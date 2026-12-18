// The model's kernels for the CUDA driver.
//
// Each kernel here is the twin of a WGSL shader in src/engine/ops.rs: the
// same name (with k_ in front), the same eight words of parameters, the same
// buffers in the same order, and the same grid, a work group of the shader
// being a block here. So the Rust that cuts a layer into dispatches is
// written once and drives either. The comments in ops.rs say what each
// kernel computes and why its sums run in the order they do; they are not
// repeated here.
//
// Most are the shader line for line. The three that carry the load (k_gemm,
// k_attn_tiles, k_conv_tiles) keep the shader's contract and are written
// for this card: tiles are staged in shared memory and multiplied on the
// tensor cores with mma.sync, f16 operands and f32 sums, which is the
// arithmetic the shaders reach through cooperative matrices. k_norm keeps
// the shader's order of additions and gives a warp to a row.
//
// Built by kernels/build.ps1 or kernels/build.sh into kernels/engine.fatbin.
// Needs compute capability 8.0. No library but the compiler's own headers.

#include <cuda_fp16.h>

typedef unsigned int u32;

#define KERNEL extern "C" __global__ void
#define INL static __device__ __forceinline__
// The shader's global_invocation_id.
#define GX (blockIdx.x * blockDim.x + threadIdx.x)
#define GY (blockIdx.y * blockDim.y + threadIdx.y)

INL u32 umin(u32 a, u32 b) { return a < b ? a : b; }
INL int iclamp(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

// Nearest bf16, ties to even: what __float2bfloat16 does.
INL float bf(float x, u32 on) {
    if (on == 0u) return x;
    u32 u = __float_as_uint(x);
    return __uint_as_float((u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u);
}

INL float4 f4(float v) { return make_float4(v, v, v, v); }
INL float4 madd(float4 acc, float4 a, float4 b) {
    return make_float4(acc.x + a.x * b.x, acc.y + a.y * b.y, acc.z + a.z * b.z, acc.w + a.w * b.w);
}
INL float lanes(float4 a) { return a.x + a.y + a.z + a.w; }

// ---------------------------------------------------------------- linear

// Abramowitz and Stegun 7.1.26, error below 1.5e-7.
INL float erf_as(float v) {
    float a = fabsf(v);
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float p = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    float s = v > 0.0f ? 1.0f : (v < 0.0f ? -1.0f : 0.0f);
    return s * (1.0f - p * expf(-a * a));
}

// What happens to a finished product s of output column n.
INL float ending(float s, u32 n, u32 mode, u32 round, const float* bias) {
    float r = bf(s, round);                                 // 0: plain
    if (mode == 1u) {                                       // 1: bias added to the stored value
        r = bf(r + bias[n], round);
    } else if (mode == 2u) {                                // 2: gelu(stored value + bias), exact
        float v = r + bias[n];
        r = bf(0.5f * v * (1.0f + erf_as(v * 0.70710678f)), round);
    } else if (mode == 3u) {                                // 3: gelu(stored value + bias), tanh form
        float v = r + bias[n];
        r = bf(0.5f * v * (1.0f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v))), round);
    } else if (mode == 4u) {                                // 4: bias as in 1, then relu
        r = fmaxf(bf(r + bias[n], round), 0.0f);
    }
    return r;
}

struct LinearU { u32 row0, k, n, mode, round, p0, p1, p2; };

KERNEL k_linear(LinearU u, const float* x, const float* w, const float* bias, float* y) {
    const u32 n = GX;
    if (n >= u.n) return;
    const u32 m = u.row0 + GY;
    const float* xr = x + (size_t)m * u.k;
    const float* wr = w + (size_t)n * u.k;
    float4 acc = f4(0.0f);
    u32 i = 0u;
    for (; i + 4u <= u.k; i += 4u) {
        acc = madd(acc, make_float4(xr[i], xr[i + 1u], xr[i + 2u], xr[i + 3u]), make_float4(wr[i], wr[i + 1u], wr[i + 2u], wr[i + 3u]));
    }
    float s = lanes(acc);
    for (; i < u.k; i++) s += xr[i] * wr[i];
    y[(size_t)m * u.n + n] = ending(s, n, u.mode, u.round, bias);
}

struct LinearFastU { u32 row0, k4, n, mode, round, m_end, p1, p2; };

// Four rows by four columns a thread. Rows and columns past the end are
// read as the last one (a shader may read past a buffer, a kernel may not)
// and their results are not stored.
KERNEL k_linear_fast(LinearFastU u, const float4* x, const float4* w, const float* bias, float* y) {
    const u32 n = GX * 4u;
    const u32 m = u.row0 + GY * 4u;
    if (n >= u.n || m >= u.m_end) return;
    const float4* xr[4];
    const float4* wr[4];
    float4 acc[4][4];
    for (int r = 0; r < 4; r++) xr[r] = x + (size_t)umin(m + r, u.m_end - 1u) * u.k4;
    for (int c = 0; c < 4; c++) wr[c] = w + (size_t)umin(n + c, u.n - 1u) * u.k4;
    for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) acc[r][c] = f4(0.0f);
    for (u32 k = 0u; k < u.k4; k++) {
        float4 a[4], b[4];
        for (int r = 0; r < 4; r++) a[r] = xr[r][k];
        for (int c = 0; c < 4; c++) b[c] = wr[c][k];
        for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) acc[r][c] = madd(acc[r][c], a[r], b[c]);
    }
    for (u32 r = 0u; r < 4u; r++) for (u32 c = 0u; c < 4u; c++) {
        if (m + r < u.m_end && n + c < u.n) y[(size_t)(m + r) * u.n + n + c] = ending(lanes(acc[r][c]), n + c, u.mode, u.round, bias);
    }
}

struct LinearEndU { u32 row0, k, n, mode, round, p0, p1, p2; };

KERNEL k_linear_end(LinearEndU u, const float* c, const float* bias, float* y) {
    const u32 n = GX;
    if (n >= u.n) return;
    const size_t i = (size_t)(u.row0 + GY) * u.n + n;
    y[i] = ending(c[i], n, u.mode, u.round, bias);
}

// ------------------------------------------------------------ layer norm

struct NormU { u32 row0, rows, d; float eps; u32 round, p0, p1, p2; };

INL float fold32(float* s) {
    for (u32 step = 16u; step > 0u; step >>= 1) {
        for (u32 l = 0u; l < step; l++) s[l] += s[l + step];
    }
    return s[0];
}

// A warp to a row: lane l adds up the elements l, l + 32, l + 64, ... and the
// 32 partial sums are joined in halves, which is the shader's order of
// additions exactly (its 32 running sums and its fold), so the two agree to
// the bit wherever the card's own arithmetic does. A block of 16 warps
// takes the 64 rows a work group of the shader takes, four rows a warp.
INL float fold_warp(float s, u32 lane) {
#pragma unroll
    for (u32 step = 16u; step > 0u; step >>= 1) {
        const float other = __shfl_down_sync(0xffffffffu, s, step);
        if (lane < step) s += other;
    }
    return __shfl_sync(0xffffffffu, s, 0);
}

KERNEL k_norm(NormU u, const float* x, const float* gamma, const float* beta, float* y) {
    const u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const float inv = 1.0f / (float)u.d;
    for (u32 r = 0u; r < 4u; r++) {
        const u32 row = blockIdx.x * 64u + warp * 4u + r;
        if (row >= u.rows) return;
        const size_t o = (size_t)(u.row0 + row) * u.d;
        float s = 0.0f;
        for (u32 i = lane; i < u.d; i += 32u) s += x[o + i];
        const float mean = fold_warp(s, lane) * inv;
        s = 0.0f;
        for (u32 i = lane; i < u.d; i += 32u) {
            float v = x[o + i] - mean;
            s += v * v;
        }
        const float inv_std = rsqrtf(fold_warp(s, lane) * inv + u.eps);
        for (u32 i = lane; i < u.d; i += 32u) y[o + i] = bf((x[o + i] - mean) * inv_std * gamma[i] + beta[i], u.round);
    }
}

// ------------------------------------------------------- token sequences

struct TokensU { u32 row0, t, s, r, d, round, p0, p1; };

KERNEL k_tokens(TokensU u, const float* patches, const float* cls, const float* pos, const float* regs, float* y) {
    const u32 d = GX;
    if (d >= u.d) return;
    const u32 row = u.row0 + GY;
    const u32 b = row / u.t, t = row % u.t;
    float v;
    if (t == 0u) {
        v = bf(cls[d] + pos[d], u.round);
    } else if (t <= u.r) {
        v = regs[(size_t)(t - 1u) * u.d + d];
    } else {
        const u32 s = t - 1u - u.r;
        v = bf(patches[((size_t)b * u.s + s) * u.d + d] + pos[(size_t)(1u + s) * u.d + d], u.round);
    }
    y[(size_t)row * u.d + d] = v;
}

struct BuildU { u32 row0, p, r, d, p0, p1, p2, p3; };

KERNEL k_build(BuildU u, const float* seq, const float* cam, const float* reg, float* y) {
    const u32 d = GX;
    if (d >= u.d) return;
    const u32 row = u.row0 + GY;
    const u32 frame = row / u.p, t = row % u.p;
    float v = seq[(size_t)row * u.d + d];
    if (t == 0u) {
        v = cam[(frame == 0u ? 0u : u.d) + d];
    } else if (t <= u.r) {
        v = reg[(size_t)(t - 1u) * u.d + d];
    }
    y[(size_t)row * u.d + d] = v;
}

// --------------------------------------------- attention, plain and tiled

struct AttnU { u32 bh0, t, h; float scale; u32 round, d, q0, p1; };

KERNEL k_attn(AttnU u, const float* qkv, float* y) {
    const u32 t = u.q0 + GX;
    if (t >= u.t) return;
    const u32 bh = u.bh0 + GY;
    const u32 b = bh / u.h, h = bh % u.h;
    const size_t row = 3u * (size_t)u.d;
    const size_t seq = (size_t)b * u.t;
    const float gain = u.scale * 1.4426950408889634f;       // scores as powers of two
    float q[64], acc[64], s[64];
    const float* qo = qkv + (seq + t) * row + h * 64u;
    for (int d = 0; d < 64; d++) { q[d] = qo[d]; acc[d] = 0.0f; }
    float top = -3.0e38f, sum = 0.0f;
    for (u32 j0 = 0u; j0 < u.t; j0 += 64u) {
        const u32 n = umin(64u, u.t - j0);
        float best = -3.0e38f;
        for (u32 j = 0u; j < n; j++) {
            const float* k = qkv + (seq + j0 + j) * row + u.d + h * 64u;
            float4 a = f4(0.0f);
            for (int d = 0; d < 64; d += 4) a = madd(a, make_float4(q[d], q[d + 1], q[d + 2], q[d + 3]), make_float4(k[d], k[d + 1], k[d + 2], k[d + 3]));
            s[j] = lanes(a) * gain;
            best = fmaxf(best, s[j]);
        }
        if (top < best) {
            const float f = exp2f(top - best);
            for (int d = 0; d < 64; d++) acc[d] *= f;
            sum *= f;
            top = best;
        }
        float part = 0.0f;
        for (u32 j = 0u; j < n; j++) {
            const float p = exp2f(s[j] - top);
            part += p;
            const float pr = bf(p, u.round);
            const float* v = qkv + (seq + j0 + j) * row + 2u * u.d + h * 64u;
            for (int d = 0; d < 64; d++) acc[d] += pr * v[d];
        }
        sum += part;
    }
    float* yo = y + (seq + t) * u.d + h * 64u;
    for (int d = 0; d < 64; d++) yo[d] = bf(acc[d] / sum, u.round);
}

struct TiledU { u32 q0, q_end, k0, kt, flags; float scale; u32 t, h; };

// Padded query index -> (photo, head, token).
struct Place { u32 b, hd, z; };
INL Place place(const TiledU& u, u32 pr) {
    const u32 tp = (u.t + 3u) & 0xfffffffcu;
    const u32 bh = pr / tp;
    Place p = { bh / u.h, bh % u.h, pr % tp };
    return p;
}

KERNEL k_scores(TiledU u, const float4* qkv, float4* sc) {
    const u32 pr = u.q0 + GX * 4u;
    if (pr >= u.q_end) return;
    const Place at = place(u, pr);
    const size_t stride = (size_t)u.h * 48u;                // a token's row, in fours
    const float gain = u.scale * 1.4426950408889634f;
    const float4* kb = qkv + ((size_t)at.b * u.t + u.k0) * stride + (u.h + at.hd) * 16u;
    const float4* qo[4];
    for (u32 r = 0u; r < 4u; r++) qo[r] = qkv + ((size_t)at.b * u.t + umin(at.z + r, u.t - 1u)) * stride + at.hd * 16u;
    for (u32 n = 0u; n < u.kt; n += 4u) {
        const float4* ko[4];
        float4 acc[4][4];
        for (u32 c = 0u; c < 4u; c++) ko[c] = kb + (size_t)umin(n + c, u.kt - 1u) * stride;
        for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) acc[r][c] = f4(0.0f);
        for (u32 i = 0u; i < 16u; i++) {
            float4 a[4], w[4];
            for (int r = 0; r < 4; r++) a[r] = qo[r][i];
            for (int c = 0; c < 4; c++) w[c] = ko[c][i];
            for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) acc[r][c] = madd(acc[r][c], a[r], w[c]);
        }
        for (u32 r = 0u; r < 4u; r++) {
            sc[((size_t)(pr + r - u.q0) * 64u + n) / 4u] =
                make_float4(lanes(acc[r][0]) * gain, lanes(acc[r][1]) * gain, lanes(acc[r][2]) * gain, lanes(acc[r][3]) * gain);
        }
    }
}

KERNEL k_fold(TiledU u, const float* sc, float* pb, float4* st) {
    const u32 pr = u.q0 + GX;
    if (pr >= u.q_end || place(u, pr).z >= u.t) return;
    const size_t base = (size_t)(pr - u.q0) * 64u;
    float top = -3.0e38f, sum = 0.0f;
    if ((u.flags & 1u) == 0u) {
        top = st[pr].x;
        sum = st[pr].y;
    }
    float best = -3.0e38f;
    for (u32 j = 0u; j < u.kt; j++) best = fmaxf(best, sc[base + j]);
    float f = 1.0f;
    if (top < best) {
        f = exp2f(top - best);
        sum *= f;
        top = best;
    }
    float part = 0.0f;
    for (u32 j = 0u; j < u.kt; j++) {
        const float p = exp2f(sc[base + j] - top);
        part += p;
        pb[base + j] = bf(p, (u.flags >> 1) & 1u);
    }
    st[pr] = make_float4(top, sum + part, f, 0.0f);
}

KERNEL k_pv(TiledU u, const float* pb, const float4* qkv, const float4* st, float4* oa) {
    const u32 c0 = GX * 4u;
    const u32 pr = u.q0 + GY * 4u;
    if (c0 >= 16u || pr >= u.q_end) return;
    const Place at = place(u, pr);
    const size_t stride = (size_t)u.h * 48u;
    const float4* vb = qkv + ((size_t)at.b * u.t + u.k0) * stride + (2u * u.h + at.hd) * 16u + c0;
    const bool first = (u.flags & 1u) == 1u;
    const float* so[4];
    float4* oo[4];
    float4 acc[4][4];
    for (u32 r = 0u; r < 4u; r++) {
        so[r] = pb + (size_t)(pr + r - u.q0) * 64u;
        oo[r] = oa + (size_t)(pr + r) * 16u + c0;
        for (int c = 0; c < 4; c++) acc[r][c] = f4(0.0f);
    }
    if (!first) {
        for (u32 r = 0u; r < 4u; r++) {
            const float f = st[pr + r].z;
            for (int c = 0; c < 4; c++) {
                const float4 o = oo[r][c];
                acc[r][c] = make_float4(o.x * f, o.y * f, o.z * f, o.w * f);
            }
        }
    }
    for (u32 j = 0u; j < u.kt; j++) {
        float p[4];
        float4 v[4];
        for (int r = 0; r < 4; r++) p[r] = so[r][j];
        for (int c = 0; c < 4; c++) v[c] = vb[(size_t)j * stride + c];
        for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) acc[r][c] = madd(acc[r][c], f4(p[r]), v[c]);
    }
    for (u32 r = 0u; r < 4u; r++) {
        if (at.z + r < u.t) {
            for (int c = 0; c < 4; c++) oo[r][c] = acc[r][c];
        }
    }
}

KERNEL k_finish(TiledU u, const float4* oa, const float4* st, float4* y) {
    const u32 pr = u.q0 + GX;
    if (pr >= u.q_end) return;
    const Place at = place(u, pr);
    if (at.z >= u.t) return;
    const float sum = st[pr].y;
    const u32 on = (u.flags >> 1) & 1u;
    float4* o = y + ((size_t)at.b * u.t + at.z) * u.h * 16u + at.hd * 16u;
    for (u32 i = 0u; i < 16u; i++) {
        const float4 v = oa[(size_t)pr * 16u + i];
        o[i] = make_float4(bf(v.x / sum, on), bf(v.y / sum, on), bf(v.z / sum, on), bf(v.w / sum, on));
    }
}

// ------------------------------------------------ the small ones per row

struct ResidualU { u32 row0, d, round, plain, p1, p2, p3, p4; };

KERNEL k_residual(ResidualU u, const float* delta, const float* bias, const float* gamma, float* x) {
    const u32 c = GX;
    if (c >= u.d) return;
    const size_t i = (size_t)(u.row0 + GY) * u.d + c;
    if (u.plain == 1u) {
        x[i] = bf(x[i] + delta[i] + bias[c], u.round);
    } else {
        x[i] = bf(x[i] + (delta[i] + bias[c]) * gamma[c], u.round);
    }
}

struct ScaleU { u32 row0, d, round, p0, p1, p2, p3, p4; };

KERNEL k_scale(ScaleU u, const float* s, float* x) {
    const u32 c = GX;
    if (c >= u.d) return;
    const size_t i = (size_t)(u.row0 + GY) * u.d + c;
    x[i] = bf(x[i] * s[c], u.round);
}

struct ChanU { u32 row0, c, relu, round, p0, p1, p2, p3; };

KERNEL k_chan(ChanU u, const float* x, const float* t, float* y) {
    const u32 c = GX;
    if (c >= u.c) return;
    const size_t i = (size_t)(u.row0 + GY) * u.c + c;
    float v = (x[i] + t[c]) * t[u.c + c] + t[2u * u.c + c];
    if (u.relu == 1u) v = fmaxf(v, 0.0f);
    y[i] = bf(v, u.round);
}

// ------------------------------------------------- queries and keys ready

struct QkprepU { u32 item0, count, h; float eps; u32 round, pw, p, d; };

INL void norm64(float* v, const float* qn, float eps) {
    float s[32];
    for (int l = 0; l < 32; l++) s[l] = v[l] + v[l + 32];
    const float mean = fold32(s) * (1.0f / 64.0f);
    for (int l = 0; l < 32; l++) {
        const float da = v[l] - mean, db = v[l + 32] - mean;
        s[l] = da * da + db * db;
    }
    const float inv = rsqrtf(fold32(s) * (1.0f / 64.0f) + eps);
    for (int i = 0; i < 64; i++) v[i] = (v[i] - mean) * inv * qn[i] + qn[64 + i];
}

// Dims 0..31 turn with the row, 32..63 with the column; dim l pairs with l + 16.
INL void rope(float* v, const float* rt, u32 py, u32 px) {
    for (u32 l = 0u; l < 16u; l++) {
        const float cy = rt[py * 32u + l], sy = rt[py * 32u + 16u + l];
        const float cx = rt[px * 32u + l], sx = rt[px * 32u + 16u + l];
        const float a0 = v[l], a1 = v[l + 16u], b0 = v[l + 32u], b1 = v[l + 48u];
        v[l] = a0 * cy - a1 * sy;
        v[l + 16u] = a0 * sy + a1 * cy;
        v[l + 32u] = b0 * cx - b1 * sx;
        v[l + 48u] = b0 * sx + b1 * cx;
    }
}

KERNEL k_qkprep(QkprepU u, const float* qkv, const float* bias, const float* qn, const float* rt, float* y) {
    if (GX >= u.count) return;
    const u32 item = u.item0 + GX;
    const u32 row = item / u.h, hh = item % u.h;
    const size_t base = (size_t)row * 3u * u.d + hh * 64u;
    const u32 bo = hh * 64u;
    float q[64], k[64];
    for (u32 i = 0u; i < 64u; i++) {
        q[i] = qkv[base + i] + bias[bo + i];
        k[i] = qkv[base + u.d + i] + bias[u.d + bo + i];
        y[base + 2u * u.d + i] = bf(qkv[base + 2u * u.d + i] + bias[2u * u.d + bo + i], u.round);
    }
    norm64(q, qn, u.eps);
    norm64(k, qn + 128, u.eps);
    if (u.pw > 0u) {
        const u32 t = row % u.p;
        u32 py = 0u, px = 0u;
        if (t >= 5u) {
            py = (t - 5u) / u.pw + 1u;
            px = (t - 5u) % u.pw + 1u;
        }
        rope(q, rt, py, px);
        rope(k, rt, py, px);
    }
    for (u32 i = 0u; i < 64u; i++) {
        y[base + i] = bf(q[i], u.round);
        y[base + u.d + i] = bf(k[i], u.round);
    }
}

// ----------------------------------------------- pictures, channels last

struct ConvtU { u32 pix0, wi, cprev, cout, round, p0, p1, p2; };

KERNEL k_convt(ConvtU u, const float* x, const float* w, const float* uv, const float* bias, float* y) {
    const u32 oc = GX;
    if (oc >= u.cout) return;
    const u32 opix = u.pix0 + GY;
    const u32 wo2 = 2u * u.wi;
    const u32 ow = opix % wo2, oh = opix / wo2;
    const u32 m = (oh / 2u) * u.wi + ow / 2u;
    const u32 tap = (oh & 1u) * 2u + (ow & 1u);
    const u32 k = u.cprev + 2u;
    const float* xr = x + (size_t)m * u.cprev;
    const float* wr = w + ((size_t)tap * u.cout + oc) * k;
    float4 acc = f4(0.0f);
    u32 i = 0u;
    for (; i + 4u <= u.cprev; i += 4u) {
        acc = madd(acc, make_float4(xr[i], xr[i + 1u], xr[i + 2u], xr[i + 3u]), make_float4(wr[i], wr[i + 1u], wr[i + 2u], wr[i + 3u]));
    }
    float s = lanes(acc);
    for (; i < u.cprev; i++) s += xr[i] * wr[i];
    s += uv[2u * (size_t)m] * wr[u.cprev] + uv[2u * (size_t)m + 1u] * wr[u.cprev + 1u];
    y[(size_t)opix * u.cout + oc] = bf(s + bias[oc], u.round);
}

struct Conv3U { u32 pix0, h, w, cin, cout, round, p0, p1; };

KERNEL k_conv3(Conv3U u, const float* x, const float* wt, float* y) {
    const u32 oc = GX;
    if (oc >= u.cout) return;
    const u32 pix = u.pix0 + GY;
    const int py = (int)(pix / u.w), px = (int)(pix % u.w);
    float4 acc = f4(0.0f);
    float tail = 0.0f;
    for (u32 t = 0u; t < 9u; t++) {
        const u32 yy = (u32)iclamp(py + (int)(t / 3u) - 1, 0, (int)u.h - 1);
        const u32 xx = (u32)iclamp(px + (int)(t % 3u) - 1, 0, (int)u.w - 1);
        const float* xr = x + ((size_t)yy * u.w + xx) * u.cin;
        const float* wr = wt + ((size_t)oc * 9u + t) * u.cin;
        u32 i = 0u;
        for (; i + 4u <= u.cin; i += 4u) {
            acc = madd(acc, make_float4(xr[i], xr[i + 1u], xr[i + 2u], xr[i + 3u]), make_float4(wr[i], wr[i + 1u], wr[i + 2u], wr[i + 3u]));
        }
        for (; i < u.cin; i++) tail += xr[i] * wr[i];
    }
    y[(size_t)pix * u.cout + oc] = bf(lanes(acc) + tail, u.round);
}

struct Conv3FastU { u32 pix0, h, w, cin4, cout, round, pix_end, p1; };

KERNEL k_conv3_fast(Conv3FastU u, const float4* x, const float4* wt, float* y) {
    const u32 oc = GX * 4u;
    const u32 pix = u.pix0 + GY * 4u;
    if (oc >= u.cout || pix >= u.pix_end) return;
    float4 acc[4][4];
    for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) acc[r][c] = f4(0.0f);
    for (u32 t = 0u; t < 9u; t++) {
        const float4* xo[4];
        const float4* wo[4];
        for (u32 r = 0u; r < 4u; r++) {
            const u32 p = umin(pix + r, u.h * u.w - 1u);
            const u32 yy = (u32)iclamp((int)(p / u.w) + (int)(t / 3u) - 1, 0, (int)u.h - 1);
            const u32 xx = (u32)iclamp((int)(p % u.w) + (int)(t % 3u) - 1, 0, (int)u.w - 1);
            xo[r] = x + ((size_t)yy * u.w + xx) * u.cin4;
        }
        for (u32 c = 0u; c < 4u; c++) wo[c] = wt + ((size_t)umin(oc + c, u.cout - 1u) * 9u + t) * u.cin4;
        for (u32 i = 0u; i < u.cin4; i++) {
            float4 a[4], w[4];
            for (int r = 0; r < 4; r++) a[r] = xo[r][i];
            for (int c = 0; c < 4; c++) w[c] = wo[c][i];
            for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) acc[r][c] = madd(acc[r][c], a[r], w[c]);
        }
    }
    for (u32 r = 0u; r < 4u; r++) for (u32 c = 0u; c < 4u; c++) {
        if (pix + r < u.pix_end && oc + c < u.cout) y[(size_t)(pix + r) * u.cout + oc + c] = bf(lanes(acc[r][c]), u.round);
    }
}

struct GnsumU { u32 h, w, c, groups, biased, segs, p1, p2; };

// Pixels a thread sums: SEG in ops.rs.
#define SEG 8u

KERNEL k_gnsum(GnsumU u, const float* x, const float* bias, float* y) {
    const u32 per = u.h * u.segs;
    const u32 id = GX;
    if (id >= u.groups * per) return;
    const u32 grp = id / per;
    const u32 row = (id % per) / u.segs;
    const u32 p0 = (id % u.segs) * SEG;
    const u32 p1 = umin(p0 + SEG, u.w);
    const u32 cg = u.c / u.groups;
    const u32 c0 = grp * cg;
    float s = 0.0f, s2 = 0.0f;
    for (u32 px = p0; px < p1; px++) {
        const float* xr = x + ((size_t)row * u.w + px) * u.c + c0;
        float4 a = f4(0.0f), b = f4(0.0f);
        for (u32 ch = 0u; ch < cg; ch += 4u) {
            float4 v = make_float4(xr[ch], xr[ch + 1u], xr[ch + 2u], xr[ch + 3u]);
            if (u.biased == 1u) {
                v = make_float4(v.x + bias[c0 + ch], v.y + bias[c0 + ch + 1u], v.z + bias[c0 + ch + 2u], v.w + bias[c0 + ch + 3u]);
            }
            a = make_float4(a.x + v.x, a.y + v.y, a.z + v.z, a.w + v.w);
            b = madd(b, v, v);
        }
        s += (a.x + a.y) + (a.z + a.w);
        s2 += (b.x + b.y) + (b.z + b.w);
    }
    y[2u * (size_t)id] = s;
    y[2u * (size_t)id + 1u] = s2;
}

struct GnfinU { u32 per, c, groups, biased; float n, eps; u32 p0, p1; };

// One block per group. Each addition keeps what it rounded away, so the
// total does not depend on how the picture was cut up. Nothing here may be
// reordered by the compiler: built without fast-math.
KERNEL k_gnfin(GnfinU u, const float* part, const float* bias, const float* gb, float* tab) {
    __shared__ float ws[64][4];             // per thread: sum, its rounding, squares, their rounding
    const u32 grp = blockIdx.x, li = threadIdx.x;
    float s = 0.0f, sc = 0.0f, q = 0.0f, qc = 0.0f;
    for (u32 i = li; i < u.per; i += 64u) {
        const size_t o = 2u * ((size_t)grp * u.per + i);
        const float a = part[o];
        const float st = s + a;
        const float sz = st - s;
        sc += (s - (st - sz)) + (a - sz);
        s = st;
        const float b = part[o + 1u];
        const float qt = q + b;
        const float qz = qt - q;
        qc += (q - (qt - qz)) + (b - qz);
        q = qt;
    }
    ws[li][0] = s; ws[li][1] = sc; ws[li][2] = q; ws[li][3] = qc;
    __syncthreads();
    s = 0.0f; sc = 0.0f; q = 0.0f; qc = 0.0f;
    for (u32 j = 0u; j < 64u; j++) {
        const float px = ws[j][0], py = ws[j][1], pz = ws[j][2], pw = ws[j][3];
        const float st = s + px;
        const float sz = st - s;
        sc += ((s - (st - sz)) + (px - sz)) + py;
        s = st;
        const float qt = q + pz;
        const float qz = qt - q;
        qc += ((q - (qt - qz)) + (pz - qz)) + pw;
        q = qt;
    }
    const float mean = (s + sc) / u.n;
    const float spread = (q + qc) / u.n - mean * mean;
    const float inv = 1.0f / sqrtf(spread + u.eps);
    const u32 cg = u.c / u.groups;
    for (u32 ch = grp * cg + li; ch < (grp + 1u) * cg; ch += 64u) {
        tab[ch] = u.biased == 1u ? bias[ch] - mean : -mean;
        tab[u.c + ch] = inv * gb[ch];
        tab[2u * u.c + ch] = gb[u.c + ch];
    }
}

struct ResizeU { u32 pix0, hi, wi, ho, wo, c, round, co; };

KERNEL k_resize(ResizeU u, const float* x, const float* uv, float* y) {
    const u32 c = GX;
    const u32 co = u.co;
    if (c >= co) return;
    const u32 pix = u.pix0 + GY;
    float* out = y + (size_t)pix * co + c;
    if (c >= u.c + 2u) {
        *out = 0.0f;
        return;
    }
    if (c >= u.c) {
        *out = uv[2u * (size_t)pix + c - u.c];
        return;
    }
    const u32 ox = pix % u.wo, oy = pix / u.wo;
    const float fy = ((float)oy + 0.5f) * (float)u.hi / (float)u.ho - 0.5f;
    const float fx = ((float)ox + 0.5f) * (float)u.wi / (float)u.wo - 0.5f;
    const int y0 = (int)floorf(fy), x0 = (int)floorf(fx);
    const float wy = fy - (float)y0, wx = fx - (float)x0;
    const u32 ya = (u32)iclamp(y0, 0, (int)u.hi - 1), yb = (u32)iclamp(y0 + 1, 0, (int)u.hi - 1);
    const u32 xa = (u32)iclamp(x0, 0, (int)u.wi - 1), xb = (u32)iclamp(x0 + 1, 0, (int)u.wi - 1);
    const float v00 = x[((size_t)ya * u.wi + xa) * u.c + c];
    const float v01 = x[((size_t)ya * u.wi + xb) * u.c + c];
    const float v10 = x[((size_t)yb * u.wi + xa) * u.c + c];
    const float v11 = x[((size_t)yb * u.wi + xb) * u.c + c];
    *out = bf((v00 * (1.0f - wx) + v01 * wx) * (1.0f - wy) + (v10 * (1.0f - wx) + v11 * wx) * wy, u.round);
}

// --------------------------------------------------------------- weights

struct FilterU { u32 row0, cin, cw, round, p0, p1, p2, p3; };

KERNEL k_filter(FilterU u, const float* x, float* y) {
    const u32 ci = GX;
    if (ci >= u.cw) return;
    const u32 row = u.row0 + GY;
    float v = 0.0f;
    if (ci < u.cin) v = bf(x[((size_t)(row / 9u) * u.cin + ci) * 9u + row % 9u], u.round);
    y[(size_t)row * u.cw + ci] = v;
}

struct UnhalfU { u32 i0, n, p0, p1, p2, p3, p4, p5; };

KERNEL k_unhalf(UnhalfU u, const u32* x, float* y) {
    const u32 gx = GX;
    const u32 i = u.i0 + GY * 4096u + gx;
    if (gx >= 4096u || i >= u.n) return;
    y[i] = __uint_as_float(((x[i / 2u] >> ((i & 1u) * 16u)) & 0xffffu) << 16);
}

// ------------------------------------------------- f32 to f16, with room

// One f32 to f16 as the shaders do it: held to the largest f16, and below
// 2^-14, where an f16 moves in steps of 2^-24, rounded to a step first.
INL __half to_half(float v) {
    v = fminf(fmaxf(v, -65504.0f), 65504.0f);
    if (fabsf(v) < 6.103515625e-5f) v = rintf(v * 16777216.0f) / 16777216.0f;
    return __float2half_rn(v);
}

struct Half4 { __half x, y, z, w; };
INL Half4 to_half4(float4 v) {
    Half4 h = { to_half(v.x), to_half(v.y), to_half(v.z), to_half(v.w) };
    return h;
}

struct PackU { u32 row0, rows, k4, kin4, p1, p2, p3, p4; };

KERNEL k_pack(PackU u, const float4* x, Half4* y) {
    const u32 c = GX;
    if (c >= u.k4) return;
    const u32 row = u.row0 + GY;
    float4 v = f4(0.0f);
    if (row < u.rows && c < u.kin4) v = x[(size_t)row * u.kin4 + c];
    y[(size_t)row * u.k4 + c] = to_half4(v);
}

struct ConvtPackU { u32 row0, rows, k4, c4, p1, p2, p3, p4; };

KERNEL k_convt_pack(ConvtPackU u, const float4* x, const float* uv, Half4* y) {
    const u32 c = GX;
    if (c >= u.k4) return;
    const u32 row = u.row0 + GY;
    float4 v = f4(0.0f);
    if (row < u.rows) {
        if (c < u.c4) v = x[(size_t)row * u.c4 + c];
        if (c == u.c4) v = make_float4(uv[2u * (size_t)row], uv[2u * (size_t)row + 1u], 0.0f, 0.0f);
    }
    y[(size_t)row * u.k4 + c] = to_half4(v);
}

struct ConvtEndU { u32 pix0, wi, cout, round, p0, p1, p2, p3; };

KERNEL k_convt_end(ConvtEndU u, const float* c, const float* bias, float* y) {
    const u32 oc = GX;
    if (oc >= u.cout) return;
    const u32 opix = u.pix0 + GY;
    const u32 wo2 = 2u * u.wi;
    const u32 ow = opix % wo2, oh = opix / wo2;
    const u32 m = (oh / 2u) * u.wi + ow / 2u;
    const u32 tap = (oh & 1u) * 2u + (ow & 1u);
    y[(size_t)opix * u.cout + oc] = bf(c[((size_t)m * 4u + tap) * u.cout + oc] + bias[oc], u.round);
}

struct PadPackU { u32 p0, h, w, cin4, cinp4, p1, p2, p3; };

KERNEL k_pad_pack(PadPackU u, const float4* x, Half4* y) {
    const u32 c = GX;
    if (c >= u.cinp4) return;
    const u32 pp = u.p0 + GY;
    const u32 wide = u.w + 2u;
    float4 v = f4(0.0f);
    if (c < u.cin4 && pp < (u.h + 2u) * wide) {
        const u32 sy = (u32)iclamp((int)(pp / wide) - 1, 0, (int)u.h - 1);
        const u32 sx = (u32)iclamp((int)(pp % wide) - 1, 0, (int)u.w - 1);
        v = x[((size_t)sy * u.w + sx) * u.cin4 + c];
    }
    y[(size_t)pp * u.cinp4 + c] = to_half4(v);
}

struct ConvEndU { u32 p0, w, wp, cout, round, p1, p2, p3; };

KERNEL k_conv_end(ConvEndU u, const float* c, float* y) {
    const u32 oc = GX;
    if (oc >= u.cout) return;
    const u32 pix = u.p0 + GY;
    y[(size_t)pix * u.cout + oc] = bf(c[((size_t)(pix / u.w) * u.wp + pix % u.w) * u.cout + oc], u.round);
}

// ========================================================== tensor cores
//
// One mma.sync multiplies a 16 x 16 tile of f16 by a 16 x 8 tile of f16 and
// adds the 16 x 8 products to f32 sums. The 32 threads of a warp hold the
// three tiles between them. With g = lane / 4 and t = lane % 4, a thread holds
//   of A (16 rows by 16 of the inner dimension), four pairs:
//       row g, inner 2t and 2t+1;  row g+8, the same;
//       row g, inner 2t+8 and 2t+9;  row g+8, the same;
//   of B (16 of the inner dimension by 8 columns), two pairs:
//       column g, inner 2t and 2t+1;  column g, inner 2t+8 and 2t+9;
//   of the sums (16 rows by 8 columns), four numbers:
//       row g, columns 2t and 2t+1;  row g+8, columns 2t and 2t+1.
// A pair is two f16 side by side in one 32-bit word, the lower index in the
// low half. So where a tile lies in memory with its inner dimension running
// along a row, every pair is one 32-bit read, and ldmatrix reads a whole
// operand's worth of them out of shared memory at once (tiles4, below).
// `vdvlt engine --check` holds every kernel built on this against the same
// sums on the CPU.

INL void mma(float* c, const u32* a, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

INL u32 pair(const __half* p) { return *(const u32*)p; }

// Four 8 x 8 tiles of f16 out of shared memory in one instruction. Each lane
// names one row of 8 (lanes 0-7 the rows of the first tile, 8-15 of the
// second, and so on); lane 4i + j receives, of each tile, row i's elements
// 2j and 2j+1 as a pair. That is a lane's share of an mma operand.
INL void tiles4(u32* r, const __half* row) {
    const u32 at = (u32)__cvta_generic_to_shared(row);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(at));
}

// The same with each tile turned over: lane 4i + j receives column i's
// elements 2j and 2j+1.
INL void tiles4t(u32* r, const __half* row) {
    const u32 at = (u32)__cvta_generic_to_shared(row);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(at));
}

// A staged tile holds up to 64 f16 along a row. Its rows are 72 apart: with
// 36 words to a row, the eight rows of an 8 x 8 tile start in eight
// different banks of shared memory. At 64 apart they would all start in one.
#define PITCH 72u

// Copy `rows` rows of `kc` f16 (a multiple of 16) into a staged tile, 16
// bytes a read, the block's threads sharing the work. `step` is the distance
// between the rows where they come from, in f16.
INL void stage(u32* tile, const __half* from, size_t step, u32 rows, u32 kc, u32 threads) {
    const u32 per = kc >> 3;
    for (u32 i = threadIdx.x; i < rows * per; i += threads) {
        const u32 row = i / per, v = i % per;
        ((uint4*)(tile + row * (PITCH / 2u)))[v] = ((const uint4*)(from + (size_t)row * step))[v];
    }
}

// One warp's share of a staged step: its 16 rows of `a` against `tiles`
// columns-of-8 of `b`, over `kc` of the inner dimension.
template <int TILES>
INL void multiply(float acc[][4], const u32* sa, const u32* sb, u32 kc, u32 warp, u32 lane) {
    // This lane's row in each of the four tiles an instruction loads: for a,
    // rows 0-7 and 8-15 of the warp's 16, at the inner dimension's first and
    // second eight; for b, two columns-of-8 at the same two eights.
    const u32 m = lane >> 3, r = lane & 7u;
    const __half* ra = (const __half*)sa + (warp * 16u + 8u * (m & 1u) + r) * PITCH + 8u * (m >> 1);
    const __half* rb = (const __half*)sb + (8u * (m >> 1) + r) * PITCH + 8u * (m & 1u);
    for (u32 ks = 0u; ks < kc; ks += 16u) {
        u32 fa[4];
        tiles4(fa, ra + ks);
#pragma unroll
        for (int j = 0; j < TILES; j += 2) {
            u32 fb[4];
            tiles4(fb, rb + j * 8u * PITCH + ks);
            mma(acc[j], fa, fb[0], fb[1]);
            mma(acc[j + 1], fa, fb[2], fb[3]);
        }
    }
}

struct GemmU { u32 row0, n, k, p0, p1, p2, p3, p4; };

// c[M,N] = a[M,K] . w[N,K]^T. A block of four warps owns 64 rows by 64
// columns; each warp owns 16 of the rows.
KERNEL k_gemm(GemmU u, const __half* a, const __half* w, float* c) {
    __shared__ __align__(16) u32 sa[64u * PITCH / 2u];
    __shared__ __align__(16) u32 sb[64u * PITCH / 2u];
    const u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, g = lane >> 2, t = lane & 3u;
    const u32 n0 = blockIdx.x * 64u, m0 = u.row0 + blockIdx.y * 64u;
    const __half* ap = a + (size_t)m0 * u.k;
    const __half* wp = w + (size_t)n0 * u.k;
    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    for (u32 k0 = 0u; k0 < u.k; k0 += 64u) {
        const u32 kc = umin(64u, u.k - k0);
        stage(sa, ap + k0, u.k, 64u, kc, 128u);
        stage(sb, wp + k0, u.k, 64u, kc, 128u);
        __syncthreads();
        multiply<8>(acc, sa, sb, kc, warp, lane);
        __syncthreads();
    }
    float* cr = c + (size_t)(m0 + warp * 16u + g) * u.n + n0 + 2u * t;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        *(float2*)(cr + 8 * j) = make_float2(acc[j][0], acc[j][1]);
        *(float2*)(cr + 8u * (size_t)u.n + 8 * j) = make_float2(acc[j][2], acc[j][3]);
    }
}

struct ConvU { u32 t0, w, wp, cinp, cout, p0, p1, p2; };

// The 3x3 convolution: a block of two warps owns 32 pixels of one row by 32
// output channels. It is the product above with nine places to read a from,
// one per tap of the filter.
KERNEL k_conv_tiles(ConvU u, const __half* x, const __half* wt, float* c) {
    __shared__ __align__(16) u32 sa[32u * PITCH / 2u];
    __shared__ __align__(16) u32 sb[32u * PITCH / 2u];
    const u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, g = lane >> 2, t = lane & 3u;
    const u32 n0 = blockIdx.x * 32u;
    const u32 pt = u.t0 + blockIdx.y;
    const u32 per = u.wp / 32u;
    const u32 yy = pt / per, xx = (pt % per) * 32u;
    float acc[4][4];
#pragma unroll
    for (int j = 0; j < 4; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    for (u32 tap = 0u; tap < 9u; tap++) {
        const __half* ap = x + ((size_t)(yy + tap / 3u) * (u.w + 2u) + xx + tap % 3u) * u.cinp;
        const __half* bp = wt + ((size_t)n0 * 9u + tap) * u.cinp;
        for (u32 k0 = 0u; k0 < u.cinp; k0 += 64u) {
            const u32 kc = umin(64u, u.cinp - k0);
            stage(sa, ap + k0, u.cinp, 32u, kc, 64u);
            stage(sb, bp + k0, 9u * (size_t)u.cinp, 32u, kc, 64u);
            __syncthreads();
            multiply<4>(acc, sa, sb, kc, warp, lane);
            __syncthreads();
        }
    }
    float* cr = c + ((size_t)yy * u.wp + xx + warp * 16u + g) * u.cout + n0 + 2u * t;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        *(float2*)(cr + 8 * j) = make_float2(acc[j][0], acc[j][1]);
        *(float2*)(cr + 8u * (size_t)u.cout + 8 * j) = make_float2(acc[j][2], acc[j][3]);
    }
}

struct AttnTilesU { u32 q0, t, h, round; float scale; u32 p0, p1, p2; };

// 2^x by the card's own instruction, within two units in the last place: one
// instruction where exp2f is a routine. A weight is rounded to bf16 as soon
// as it is made, which is far coarser than that. The plain kernels (k_attn,
// k_fold) keep exp2f.
INL float ex2(float x) {
    float r;
    asm volatile("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
    return r;
}

INL u32 halves(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *(const u32*)&h;
}

// Attention in one kernel, nothing in the card's memory between the two
// products. A block of four warps owns 64 queries of one head, 16 a warp,
// and walks the keys 64 at a time:
//   scores = Q K^T on the tensor cores;
//   each query's 64 scores to weights, with its running maximum and sum;
//   output so far rescaled where the maximum rose;
//   output += weights V on the tensor cores.
// Everything of a query lives in the registers of the four threads that
// share its row of the sums, so the maximum and the sum are taken across
// those four. The weights go to the second product where they are: a
// thread's share of the sums of two neighbouring 8-wide tiles is exactly its
// share of one 16-wide left operand.
//
// The arithmetic is the plain kernel's (k_attn), except inside the two
// products and in a query's sum of weights, where the order is this one's,
// and in 2^x (ex2, above).
//
// Measured on an RTX 4060 Ti, 54712 tokens by 12 heads: 243 ms, of which
// about 190 are the multiplies themselves, 24 the staging and 27 the
// arithmetic between the products. Reading the tiles a pair at a time and
// turning the values over by hand while staging took 282; exp2f for 2^x,
// and a key mask applied where no key is past the end, 320.
//
// Queries are numbered over a padded grid, each sequence's length rounded up
// to 64. q is f16 with 64 rows of zeros after its last, so a tile past the
// end of a sequence reads numbers that are never used.
KERNEL k_attn_tiles(AttnTilesU u, const __half* q, float* y) {
    __shared__ __align__(16) u32 sk[64u * PITCH / 2u];      // keys: [key][dim]
    __shared__ __align__(16) u32 sv[64u * PITCH / 2u];      // values: [key][dim]
    const u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, g = lane >> 2, t = lane & 3u;
    const u32 lm = lane >> 3, lr = lane & 7u;               // the tile and the row this lane names to a load
    const u32 tp = (u.t + 63u) & 0xffffffc0u;
    const u32 pr = u.q0 + blockIdx.x * 64u;
    const u32 bh = pr / tp;
    const u32 b = bh / u.h, hd = bh % u.h, z = pr % tp;
    const size_t stride = (size_t)u.h * 192u;
    const __half* seq = q + (size_t)b * u.t * stride;
    const __half* kp = seq + (u.h + hd) * 64u;
    const __half* vp = seq + (2u * u.h + hd) * 64u;
    const float gain = u.scale * 1.4426950408889634f;       // scores as powers of two

    // This warp's 16 queries, held for the whole walk.
    const __half* qp = seq + (size_t)(z + warp * 16u + g) * stride + hd * 64u + 2u * t;
    u32 fq[4][4];
#pragma unroll
    for (u32 ks = 0u; ks < 4u; ks++) {
        fq[ks][0] = pair(qp + ks * 16u);
        fq[ks][1] = pair(qp + 8u * stride + ks * 16u);
        fq[ks][2] = pair(qp + ks * 16u + 8u);
        fq[ks][3] = pair(qp + 8u * stride + ks * 16u + 8u);
    }

    // Index 0 is the thread's query g, index 1 its query g + 8.
    float top[2] = { -3.0e38f, -3.0e38f };
    float sum[2] = { 0.0f, 0.0f };
    float o[8][4];
#pragma unroll
    for (int j = 0; j < 8; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;

    for (u32 k0 = 0u; k0 < u.t; k0 += 64u) {
        const u32 kt = umin(64u, u.t - k0);
        for (u32 i = threadIdx.x; i < 512u; i += 128u) {
            const u32 key = i >> 3, v = i & 7u;
            ((uint4*)(sk + key * (PITCH / 2u)))[v] = ((const uint4*)(kp + (size_t)(k0 + key) * stride))[v];
            ((uint4*)(sv + key * (PITCH / 2u)))[v] = ((const uint4*)(vp + (size_t)(k0 + key) * stride))[v];
        }
        __syncthreads();

        float s[8][4];
#pragma unroll
        for (int j = 0; j < 8; j++) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.0f;
        // Keys lie [key][dim], which is the right operand as it is: two
        // columns-of-8 keys at the first and second eight of 16 dims.
        const __half* rk = (const __half*)sk + (8u * (lm >> 1) + lr) * PITCH + 8u * (lm & 1u);
#pragma unroll
        for (u32 ks = 0u; ks < 4u; ks++) {
#pragma unroll
            for (u32 j = 0u; j < 8u; j += 2u) {
                u32 fb[4];
                tiles4(fb, rk + j * 8u * PITCH + ks * 16u);
                mma(s[j], fq[ks], fb[0], fb[1]);
                mma(s[j + 1u], fq[ks], fb[2], fb[3]);
            }
        }

        // A key past the end of the sequence scores as low as a number goes:
        // it never wins the maximum and its weight comes out as exactly zero.
        float best[2] = { -3.0e38f, -3.0e38f };
        if (kt == 64u) {
#pragma unroll
            for (u32 j = 0u; j < 8u; j++) {
#pragma unroll
                for (u32 i = 0u; i < 4u; i++) {
                    const float x = s[j][i] * gain;
                    s[j][i] = x;
                    best[i >> 1] = fmaxf(best[i >> 1], x);
                }
            }
        } else {
#pragma unroll
            for (u32 j = 0u; j < 8u; j++) {
#pragma unroll
                for (u32 i = 0u; i < 4u; i++) {
                    const float x = (8u * j + 2u * t + (i & 1u) < kt) ? s[j][i] * gain : -3.0e38f;
                    s[j][i] = x;
                    best[i >> 1] = fmaxf(best[i >> 1], x);
                }
            }
        }
        float part[2] = { 0.0f, 0.0f };
#pragma unroll
        for (u32 r = 0u; r < 2u; r++) {
            best[r] = fmaxf(best[r], __shfl_xor_sync(0xffffffffu, best[r], 1));
            best[r] = fmaxf(best[r], __shfl_xor_sync(0xffffffffu, best[r], 2));
            if (top[r] < best[r]) {
                const float f = ex2(top[r] - best[r]);
                sum[r] *= f;
                top[r] = best[r];
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    o[j][2u * r] *= f;
                    o[j][2u * r + 1u] *= f;
                }
            }
        }
#pragma unroll
        for (u32 j = 0u; j < 8u; j++) {
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) {
                const float p = ex2(s[j][i] - top[i >> 1]);
                part[i >> 1] += p;
                s[j][i] = bf(p, u.round);
            }
        }
#pragma unroll
        for (u32 r = 0u; r < 2u; r++) {
            part[r] += __shfl_xor_sync(0xffffffffu, part[r], 1);
            part[r] += __shfl_xor_sync(0xffffffffu, part[r], 2);
            sum[r] += part[r];
        }

        // Values lie [key][dim] too, and here the keys are the inner
        // dimension: the tiles are loaded turned over, the first and second
        // eight of 16 keys for two columns-of-8 dims.
        const __half* rv = (const __half*)sv + (8u * (lm & 1u) + lr) * PITCH + 8u * (lm >> 1);
#pragma unroll
        for (u32 ks = 0u; ks < 4u; ks++) {
            const u32 fp[4] = {
                halves(s[2u * ks][0], s[2u * ks][1]), halves(s[2u * ks][2], s[2u * ks][3]),
                halves(s[2u * ks + 1u][0], s[2u * ks + 1u][1]), halves(s[2u * ks + 1u][2], s[2u * ks + 1u][3]),
            };
#pragma unroll
            for (u32 j = 0u; j < 8u; j += 2u) {
                u32 fb[4];
                tiles4t(fb, rv + ks * 16u * PITCH + j * 8u);
                mma(o[j], fp, fb[0], fb[1]);
                mma(o[j + 1u], fp, fb[2], fb[3]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (u32 r = 0u; r < 2u; r++) {
        const u32 row = z + warp * 16u + g + 8u * r;
        if (row < u.t) {
            float* yo = y + (((size_t)b * u.t + row) * u.h + hd) * 64u + 2u * t;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                yo[8 * j] = bf(o[j][2u * r] / sum[r], u.round);
                yo[8 * j + 1] = bf(o[j][2u * r + 1u] / sum[r], u.round);
            }
        }
    }
}

//! The network's building blocks as compute shaders, plus the same maths on
//! the CPU to check them against.
//!
//! These are the plain versions: one thread per output, no tensor cores. They
//! exist to be right. The tuned kernels from the spike replace `linear` and
//! `attn` once every stage matches the CUDA build.
//!
//! Rounding. The CUDA build keeps every intermediate as bf16 (a float with 8
//! bits of precision) and rounds after each step. `bf()` does the same
//! rounding here, at the same points, so the two engines drift apart only by
//! the order they add numbers up in. With rounding off the engine keeps full
//! f32: closer to the true model, further from the CUDA build.
//!
//! Every shader here has a twin in kernels/engine.cu, for the CUDA driver:
//! the same name, the same parameter block, the same buffers, the same grid.
//! The dispatch code below serves both, and `vdvlt engine --check` holds
//! both to the CPU reference at the end of this file. A shader changed here
//! is changed there too.

use super::gpu::{Buf, Gpu, Op, Run, B};

const PRELUDE: &str = r#"
// Nearest bf16, ties to even: what __float2bfloat16 does.
fn bf(x: f32, on: u32) -> f32 {
    if on == 0u { return x; }
    let u = bitcast<u32>(x);
    return bitcast<f32>((u + 0x7fffu + ((u >> 16u) & 1u)) & 0xffff0000u);
}
"#;

/// y[M,N] = x[M,K] . W[N,K]^T, then one of the endings the CUDA build uses.
const LINEAR: &str = r#"
struct U { row0: u32, k: u32, n: u32, mode: u32, round: u32, p0: u32, p1: u32, p2: u32 }
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let n = g.x;
    if n >= u.n { return; }
    let m = u.row0 + g.y;
    let xo = m * u.k;
    let wo = n * u.k;
    var acc = vec4<f32>(0.0);
    var i = 0u;
    while i + 4u <= u.k {
        acc += vec4<f32>(x[xo + i], x[xo + i + 1u], x[xo + i + 2u], x[xo + i + 3u])
             * vec4<f32>(w[wo + i], w[wo + i + 1u], w[wo + i + 2u], w[wo + i + 3u]);
        i += 4u;
    }
    var s = acc.x + acc.y + acc.z + acc.w;
    while i < u.k {
        s += x[xo + i] * w[wo + i];
        i += 1u;
    }
    y[m * u.n + n] = ending(s, n);
}
"#;

/// What happens to a finished product s of output column n. Shared by the
/// plain and the fast linear kernels; reads `u.mode`, `u.round` and `bias`.
const ENDING: &str = r#"
// Abramowitz and Stegun 7.1.26, error below 1.5e-7.
fn erf(v: f32) -> f32 {
    let a = abs(v);
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let p = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    return sign(v) * (1.0 - p * exp(-a * a));
}

fn ending(s: f32, n: u32) -> f32 {
    var r = bf(s, u.round);                                 // 0: plain
    if u.mode == 1u {                                       // 1: bias added to the stored value
        r = bf(r + bias[n], u.round);
    } else if u.mode == 2u {                                // 2: gelu(stored value + bias), exact
        let v = r + bias[n];
        r = bf(0.5 * v * (1.0 + erf(v * 0.70710678)), u.round);
    } else if u.mode == 3u {                                // 3: gelu(stored value + bias), tanh form
        let v = r + bias[n];
        r = bf(0.5 * v * (1.0 + tanh(0.7978845608 * (v + 0.044715 * v * v * v))), u.round);
    } else if u.mode == 4u {                                // 4: bias as in 1, then relu
        r = max(bf(r + bias[n], u.round), 0.0);
    }
    return r;
}
"#;

/// Layer norm over the last axis. Sums run in the CUDA kernel's order: 32
/// strided partial sums folded pairwise.
const NORM: &str = r#"
struct U { row0: u32, rows: u32, d: u32, eps: f32, round: u32, p0: u32, p1: u32, p2: u32 }
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> gamma: array<f32>;
@group(0) @binding(3) var<storage, read> beta: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if g.x >= u.rows { return; }
    let o = (u.row0 + g.x) * u.d;
    let inv = 1.0 / f32(u.d);
    var s: array<f32, 32>;
    for (var i = 0u; i < u.d; i += 1u) { s[i & 31u] += x[o + i]; }
    for (var step = 16u; step > 0u; step = step >> 1u) {
        for (var l = 0u; l < step; l += 1u) { s[l] += s[l + step]; }
    }
    let mean = s[0] * inv;
    for (var l = 0u; l < 32u; l += 1u) { s[l] = 0.0; }
    for (var i = 0u; i < u.d; i += 1u) {
        let v = x[o + i] - mean;
        s[i & 31u] += v * v;
    }
    for (var step = 16u; step > 0u; step = step >> 1u) {
        for (var l = 0u; l < step; l += 1u) { s[l] += s[l + step]; }
    }
    let inv_std = inverseSqrt(s[0] * inv + u.eps);
    for (var i = 0u; i < u.d; i += 1u) {
        y[o + i] = bf((x[o + i] - mean) * inv_std * gamma[i] + beta[i], u.round);
    }
}
"#;

/// One frame's sequence: [class + position, registers, patches + positions].
const TOKENS: &str = r#"
struct U { row0: u32, t: u32, s: u32, r: u32, d: u32, round: u32, p0: u32, p1: u32 }
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> patches: array<f32>;   // [B, S, D]
@group(0) @binding(2) var<storage, read> cls: array<f32>;       // [D]
@group(0) @binding(3) var<storage, read> pos: array<f32>;       // [1 + S, D]
@group(0) @binding(4) var<storage, read> regs: array<f32>;      // [R, D]
@group(0) @binding(5) var<storage, read_write> y: array<f32>;   // [B, T, D]

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let d = g.x;
    if d >= u.d { return; }
    let row = u.row0 + g.y;
    let b = row / u.t;
    let t = row % u.t;
    var v = 0.0;
    if t == 0u {
        v = bf(cls[d] + pos[d], u.round);
    } else if t <= u.r {
        v = regs[(t - 1u) * u.d + d];
    } else {
        let s = t - 1u - u.r;
        v = bf(patches[(b * u.s + s) * u.d + d] + pos[(1u + s) * u.d + d], u.round);
    }
    y[row * u.d + d] = v;
}
"#;

/// Attention inside one frame, straight from the qkv rows: q, k and v of head
/// h are the three 64-wide slices of a row. One thread per query writes its
/// head's slice of the output row.
///
/// The arithmetic follows the CUDA kernel (CUTLASS fused attention) so the
/// same numbers get rounded the same way: keys are taken 64 at a time; the
/// output so far is rescaled whenever a block raises the row's maximum; the
/// weights are rounded to bf16 before they multiply the values, while the
/// sum that normalises the row is taken over the unrounded weights.
const ATTN: &str = r#"
struct U { bh0: u32, t: u32, h: u32, scale: f32, round: u32, d: u32, q0: u32, p1: u32 }
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> qkv: array<f32>;       // [B*T, 3D]
@group(0) @binding(2) var<storage, read_write> y: array<f32>;   // [B*T, D]

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let t = u.q0 + g.x;
    if t >= u.t { return; }
    let bh = u.bh0 + g.y;
    let b = bh / u.h;
    let h = bh % u.h;
    let row = 3u * u.d;
    let qo = (b * u.t + t) * row + h * 64u;
    let gain = u.scale * 1.4426950408889634;                    // scores as powers of two
    var q: array<f32, 64>;
    var acc: array<f32, 64>;
    var s: array<f32, 64>;
    for (var d = 0u; d < 64u; d += 1u) { q[d] = qkv[qo + d]; }
    var top = -3.0e38;
    var sum = 0.0;
    for (var j0 = 0u; j0 < u.t; j0 += 64u) {
        let n = min(64u, u.t - j0);
        var best = -3.0e38;
        for (var j = 0u; j < n; j += 1u) {
            let ko = (b * u.t + j0 + j) * row + u.d + h * 64u;
            var a = vec4<f32>(0.0);
            for (var d = 0u; d < 64u; d += 4u) {
                a += vec4<f32>(q[d], q[d + 1u], q[d + 2u], q[d + 3u])
                   * vec4<f32>(qkv[ko + d], qkv[ko + d + 1u], qkv[ko + d + 2u], qkv[ko + d + 3u]);
            }
            s[j] = (a.x + a.y + a.z + a.w) * gain;
            best = max(best, s[j]);
        }
        if top < best {
            let f = exp2(top - best);
            for (var d = 0u; d < 64u; d += 1u) { acc[d] *= f; }
            sum *= f;
            top = best;
        }
        var part = 0.0;
        for (var j = 0u; j < n; j += 1u) {
            let p = exp2(s[j] - top);
            part += p;
            let pr = bf(p, u.round);
            let vo = (b * u.t + j0 + j) * row + 2u * u.d + h * 64u;
            for (var d = 0u; d < 64u; d += 1u) { acc[d] += pr * qkv[vo + d]; }
        }
        sum += part;
    }
    let oo = (b * u.t + t) * u.d + h * 64u;
    for (var d = 0u; d < 64u; d += 1u) { y[oo + d] = bf(acc[d] / sum, u.round); }
}
"#;

/// x += (delta + bias) * gamma: bias, layer scale and the skip connection.
/// With `plain` set there is no gamma and the sum runs left to right, as the
/// heads' kernel does it: x + delta + bias.
const RESIDUAL: &str = r#"
struct U { row0: u32, d: u32, round: u32, plain: u32, p1: u32, p2: u32, p3: u32, p4: u32 }
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> delta: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read> gamma: array<f32>;
@group(0) @binding(4) var<storage, read_write> x: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    if c >= u.d { return; }
    let i = (u.row0 + g.y) * u.d + c;
    if u.plain == 1u {
        x[i] = bf(x[i] + delta[i] + bias[c], u.round);
    } else {
        x[i] = bf(x[i] + (delta[i] + bias[c]) * gamma[c], u.round);
    }
}
"#;

/// The loop's starting sequence: the encoder's, with each photo's first five
/// tokens swapped for the camera token (one for the first photo, another for
/// the rest) and four registers.
const BUILD: &str = r#"
struct U { row0: u32, p: u32, r: u32, d: u32, p0: u32, p1: u32, p2: u32, p3: u32 }
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> seq: array<f32>;       // [S, P, D]
@group(0) @binding(2) var<storage, read> cam: array<f32>;       // [2, D]
@group(0) @binding(3) var<storage, read> reg: array<f32>;       // [R, D]
@group(0) @binding(4) var<storage, read_write> y: array<f32>;   // [S, P, D]

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let d = g.x;
    if d >= u.d { return; }
    let row = u.row0 + g.y;
    let frame = row / u.p;
    let t = row % u.p;
    var v = seq[row * u.d + d];
    if t == 0u {
        v = cam[select(u.d, 0u, frame == 0u) + d];
    } else if t <= u.r {
        v = reg[(t - 1u) * u.d + d];
    }
    y[row * u.d + d] = v;
}
"#;

/// Get q, k and v ready for attention, one thread per (token, head): add the
/// bias, normalise each head's 64 queries and 64 keys, and (inside a photo)
/// rotate them by the patch's row and column. Rounded once, at the end. The
/// sums fold in the CUDA kernel's order: 32 pair sums, then halves.
const QKPREP: &str = r#"
struct U { item0: u32, count: u32, h: u32, eps: f32, round: u32, pw: u32, p: u32, d: u32 }
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> qkv: array<f32>;       // [M, 3D]
@group(0) @binding(2) var<storage, read> bias: array<f32>;      // [3D]
@group(0) @binding(3) var<storage, read> qn: array<f32>;        // q weight, q bias, k weight, k bias: 4 x 64
@group(0) @binding(4) var<storage, read> rt: array<f32>;        // per position: 16 cos, 16 sin
@group(0) @binding(5) var<storage, read_write> y: array<f32>;   // [M, 3D]

fn fold(s_in: array<f32, 32>) -> f32 {
    var s = s_in;
    for (var step = 16u; step > 0u; step = step >> 1u) {
        for (var l = 0u; l < step; l += 1u) { s[l] += s[l + step]; }
    }
    return s[0];
}

fn norm64(v_in: array<f32, 64>, off: u32) -> array<f32, 64> {
    var v = v_in;
    var s: array<f32, 32>;
    for (var l = 0u; l < 32u; l += 1u) { s[l] = v[l] + v[l + 32u]; }
    let mean = fold(s) * (1.0 / 64.0);
    for (var l = 0u; l < 32u; l += 1u) {
        let da = v[l] - mean;
        let db = v[l + 32u] - mean;
        s[l] = da * da + db * db;
    }
    let inv = inverseSqrt(fold(s) * (1.0 / 64.0) + u.eps);
    for (var i = 0u; i < 64u; i += 1u) { v[i] = (v[i] - mean) * inv * qn[off + i] + qn[off + 64u + i]; }
    return v;
}

// Dims 0..31 turn with the row, 32..63 with the column; dim l pairs with l + 16.
fn rope(v_in: array<f32, 64>, py: u32, px: u32) -> array<f32, 64> {
    var v = v_in;
    for (var l = 0u; l < 16u; l += 1u) {
        let cy = rt[py * 32u + l];
        let sy = rt[py * 32u + 16u + l];
        let cx = rt[px * 32u + l];
        let sx = rt[px * 32u + 16u + l];
        let a0 = v[l];
        let a1 = v[l + 16u];
        let b0 = v[l + 32u];
        let b1 = v[l + 48u];
        v[l] = a0 * cy - a1 * sy;
        v[l + 16u] = a0 * sy + a1 * cy;
        v[l + 32u] = b0 * cx - b1 * sx;
        v[l + 48u] = b0 * sx + b1 * cx;
    }
    return v;
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if g.x >= u.count { return; }
    let item = u.item0 + g.x;
    let row = item / u.h;
    let hh = item % u.h;
    let base = row * 3u * u.d + hh * 64u;
    let bo = hh * 64u;
    var q: array<f32, 64>;
    var k: array<f32, 64>;
    for (var i = 0u; i < 64u; i += 1u) {
        q[i] = qkv[base + i] + bias[bo + i];
        k[i] = qkv[base + u.d + i] + bias[u.d + bo + i];
        y[base + 2u * u.d + i] = bf(qkv[base + 2u * u.d + i] + bias[2u * u.d + bo + i], u.round);
    }
    q = norm64(q, 0u);
    k = norm64(k, 128u);
    if u.pw > 0u {
        let t = row % u.p;
        var py = 0u;
        var px = 0u;
        if t >= 5u {
            py = (t - 5u) / u.pw + 1u;
            px = (t - 5u) % u.pw + 1u;
        }
        q = rope(q, py, px);
        k = rope(k, py, px);
    }
    for (var i = 0u; i < 64u; i += 1u) {
        y[base + i] = bf(q[i], u.round);
        y[base + u.d + i] = bf(k[i], u.round);
    }
}
"#;

/// x *= s, per channel.
const SCALE: &str = r#"
struct U { row0: u32, d: u32, round: u32, p0: u32, p1: u32, p2: u32, p3: u32, p4: u32 }
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> s: array<f32>;
@group(0) @binding(2) var<storage, read_write> x: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    if c >= u.d { return; }
    let i = (u.row0 + g.y) * u.d + c;
    x[i] = bf(x[i] * s[c], u.round);
}
"#;

/// Images below are channels-last: [H*W, C], one row per pixel.

/// Transposed convolution, 2x2 with stride 2: every input pixel becomes a
/// 2x2 block of output pixels, so each output reads exactly one input pixel.
/// Two extra inputs ride along with the channels: the pixel's position
/// across and down the picture (u, v), precomputed per input pixel.
const CONVT: &str = r#"
struct U { pix0: u32, wi: u32, cprev: u32, cout: u32, round: u32, p0: u32, p1: u32, p2: u32 }
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> x: array<f32>;         // [Hi*Wi, Cprev]
@group(0) @binding(2) var<storage, read> w: array<f32>;         // [4*Cout, Cprev + 2], tap-major
@group(0) @binding(3) var<storage, read> uv: array<f32>;        // [Hi*Wi, 2]
@group(0) @binding(4) var<storage, read> bias: array<f32>;      // [Cout]
@group(0) @binding(5) var<storage, read_write> y: array<f32>;   // [2Hi*2Wi, Cout]

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let oc = g.x;
    if oc >= u.cout { return; }
    let opix = u.pix0 + g.y;
    let wo2 = 2u * u.wi;
    let ow = opix % wo2;
    let oh = opix / wo2;
    let m = (oh / 2u) * u.wi + ow / 2u;
    let tap = (oh & 1u) * 2u + (ow & 1u);
    let k = u.cprev + 2u;
    let xo = m * u.cprev;
    let wo = (tap * u.cout + oc) * k;
    var acc = vec4<f32>(0.0);
    var i = 0u;
    while i + 4u <= u.cprev {
        acc += vec4<f32>(x[xo + i], x[xo + i + 1u], x[xo + i + 2u], x[xo + i + 3u])
             * vec4<f32>(w[wo + i], w[wo + i + 1u], w[wo + i + 2u], w[wo + i + 3u]);
        i += 4u;
    }
    var s = acc.x + acc.y + acc.z + acc.w;
    while i < u.cprev {
        s += x[xo + i] * w[wo + i];
        i += 1u;
    }
    s += uv[2u * m] * w[wo + u.cprev] + uv[2u * m + 1u] * w[wo + u.cprev + 1u];
    y[opix * u.cout + oc] = bf(s + bias[oc], u.round);
}
"#;

/// 3x3 convolution, stride 1. Past the edge the picture repeats its border
/// pixel. No bias: whatever follows adds it.
const CONV3: &str = r#"
struct U { pix0: u32, h: u32, w: u32, cin: u32, cout: u32, round: u32, p0: u32, p1: u32 }
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> x: array<f32>;         // [H*W, Cin]
@group(0) @binding(2) var<storage, read> wt: array<f32>;        // [Cout, 9, Cin]
@group(0) @binding(3) var<storage, read_write> y: array<f32>;   // [H*W, Cout]

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let oc = g.x;
    if oc >= u.cout { return; }
    let pix = u.pix0 + g.y;
    let py = i32(pix / u.w);
    let px = i32(pix % u.w);
    var acc = vec4<f32>(0.0);
    var tail = 0.0;
    for (var t = 0u; t < 9u; t += 1u) {
        let yy = u32(clamp(py + i32(t / 3u) - 1, 0, i32(u.h) - 1));
        let xx = u32(clamp(px + i32(t % 3u) - 1, 0, i32(u.w) - 1));
        let xo = (yy * u.w + xx) * u.cin;
        let wo = (oc * 9u + t) * u.cin;
        var i = 0u;
        while i + 4u <= u.cin {
            acc += vec4<f32>(x[xo + i], x[xo + i + 1u], x[xo + i + 2u], x[xo + i + 3u])
                 * vec4<f32>(wt[wo + i], wt[wo + i + 1u], wt[wo + i + 2u], wt[wo + i + 3u]);
            i += 4u;
        }
        while i < u.cin {
            tail += x[xo + i] * wt[wo + i];
            i += 1u;
        }
    }
    y[pix * u.cout + oc] = bf(acc.x + acc.y + acc.z + acc.w + tail, u.round);
}
"#;

/// Per channel: y = (x + a) * b + d, then an optional relu. One shader for
/// "add the bias", "bias then relu" and the second half of a group norm.
const CHAN: &str = r#"
struct U { row0: u32, c: u32, relu: u32, round: u32, p0: u32, p1: u32, p2: u32, p3: u32 }
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> x: array<f32>;         // [rows, C]
@group(0) @binding(2) var<storage, read> t: array<f32>;         // [3, C]: a, b, d
@group(0) @binding(3) var<storage, read_write> y: array<f32>;   // [rows, C]

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    if c >= u.c { return; }
    let i = (u.row0 + g.y) * u.c + c;
    var v = (x[i] + t[c]) * t[u.c + c] + t[2u * u.c + c];
    if u.relu == 1u { v = max(v, 0.0); }
    y[i] = bf(v, u.round);
}
"#;

/// First half of a group norm: sums and sums of squares over short runs of
/// pixels (SEG along a picture row), one thread per (group, row, run), so a
/// picture is summed by thousands of threads instead of one per row.
const GNSUM: &str = r#"
struct U { h: u32, w: u32, c: u32, groups: u32, biased: u32, segs: u32, p1: u32, p2: u32 }
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> x: array<f32>;         // [H*W, C]
@group(0) @binding(2) var<storage, read> bias: array<f32>;      // [C], read when biased
@group(0) @binding(3) var<storage, read_write> y: array<f32>;   // [groups*H*segs, 2]

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let per = u.h * u.segs;
    if g.x >= u.groups * per { return; }
    let grp = g.x / per;
    let row = (g.x % per) / u.segs;
    let p0 = (g.x % u.segs) * SEGu;
    let p1 = min(p0 + SEGu, u.w);
    let cg = u.c / u.groups;
    let c0 = grp * cg;
    var s = 0.0;
    var s2 = 0.0;
    for (var px = p0; px < p1; px += 1u) {
        let o = (row * u.w + px) * u.c + c0;
        var a = vec4<f32>(0.0);
        var b = vec4<f32>(0.0);
        for (var ch = 0u; ch < cg; ch += 4u) {
            var v = vec4<f32>(x[o + ch], x[o + ch + 1u], x[o + ch + 2u], x[o + ch + 3u]);
            if u.biased == 1u {
                v += vec4<f32>(bias[c0 + ch], bias[c0 + ch + 1u], bias[c0 + ch + 2u], bias[c0 + ch + 3u]);
            }
            a += v;
            b += v * v;
        }
        s += (a.x + a.y) + (a.z + a.w);
        s2 += (b.x + b.y) + (b.z + b.w);
    }
    y[2u * g.x] = s;
    y[2u * g.x + 1u] = s2;
}
"#;

/// Pixels per thread in GNSUM.
const SEG: usize = 8;

/// Second half of a group norm: add the partial sums of each group and write
/// the channel table (bias - mean, gamma / std, beta) that CHAN applies.
/// One workgroup per group: its 64 threads each add every 64th partial sum,
/// then every thread adds those 64 the same way. Each addition keeps what it
/// rounded away (in `sc`, `qc`), so the total is as good as a sum in twice
/// the precision and does not depend on how the picture was cut up.
const GNFIN: &str = r#"
struct U { per: u32, c: u32, groups: u32, biased: u32, n: f32, eps: f32, p0: u32, p1: u32 }
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> part: array<f32>;      // [groups*per, 2]
@group(0) @binding(2) var<storage, read> bias: array<f32>;      // [C], read when biased
@group(0) @binding(3) var<storage, read> gb: array<f32>;        // [2, C]: gamma, beta
@group(0) @binding(4) var<storage, read_write> tab: array<f32>; // [3, C]

var<workgroup> ws: array<vec4<f32>, 64>;    // per thread: sum, its rounding, squares, their rounding

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let grp = wg.x;
    var s = 0.0;
    var sc = 0.0;
    var q = 0.0;
    var qc = 0.0;
    for (var i = li; i < u.per; i += 64u) {
        let o = 2u * (grp * u.per + i);
        let a = part[o];
        let st = s + a;
        let sz = st - s;
        sc += (s - (st - sz)) + (a - sz);
        s = st;
        let b = part[o + 1u];
        let qt = q + b;
        let qz = qt - q;
        qc += (q - (qt - qz)) + (b - qz);
        q = qt;
    }
    ws[li] = vec4<f32>(s, sc, q, qc);
    workgroupBarrier();
    s = 0.0;
    sc = 0.0;
    q = 0.0;
    qc = 0.0;
    for (var j = 0u; j < 64u; j += 1u) {
        let p = ws[j];
        let st = s + p.x;
        let sz = st - s;
        sc += ((s - (st - sz)) + (p.x - sz)) + p.y;
        s = st;
        let qt = q + p.z;
        let qz = qt - q;
        qc += ((q - (qt - qz)) + (p.z - qz)) + p.w;
        q = qt;
    }
    let mean = (s + sc) / u.n;
    let spread = (q + qc) / u.n - mean * mean;
    let inv = 1.0 / sqrt(spread + u.eps);
    let cg = u.c / u.groups;
    for (var ch = grp * cg + li; ch < (grp + 1u) * cg; ch += 64u) {
        var shift = -mean;
        if u.biased == 1u { shift = bias[ch] - mean; }
        tab[ch] = shift;
        tab[u.c + ch] = inv * gb[ch];
        tab[2u * u.c + ch] = gb[u.c + ch];
    }
}
"#;

/// Resize to (Ho, Wo) by blending the four nearest pixels (pixel centres
/// aligned, edges clamped), and append each output pixel's position (u, v)
/// as two more channels.
const RESIZE: &str = r#"
struct U { pix0: u32, hi: u32, wi: u32, ho: u32, wo: u32, c: u32, round: u32, co: u32 }
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> x: array<f32>;         // [Hi*Wi, C]
@group(0) @binding(2) var<storage, read> uv: array<f32>;        // [Ho*Wo, 2]
@group(0) @binding(3) var<storage, read_write> y: array<f32>;   // [Ho*Wo, co], co >= C + 2, zero past C + 2

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    let co = u.co;
    if c >= co { return; }
    let pix = u.pix0 + g.y;
    if c >= u.c + 2u {
        y[pix * co + c] = 0.0;
        return;
    }
    if c >= u.c {
        y[pix * co + c] = uv[2u * pix + c - u.c];
        return;
    }
    let ox = pix % u.wo;
    let oy = pix / u.wo;
    let fy = (f32(oy) + 0.5) * f32(u.hi) / f32(u.ho) - 0.5;
    let fx = (f32(ox) + 0.5) * f32(u.wi) / f32(u.wo) - 0.5;
    let y0 = i32(floor(fy));
    let x0 = i32(floor(fx));
    let wy = fy - f32(y0);
    let wx = fx - f32(x0);
    let ya = u32(clamp(y0, 0, i32(u.hi) - 1));
    let yb = u32(clamp(y0 + 1, 0, i32(u.hi) - 1));
    let xa = u32(clamp(x0, 0, i32(u.wi) - 1));
    let xb = u32(clamp(x0 + 1, 0, i32(u.wi) - 1));
    let v00 = x[(ya * u.wi + xa) * u.c + c];
    let v01 = x[(ya * u.wi + xb) * u.c + c];
    let v10 = x[(yb * u.wi + xa) * u.c + c];
    let v11 = x[(yb * u.wi + xb) * u.c + c];
    y[pix * co + c] = bf((v00 * (1.0 - wx) + v01 * wx) * (1.0 - wy) + (v10 * (1.0 - wx) + v11 * wx) * wy, u.round);
}
"#;

/// Outputs one thread of the fast kernels owns: a 4 x 4 block. Each output
/// keeps its own four-lane accumulator, added up exactly as the plain
/// kernel adds it, so the two give the same bits; what changes is that a
/// loaded row of x is used four times and a loaded row of w four times.
const BLOCK: usize = 4;

fn each(n: usize, f: impl Fn(usize) -> String) -> String {
    (0..n).map(f).collect()
}

fn grid(f: impl Fn(usize, usize) -> String) -> String {
    each(BLOCK, |r| each(BLOCK, |c| f(r, c)))
}

const LANES: &str = "acc_R_C.x + acc_R_C.y + acc_R_C.z + acc_R_C.w";

fn lanes(r: usize, c: usize) -> String {
    LANES.replace('R', &r.to_string()).replace('C', &c.to_string())
}

/// `linear` for widths that are a multiple of 4.
fn linear_fast() -> String {
    let mut s = String::from(
        r#"
struct U { row0: u32, k4: u32, n: u32, mode: u32, round: u32, m_end: u32, p1: u32, p2: u32 }
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
"#,
    );
    s += ENDING;
    s += "@compute @workgroup_size(8, 8, 1)\nfn main(@builtin(global_invocation_id) g: vec3<u32>) {\n  let n = g.x * 4u;\n  let m = u.row0 + g.y * 4u;\n  if n >= u.n || m >= u.m_end { return; }\n";
    s += &each(BLOCK, |r| format!("  let ao{r} = (m + {r}u) * u.k4;\n"));
    s += &each(BLOCK, |c| format!("  let wo{c} = (n + {c}u) * u.k4;\n"));
    s += &grid(|r, c| format!("  var acc_{r}_{c} = vec4<f32>(0.0);\n"));
    s += "  for (var k = 0u; k < u.k4; k += 1u) {\n";
    s += &each(BLOCK, |r| format!("    let a{r} = x[ao{r} + k];\n"));
    s += &each(BLOCK, |c| format!("    let w{c} = w[wo{c} + k];\n"));
    s += &grid(|r, c| format!("    acc_{r}_{c} += a{r} * w{c};\n"));
    s += "  }\n";
    s += &grid(|r, c| format!("  if m + {r}u < u.m_end && n + {c}u < u.n {{ y[(m + {r}u) * u.n + n + {c}u] = ending({}, n + {c}u); }}\n", lanes(r, c)));
    s + "}\n"
}

/// `conv3` for channel counts that are a multiple of 4: four pixels by four
/// output channels per thread.
fn conv3_fast() -> String {
    let mut s = String::from(
        r#"
struct U { pix0: u32, h: u32, w: u32, cin4: u32, cout: u32, round: u32, pix_end: u32, p1: u32 }
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> wt: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;

fn at(pix: u32, t: u32) -> u32 {
    let p = min(pix, u.h * u.w - 1u);
    let yy = u32(clamp(i32(p / u.w) + i32(t / 3u) - 1, 0, i32(u.h) - 1));
    let xx = u32(clamp(i32(p % u.w) + i32(t % 3u) - 1, 0, i32(u.w) - 1));
    return (yy * u.w + xx) * u.cin4;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let oc = g.x * 4u;
  let pix = u.pix0 + g.y * 4u;
  if oc >= u.cout || pix >= u.pix_end { return; }
"#,
    );
    s += &grid(|r, c| format!("  var acc_{r}_{c} = vec4<f32>(0.0);\n"));
    s += "  for (var t = 0u; t < 9u; t += 1u) {\n";
    s += &each(BLOCK, |r| format!("    let xo{r} = at(pix + {r}u, t);\n"));
    s += &each(BLOCK, |c| format!("    let wo{c} = ((oc + {c}u) * 9u + t) * u.cin4;\n"));
    s += "    for (var i = 0u; i < u.cin4; i += 1u) {\n";
    s += &each(BLOCK, |r| format!("      let a{r} = x[xo{r} + i];\n"));
    s += &each(BLOCK, |c| format!("      let w{c} = wt[wo{c} + i];\n"));
    s += &grid(|r, c| format!("      acc_{r}_{c} += a{r} * w{c};\n"));
    s += "    }\n  }\n";
    s += &grid(|r, c| format!("  if pix + {r}u < u.pix_end && oc + {c}u < u.cout {{ y[(pix + {r}u) * u.cout + oc + {c}u] = bf({}, u.round); }}\n", lanes(r, c)));
    s + "}\n"
}

/// Attention in three passes per tile of 64 keys, for every query at once:
///   1. scores = Q K^T                      (a small matmul)
///   2. per query: scores -> weights, and the running maximum and sum
///   3. out = out * rescale + weights V     (a small matmul)
/// then one pass divides by the sum. It is the plain kernel's arithmetic in
/// the plain kernel's order (keys 64 at a time, as the CUDA build takes
/// them), so it gives the same bits; but passes 1 and 3 share every loaded
/// key and value between four queries, and no thread carries 192 numbers
/// of private state.
///
/// Queries are numbered over a padded grid: sequence (photo, head) by token,
/// with each sequence's length rounded up to a multiple of 4 so a thread's
/// four queries always share their keys. flags: bit 0 first tile, bit 1 round.
const TILED: &str = r#"
struct U { q0: u32, q_end: u32, k0: u32, kt: u32, flags: u32, scale: f32, t: u32, h: u32 }
@group(0) @binding(0) var<uniform> u: U;

// Padded query index -> (photo, head, token).
fn place(pr: u32) -> vec3<u32> {
    let tp = (u.t + 3u) & 0xfffffffcu;
    let bh = pr / tp;
    return vec3<u32>(bh / u.h, bh % u.h, pr % tp);
}
"#;

fn scores_wgsl() -> String {
    let mut s = String::from(TILED);
    s += r#"
@group(0) @binding(1) var<storage, read> qkv: array<vec4<f32>>;      // [B*T, 3D]
@group(0) @binding(2) var<storage, read_write> sc: array<vec4<f32>>; // [block, 64]

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let pr = u.q0 + g.x * 4u;
  if pr >= u.q_end { return; }
  let at = place(pr);
  let stride = u.h * 48u;                                     // a token's row, in vec4s
  let gain = u.scale * 1.4426950408889634;                    // scores as powers of two
  let kb = (at.x * u.t + u.k0) * stride + (u.h + at.y) * 16u;
"#;
    s += &each(BLOCK, |r| format!("  let qo{r} = (at.x * u.t + min(at.z + {r}u, u.t - 1u)) * stride + at.y * 16u;\n"));
    s += "  for (var n = 0u; n < u.kt; n += 4u) {\n";
    s += &each(BLOCK, |c| format!("    let ko{c} = kb + min(n + {c}u, u.kt - 1u) * stride;\n"));
    s += &grid(|r, c| format!("    var acc_{r}_{c} = vec4<f32>(0.0);\n"));
    s += "    for (var i = 0u; i < 16u; i += 1u) {\n";
    s += &each(BLOCK, |r| format!("      let a{r} = qkv[qo{r} + i];\n"));
    s += &each(BLOCK, |c| format!("      let w{c} = qkv[ko{c} + i];\n"));
    s += &grid(|r, c| format!("      acc_{r}_{c} += a{r} * w{c};\n"));
    s += "    }\n";
    s += &each(BLOCK, |r| format!("    sc[((pr + {r}u - u.q0) * 64u + n) / 4u] = vec4<f32>({}) * gain;\n", (0..BLOCK).map(|c| lanes(r, c)).collect::<Vec<_>>().join(", ")));
    s + "  }\n}\n"
}

const FOLD: &str = r#"
@group(0) @binding(1) var<storage, read> sc: array<f32>;             // [block, 64]
@group(0) @binding(2) var<storage, read_write> pb: array<f32>;       // [block, 64]
@group(0) @binding(3) var<storage, read_write> st: array<vec4<f32>>; // per query: max, sum, rescale

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let pr = u.q0 + g.x;
    if pr >= u.q_end || place(pr).z >= u.t { return; }
    let base = (pr - u.q0) * 64u;
    var top = -3.0e38;
    var sum = 0.0;
    if (u.flags & 1u) == 0u {
        top = st[pr].x;
        sum = st[pr].y;
    }
    var best = -3.0e38;
    for (var j = 0u; j < u.kt; j += 1u) { best = max(best, sc[base + j]); }
    var f = 1.0;
    if top < best {
        f = exp2(top - best);
        sum *= f;
        top = best;
    }
    var part = 0.0;
    for (var j = 0u; j < u.kt; j += 1u) {
        let p = exp2(sc[base + j] - top);
        part += p;
        pb[base + j] = bf(p, (u.flags >> 1u) & 1u);
    }
    st[pr] = vec4<f32>(top, sum + part, f, 0.0);
}
"#;

fn pv_wgsl() -> String {
    let mut s = String::from(TILED);
    s += r#"
@group(0) @binding(1) var<storage, read> pb: array<f32>;             // [block, 64]
@group(0) @binding(2) var<storage, read> qkv: array<vec4<f32>>;      // [B*T, 3D]
@group(0) @binding(3) var<storage, read> st: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> oa: array<vec4<f32>>; // [queries, 64]

@compute @workgroup_size(4, 16, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let c0 = g.x * 4u;
  let pr = u.q0 + g.y * 4u;
  if c0 >= 16u || pr >= u.q_end { return; }
  let at = place(pr);
  let stride = u.h * 48u;
  let vb = (at.x * u.t + u.k0) * stride + (2u * u.h + at.y) * 16u + c0;
  let first = (u.flags & 1u) == 1u;
"#;
    s += &each(BLOCK, |r| format!("  let so{r} = (pr + {r}u - u.q0) * 64u;\n  let oo{r} = (pr + {r}u) * 16u + c0;\n"));
    s += &grid(|r, c| format!("  var acc_{r}_{c} = vec4<f32>(0.0);\n"));
    s += "  if !first {\n";
    s += &each(BLOCK, |r| format!("    let f{r} = st[pr + {r}u].z;\n"));
    s += &grid(|r, c| format!("    acc_{r}_{c} = oa[oo{r} + {c}u] * f{r};\n"));
    s += "  }\n  for (var j = 0u; j < u.kt; j += 1u) {\n";
    s += &each(BLOCK, |r| format!("    let p{r} = pb[so{r} + j];\n"));
    s += &each(BLOCK, |c| format!("    let v{c} = qkv[vb + j * stride + {c}u];\n"));
    s += &grid(|r, c| format!("    acc_{r}_{c} += p{r} * v{c};\n"));
    s += "  }\n";
    s += &each(BLOCK, |r| format!("  if at.z + {r}u < u.t {{\n{}  }}\n", each(BLOCK, |c| format!("    oa[oo{r} + {c}u] = acc_{r}_{c};\n"))));
    s + "}\n"
}

const FINISH: &str = r#"
@group(0) @binding(1) var<storage, read> oa: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> st: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> y: array<vec4<f32>>;  // [B*T, D]

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let pr = u.q0 + g.x;
    if pr >= u.q_end { return; }
    let at = place(pr);
    if at.z >= u.t { return; }
    let sum = st[pr].y;
    let on = (u.flags >> 1u) & 1u;
    let o = (at.x * u.t + at.z) * u.h * 16u + at.y * 16u;
    for (var i = 0u; i < 16u; i += 1u) {
        let v = oa[pr * 16u + i] / sum;
        y[o + i] = vec4<f32>(bf(v.x, on), bf(v.y, on), bf(v.z, on), bf(v.w, on));
    }
}
"#;

/// Queries one block of tiled attention holds: its two scratch buffers take
/// 64 numbers per query.
const QUERIES: usize = 1 << 17;

/// Tensor cores. They multiply 16 x 16 tiles of f16 into f32 sums, which is
/// what the CUDA build's bf16 products run on too. Every bf16 number from
/// 2^-17 up to 65504 in size is also an f16 number, so in the CUDA rounding
/// mode nothing is lost by handing them over as f16; only the order the
/// products are added in is the card's own.
///
/// One subgroup holds a tile between its threads, so every address depends
/// only on the workgroup. The shader compiler refuses a tile operation after
/// a conditional return, so these kernels have no bounds guard: sizes are
/// padded to whole tiles and the dispatch grids are exact. It also (naga 30)
/// fails on an index or stride written inline in a tile load or store, so
/// each is bound to a `let` first.
const HALF: &str = "enable f16;\n";
const TILES: &str = "enable f16;\nenable wgpu_cooperative_matrix;\n";
const AM: &str = "coop_mat16x16<f16, A>";
const BM: &str = "coop_mat16x16<f16, B>";
const CM: &str = "coop_mat16x16<f32, C>";

/// Rows of `kin4` vec4s of f32 to rows of `k4` vec4s of f16. Rows from
/// `rows` on and columns from `kin4` on are written as zeros, so padding
/// never holds stale numbers.
const PACK: &str = r#"
struct U { row0: u32, rows: u32, k4: u32, kin4: u32, p1: u32, p2: u32, p3: u32, p4: u32 }
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> y: array<vec4<f16>>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    if c >= u.k4 { return; }
    let row = u.row0 + g.y;
    var v = vec4<f32>(0.0);
    if row < u.rows && c < u.kin4 { v = clamp(x[row * u.kin4 + c], vec4<f32>(-65504.0), vec4<f32>(65504.0)); }
    // Below 2^-14 an f16 moves in steps of 2^-24: round to one here, so the
    // conversion never has to choose.
    v = select(v, round(v * 16777216.0) / 16777216.0, abs(v) < vec4<f32>(6.103515625e-5));
    y[row * u.k4 + c] = vec4<f16>(v);
}
"#;

/// c[M,N] = a[M,K] . w[N,K]^T on tensor cores: a workgroup owns 4 x 4 tiles,
/// 64 rows by 64 columns. a is read row by row; w read column by column
/// with stride K is already the K x N right-hand operand.
///
/// The barrier in the loop is not there for the threads: without it NVIDIA's
/// driver (617.14, RTX 4060 Ti) returns zeros for half of every tile for
/// about 0.65 s, once, a few seconds into a run, and is right before and
/// after. With it, no repeat in minutes differed. `dvlt-vk soak` looks.
fn gemm_tiles(sg: u32) -> String {
    let mut s = format!(
        r#"
struct U {{ row0: u32, n: u32, k: u32, p0: u32, p1: u32, p2: u32, p3: u32, p4: u32 }}
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> a: array<f16>;
@group(0) @binding(2) var<storage, read> w: array<f16>;
@group(0) @binding(3) var<storage, read_write> c: array<f32>;

@compute @workgroup_size({sg}, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>) {{
  let n0 = wg.x * 64u;
  let m0 = u.row0 + wg.y * 64u;
  let kk = u.k;
  let nn = u.n;
"#
    );
    s += &grid(|r, c| format!("  var acc_{r}_{c}: {CM};\n"));
    s += "  for (var k = 0u; k < kk; k += 16u) {\n";
    s += &each(BLOCK, |r| format!("    let ia{r} = (m0 + {}u) * kk + k;\n    let a{r} = coopLoadT<{AM}>(&a[ia{r}], kk);\n", 16 * r));
    s += &each(BLOCK, |c| format!("    let ib{c} = (n0 + {}u) * kk + k;\n    let b{c} = coopLoad<{BM}>(&w[ib{c}], kk);\n", 16 * c));
    s += &grid(|r, c| format!("    acc_{r}_{c} = coopMultiplyAdd(a{r}, b{c}, acc_{r}_{c});\n"));
    s += "    workgroupBarrier();\n  }\n";
    s += &grid(|r, c| format!("  let io_{r}_{c} = (m0 + {}u) * nn + n0 + {}u;\n  coopStoreT(acc_{r}_{c}, &c[io_{r}_{c}], nn);\n", 16 * r, 16 * c));
    s + "}\n"
}

/// The ending of a linear layer, applied to finished products.
const LINEAR_END: &str = r#"
struct U { row0: u32, k: u32, n: u32, mode: u32, round: u32, p0: u32, p1: u32, p2: u32 }
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> c: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let n = g.x;
    if n >= u.n { return; }
    let m = u.row0 + g.y;
    y[m * u.n + n] = ending(c[m * u.n + n], n);
}
"#;

/// The transposed convolution's input for the tensor cores: each pixel's
/// channels, then its two position numbers, then zeros up to `k4` vec4s.
/// Rows from `rows` on are zeros.
const CONVT_PACK: &str = r#"
struct U { row0: u32, rows: u32, k4: u32, c4: u32, p1: u32, p2: u32, p3: u32, p4: u32 }
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;       // [Hi*Wi, Cprev]
@group(0) @binding(2) var<storage, read> uv: array<f32>;            // [Hi*Wi, 2]
@group(0) @binding(3) var<storage, read_write> y: array<vec4<f16>>; // [rows up, k4]

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    if c >= u.k4 { return; }
    let row = u.row0 + g.y;
    var v = vec4<f32>(0.0);
    if row < u.rows {
        if c < u.c4 { v = x[row * u.c4 + c]; }
        if c == u.c4 { v = vec4<f32>(uv[2u * row], uv[2u * row + 1u], 0.0, 0.0); }
    }
    v = clamp(v, vec4<f32>(-65504.0), vec4<f32>(65504.0));
    v = select(v, round(v * 16777216.0) / 16777216.0, abs(v) < vec4<f32>(6.103515625e-5));
    y[row * u.k4 + c] = vec4<f16>(v);
}
"#;

/// The transposed convolution's products [Hi*Wi, 4*Cout], one row per input
/// pixel and one column per (tap, output channel), dealt out to the output
/// pixels with the bias added.
const CONVT_END: &str = r#"
struct U { pix0: u32, wi: u32, cout: u32, round: u32, p0: u32, p1: u32, p2: u32, p3: u32 }
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> c: array<f32>;         // [Hi*Wi, 4*Cout]
@group(0) @binding(2) var<storage, read> bias: array<f32>;      // [Cout]
@group(0) @binding(3) var<storage, read_write> y: array<f32>;   // [2Hi*2Wi, Cout]

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let oc = g.x;
    if oc >= u.cout { return; }
    let opix = u.pix0 + g.y;
    let wo2 = 2u * u.wi;
    let ow = opix % wo2;
    let oh = opix / wo2;
    let m = (oh / 2u) * u.wi + ow / 2u;
    let tap = (oh & 1u) * 2u + (ow & 1u);
    y[opix * u.cout + oc] = bf(c[(m * 4u + tap) * u.cout + oc] + bias[oc], u.round);
}
"#;

/// Attention as the CUDA build runs it: one kernel, nothing in global
/// memory between the two products. A workgroup owns 16 queries of one
/// head and walks the keys 64 at a time:
///   scores = Q K^T on tensor cores, put in shared memory;
///   two threads per query take its 64 scores to weights and keep the
///   query's running maximum and sum;
///   the output so far goes through the same shared memory, where each
///   query's row is rescaled when its maximum rose;
///   output += weights V on tensor cores.
/// The arithmetic is the plain kernel's, except inside the two products,
/// where the order is the card's, and in a query's sum of weights, which
/// is added up as two halves.
///
/// How fast this runs is set by how much shared memory a workgroup holds
/// (measured: twice the memory, twice the time), because that decides how
/// many of them a card runs at once. Hence 16 queries rather than more, and
/// one array doing two jobs.
///
/// Queries are numbered over a padded grid, each sequence's length rounded
/// up to a multiple of 16; qkv is f16 with 64 rows of zeros after its last,
/// so a tile that runs past a sequence reads numbers that are never used.
fn attn_tiles(sg: u32) -> String {
    let mut s = format!(
        r#"
struct U {{ q0: u32, t: u32, h: u32, round: u32, scale: f32, p0: u32, p1: u32, p2: u32 }}
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> q: array<f16>;            // [B*T + 64, 3D]
@group(0) @binding(2) var<storage, read_write> y: array<f32>;      // [B*T, D]

// Shared memory is read four numbers at a time: what a thread's part of
// this kernel costs is the number of reads, not the arithmetic on them.
var<workgroup> wa: array<vec4<f32>, 256>;    // 16 queries x 64: scores, then the output so far
var<workgroup> wpb: array<vec4<f16>, 256>;   // 16 queries x 64 keys: weights
var<workgroup> wmax: array<f32, 32>;         // each thread's half of a maximum
var<workgroup> wsum: array<f32, 32>;         // and of a sum

fn bf4(x: vec4<f32>, on: u32) -> vec4<f32> {{
    if on == 0u {{ return x; }}
    let v = bitcast<vec4<u32>>(x);
    return bitcast<vec4<f32>>((v + vec4<u32>(0x7fffu) + ((v >> vec4<u32>(16u)) & vec4<u32>(1u))) & vec4<u32>(0xffff0000u));
}}

@compute @workgroup_size({sg}, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {{
  let tp = (u.t + 15u) & 0xfffffff0u;
  let pr = u.q0 + wg.x * 16u;
  let bh = pr / tp;
  let b = bh / u.h;
  let hd = bh % u.h;
  let z = pr % tp;
  let stride = u.h * 192u;
  let qb = (b * u.t + z) * stride + hd * 64u;
  let kb = b * u.t * stride + (u.h + hd) * 64u;
  let vb = b * u.t * stride + (2u * u.h + hd) * 64u;
  let gain = u.scale * 1.4426950408889634;                  // scores as powers of two
  let mine = li < 32u;
  let qi = li & 15u;                                        // this thread's query,
  let half = (li >> 4u) & 1u;                               // and which half of its row
  let row = qi * 16u + half * 8u;                           // in vec4s
  let j0 = half * 32u;
  let lane = vec4<u32>(0u, 1u, 2u, 3u);
  var top = -3.0e38;
  var sum = 0.0;
"#
    );
    s += &each(4, |c| format!("  var o_{c}: {CM};\n  let at_{c} = {}u;\n", 4 * c));
    s += "  for (var k0 = 0u; k0 < u.t; k0 += 64u) {\n    let kt = min(64u, u.t - k0);\n";
    s += &each(4, |c| format!("    var s_{c}: {CM};\n"));
    s += "    for (var d = 0u; d < 64u; d += 16u) {\n";
    s += &format!("      let ia = qb + d;\n      let a = coopLoadT<{AM}>(&q[ia], stride);\n");
    s += &each(4, |c| format!("      let ib{c} = kb + (k0 + {}u) * stride + d;\n      let b{c} = coopLoad<{BM}>(&q[ib{c}], stride);\n      s_{c} = coopMultiplyAdd(a, b{c}, s_{c});\n", 16 * c));
    s += "    }\n";
    s += &each(4, |c| format!("    coopStoreT(s_{c}, &wa[at_{c}], STRIDE);\n"));
    s += "    workgroupBarrier();\n";
    // This thread's 32 scores, read once. A key past the end of the sequence
    // scores as low as a number goes: it never wins the maximum and its
    // weight comes out as exactly zero.
    s += &each(8, |j| format!("    let x{j} = select(vec4<f32>(-3.0e38), wa[row + {j}u] * gain, vec4<u32>(j0 + {}u) + lane < vec4<u32>(kt));\n", 4 * j));
    s += "    if mine {\n      var m4 = x0;\n";
    s += &each(7, |j| format!("      m4 = max(m4, x{});\n", j + 1));
    s += r#"      wmax[li] = max(max(m4.x, m4.y), max(m4.z, m4.w));
    }
    workgroupBarrier();
    var f = 1.0;
    if mine {
      let best = max(wmax[qi], wmax[qi + 16u]);
      if top < best {
        f = exp2(top - best);
        sum *= f;
        top = best;
      }
      var part = 0.0;
"#;
    // Below 2^-14 an f16 moves in steps of 2^-24: round to one here, so the
    // conversion never has to choose.
    s += &each(8, |j| format!(
        "      let p{j} = exp2(x{j} - vec4<f32>(top));\n      part += p{j}.x;\n      part += p{j}.y;\n      part += p{j}.z;\n      part += p{j}.w;\n      let r{j} = bf4(p{j}, u.round);\n      wpb[row + {j}u] = vec4<f16>(select(r{j}, round(r{j} * 16777216.0) * 5.9604644775390625e-8, r{j} < vec4<f32>(6.103515625e-5)));\n"
    ));
    s += "      wsum[li] = part;\n    }\n    workgroupBarrier();\n";
    s += &each(4, |c| format!("    coopStoreT(o_{c}, &wa[at_{c}], STRIDE);\n"));
    s += r#"    workgroupBarrier();
    if mine {
      sum += wsum[qi] + wsum[qi + 16u];
      if f != 1.0 {
        for (var d = 0u; d < 8u; d += 1u) { wa[row + d] *= f; }
      }
    }
    workgroupBarrier();
"#;
    s += &each(4, |c| format!("    o_{c} = coopLoadT<{CM}>(&wa[at_{c}], STRIDE);\n"));
    s += "    for (var j = 0u; j < 4u; j += 1u) {\n";
    s += &format!("      let ip = j * 4u;\n      let p = coopLoadT<{AM}>(&wpb[ip], STRIDE);\n");
    s += &each(4, |c| format!("      let iv{c} = vb + (k0 + j * 16u) * stride + {}u;\n      let v{c} = coopLoadT<{BM}>(&q[iv{c}], stride);\n      o_{c} = coopMultiplyAdd(p, v{c}, o_{c});\n", 16 * c));
    s += "    }\n  }\n";
    s += &each(4, |c| format!("  coopStoreT(o_{c}, &wa[at_{c}], STRIDE);\n"));
    s += r#"  workgroupBarrier();
  if mine && z + qi < u.t {
    let o = ((b * u.t + z + qi) * u.h + hd) * 64u + half * 32u;
    for (var d = 0u; d < 8u; d += 1u) {
      let v = bf4(wa[row + d] / sum, u.round);
      y[o + d * 4u] = v.x;
      y[o + d * 4u + 1u] = v.y;
      y[o + d * 4u + 2u] = v.z;
      y[o + d * 4u + 3u] = v.w;
    }
  }
}
"#;
    s.replace("STRIDE", "16u")
}

/// A picture for the tensor-core convolution: f16, with its border repeated
/// one pixel outward so every 3x3 neighbourhood is three runs of rows, and
/// its channels padded with zeros to whole tiles. Rows past the picture are
/// zeros, for tiles that run past its end.
const PAD_PACK: &str = r#"
struct U { p0: u32, h: u32, w: u32, cin4: u32, cinp4: u32, p1: u32, p2: u32, p3: u32 }
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;        // [h*w, cin]
@group(0) @binding(2) var<storage, read_write> y: array<vec4<f16>>;  // [(h+2)*(w+2) + 64, cinp]

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    if c >= u.cinp4 { return; }
    let pp = u.p0 + g.y;
    let wide = u.w + 2u;
    var v = vec4<f32>(0.0);
    if c < u.cin4 && pp < (u.h + 2u) * wide {
        let sy = u32(clamp(i32(pp / wide) - 1, 0, i32(u.h) - 1));
        let sx = u32(clamp(i32(pp % wide) - 1, 0, i32(u.w) - 1));
        v = clamp(x[(sy * u.w + sx) * u.cin4 + c], vec4<f32>(-65504.0), vec4<f32>(65504.0));
    }
    v = select(v, round(v * 16777216.0) / 16777216.0, abs(v) < vec4<f32>(6.103515625e-5));
    y[pp * u.cinp4 + c] = vec4<f16>(v);
}
"#;

/// The 3x3 convolution on tensor cores: a workgroup owns 32 pixels of one
/// row by 32 output channels. Products go to a picture `wp` wide, the
/// width rounded up to whole tiles; `CONV_END` keeps the real pixels.
///
/// The sums live in shared memory between rounds, as the attention kernel's
/// do. Carried in local variables they met the fault described at
/// `gemm_tiles`, and here no placing of barriers ended it; this did.
fn conv_tiles(sg: u32) -> String {
    let mut s = format!(
        r#"
struct U {{ t0: u32, w: u32, wp: u32, cinp: u32, cout: u32, p0: u32, p1: u32, p2: u32 }}
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> x: array<f16>;
@group(0) @binding(2) var<storage, read> wt: array<f16>;             // [cout, 9, cinp]
@group(0) @binding(3) var<storage, read_write> c: array<f32>;        // [h*wp, cout]
var<workgroup> sums: array<f32, 1024>;                               // 2 x 2 tiles

@compute @workgroup_size({sg}, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>) {{
  let n0 = wg.x * 32u;
  let pt = u.t0 + wg.y;
  let per = u.wp / 32u;
  let yy = pt / per;
  let xx = (pt % per) * 32u;
  let kk = u.cinp;
  let ws = 9u * kk;
  let nn = u.cout;
"#
    );
    let rc = |f: &dyn Fn(usize, usize) -> String| each(2, |r| each(2, |c| f(r, c)));
    s += "  let st = 16u;\n";
    s += &rc(&|r, c| format!("  let at_{r}_{c} = {}u;\n", (2 * r + c) * 256));
    s += "  for (var t = 0u; t < 9u; t += 1u) {\n    let base = ((yy + t / 3u) * (u.w + 2u) + xx + t % 3u) * kk;\n    for (var i = 0u; i < kk; i += 16u) {\n";
    s += &each(2, |r| format!("      let ia{r} = base + {}u * kk + i;\n      let a{r} = coopLoadT<{AM}>(&x[ia{r}], kk);\n", 16 * r));
    s += &each(2, |c| format!("      let ib{c} = ((n0 + {}u) * 9u + t) * kk + i;\n      let b{c} = coopLoad<{BM}>(&wt[ib{c}], ws);\n", 16 * c));
    s += &rc(&|r, c| format!("      let old_{r}_{c} = coopLoadT<{CM}>(&sums[at_{r}_{c}], st);\n      let new_{r}_{c} = coopMultiplyAdd(a{r}, b{c}, old_{r}_{c});\n      coopStoreT(new_{r}_{c}, &sums[at_{r}_{c}], st);\n"));
    s += "      workgroupBarrier();\n    }\n  }\n";
    s += &rc(&|r, c| format!("  let io_{r}_{c} = (yy * u.wp + xx + {}u) * nn + n0 + {}u;\n  let end_{r}_{c} = coopLoadT<{CM}>(&sums[at_{r}_{c}], st);\n  coopStoreT(end_{r}_{c}, &c[io_{r}_{c}], nn);\n", 16 * r, 16 * c));
    s + "}\n"
}

const CONV_END: &str = r#"
struct U { p0: u32, w: u32, wp: u32, cout: u32, round: u32, p1: u32, p2: u32, p3: u32 }
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> c: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;        // [h*w, cout]

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let oc = g.x;
    if oc >= u.cout { return; }
    let pix = u.p0 + g.y;
    y[pix * u.cout + oc] = bf(c[((pix / u.w) * u.wp + pix % u.w) * u.cout + oc], u.round);
}
"#;

/// Multiply-adds one tensor-core dispatch may hold: `Gpu::tensor_budget`.

/// The kernels that only exist where tensor cores do.
struct Tensor {
    pack: Op,
    gemm: Op,
    linear_end: Op,
    attn: Op,
    pad_pack: Op,
    conv: Op,
    conv_end: Op,
    convt_pack: Op,
    convt_end: Op,
    /// Multiply-adds one dispatch may hold.
    budget: f64,
    /// Queries one work group of `attn` owns.
    queries: usize,
}

impl Tensor {
    /// c[mp, n] = a[mp, k] . w[n, k]^T, all in whole tiles, in as many
    /// dispatches as keeps each one short.
    #[allow(clippy::too_many_arguments)]
    fn products<'g>(&'g self, run: &mut Run<'g>, a: &Buf, w: &Buf, c: &Buf, mp: usize, k: usize, n: usize) {
        let per = (((self.budget / (k * n) as f64) as usize) / 64 * 64).clamp(64, 65535 * 64);
        for r0 in (0..mp).step_by(per) {
            run.step(&self.gemm, &[a, w, c], [r0 as u32, n as u32, k as u32, 0, 0, 0, 0, 0], ((n / 64) as u32, (per.min(mp - r0) / 64) as u32));
        }
    }
}

/// A 3x3 filter from the file's order [cout, cin, 3, 3] to the shaders'
/// [cout, 9, cw]: one row per (output channel, tap), `cw` numbers wide with
/// zeros past cin.
const FILTER: &str = r#"
struct U { row0: u32, cin: u32, cw: u32, round: u32, p0: u32, p1: u32, p2: u32, p3: u32 }
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> x: array<f32>;         // [cout, cin, 9]
@group(0) @binding(2) var<storage, read_write> y: array<f32>;   // [cout*9, cw]

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let ci = g.x;
    if ci >= u.cw { return; }
    let row = u.row0 + g.y;
    var v = 0.0;
    if ci < u.cin { v = bf(x[((row / 9u) * u.cin + ci) * 9u + row % 9u], u.round); }
    y[row * u.cw + ci] = v;
}
"#;

/// bf16 bit patterns, two to a word as the weight file packs them, to f32.
const UNHALF: &str = r#"
struct U { i0: u32, n: u32, p0: u32, p1: u32, p2: u32, p3: u32, p4: u32, p5: u32 }
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> x: array<u32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = u.i0 + g.y * 4096u + g.x;
    if g.x >= 4096u || i >= u.n { return; }
    y[i] = bitcast<f32>(((x[i / 2u] >> ((i & 1u) * 16u)) & 0xffffu) << 16u);
}
"#;

/// A weight matrix on the card, in the form its linear kernel wants: f32,
/// or f16 for tensor cores.
pub struct Weight {
    buf: Buf,
    half: bool,
}

impl Weight {
    /// f32 numbers already on the card.
    pub fn plain(buf: Buf) -> Weight {
        Weight { buf, half: false }
    }
}

/// How a linear layer ends.
#[derive(Clone, Copy, PartialEq)]
pub enum End {
    /// Store the product.
    Plain = 0,
    /// Store the product, then add the bias to the stored value.
    Bias = 1,
    /// gelu(stored product + bias), exact (erf).
    GeluErf = 2,
    /// gelu(stored product + bias), tanh approximation. This is what the CUDA
    /// build's fused layer (cuBLASLt GELU_BIAS) computes: the product is
    /// rounded to bf16 before the bias goes on. Found by feeding its own
    /// dumped input through candidates; this one reproduces 99.99% of its
    /// outputs bit for bit.
    GeluTanh = 3,
    /// Bias as in `Bias`, then relu.
    BiasRelu = 4,
}

pub struct Ops {
    linear: Op,
    norm: Op,
    tokens: Op,
    attn: Op,
    residual: Op,
    build: Op,
    qkprep: Op,
    scale: Op,
    convt: Op,
    conv3: Op,
    chan: Op,
    gnsum: Op,
    gnfin: Op,
    filter: Op,
    resize: Op,
    linear_fast: Op,
    conv3_fast: Op,
    scores: Op,
    fold: Op,
    pv: Op,
    finish: Op,
    /// Scratch for the tiled attention, kept between calls: scores, weights,
    /// per-query state, output so far.
    /// then the tensor-core linear layer's f16 input, f16 weights, products.
    tmp: std::cell::RefCell<[Option<(usize, Buf)>; 8]>,
    tensor: Option<Tensor>,
    unhalf: Op,
    /// Stands in for a bias nobody reads.
    zero: Buf,
}

/// Multiply-adds one dispatch may hold. Keeps each one far below the two
/// seconds after which the OS decides the GPU has hung.
const BUDGET: f64 = 2.0e9;

/// Split `rows` into (first, count) pieces of bounded cost and bounded count.
fn pieces(rows: usize, cost_per_row: f64, most: usize) -> Vec<(usize, usize)> {
    let per = ((BUDGET / cost_per_row.max(1.0)) as usize).clamp(1, most);
    (0..rows).step_by(per).map(|r| (r, per.min(rows - r))).collect()
}

fn groups(n: usize) -> u32 {
    n.div_ceil(64) as u32
}

/// Workgroups along one axis of a fast kernel: 8 threads of 4 outputs each.
fn tiles(n: usize) -> u32 {
    n.div_ceil(32) as u32
}

/// `pieces` for the fast kernels: every piece but the last a whole number
/// of 32-row workgroups.
fn blocks(rows: usize, cost_per_row: f64) -> Vec<(usize, usize)> {
    let per = (((BUDGET / cost_per_row.max(1.0)) as usize) / 32 * 32).clamp(32, 65535 * 32);
    (0..rows).step_by(per).map(|r| (r, per.min(rows - r))).collect()
}

impl Ops {
    pub fn new(g: &Gpu) -> Ops {
        let op = |name: &'static str, body: &str, spec: &[B]| g.op(name, &format!("{PRELUDE}{body}"), spec);
        Ops {
            linear: op("linear", &format!("{LINEAR}{ENDING}"), &[B::Ro, B::Ro, B::Ro, B::Rw]),
            norm: op("norm", NORM, &[B::Ro, B::Ro, B::Ro, B::Rw]),
            tokens: op("tokens", TOKENS, &[B::Ro, B::Ro, B::Ro, B::Ro, B::Rw]),
            attn: op("attn", ATTN, &[B::Ro, B::Rw]),
            residual: op("residual", RESIDUAL, &[B::Ro, B::Ro, B::Ro, B::Rw]),
            build: op("build", BUILD, &[B::Ro, B::Ro, B::Ro, B::Rw]),
            qkprep: op("qkprep", QKPREP, &[B::Ro, B::Ro, B::Ro, B::Ro, B::Rw]),
            scale: op("scale", SCALE, &[B::Ro, B::Rw]),
            convt: op("convt", CONVT, &[B::Ro, B::Ro, B::Ro, B::Ro, B::Rw]),
            conv3: op("conv3", CONV3, &[B::Ro, B::Ro, B::Rw]),
            chan: op("chan", CHAN, &[B::Ro, B::Ro, B::Rw]),
            gnsum: op("gnsum", &GNSUM.replace("SEGu", &format!("{SEG}u")), &[B::Ro, B::Ro, B::Rw]),
            gnfin: op("gnfin", GNFIN, &[B::Ro, B::Ro, B::Ro, B::Rw]),
            resize: op("resize", RESIZE, &[B::Ro, B::Ro, B::Rw]),
            linear_fast: op("linear_fast", &linear_fast(), &[B::Ro, B::Ro, B::Ro, B::Rw]),
            conv3_fast: op("conv3_fast", &conv3_fast(), &[B::Ro, B::Ro, B::Rw]),
            scores: op("scores", &scores_wgsl(), &[B::Ro, B::Rw]),
            fold: op("fold", &format!("{TILED}{FOLD}"), &[B::Ro, B::Rw, B::Rw]),
            pv: op("pv", &pv_wgsl(), &[B::Ro, B::Ro, B::Ro, B::Rw]),
            finish: op("finish", &format!("{TILED}{FINISH}"), &[B::Ro, B::Ro, B::Rw]),
            tmp: Default::default(),
            unhalf: op("unhalf", UNHALF, &[B::Ro, B::Rw]),
            filter: op("filter", FILTER, &[B::Ro, B::Rw]),
            tensor: g.tensor.then(|| Tensor {
                pack: g.op("pack", &format!("{HALF}{PACK}"), &[B::Ro, B::Rw]),
                gemm: g.op("gemm", &format!("{TILES}{}", gemm_tiles(g.subgroup)), &[B::Ro, B::Ro, B::Rw]),
                linear_end: g.op("linear_end", &format!("{PRELUDE}{LINEAR_END}{ENDING}"), &[B::Ro, B::Ro, B::Rw]),
                attn: g.op("attn_tiles", &format!("{TILES}{PRELUDE}{}", attn_tiles(g.subgroup)), &[B::Ro, B::Rw]),
                pad_pack: g.op("pad_pack", &format!("{HALF}{PAD_PACK}"), &[B::Ro, B::Rw]),
                conv: g.op("conv_tiles", &format!("{TILES}{}", conv_tiles(g.subgroup)), &[B::Ro, B::Ro, B::Rw]),
                conv_end: g.op("conv_end", &format!("{PRELUDE}{CONV_END}"), &[B::Ro, B::Rw]),
                convt_pack: g.op("convt_pack", &format!("{HALF}{CONVT_PACK}"), &[B::Ro, B::Ro, B::Rw]),
                convt_end: g.op("convt_end", &format!("{PRELUDE}{CONVT_END}"), &[B::Ro, B::Ro, B::Rw]),
                budget: g.tensor_budget,
                queries: g.queries,
            }),
            zero: g.upload(&[0.0; 4]),
        }
    }

    /// A stored tensor of `n` numbers as f32 on the card. bf16 goes up as
    /// the file has it, two bytes a number, and is widened there.
    fn full<'g>(&'g self, run: &mut Run<'g>, raw: &super::weights::Raw, n: usize) -> Buf {
        let g = run.gpu();
        match raw.half() {
            Some(bytes) => {
                assert_eq!(bytes.len(), 2 * n);
                let (src, dst) = (g.upload_bytes(bytes), g.scratch(n));
                for i0 in (0..n).step_by(4096 * 65535) {
                    let rows = (n - i0).min(4096 * 65535).div_ceil(4096);
                    run.step(&self.unhalf, &[&src, &dst], [i0 as u32, n as u32, 0, 0, 0, 0, 0, 0], (64, rows as u32));
                }
                dst
            }
            None => {
                let super::weights::Raw::Full(v) = raw else { unreachable!() };
                assert_eq!(v.len(), n);
                g.upload(v)
            }
        }
    }

    /// A 3x3 filter as the file has it, [cout, cin, 3, 3], put on the card
    /// in the form its convolution wants: rows of `cw` numbers per (output
    /// channel, tap), zeros past cin.
    pub fn filter(&self, g: &Gpu, raw: &super::weights::Raw, cout: usize, cin: usize, cw: usize, round: bool) -> Weight {
        let mut run = Run::new(g);
        let full = self.full(&mut run, raw, cout * cin * 9);
        let wt = g.scratch(cout * 9 * cw);
        for (r0, cnt) in pieces(cout * 9, cw as f64, 65535) {
            run.step(&self.filter, &[&full, &wt], [r0 as u32, cin as u32, cw as u32, round as u32, 0, 0, 0, 0], (groups(cw), cnt as u32));
        }
        run.flush();
        self.conv_weight(g, wt, cout, cw, round)
    }

    /// A 3x3 filter already in the shaders' order, [cout*9, cin]. For
    /// tensor cores (the CUDA rounding mode, inputs in fours, outputs in
    /// whole tiles) it becomes f16 with rows padded to whole tiles.
    pub fn conv_weight(&self, g: &Gpu, wt: Buf, cout: usize, cin: usize, round: bool) -> Weight {
        let Some(t) = self.tensor.as_ref().filter(|_| round && cin % 4 == 0 && cout % 32 == 0) else {
            return Weight::plain(wt);
        };
        let cinp = cin.next_multiple_of(16);
        let w16 = g.scratch(cout * 9 * cinp / 2);
        let mut run = Run::new(g);
        for (r0, cnt) in pieces(cout * 9, cinp as f64, 65535) {
            run.step(&t.pack, &[&wt, &w16], [r0 as u32, (cout * 9) as u32, (cinp / 4) as u32, (cin / 4) as u32, 0, 0, 0, 0], (groups(cinp / 4), cnt as u32));
        }
        run.flush();
        Weight { buf: w16, half: true }
    }

    /// Put an `n` x `k` weight matrix on the card, once, in the form its
    /// linear layer will want. The file's bf16 goes up as it is, two bytes
    /// a number, and is unpacked there. Where tensor cores will run the
    /// layer (the CUDA rounding mode, sizes in whole tiles) the result is
    /// f16, which holds every bf16 weight exactly, and every TF32 one: a
    /// matrix the file stores as f32 must come here already rounded to TF32,
    /// as the CUDA build's tensor cores see it.
    pub fn weight(&self, g: &Gpu, raw: &super::weights::Raw, n: usize, k: usize, round: bool) -> Weight {
        let mut run = Run::new(g);
        let full = self.full(&mut run, raw, n * k);
        let Some(t) = self.tensor.as_ref().filter(|_| round && k % 16 == 0 && n % 64 == 0) else {
            run.flush();
            return Weight { buf: full, half: false };
        };
        let half = g.scratch(n * k / 2);
        for (r0, cnt) in pieces(n, k as f64, 65535) {
            run.step(&t.pack, &[&full, &half], [r0 as u32, n as u32, (k / 4) as u32, (k / 4) as u32, 0, 0, 0, 0], (groups(k / 4), cnt as u32));
        }
        run.flush();
        Weight { buf: half, half: true }
    }

    /// y[m,n] = x[m,k] . w[n,k]^T, ended as `end` says.
    #[allow(clippy::too_many_arguments)]
    pub fn linear<'g>(&'g self, run: &mut Run<'g>, x: &Buf, w: &Weight, bias: Option<&Buf>, y: &Buf, m: usize, k: usize, n: usize, end: End, round: bool) {
        assert!(end == End::Plain || bias.is_some(), "this ending needs a bias");
        let bias = bias.unwrap_or(&self.zero);
        // Tensor cores take f16, which holds every bf16 number the layers
        // pass around but not a full f32: only in the CUDA rounding mode.
        if let Some(t) = self.tensor.as_ref().filter(|_| w.half) {
            assert!(round, "f16 weights are only for the CUDA rounding mode");
            let g = run.gpu();
            let mp = m.next_multiple_of(64);
            let (x16, c) = (self.tmp(g, 4, mp * k / 2), self.tmp(g, 6, mp * n));
            let w16 = &w.buf;
            for (r0, cnt) in pieces(mp, k as f64, 65535) {
                run.step(&t.pack, &[x, &x16], [r0 as u32, m as u32, (k / 4) as u32, (k / 4) as u32, 0, 0, 0, 0], (groups(k / 4), cnt as u32));
            }
            t.products(run, &x16, w16, &c, mp, k, n);
            for (r0, cnt) in pieces(m, n as f64, 65535) {
                run.step(&t.linear_end, &[&c, bias, y], [r0 as u32, k as u32, n as u32, end as u32, round as u32, 0, 0, 0], (groups(n), cnt as u32));
            }
            return;
        }
        let w = &w.buf;
        if k % 4 == 0 {
            for (r0, cnt) in blocks(m, (k * n) as f64) {
                let params = [r0 as u32, (k / 4) as u32, n as u32, end as u32, round as u32, (r0 + cnt) as u32, 0, 0];
                run.step(&self.linear_fast, &[x, w, bias, y], params, (tiles(n), tiles(cnt)));
            }
            return;
        }
        for (r0, cnt) in pieces(m, (k * n) as f64, 65535) {
            run.step(&self.linear, &[x, w, bias, y], [r0 as u32, k as u32, n as u32, end as u32, round as u32, 0, 0, 0], (groups(n), cnt as u32));
        }
    }

    /// Layer norm of each of `rows` rows of width `d`.
    #[allow(clippy::too_many_arguments)]
    pub fn norm<'g>(&'g self, run: &mut Run<'g>, x: &Buf, gamma: &Buf, beta: &Buf, y: &Buf, rows: usize, d: usize, eps: f32, round: bool) {
        for (r0, cnt) in pieces(rows, 3.0 * d as f64, 65535 * 64) {
            run.step(&self.norm, &[x, gamma, beta, y], [r0 as u32, cnt as u32, d as u32, eps.to_bits(), round as u32, 0, 0, 0], (groups(cnt), 1));
        }
    }

    /// Build `frames` sequences of 1 + r + s tokens of width d.
    #[allow(clippy::too_many_arguments)]
    pub fn tokens<'g>(&'g self, run: &mut Run<'g>, patches: &Buf, cls: &Buf, pos: &Buf, regs: &Buf, y: &Buf, frames: usize, s: usize, r: usize, d: usize, round: bool) {
        let t = 1 + r + s;
        for (r0, cnt) in pieces(frames * t, d as f64, 65535) {
            run.step(&self.tokens, &[patches, cls, pos, regs, y], [r0 as u32, t as u32, s as u32, r as u32, d as u32, round as u32, 0, 0], (groups(d), cnt as u32));
        }
    }

    /// A scratch buffer of at least n numbers, reused from call to call.
    fn tmp(&self, g: &Gpu, slot: usize, n: usize) -> Buf {
        let mut all = self.tmp.borrow_mut();
        match &all[slot] {
            Some((have, b)) if *have >= n => b.clone(),
            _ => {
                let b = g.scratch(n);
                all[slot] = Some((n, b.clone()));
                b
            }
        }
    }

    /// Attention within each of `frames` sequences of `t` tokens, `heads`
    /// heads of 64, reading qkv rows of 3d and writing rows of d. Tiled:
    /// see `TILED`.
    #[allow(clippy::too_many_arguments)]
    pub fn attn<'g>(&'g self, run: &mut Run<'g>, qkv: &Buf, y: &Buf, frames: usize, t: usize, heads: usize, scale: f32, round: bool) {
        let g = run.gpu();
        if let Some(tc) = self.tensor.as_ref().filter(|_| round) {
            let (m, w) = (frames * t, 3 * heads * 64);
            let q16 = self.tmp(g, 7, (m + 64) * w / 2);
            for (r0, cnt) in pieces(m + 64, w as f64, 65535) {
                run.step(&tc.pack, &[qkv, &q16], [r0 as u32, m as u32, (w / 4) as u32, (w / 4) as u32, 0, 0, 0, 0], (groups(w / 4), cnt as u32));
            }
            // A work group owns `qs` queries (16 in the shader, 64 in the
            // CUDA kernel), each meeting t keys twice over. Queries are
            // numbered over sequences padded to whole work groups; the 64
            // rows of zeros after q16's last cover either size.
            let qs = tc.queries;
            let tp = t.next_multiple_of(qs);
            let all = frames * heads * tp / qs;
            let per = ((tc.budget / (qs * t * 128) as f64) as usize).clamp(1, 65535);
            for g0 in (0..all).step_by(per) {
                run.step(&tc.attn, &[&q16, y], [(g0 * qs) as u32, t as u32, heads as u32, round as u32, scale.to_bits(), 0, 0, 0], (per.min(all - g0) as u32, 1));
            }
            return;
        }
        let rows = frames * heads * t.next_multiple_of(4);
        let block = rows.min(QUERIES);
        let (sc, pb) = (self.tmp(g, 0, block * 64), self.tmp(g, 1, block * 64));
        let (st, oa) = (self.tmp(g, 2, rows * 4), self.tmp(g, 3, rows * 64));
        for q0 in (0..rows).step_by(block) {
            let q1 = (q0 + block).min(rows);
            let c = q1 - q0;
            let params = |k0: usize, kt: usize| [q0 as u32, q1 as u32, k0 as u32, kt as u32, (k0 == 0) as u32 | (round as u32) << 1, scale.to_bits(), t as u32, heads as u32];
            for k0 in (0..t).step_by(64) {
                let p = params(k0, 64.min(t - k0));
                run.step(&self.scores, &[qkv, &sc], p, (groups(c / 4), 1));
                run.step(&self.fold, &[&sc, &pb, &st], p, (groups(c), 1));
                run.step(&self.pv, &[&pb, qkv, &st, &oa], p, (1, (c / 4).div_ceil(16) as u32));
            }
            run.step(&self.finish, &[&oa, &st, y], params(1, 0), (groups(c), 1));
        }
    }

    /// The same attention as one pass, one thread per query: slow, simple,
    /// and what the tiled kernels are checked against.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_plain<'g>(&'g self, run: &mut Run<'g>, qkv: &Buf, y: &Buf, frames: usize, t: usize, heads: usize, scale: f32, round: bool) {
        let d = heads * 64;
        // A slice of queries at a time when one head of one sequence is
        // already more than a dispatch should hold (global attention).
        let per_q = ((BUDGET / (64 * t * 128) as f64) as usize).clamp(1, groups(t) as usize);
        let slices: Vec<usize> = (0..groups(t) as usize).step_by(per_q).collect();
        let head_cost = if slices.len() > 1 { BUDGET } else { (t * t * 128) as f64 };
        for (b0, cnt) in pieces(frames * heads, head_cost, 65535) {
            for &g0 in &slices {
                let n = per_q.min(groups(t) as usize - g0);
                run.step(&self.attn, &[qkv, y], [b0 as u32, t as u32, heads as u32, scale.to_bits(), round as u32, d as u32, (g0 * 64) as u32, 0], (n as u32, cnt as u32));
            }
        }
    }

    /// x += (delta + bias) * gamma over `rows` rows of width d.
    #[allow(clippy::too_many_arguments)]
    pub fn residual<'g>(&'g self, run: &mut Run<'g>, x: &Buf, delta: &Buf, bias: &Buf, gamma: &Buf, rows: usize, d: usize, round: bool) {
        for (r0, cnt) in pieces(rows, d as f64, 65535) {
            run.step(&self.residual, &[delta, bias, gamma, x], [r0 as u32, d as u32, round as u32, 0, 0, 0, 0, 0], (groups(d), cnt as u32));
        }
    }

    /// The loop's starting tokens from the encoder's: `frames` sequences of
    /// `p` tokens, the first 1 + r of each replaced.
    #[allow(clippy::too_many_arguments)]
    pub fn build<'g>(&'g self, run: &mut Run<'g>, seq: &Buf, cam: &Buf, reg: &Buf, y: &Buf, frames: usize, p: usize, r: usize, d: usize) {
        for (r0, cnt) in pieces(frames * p, d as f64, 65535) {
            run.step(&self.build, &[seq, cam, reg, y], [r0 as u32, p as u32, r as u32, d as u32, 0, 0, 0, 0], (groups(d), cnt as u32));
        }
    }

    /// Bias, per-head norm of q and k, and rotation by patch position when
    /// `pw` (patches per row) is not zero. `p` is the tokens per photo.
    #[allow(clippy::too_many_arguments)]
    pub fn qkprep<'g>(&'g self, run: &mut Run<'g>, qkv: &Buf, bias: &Buf, qn: &Buf, rope: &Buf, y: &Buf, rows: usize, heads: usize, eps: f32, pw: usize, p: usize, round: bool) {
        let d = heads * 64;
        for (i0, cnt) in pieces(rows * heads, 640.0, 65535 * 64) {
            run.step(&self.qkprep, &[qkv, bias, qn, rope, y], [i0 as u32, cnt as u32, heads as u32, eps.to_bits(), round as u32, pw as u32, p as u32, d as u32], (groups(cnt), 1));
        }
    }

    /// x += delta + bias over `rows` rows of width d: the heads' skip connection.
    #[allow(clippy::too_many_arguments)]
    pub fn skip<'g>(&'g self, run: &mut Run<'g>, x: &Buf, delta: &Buf, bias: &Buf, rows: usize, d: usize, round: bool) {
        for (r0, cnt) in pieces(rows, d as f64, 65535) {
            run.step(&self.residual, &[delta, bias, &self.zero, x], [r0 as u32, d as u32, round as u32, 1, 0, 0, 0, 0], (groups(d), cnt as u32));
        }
    }

    /// A transposed convolution's taps [4*cout, cprev + 2] on the card. For
    /// tensor cores: f16, each row padded with zeros to whole tiles. In the
    /// CUDA rounding mode the taps come here rounded to TF32, which f16 holds.
    pub fn convt_weight(&self, g: &Gpu, taps: &[f32], cprev: usize, cout: usize, round: bool) -> Weight {
        let k = cprev + 2;
        if self.tensor.is_none() || !round || cprev % 4 != 0 || cout % 16 != 0 {
            return Weight::plain(g.upload(taps));
        }
        let k16 = k.next_multiple_of(16);
        let mut wide = vec![0f32; 4 * cout * k16];
        for (row, src) in wide.chunks_exact_mut(k16).zip(taps.chunks_exact(k)) {
            row[..k].copy_from_slice(src);
        }
        self.weight(g, &super::weights::Raw::Full(wide), 4 * cout, k16, round)
    }

    /// Transposed convolution, 2x2 with stride 2, of an `hi` x `wi` picture:
    /// `cprev` channels and the two position numbers `uv` to `cout`. It is a
    /// matrix product, one row per input pixel, dealt out to four pixels.
    #[allow(clippy::too_many_arguments)]
    pub fn convt<'g>(&'g self, run: &mut Run<'g>, x: &Buf, w: &Weight, uv: &Buf, bias: &Buf, y: &Buf, hi: usize, wi: usize, cprev: usize, cout: usize, round: bool) {
        if let Some(t) = self.tensor.as_ref().filter(|_| w.half) {
            let g = run.gpu();
            let (m, n, k) = (hi * wi, 4 * cout, (cprev + 2).next_multiple_of(16));
            let mp = m.next_multiple_of(64);
            let (x16, c) = (self.tmp(g, 4, mp * k / 2), self.tmp(g, 6, mp * n));
            for (r0, cnt) in pieces(mp, k as f64, 65535) {
                run.step(&t.convt_pack, &[x, uv, &x16], [r0 as u32, m as u32, (k / 4) as u32, (cprev / 4) as u32, 0, 0, 0, 0], (groups(k / 4), cnt as u32));
            }
            t.products(run, &x16, &w.buf, &c, mp, k, n);
            for (p0, cnt) in pieces(4 * m, cout as f64, 65535) {
                run.step(&t.convt_end, &[&c, bias, y], [p0 as u32, wi as u32, cout as u32, round as u32, 0, 0, 0, 0], (groups(cout), cnt as u32));
            }
            return;
        }
        let w = &w.buf;
        for (p0, cnt) in pieces(4 * hi * wi, ((cprev + 2) * cout) as f64, 65535) {
            run.step(&self.convt, &[x, w, uv, bias, y], [p0 as u32, wi as u32, cprev as u32, cout as u32, round as u32, 0, 0, 0], (groups(cout), cnt as u32));
        }
    }

    /// 3x3 convolution of an `h` x `w` picture, `cin` channels to `cout`.
    #[allow(clippy::too_many_arguments)]
    pub fn conv3<'g>(&'g self, run: &mut Run<'g>, x: &Buf, wt: &Weight, y: &Buf, h: usize, w: usize, cin: usize, cout: usize, round: bool) {
        if let Some(t) = self.tensor.as_ref().filter(|_| wt.half) {
            let g = run.gpu();
            let (cinp, wp) = (cin.next_multiple_of(16), w.next_multiple_of(32));
            let rows = (h + 2) * (w + 2) + 64;
            let (x16, w16, c) = (self.tmp(g, 4, rows * cinp / 2), &wt.buf, self.tmp(g, 6, h * wp * cout));
            for (r0, cnt) in pieces(rows, cinp as f64, 65535) {
                run.step(&t.pad_pack, &[x, &x16], [r0 as u32, h as u32, w as u32, (cin / 4) as u32, (cinp / 4) as u32, 0, 0, 0], (groups(cinp / 4), cnt as u32));
            }
            let all = h * wp / 32;
            let per = ((t.budget / (32 * 9 * cinp * cout) as f64) as usize).clamp(1, 65535);
            for t0 in (0..all).step_by(per) {
                run.step(&t.conv, &[&x16, w16, &c], [t0 as u32, w as u32, wp as u32, cinp as u32, cout as u32, 0, 0, 0], ((cout / 32) as u32, per.min(all - t0) as u32));
            }
            for (p0, cnt) in pieces(h * w, cout as f64, 65535) {
                run.step(&t.conv_end, &[&c, y], [p0 as u32, w as u32, wp as u32, cout as u32, round as u32, 0, 0, 0], (groups(cout), cnt as u32));
            }
            return;
        }
        let wt = &wt.buf;
        if cin % 4 == 0 {
            for (p0, cnt) in blocks(h * w, (9 * cin * cout) as f64) {
                let params = [p0 as u32, h as u32, w as u32, (cin / 4) as u32, cout as u32, round as u32, (p0 + cnt) as u32, 0];
                run.step(&self.conv3_fast, &[x, wt, y], params, (tiles(cout), tiles(cnt)));
            }
            return;
        }
        for (p0, cnt) in pieces(h * w, (9 * cin * cout) as f64, 65535) {
            run.step(&self.conv3, &[x, wt, y], [p0 as u32, h as u32, w as u32, cin as u32, cout as u32, round as u32, 0, 0], (groups(cout), cnt as u32));
        }
    }

    /// y = (x + a) * b + d per channel, with the table `t` = [a, b, d] of
    /// 3c numbers, then relu if asked.
    #[allow(clippy::too_many_arguments)]
    pub fn chan<'g>(&'g self, run: &mut Run<'g>, x: &Buf, t: &Buf, y: &Buf, rows: usize, c: usize, relu: bool, round: bool) {
        for (r0, cnt) in pieces(rows, c as f64, 65535) {
            run.step(&self.chan, &[x, t, y], [r0 as u32, c as u32, relu as u32, round as u32, 0, 0, 0, 0], (groups(c), cnt as u32));
        }
    }

    /// Group norm of x [h*w, c] (after `bias`, if any) as a channel table
    /// for `chan`: `gb` holds gamma then beta, `tab` [3, c] receives it.
    #[allow(clippy::too_many_arguments)]
    pub fn group_norm<'g>(&'g self, run: &mut Run<'g>, x: &Buf, bias: Option<&Buf>, gb: &Buf, tab: &Buf, h: usize, w: usize, c: usize, grps: usize, eps: f32) {
        assert!(c % (4 * grps) == 0, "group norm: {c} channels in {grps} groups");
        let segs = w.div_ceil(SEG);
        let per = h * segs;
        let part = run.gpu().scratch(grps * per * 2);
        let biased = bias.is_some() as u32;
        let bias = bias.unwrap_or(&self.zero);
        run.step(&self.gnsum, &[x, bias, &part], [h as u32, w as u32, c as u32, grps as u32, biased, segs as u32, 0, 0], (groups(grps * per), 1));
        let n = (c / grps * h * w) as f32;
        run.step(&self.gnfin, &[&part, bias, gb, tab], [per as u32, c as u32, grps as u32, biased, n.to_bits(), eps.to_bits(), 0, 0], (grps as u32, 1));
    }

    /// Resize `hi` x `wi` to `ho` x `wo` and append the two channels of
    /// `uv`, in rows of `co` numbers (zero past c + 2).
    #[allow(clippy::too_many_arguments)]
    pub fn resize<'g>(&'g self, run: &mut Run<'g>, x: &Buf, uv: &Buf, y: &Buf, hi: usize, wi: usize, ho: usize, wo: usize, c: usize, co: usize, round: bool) {
        for (p0, cnt) in pieces(ho * wo, 8.0 * co as f64, 65535) {
            run.step(&self.resize, &[x, uv, y], [p0 as u32, hi as u32, wi as u32, ho as u32, wo as u32, c as u32, round as u32, co as u32], (groups(co), cnt as u32));
        }
    }

    /// x *= s per channel over `rows` rows of width d.
    pub fn scale<'g>(&'g self, run: &mut Run<'g>, x: &Buf, s: &Buf, rows: usize, d: usize, round: bool) {
        for (r0, cnt) in pieces(rows, d as f64, 65535) {
            run.step(&self.scale, &[s, x], [r0 as u32, d as u32, round as u32, 0, 0, 0, 0, 0], (groups(d), cnt as u32));
        }
    }
}

// ------------------------------------------------------------- CPU reference

/// Nearest bf16, ties to even.
pub fn bf(x: f32) -> f32 {
    let u = x.to_bits();
    f32::from_bits(u.wrapping_add(0x7fff + ((u >> 16) & 1)) & 0xffff_0000)
}

/// Nearest TF32 (a float with 11 bits of precision), the way CUTLASS feeds
/// f32 to the tensor cores: add half a step, drop the low 13 bits. The CUDA
/// build's f32 matrix multiplies (ray head, transposed convolutions) see
/// their inputs through this.
pub fn tf(x: f32) -> f32 {
    f32::from_bits(x.to_bits().wrapping_add(0x1000) & 0xffff_e000)
}

fn keep(x: f32, round: bool) -> f32 {
    if round {
        bf(x)
    } else {
        x
    }
}

fn erf(v: f32) -> f32 {
    let a = v.abs();
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let p = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    v.signum() * (1.0 - p * (-a * a).exp())
}

pub mod cpu {
    use super::{erf, keep, End};

    #[allow(clippy::too_many_arguments)]
    pub fn linear(x: &[f32], w: &[f32], bias: &[f32], m: usize, k: usize, n: usize, end: End, round: bool) -> Vec<f32> {
        let mut y = vec![0.0; m * n];
        for i in 0..m {
            for j in 0..n {
                let s: f64 = (0..k).map(|c| x[i * k + c] as f64 * w[j * k + c] as f64).sum();
                let s = s as f32;
                y[i * n + j] = match end {
                    End::Plain => keep(s, round),
                    End::Bias => keep(keep(s, round) + bias[j], round),
                    End::GeluErf => {
                        let v = keep(s, round) + bias[j];
                        keep(0.5 * v * (1.0 + erf(v * 0.70710678)), round)
                    }
                    End::GeluTanh => {
                        let v = keep(s, round) + bias[j];
                        keep(0.5 * v * (1.0 + (0.7978845608 * (v + 0.044715 * v * v * v)).tanh()), round)
                    }
                    End::BiasRelu => keep(keep(s, round) + bias[j], round).max(0.0),
                };
            }
        }
        y
    }

    pub fn norm(x: &[f32], gamma: &[f32], beta: &[f32], d: usize, eps: f32, round: bool) -> Vec<f32> {
        let mut y = vec![0.0; x.len()];
        for (row, out) in x.chunks(d).zip(y.chunks_mut(d)) {
            let mean = row.iter().map(|&v| v as f64).sum::<f64>() / d as f64;
            let var = row.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / d as f64;
            let inv = 1.0 / (var + eps as f64).sqrt();
            for i in 0..d {
                out[i] = keep(((row[i] as f64 - mean) * inv) as f32 * gamma[i] + beta[i], round);
            }
        }
        y
    }

    /// qkv [frames*t, 3d] -> [frames*t, d], heads of 64. Same recipe as the
    /// shader: keys 64 at a time, running maximum, weights rounded before
    /// they meet the values.
    pub fn attn(qkv: &[f32], frames: usize, t: usize, heads: usize, scale: f32, round: bool) -> Vec<f32> {
        let d = heads * 64;
        let gain = scale as f64 * std::f64::consts::LOG2_E;
        let mut y = vec![0.0; frames * t * d];
        for b in 0..frames {
            for h in 0..heads {
                for i in 0..t {
                    let q = &qkv[(b * t + i) * 3 * d + h * 64..][..64];
                    let (mut top, mut sum, mut acc) = (f64::MIN, 0.0f64, [0.0f64; 64]);
                    for j0 in (0..t).step_by(64) {
                        let s: Vec<f64> = (j0..t.min(j0 + 64))
                            .map(|j| {
                                let k = &qkv[(b * t + j) * 3 * d + d + h * 64..][..64];
                                q.iter().zip(k).map(|(&a, &c)| a as f64 * c as f64).sum::<f64>() * gain
                            })
                            .collect();
                        let best = s.iter().cloned().fold(f64::MIN, f64::max);
                        if top < best {
                            let f = (top - best).exp2();
                            acc.iter_mut().for_each(|a| *a *= f);
                            sum *= f;
                            top = best;
                        }
                        for (n, &sj) in s.iter().enumerate() {
                            let p = (sj - top).exp2();
                            sum += p;
                            let pr = keep(p as f32, round) as f64;
                            let v = &qkv[(b * t + j0 + n) * 3 * d + 2 * d + h * 64..][..64];
                            for c in 0..64 {
                                acc[c] += pr * v[c] as f64;
                            }
                        }
                    }
                    for c in 0..64 {
                        y[(b * t + i) * d + h * 64 + c] = keep((acc[c] / sum) as f32, round);
                    }
                }
            }
        }
        y
    }

    /// qkv [rows, 3d] -> the same layout with bias added, q and k normalised
    /// per head and, when pw > 0, rotated by patch position.
    #[allow(clippy::too_many_arguments)]
    pub fn qkprep(qkv: &[f32], bias: &[f32], qn: &[f32], rope: &[f32], heads: usize, eps: f32, pw: usize, p: usize, round: bool) -> Vec<f32> {
        let d = heads * 64;
        let mut y = vec![0.0; qkv.len()];
        for row in 0..qkv.len() / (3 * d) {
            let t = row % p;
            let (py, px) = if pw > 0 && t >= 5 { ((t - 5) / pw + 1, (t - 5) % pw + 1) } else { (0, 0) };
            for h in 0..heads {
                let base = row * 3 * d + h * 64;
                for part in 0..2 {
                    let mut v: Vec<f32> = (0..64).map(|i| qkv[base + part * d + i] + bias[part * d + h * 64 + i]).collect();
                    let mean = v.iter().map(|&c| c as f64).sum::<f64>() / 64.0;
                    let var = v.iter().map(|&c| (c as f64 - mean).powi(2)).sum::<f64>() / 64.0;
                    let inv = 1.0 / (var + eps as f64).sqrt();
                    for i in 0..64 {
                        v[i] = ((v[i] as f64 - mean) * inv) as f32 * qn[part * 128 + i] + qn[part * 128 + 64 + i];
                    }
                    if pw > 0 {
                        for l in 0..16 {
                            let (cy, sy, cx, sx) = (rope[py * 32 + l], rope[py * 32 + 16 + l], rope[px * 32 + l], rope[px * 32 + 16 + l]);
                            let (a0, a1, b0, b1) = (v[l], v[l + 16], v[l + 32], v[l + 48]);
                            v[l] = a0 * cy - a1 * sy;
                            v[l + 16] = a0 * sy + a1 * cy;
                            v[l + 32] = b0 * cx - b1 * sx;
                            v[l + 48] = b0 * sx + b1 * cx;
                        }
                    }
                    for i in 0..64 {
                        y[base + part * d + i] = keep(v[i], round);
                    }
                }
                for i in 0..64 {
                    y[base + 2 * d + i] = keep(qkv[base + 2 * d + i] + bias[2 * d + h * 64 + i], round);
                }
            }
        }
        y
    }

    pub fn scale(x: &[f32], s: &[f32], d: usize, round: bool) -> Vec<f32> {
        x.iter().enumerate().map(|(i, &v)| keep(v * s[i % d], round)).collect()
    }

    pub fn residual(x: &[f32], delta: &[f32], bias: &[f32], gamma: &[f32], d: usize, round: bool) -> Vec<f32> {
        x.iter().zip(delta).enumerate().map(|(i, (&x, &dl))| keep(x + (dl + bias[i % d]) * gamma[i % d], round)).collect()
    }

    pub fn skip(x: &[f32], delta: &[f32], bias: &[f32], d: usize, round: bool) -> Vec<f32> {
        x.iter().zip(delta).enumerate().map(|(i, (&x, &dl))| keep(x + dl + bias[i % d], round)).collect()
    }

    /// x [hi*wi, cprev], w [4*cout, cprev+2], uv [hi*wi, 2] -> [2hi*2wi, cout].
    #[allow(clippy::too_many_arguments)]
    pub fn convt(x: &[f32], w: &[f32], uv: &[f32], bias: &[f32], hi: usize, wi: usize, cprev: usize, cout: usize, round: bool) -> Vec<f32> {
        let k = cprev + 2;
        let mut y = vec![0.0; 4 * hi * wi * cout];
        for oh in 0..2 * hi {
            for ow in 0..2 * wi {
                let (m, tap) = ((oh / 2) * wi + ow / 2, (oh & 1) * 2 + (ow & 1));
                for oc in 0..cout {
                    let wr = &w[(tap * cout + oc) * k..][..k];
                    let mut s: f64 = (0..cprev).map(|c| x[m * cprev + c] as f64 * wr[c] as f64).sum();
                    s += uv[2 * m] as f64 * wr[cprev] as f64 + uv[2 * m + 1] as f64 * wr[cprev + 1] as f64;
                    y[(oh * 2 * wi + ow) * cout + oc] = keep(s as f32 + bias[oc], round);
                }
            }
        }
        y
    }

    /// x [h*w, cin], wt [cout, 9, cin] -> [h*w, cout], border repeated.
    pub fn conv3(x: &[f32], wt: &[f32], h: usize, w: usize, cin: usize, cout: usize, round: bool) -> Vec<f32> {
        let mut y = vec![0.0; h * w * cout];
        for py in 0..h {
            for px in 0..w {
                for oc in 0..cout {
                    let mut s = 0f64;
                    for t in 0..9 {
                        let yy = (py + t / 3).saturating_sub(1).min(h - 1);
                        let xx = (px + t % 3).saturating_sub(1).min(w - 1);
                        let (xr, wr) = (&x[(yy * w + xx) * cin..][..cin], &wt[(oc * 9 + t) * cin..][..cin]);
                        s += xr.iter().zip(wr).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>();
                    }
                    y[(py * w + px) * cout + oc] = keep(s as f32, round);
                }
            }
        }
        y
    }

    pub fn chan(x: &[f32], t: &[f32], c: usize, relu: bool, round: bool) -> Vec<f32> {
        x.iter()
            .enumerate()
            .map(|(i, &v)| {
                let v = (v + t[i % c]) * t[c + i % c] + t[2 * c + i % c];
                keep(if relu { v.max(0.0) } else { v }, round)
            })
            .collect()
    }

    /// A 3x3 filter from the file's [cout, cin, 3, 3] to [cout, 9, cw].
    pub fn filter(w: &[f32], cout: usize, cin: usize, cw: usize, round: bool) -> Vec<f32> {
        let mut out = vec![0.0; cout * 9 * cw];
        for co in 0..cout {
            for ci in 0..cin {
                for t in 0..9 {
                    out[(co * 9 + t) * cw + ci] = keep(w[(co * cin + ci) * 9 + t], round);
                }
            }
        }
        out
    }

    /// Group norm's channel table [3, c], worked out in f64.
    pub fn group_norm(x: &[f32], bias: Option<&[f32]>, gamma: &[f32], beta: &[f32], c: usize, grps: usize, eps: f32) -> Vec<f32> {
        let cg = c / grps;
        let mut sums = vec![(0f64, 0f64); grps];
        for (i, &v) in x.iter().enumerate() {
            let v = v as f64 + bias.map_or(0.0, |b| b[i % c] as f64);
            sums[(i % c) / cg].0 += v;
            sums[(i % c) / cg].1 += v * v;
        }
        let n = (x.len() / grps) as f64;
        let mut t = vec![0f32; 3 * c];
        for ch in 0..c {
            let (sum, sq) = sums[ch / cg];
            let mean = sum / n;
            t[ch] = (bias.map_or(0.0, |b| b[ch] as f64) - mean) as f32;
            t[c + ch] = (gamma[ch] as f64 / (sq / n - mean * mean + eps as f64).sqrt()) as f32;
            t[2 * c + ch] = beta[ch];
        }
        t
    }

    /// x [hi*wi, c], uv [ho*wo, 2] -> [ho*wo, co], zero past c + 2.
    #[allow(clippy::too_many_arguments)]
    pub fn resize(x: &[f32], uv: &[f32], hi: usize, wi: usize, ho: usize, wo: usize, c: usize, co: usize, round: bool) -> Vec<f32> {
        let mut y = vec![0.0; ho * wo * co];
        let at = |v: i32, n: usize| v.clamp(0, n as i32 - 1) as usize;
        for oy in 0..ho {
            for ox in 0..wo {
                let fy = (oy as f32 + 0.5) * hi as f32 / ho as f32 - 0.5;
                let fx = (ox as f32 + 0.5) * wi as f32 / wo as f32 - 0.5;
                let (y0, x0) = (fy.floor() as i32, fx.floor() as i32);
                let (wy, wx) = (fy - y0 as f32, fx - x0 as f32);
                let (ya, yb, xa, xb) = (at(y0, hi), at(y0 + 1, hi), at(x0, wi), at(x0 + 1, wi));
                let o = (oy * wo + ox) * co;
                for ch in 0..c {
                    let p = |yy: usize, xx: usize| x[(yy * wi + xx) * c + ch];
                    y[o + ch] = keep((p(ya, xa) * (1.0 - wx) + p(ya, xb) * wx) * (1.0 - wy) + (p(yb, xa) * (1.0 - wx) + p(yb, xb) * wx) * wy, round);
                }
                y[o + c] = uv[2 * (oy * wo + ox)];
                y[o + c + 1] = uv[2 * (oy * wo + ox) + 1];
            }
        }
        y
    }
}

//! Stage 3 of the network: the tokens the loop leaves behind become, per
//! pixel, a viewing ray (ray head) and a distance along it with a confidence
//! (depth head). A third, small head reads a camera pose off one token.
//!
//! Follows kernels/decoder_head.cuh and conv_head_nhwc.cuh step for step.
//! Pictures are channels-last throughout: [H*W, C], one row per pixel.

use super::gpu::{Buf, Gpu, Run};
use super::ops::{bf, tf, End, Ops, Weight};
use super::weights::{self, D, DD, DEC_HEADS, PATCH, REGS, UP};

const EPS: f32 = 1e-5;
/// Numbers per patch out of the ray head: six channels of a 14x14 tile.
const TILE: usize = 6 * PATCH * PATCH;

struct BlockG {
    n1w: Buf,
    n1b: Buf,
    qkv_w: Weight,
    qkv_b: Buf,
    qk_norm: Buf,
    proj_w: Weight,
    proj_b: Buf,
    n2w: Buf,
    n2b: Buf,
    fc1_w: Weight,
    fc1_b: Buf,
    fc2_w: Weight,
    fc2_b: Buf,
}

struct DecG {
    proj_in_w: Weight,
    proj_in_b: Buf,
    blocks: Vec<BlockG>,
    norm_w: Buf,
    norm_b: Buf,
}

impl DecG {
    fn new(g: &Gpu, ops: &Ops, w: weights::Decoder, round: bool) -> DecG {
        let up = |v: &[f32]| g.upload(v);
        DecG {
            // Stored as f32, which the CUDA build's tensor cores take as TF32.
            proj_in_w: ops.weight(g, &weights::Raw::Full(if round { w.proj_in_w.iter().map(|&v| tf(v)).collect() } else { w.proj_in_w }), DD, D, round),
            proj_in_b: up(&w.proj_in_b),
            norm_w: up(&w.norm_w),
            norm_b: up(&w.norm_b),
            blocks: w
                .blocks
                .iter()
                .map(|b| BlockG {
                    n1w: up(&b.norm1_w),
                    n1b: up(&b.norm1_b),
                    qkv_w: ops.weight(g, &b.qkv_w, 3 * DD, DD, round),
                    qkv_b: up(&b.qkv_b),
                    qk_norm: up(&b.qk_norm),
                    proj_w: ops.weight(g, &b.proj_w, DD, DD, round),
                    proj_b: up(&b.proj_b),
                    n2w: up(&b.norm2_w),
                    n2b: up(&b.norm2_b),
                    fc1_w: ops.weight(g, &b.fc1_w, 4 * DD, DD, round),
                    fc1_b: up(&b.fc1_b),
                    fc2_w: ops.weight(g, &b.fc2_w, DD, 4 * DD, round),
                    fc2_b: up(&b.fc2_b),
                })
                .collect(),
        }
    }
}

struct ResG {
    /// Each group norm's gamma, then its beta.
    gn1: Buf,
    conv1: Weight,
    conv1_bias: Buf,
    gn2: Buf,
    conv2: Weight,
    conv2_b: Buf,
}

struct UpG {
    convt: Weight,
    convt_b: Buf,
    conv: Weight,
    /// The conv's bias as a channel table.
    conv_b: Buf,
    res: Vec<ResG>,
}

struct ConvG {
    up: Vec<UpG>,
    out1: Weight,
    out1_b: Buf,
    out2: Buf,
    out2_b: Buf,
}

/// A transposed-conv filter from the file's [cprev + 2, cout, 2, 2] to the
/// shader's [4 * cout, cprev + 2]: one row per (tap, output channel). The
/// CUDA build runs this layer on tensor cores in TF32.
fn taps(w: &[f32], cprev: usize, cout: usize, round: bool) -> Vec<f32> {
    let k = cprev + 2;
    let mut out = vec![0.0; w.len()];
    for t in 0..4 {
        for oc in 0..cout {
            for c in 0..k {
                let v = w[(c * cout + oc) * 4 + t];
                out[(t * cout + oc) * k + c] = if round { tf(v) } else { v };
            }
        }
    }
    out
}

/// Where each pixel of an h x w picture sits, as two numbers in about -1..1
/// scaled so the picture's diagonal has the same length whatever its shape.
fn uv(h: usize, w: usize, round: impl Fn(f32) -> f32) -> Vec<f32> {
    let ar = w as f32 / h as f32;
    let (sx, sy) = (ar / (1.0 + ar * ar).sqrt(), 1.0 / (1.0 + ar * ar).sqrt());
    let mut out = vec![0.0; h * w * 2];
    for y in 0..h {
        for x in 0..w {
            out[(y * w + x) * 2] = round(sx * (2 * x as i32 - (w as i32 - 1)) as f32 / w as f32);
            out[(y * w + x) * 2 + 1] = round(sy * (2 * y as i32 - (h as i32 - 1)) as f32 / h as f32);
        }
    }
    out
}

/// Call `f(photo, that photo's part of out)` for every photo, the photos
/// shared out over the host's cores. `out` holds `each` numbers a photo.
fn per_photo(out: &mut [f32], each: usize, f: impl Fn(usize, &mut [f32]) + Sync) {
    let mut jobs: Vec<(usize, &mut [f32])> = out.chunks_mut(each).enumerate().collect();
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let per = jobs.len().div_ceil(cores).max(1);
    std::thread::scope(|scope| {
        for part in jobs.chunks_mut(per) {
            let f = &f;
            scope.spawn(move || part.iter_mut().for_each(|(b, o)| f(*b, o)));
        }
    });
}

/// A channel table that only adds a bias.
fn bias_table(b: &[f32]) -> Vec<f32> {
    let c = b.len();
    [b, &vec![1.0; c][..], &vec![0.0; c][..]].concat()
}

pub struct Heads<'g> {
    g: &'g Gpu,
    ops: &'g Ops,
    ray: DecG,
    /// The ray head's last layer, as the CUDA build's tensor cores see it
    /// (TF32) and as it is in the file.
    ray_w: Buf,
    ray_w_full: Buf,
    ray_b: Buf,
    depth: DecG,
    conv: ConvG,
    /// Pixel positions for the depth head's pictures: one per upsampling
    /// stage (at its input size), then the full picture.
    uv: Vec<Buf>,
    /// The depth head's scratch pictures, in the order a photo asks for them.
    pool: std::cell::RefCell<Vec<(usize, Buf)>>,
    rope: Buf,
    /// Photos, tokens per photo, patch grid.
    s: usize,
    p: usize,
    gh: usize,
    gw: usize,
    round: bool,
    gelu: End,
    ln: Buf,
    qkv: Buf,
    qk: Buf,
    att: Buf,
    proj: Buf,
    ln2: Buf,
    fc1: Buf,
    mlp: Buf,
}

impl<'g> Heads<'g> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(g: &'g Gpu, ops: &'g Ops, w: weights::Heads, s: usize, gh: usize, gw: usize, round: bool, gelu: End) -> Heads<'g> {
        let p = 1 + REGS + gh * gw;
        let m = s * p;
        let up = |v: &[f32]| g.upload(v);
        let mut cin = DD;
        let mut stages = Vec::new();
        for (u, &out) in w.conv.up.iter().zip(&UP) {
            let hid = 2 * out;
            stages.push(UpG {
                convt: ops.convt_weight(g, &taps(&u.convt_w, cin, out, round), cin, out, round),
                convt_b: up(&u.convt_b),
                conv: ops.filter(g, &u.conv_w, out, out, out, round),
                conv_b: up(&bias_table(&u.conv_b)),
                res: u
                    .res
                    .iter()
                    .map(|r| ResG {
                        gn1: up(&[&r.gn1_w[..], &r.gn1_b[..]].concat()),
                        conv1: ops.filter(g, &r.conv1_w, hid, out, out, round),
                        conv1_bias: up(&r.conv1_b),
                        gn2: up(&[&r.gn2_w[..], &r.gn2_b[..]].concat()),
                        conv2: ops.filter(g, &r.conv2_w, out, hid, hid, round),
                        conv2_b: up(&r.conv2_b),
                    })
                    .collect(),
            });
            cin = out;
        }
        let conv = ConvG {
            up: stages,
            out1: ops.filter(g, &w.conv.out1_w, 32, cin + 2, (cin + 2).next_multiple_of(4), round),
            out1_b: up(&bias_table(&w.conv.out1_b)),
            out2: up(&w.conv.out2_w),
            out2_b: up(&w.conv.out2_b),
        };
        let ray_tf: Vec<f32> = if round { w.ray_w.iter().map(|&v| tf(v)).collect() } else { w.ray_w.clone() };
        Heads {
            g,
            ops,
            ray: DecG::new(g, ops, w.ray, round),
            ray_w: up(&ray_tf),
            ray_w_full: up(&w.ray_w),
            ray_b: up(&w.ray_b),
            depth: DecG::new(g, ops, w.depth, round),
            conv,
            uv: (0..UP.len())
                .map(|i| up(&uv(gh << i, gw << i, |v| if round { tf(v) } else { v })))
                .chain([up(&uv(gh * PATCH, gw * PATCH, |v| if round { bf(v) } else { v }))])
                .collect(),
            pool: Default::default(),
            rope: up(&weights::rope(gh.max(gw) + 4)),
            s,
            p,
            gh,
            gw,
            round,
            gelu,
            ln: g.scratch(m * DD),
            qkv: g.scratch(m * 3 * DD),
            qk: g.scratch(m * 3 * DD),
            att: g.scratch(m * DD),
            proj: g.scratch(m * DD),
            ln2: g.scratch(m * DD),
            fc1: g.scratch(m * 4 * DD),
            mlp: g.scratch(m * DD),
        }
    }

    /// What both big heads start with. Returns the tokens after the two
    /// blocks, [S*P, DD], and the same after the closing norm.
    fn decode(&self, w: &DecG, x: &Buf) -> (Buf, Buf) {
        let (g, ops, round) = (self.g, self.ops, self.round);
        let m = self.s * self.p;
        let (h, normed) = (g.scratch(m * DD), g.scratch(m * DD));
        let mut run = Run::new(g);
        ops.linear(&mut run, x, &w.proj_in_w, Some(&w.proj_in_b), &h, m, D, DD, End::Bias, round);
        for b in &w.blocks {
            ops.norm(&mut run, &h, &b.n1w, &b.n1b, &self.ln, m, DD, EPS, round);
            ops.linear(&mut run, &self.ln, &b.qkv_w, None, &self.qkv, m, DD, 3 * DD, End::Plain, round);
            ops.qkprep(&mut run, &self.qkv, &b.qkv_b, &b.qk_norm, &self.rope, &self.qk, m, DEC_HEADS, EPS, self.gw, self.p, round);
            ops.attn(&mut run, &self.qk, &self.att, self.s, self.p, DEC_HEADS, 0.125, round);
            ops.linear(&mut run, &self.att, &b.proj_w, None, &self.proj, m, DD, DD, End::Plain, round);
            ops.skip(&mut run, &h, &self.proj, &b.proj_b, m, DD, round);

            ops.norm(&mut run, &h, &b.n2w, &b.n2b, &self.ln2, m, DD, EPS, round);
            ops.linear(&mut run, &self.ln2, &b.fc1_w, Some(&b.fc1_b), &self.fc1, m, DD, 4 * DD, self.gelu, round);
            ops.linear(&mut run, &self.fc1, &b.fc2_w, None, &self.mlp, m, 4 * DD, DD, End::Plain, round);
            ops.skip(&mut run, &h, &self.mlp, &b.fc2_b, m, DD, round);
        }
        ops.norm(&mut run, &h, &w.norm_w, &w.norm_b, &normed, m, DD, EPS, round);
        run.flush();
        (h, normed)
    }

    /// The ray head's tokens after its closing norm, left on the card.
    pub fn ray_normed(&self, x: &Buf) -> Buf {
        self.decode(&self.ray, x).1
    }

    /// Rays per pixel, [S, 6, H, W]: each patch token becomes a 14x14 tile
    /// of six numbers (direction, then origin). `tensor_cores` picks the
    /// weights as the CUDA build's tensor cores see them.
    pub fn rays(&self, normed: &Buf, tensor_cores: bool) -> Vec<f32> {
        let (g, s, p, gh, gw) = (self.g, self.s, self.p, self.gh, self.gw);
        let m = s * p;
        let lin = g.scratch(m * TILE);
        let mut run = Run::new(g);
        let w = Weight::plain(if tensor_cores { self.ray_w.clone() } else { self.ray_w_full.clone() });
        self.ops.linear(&mut run, normed, &w, Some(&self.ray_b), &lin, m, DD, TILE, End::Bias, false);
        run.flush();
        let lin = g.read(&lin, m * TILE);
        let (hh, ww) = (gh * PATCH, gw * PATCH);
        let mut out = vec![0f32; s * 6 * hh * ww];
        per_photo(&mut out, 6 * hh * ww, |b, out| {
            for sp in 0..gh * gw {
                let tile = &lin[(b * p + 1 + REGS + sp) * TILE..][..TILE];
                let (py, px) = (sp / gw * PATCH, sp % gw * PATCH);
                for c in 0..6 {
                    for i in 0..PATCH {
                        let o = (c * hh + py + i) * ww + px;
                        out[o..o + PATCH].copy_from_slice(&tile[(c * PATCH + i) * PATCH..][..PATCH]);
                    }
                }
            }
        });
        out
    }

    /// The depth head's transformer: per photo, its patch tokens after the
    /// closing norm as a picture, [S, gh*gw, DD].
    pub fn depth_tokens(&self, x: &Buf) -> Vec<f32> {
        let (_, normed) = self.decode(&self.depth, x);
        let all = self.g.read(&normed, self.s * self.p * DD);
        (0..self.s).flat_map(|b| all[(b * self.p + 1 + REGS) * DD..(b + 1) * self.p * DD].iter().copied()).collect()
    }

    /// The depth head's convolutions on one photo: its patch tokens as a
    /// gh x gw picture [gh*gw, DD] to [H*W, 2] = (log depth, log confidence),
    /// queued and left on the card. Every photo works in the same scratch
    /// buffers (`pool`), each fully rewritten before it is read; only the
    /// result is the photo's own.
    fn depth_frame(&self, tokens: &[f32]) -> Buf {
        let (g, ops, round) = (self.g, self.ops, self.round);
        let (mut h, mut w, mut c) = (self.gh, self.gw, DD);
        let mut taken = 0;
        let mut scratch = |n: usize| {
            let mut pool = self.pool.borrow_mut();
            if taken == pool.len() {
                pool.push((n, g.scratch(n)));
            }
            assert_eq!(pool[taken].0, n, "the depth head's pictures changed size");
            taken += 1;
            pool[taken - 1].1.clone()
        };
        let mut a = g.upload(tokens);
        let mut run = Run::new(g);
        for ((u, &out), coords) in self.conv.up.iter().zip(&UP).zip(&self.uv) {
            let hid = 2 * out;
            let (h2, w2) = (2 * h, 2 * w);
            let px = h2 * w2;
            let (big, conv, x) = (scratch(px * out), scratch(px * out), scratch(px * out));
            ops.convt(&mut run, &a, &u.convt, coords, &u.convt_b, &big, h, w, c, out, round);
            ops.conv3(&mut run, &big, &u.conv, &conv, h2, w2, out, out, round);
            ops.chan(&mut run, &conv, &u.conv_b, &x, px, out, false, round);
            let (act, mid, act2, back) = (scratch(px * out), scratch(px * hid), scratch(px * hid), scratch(px * out));
            let (t1, t2) = (scratch(3 * out), scratch(3 * hid));
            for r in &u.res {
                ops.group_norm(&mut run, &x, None, &r.gn1, &t1, h2, w2, out, 1, EPS);
                ops.chan(&mut run, &x, &t1, &act, px, out, true, round);
                ops.conv3(&mut run, &act, &r.conv1, &mid, h2, w2, out, hid, round);
                ops.group_norm(&mut run, &mid, Some(&r.conv1_bias), &r.gn2, &t2, h2, w2, hid, hid / 32, EPS);
                ops.chan(&mut run, &mid, &t2, &act2, px, hid, true, round);
                ops.conv3(&mut run, &act2, &r.conv2, &back, h2, w2, hid, out, round);
                ops.skip(&mut run, &x, &back, &r.conv2_b, px, out, round);
            }
            (a, h, w, c) = (x, h2, w2, out);
        }
        let (hh, ww) = (self.gh * PATCH, self.gw * PATCH);
        let px = hh * ww;
        // The 64 channels and the two position channels, in rows of 68: two
        // zeros keep the rows a multiple of 4 wide for the fast kernel.
        let co = (c + 2).next_multiple_of(4);
        let (wide, c1, c2, out) = (scratch(px * co), scratch(px * 32), scratch(px * 32), g.scratch(px * 2));
        ops.resize(&mut run, &a, &self.uv[UP.len()], &wide, h, w, hh, ww, c, co, round);
        ops.conv3(&mut run, &wide, &self.conv.out1, &c1, hh, ww, co, 32, round);
        ops.chan(&mut run, &c1, &self.conv.out1_b, &c2, px, 32, true, round);
        ops.linear(&mut run, &c2, &Weight::plain(self.conv.out2.clone()), Some(&self.conv.out2_b), &out, px, 32, 2, End::Bias, false);
        run.flush();
        out
    }

    /// The conv half on every photo: tokens [S, gh*gw, DD] to [S, 2, H, W].
    /// The card is given every photo before anything is read back.
    pub fn depth(&self, tokens: &[f32]) -> Vec<f32> {
        let sp = self.gh * self.gw;
        let px = sp * PATCH * PATCH;
        let done: Vec<Vec<f32>> = (0..self.s)
            .map(|b| self.depth_frame(&tokens[b * sp * DD..(b + 1) * sp * DD]))
            .collect::<Vec<_>>()
            .iter()
            .map(|out| self.g.read(out, px * 2))
            .collect();
        let mut out = vec![0f32; self.s * 2 * px];
        per_photo(&mut out, 2 * px, |b, out| {
            for (i, pair) in done[b].chunks_exact(2).enumerate() {
                out[i] = pair[0];
                out[px + i] = pair[1];
            }
        });
        out
    }
}

/// What the network says about every pixel, ready to write out.
pub struct Scene {
    /// [S, H, W, 6]: ray direction, ray origin.
    pub rays: Vec<f32>,
    /// [S, H, W]
    pub depth: Vec<f32>,
    pub conf: Vec<f32>,
    /// [S, H, W, 3]: origin + direction * depth.
    pub world: Vec<f32>,
}

/// The last step: undo the logs and walk each ray out to its depth.
/// rays [S, 6, H, W], depth_out [S, 2, H, W].
pub fn finalize(rays: &[f32], depth_out: &[f32], s: usize, h: usize, w: usize) -> Scene {
    let px = h * w;
    let mut sc = Scene { rays: vec![0.0; s * px * 6], depth: vec![0.0; s * px], conf: vec![0.0; s * px], world: vec![0.0; s * px * 3] };
    per_photo(&mut sc.rays, px * 6, |b, out| {
        for (i, r) in out.chunks_exact_mut(6).enumerate() {
            for (c, v) in r.iter_mut().enumerate() {
                *v = rays[(b * 6 + c) * px + i];
            }
        }
    });
    per_photo(&mut sc.depth, px, |b, out| {
        for (d, &v) in out.iter_mut().zip(&depth_out[b * 2 * px..]) {
            *d = v.min(15.0).exp();
        }
    });
    per_photo(&mut sc.conf, px, |b, out| {
        for (c, &v) in out.iter_mut().zip(&depth_out[(b * 2 + 1) * px..]) {
            *c = v.exp() + 1.0;
        }
    });
    let (rays, depth) = (&sc.rays, &sc.depth);
    per_photo(&mut sc.world, px * 3, |b, out| {
        for (i, p) in out.chunks_exact_mut(3).enumerate() {
            let r = &rays[(b * px + i) * 6..][..6];
            for k in 0..3 {
                p[k] = r[3 + k] + r[k] * depth[b * px + i];
            }
        }
    });
    sc
}

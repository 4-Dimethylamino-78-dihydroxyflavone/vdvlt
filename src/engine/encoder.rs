//! Stage 1 of the network: each photo, on its own, becomes a row of tokens.
//!
//! Follows the CUDA build step for step (kernels/dinov2_encoder.cuh and
//! dinov2_block.cuh), including where it rounds to bf16.

use super::gpu::{Buf, Gpu, Run};
use super::ops::{bf, End, Ops, Weight};
use super::weights::{self, D, HEADS, PATCH, REGS};

/// Photos ready for the network: [S,3,H,W], normalised, H and W multiples of 14.
pub struct Frames {
    pub s: usize,
    pub h: usize,
    pub w: usize,
    pub data: Vec<f32>,
}

/// Read a "DVLF" file: photos as the CUDA engine's own reader prepared them
/// (dvlt-vk's tools/dump_frames writes one). Here to test the photo reader.
#[cfg(test)]
pub fn read_frames(path: &std::path::Path) -> Result<Frames, String> {
    let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if b.len() < 16 || &b[..4] != b"DVLF" {
        return Err(format!("{}: not a DVLF frame file", path.display()));
    }
    let dim = |i: usize| i32::from_le_bytes(b[4 + i * 4..8 + i * 4].try_into().unwrap()) as usize;
    let (s, h, w) = (dim(0), dim(1), dim(2));
    if b.len() != 16 + s * 3 * h * w * 4 || h % PATCH != 0 || w % PATCH != 0 {
        return Err(format!("{}: size does not match its header ({s} frames of {w}x{h})", path.display()));
    }
    Ok(Frames { s, h, w, data: bytemuck::cast_slice(&b[16..]).to_vec() })
}

#[derive(Clone, Copy)]
pub struct Opts {
    /// Round to bf16 wherever the CUDA build does.
    pub round: bool,
    /// Which GELU the MLP uses.
    pub gelu: End,
}

/// Run the encoder. Returns the final sequence [S, 1 + REGS + patches, D],
/// still on the GPU.
pub fn encode(g: &Gpu, ops: &Ops, w: &weights::Encoder, f: &Frames, o: Opts) -> Buf {
    let (gh, gw) = (f.h / PATCH, f.w / PATCH);
    let sp = gh * gw;
    let t = 1 + REGS + sp;
    let (m, k) = (f.s * t, 3 * PATCH * PATCH);
    let keep = |v: f32| if o.round { bf(v) } else { v };

    // Cut every photo into 14x14 patches, one row of 588 numbers each.
    let mut cols = vec![0.0f32; f.s * sp * k];
    for b in 0..f.s {
        for pr in 0..gh {
            for pc in 0..gw {
                let row = &mut cols[((b * sp) + pr * gw + pc) * k..][..k];
                for c in 0..3 {
                    for py in 0..PATCH {
                        for px in 0..PATCH {
                            row[(c * PATCH + py) * PATCH + px] = keep(f.data[((b * 3 + c) * f.h + pr * PATCH + py) * f.w + pc * PATCH + px]);
                        }
                    }
                }
            }
        }
    }

    let up = |v: &[f32]| g.upload(v);
    let cols = up(&cols);
    let (patch_w, patch_b) = (Weight::plain(up(&w.patch_w)), up(&w.patch_b));
    let (cls, regs) = (up(&w.cls), up(&w.regs));
    let pos = up(&weights::positions(&w.pos, gh, gw));
    let (ones, zeros) = (up(&vec![1.0; D]), up(&vec![0.0; D]));

    let patches = g.scratch(f.s * sp * D);
    let x = g.scratch(m * D);
    let ln = g.scratch(m * D);
    let qkv = g.scratch(m * 3 * D);
    let att = g.scratch(m * D);
    let proj = g.scratch(m * D);
    let fc1 = g.scratch(m * 4 * D);
    let mlp = g.scratch(m * D);

    let mut run = Run::new(g);
    ops.linear(&mut run, &cols, &patch_w, Some(&patch_b), &patches, f.s * sp, k, D, End::Bias, o.round);
    ops.tokens(&mut run, &patches, &cls, &pos, &regs, &x, f.s, sp, REGS, D, o.round);
    run.flush();

    let scale = 1.0 / 8.0; // 1 / sqrt(64)
    for b in &w.blocks {
        let (n1w, n1b, n2w, n2b) = (up(&b.norm1_w), up(&b.norm1_b), up(&b.norm2_w), up(&b.norm2_b));
        let (qkv_w, qkv_b) = (ops.weight(g, &b.qkv_w, 3 * D, D, o.round), up(&b.qkv_b));
        let (proj_w, proj_b) = (ops.weight(g, &b.proj_w, D, D, o.round), up(&b.proj_b));
        let (fc1_w, fc1_b) = (ops.weight(g, &b.fc1_w, 4 * D, D, o.round), up(&b.fc1_b));
        let (fc2_w, fc2_b) = (ops.weight(g, &b.fc2_w, D, 4 * D, o.round), up(&b.fc2_b));
        let (ls1, ls2) = (up(&b.ls1), up(&b.ls2));

        // x += ls1 * attention(norm1(x))
        ops.norm(&mut run, &x, &n1w, &n1b, &ln, m, D, 1e-6, o.round);
        ops.linear(&mut run, &ln, &qkv_w, Some(&qkv_b), &qkv, m, D, 3 * D, End::Bias, o.round);
        ops.attn(&mut run, &qkv, &att, f.s, t, HEADS, scale, o.round);
        ops.linear(&mut run, &att, &proj_w, None, &proj, m, D, D, End::Plain, o.round);
        ops.residual(&mut run, &x, &proj, &proj_b, &ls1, m, D, o.round);

        // x += ls2 * mlp(norm2(x))
        ops.norm(&mut run, &x, &n2w, &n2b, &ln, m, D, 1e-6, o.round);
        ops.linear(&mut run, &ln, &fc1_w, Some(&fc1_b), &fc1, m, D, 4 * D, o.gelu, o.round);
        ops.linear(&mut run, &fc1, &fc2_w, None, &mlp, m, 4 * D, D, End::Plain, o.round);
        ops.residual(&mut run, &x, &mlp, &fc2_b, &ls2, m, D, o.round);
        run.flush();
    }

    // dvlt swaps DINOv2's last norm for a plain one: no scale, no shift.
    ops.norm(&mut run, &x, &ones, &zeros, &ln, m, D, 1e-5, o.round);
    run.flush();
    ln
}

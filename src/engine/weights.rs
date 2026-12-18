//! The weight file the CUDA build reads ("DVL1"), read the same way: a list
//! of tensors with no names, told apart only by their order.
//!
//! Header: "DVL1", u32 tensor count. Each tensor: u8 kind (1 = bf16, 0 = f32),
//! u64 element count, then the elements. bf16 is the top half of an f32, so
//! it widens to f32 with no loss.

use super::ops::bf;
use std::ops::Range;
use std::path::Path;
use std::rc::Rc;

/// The file's bytes, shared by every tensor that is used as it is stored.
type Bytes = Rc<dyn AsRef<[u8]>>;

pub const D: usize = 768;
pub const HEADS: usize = 12;
pub const PATCH: usize = 14;
pub const REGS: usize = 4;
pub const BLOCKS: usize = 12;
/// Side of the patch grid the position table was saved at.
pub const NATIVE: usize = 37;

pub struct Blob {
    bytes: Bytes,
    at: usize,
    left: u32,
}

impl Blob {
    pub fn open(path: &Path) -> Result<Blob, String> {
        let file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        // SAFETY: the map is only read. A program that rewrote the file
        // while this one runs would change the numbers under it, and one
        // that cut it short could stop this one; neither is guarded against.
        let map = unsafe { memmap2::Mmap::map(&file) }.map_err(|e| format!("{}: {e}", path.display()))?;
        if map.len() < 8 || &map[..4] != b"DVL1" {
            return Err(format!("{}: not a DVL1 weight file", path.display()));
        }
        let left = u32::from_le_bytes(map[4..8].try_into().unwrap());
        Ok(Blob { bytes: Rc::new(map), at: 8, left })
    }

    /// The next tensor, which must hold `n` numbers, as the file has it.
    /// For the large matrices: they go to the card as they are and are
    /// unpacked there, which is far quicker than doing it here.
    pub fn raw(&mut self, n: usize, what: &str) -> Result<Raw, String> {
        let bytes: &[u8] = (*self.bytes).as_ref();
        if self.left == 0 || self.at + 9 > bytes.len() {
            return Err(format!("weights end before {what}"));
        }
        let half = bytes[self.at] != 0;
        let count = u64::from_le_bytes(bytes[self.at + 1..self.at + 9].try_into().unwrap()) as usize;
        if count != n {
            return Err(format!("{what}: the file has {count} numbers here, the model wants {n}"));
        }
        let start = self.at + 9;
        let end = start + count * if half { 2 } else { 4 };
        let data = bytes.get(start..end).ok_or_else(|| format!("weights cut short inside {what}"))?;
        let raw = if half {
            Raw::Half(self.bytes.clone(), start..end)
        } else {
            Raw::Full(data.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
        };
        self.at = end;
        self.left -= 1;
        Ok(raw)
    }

    /// The next tensor, which must hold `n` numbers.
    pub fn next(&mut self, n: usize, what: &str) -> Result<Vec<f32>, String> {
        Ok(self.raw(n, what)?.f32())
    }
}

/// A tensor as the weight file stores it: bf16 bit patterns, two bytes a
/// number (a stretch of the file itself, not a copy), or plain f32.
pub enum Raw {
    Half(Bytes, Range<usize>),
    Full(Vec<f32>),
}

impl Raw {
    /// bf16 bit patterns that are not in a file.
    pub fn bf16(bytes: Vec<u8>) -> Raw {
        let n = bytes.len();
        Raw::Half(Rc::new(bytes), 0..n)
    }

    /// The bf16 bytes, if that is how the tensor is stored.
    pub fn half(&self) -> Option<&[u8]> {
        match self {
            Raw::Half(bytes, r) => Some(&(**bytes).as_ref()[r.clone()]),
            Raw::Full(_) => None,
        }
    }

    pub fn f32(self) -> Vec<f32> {
        match self {
            Raw::Full(v) => v,
            half => half.half().unwrap().chunks_exact(2).map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)).collect(),
        }
    }
}

pub struct Block {
    pub norm1_w: Vec<f32>,
    pub norm1_b: Vec<f32>,
    pub qkv_w: Raw,
    pub qkv_b: Vec<f32>,
    pub proj_w: Raw,
    pub proj_b: Vec<f32>,
    pub ls1: Vec<f32>,
    pub norm2_w: Vec<f32>,
    pub norm2_b: Vec<f32>,
    pub fc1_w: Raw,
    pub fc1_b: Vec<f32>,
    pub fc2_w: Raw,
    pub fc2_b: Vec<f32>,
    pub ls2: Vec<f32>,
}

/// The per-photo image encoder (DINOv2 ViT-B/14 with registers).
pub struct Encoder {
    pub patch_w: Vec<f32>,
    pub patch_b: Vec<f32>,
    pub cls: Vec<f32>,
    /// Position table at the native grid: [1 + 37*37, D], full f32.
    pub pos: Vec<f32>,
    pub regs: Vec<f32>,
    pub blocks: Vec<Block>,
}

/// Read the encoder: the first tensors in the file.
pub fn encoder(b: &mut Blob) -> Result<Encoder, String> {
    let patch_w = b.next(D * 3 * PATCH * PATCH, "patch weights")?;
    let patch_b = b.next(D, "patch bias")?;
    let cls = b.next(D, "class token")?;
    let pos = b.next((1 + NATIVE * NATIVE) * D, "position table")?;
    let regs = b.next(REGS * D, "register tokens")?;
    let mut blocks = Vec::new();
    for i in 0..BLOCKS {
        let mut t = |n: usize, part: &str| b.raw(n, &format!("encoder block {i} {part}"));
        blocks.push(Block {
            norm1_w: t(D, "norm1 weight")?.f32(),
            norm1_b: t(D, "norm1 bias")?.f32(),
            qkv_w: t(3 * D * D, "qkv weight")?,
            qkv_b: t(3 * D, "qkv bias")?.f32(),
            proj_w: t(D * D, "proj weight")?,
            proj_b: t(D, "proj bias")?.f32(),
            ls1: t(D, "layer scale 1")?.f32(),
            norm2_w: t(D, "norm2 weight")?.f32(),
            norm2_b: t(D, "norm2 bias")?.f32(),
            fc1_w: t(4 * D * D, "fc1 weight")?,
            fc1_b: t(4 * D, "fc1 bias")?.f32(),
            fc2_w: t(D * 4 * D, "fc2 weight")?,
            fc2_b: t(D, "fc2 bias")?.f32(),
            ls2: t(D, "layer scale 2")?.f32(),
        });
    }
    Ok(Encoder { patch_w, patch_b, cls, pos, regs, blocks })
}

fn cubic(x: f32) -> f32 {
    let ax = x.abs();
    if ax < 1.0 {
        (1.5 * ax - 2.5) * ax * ax + 1.0
    } else if ax < 2.0 {
        ((-0.5 * ax + 2.5) * ax - 4.0) * ax + 2.0
    } else {
        0.0
    }
}

/// The position table stretched from the native 37x37 grid to `gh` x `gw`
/// (bicubic, pixel centres, edges clamped) and rounded to bf16, as the CUDA
/// build does on the host: [1 + gh*gw, D].
pub fn positions(native: &[f32], gh: usize, gw: usize) -> Vec<f32> {
    let m = NATIVE;
    let mut out = vec![0.0; (1 + gh * gw) * D];
    for c in 0..D {
        out[c] = bf(native[c]);
    }
    let grid = &native[D..];
    if gh == m && gw == m {
        for (o, &v) in out[D..].iter_mut().zip(grid) {
            *o = bf(v);
        }
        return out;
    }
    let (sh, sw) = (m as f32 / gh as f32, m as f32 / gw as f32);
    let clamp = |v: i32| v.clamp(0, m as i32 - 1) as usize;
    for oh in 0..gh {
        let ih = (oh as f32 + 0.5) * sh - 0.5;
        let ih0 = ih.floor() as i32;
        for ow in 0..gw {
            let iw = (ow as f32 + 0.5) * sw - 0.5;
            let iw0 = iw.floor() as i32;
            for c in 0..D {
                let mut sum = 0.0f32;
                for dy in -1..=2 {
                    let y = ih0 + dy;
                    let wy = cubic(ih - y as f32);
                    for dx in -1..=2 {
                        let x = iw0 + dx;
                        let wx = cubic(iw - x as f32);
                        sum += wy * wx * grid[(clamp(y) * m + clamp(x)) * D + c];
                    }
                }
                out[(1 + oh * gw + ow) * D + c] = bf(sum);
            }
        }
    }
    out
}

/// One block of the looping stage: an encoder block plus a norm on each
/// head's queries and keys.
pub struct LoopBlock {
    pub norm1_w: Vec<f32>,
    pub norm1_b: Vec<f32>,
    pub qkv_w: Raw,
    pub qkv_b: Vec<f32>,
    /// Query norm weight, query norm bias, key norm weight, key norm bias: 4 x 64.
    pub qk_norm: Vec<f32>,
    pub proj_w: Raw,
    pub proj_b: Vec<f32>,
    pub ls1: Vec<f32>,
    pub norm2_w: Vec<f32>,
    pub norm2_b: Vec<f32>,
    pub fc1_w: Raw,
    pub fc1_b: Vec<f32>,
    pub fc2_w: Raw,
    pub fc2_b: Vec<f32>,
    pub ls2: Vec<f32>,
}

/// The small network that turns "which loop step is this" into three
/// per-channel gains for a block.
pub struct Gate {
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
}

pub const GATE_HIDDEN: usize = 64;

/// Stage 2: the block pair that is applied over and over.
pub struct Looped {
    /// Camera token: row 0 for the first photo, row 1 for the rest. [2, D]
    pub camera: Vec<f32>,
    pub register: Vec<f32>,
    pub frame: LoopBlock,
    pub frame_gate: Gate,
    pub global: LoopBlock,
    pub global_gate: Gate,
}

/// Read the looping stage: the tensors right after the encoder.
pub fn looped(b: &mut Blob) -> Result<Looped, String> {
    let camera = b.next(2 * D, "camera token")?;
    let register = b.next(REGS * D, "loop register tokens")?;
    let block = |b: &mut Blob, name: &str| -> Result<(LoopBlock, Gate), String> {
        let mut t = |n: usize, part: &str| b.raw(n, &format!("{name} block {part}"));
        let (norm1_w, norm1_b) = (t(D, "norm1 weight")?.f32(), t(D, "norm1 bias")?.f32());
        let (qkv_w, qkv_b) = (t(3 * D * D, "qkv weight")?, t(3 * D, "qkv bias")?.f32());
        let mut qk_norm = t(64, "query norm weight")?.f32();
        for part in ["query norm bias", "key norm weight", "key norm bias"] {
            qk_norm.extend(t(64, part)?.f32());
        }
        let blk = LoopBlock {
            norm1_w,
            norm1_b,
            qkv_w,
            qkv_b,
            qk_norm,
            proj_w: t(D * D, "proj weight")?,
            proj_b: t(D, "proj bias")?.f32(),
            ls1: t(D, "layer scale 1")?.f32(),
            norm2_w: t(D, "norm2 weight")?.f32(),
            norm2_b: t(D, "norm2 bias")?.f32(),
            fc1_w: t(4 * D * D, "fc1 weight")?,
            fc1_b: t(4 * D, "fc1 bias")?.f32(),
            fc2_w: t(D * 4 * D, "fc2 weight")?,
            fc2_b: t(D, "fc2 bias")?.f32(),
            ls2: t(D, "layer scale 2")?.f32(),
        };
        let gate = Gate {
            w1: t(GATE_HIDDEN * 2 * GATE_HIDDEN, "gate w1")?.f32(),
            b1: t(GATE_HIDDEN, "gate b1")?.f32(),
            w2: t(3 * D * GATE_HIDDEN, "gate w2")?.f32(),
            b2: t(3 * D, "gate b2")?.f32(),
        };
        Ok((blk, gate))
    };
    let (frame, frame_gate) = block(b, "frame")?;
    let (global, global_gate) = block(b, "global")?;
    Ok(Looped { camera, register, frame, frame_gate, global, global_gate })
}

/// The three gains of one block at one loop step: [3, D], as the CUDA build
/// computes them on the host (kernels/looped_aa.cuh, interval_gate).
pub fn gate(g: &Gate, t_now: f32, t_next: f32) -> Vec<f32> {
    let (h, half) = (GATE_HIDDEN, GATE_HIDDEN / 2);
    let freqs: Vec<f32> = (0..half).map(|i| (-(10000f32.ln()) * i as f32 / half as f32).exp()).collect();
    let mut emb = vec![0f32; 2 * h];
    for (v, base) in [(t_now, 0), (t_next, h)] {
        for i in 0..half {
            let a = v * freqs[i];
            emb[base + i] = a.cos();
            emb[base + half + i] = a.sin();
        }
    }
    let hid: Vec<f32> = (0..h)
        .map(|i| {
            let mut acc = g.b1[i];
            for j in 0..2 * h {
                acc += g.w1[i * 2 * h + j] * emb[j];
            }
            acc / (1.0 + (-acc).exp())
        })
        .collect();
    (0..3 * D)
        .map(|o| {
            let mut acc = g.b2[o];
            for j in 0..h {
                acc += g.w2[o * h + j] * hid[j];
            }
            acc + 1.0
        })
        .collect()
}

/// Rotation table for patch positions 0..len: per position, 16 cosines then
/// 16 sines (base 100), as kernels/rope2d.cuh builds it.
pub fn rope(len: usize) -> Vec<f32> {
    let mut t = vec![0f32; len * 32];
    for i in 0..16 {
        let inv = 1.0 / 100f32.powf((2 * i) as f32 / 32.0);
        for p in 0..len {
            let a = p as f32 * inv;
            t[p * 32 + i] = a.cos();
            t[p * 32 + 16 + i] = a.sin();
        }
    }
    t
}

// ------------------------------------------------------------------ heads

/// Width of the heads' transformers, and their attention heads of 64.
pub const DD: usize = 384;
pub const DEC_HEADS: usize = 6;
/// Channels after each of the depth head's three upsampling stages.
pub const UP: [usize; 3] = [256, 128, 64];

/// A head's transformer block: the loop's block without the layer scales.
pub struct DecBlock {
    pub norm1_w: Vec<f32>,
    pub norm1_b: Vec<f32>,
    pub qkv_w: Raw,
    pub qkv_b: Vec<f32>,
    pub qk_norm: Vec<f32>,
    pub proj_w: Raw,
    pub proj_b: Vec<f32>,
    pub norm2_w: Vec<f32>,
    pub norm2_b: Vec<f32>,
    pub fc1_w: Raw,
    pub fc1_b: Vec<f32>,
    pub fc2_w: Raw,
    pub fc2_b: Vec<f32>,
}

/// What both the ray head and the depth head start with: narrow the tokens
/// from 768 to 384, two blocks, a norm.
pub struct Decoder {
    pub proj_in_w: Vec<f32>,
    pub proj_in_b: Vec<f32>,
    pub blocks: Vec<DecBlock>,
    pub norm_w: Vec<f32>,
    pub norm_b: Vec<f32>,
}

/// io += conv2(relu(gn2(conv1(relu(gn1(io)))))).
pub struct Res {
    pub gn1_w: Vec<f32>,
    pub gn1_b: Vec<f32>,
    /// [hidden, c, 3, 3]
    pub conv1_w: Raw,
    pub conv1_b: Vec<f32>,
    pub gn2_w: Vec<f32>,
    pub gn2_b: Vec<f32>,
    /// [c, hidden, 3, 3]
    pub conv2_w: Raw,
    pub conv2_b: Vec<f32>,
}

/// One doubling of the picture: transposed conv, conv, two residual blocks.
pub struct Up {
    /// [in + 2, out, 2, 2]
    pub convt_w: Vec<f32>,
    pub convt_b: Vec<f32>,
    /// [out, out, 3, 3]
    pub conv_w: Raw,
    pub conv_b: Vec<f32>,
    pub res: Vec<Res>,
}

/// The depth head's convolutional half: patch grid in, depth and confidence
/// per pixel out.
pub struct ConvHead {
    pub up: Vec<Up>,
    /// [32, 66, 3, 3]
    pub out1_w: Raw,
    pub out1_b: Vec<f32>,
    /// [2, 32]
    pub out2_w: Vec<f32>,
    pub out2_b: Vec<f32>,
}

/// Stage 3: everything after the loop.
pub struct Heads {
    pub ray: Decoder,
    /// [6*14*14, DD] and its bias, full f32: one 14x14 tile of six numbers per patch.
    pub ray_w: Vec<f32>,
    pub ray_b: Vec<f32>,
    pub depth: Decoder,
    pub conv: ConvHead,
}

/// Read the heads: the tensors right after the loop, to the end of the file.
pub fn heads(b: &mut Blob) -> Result<Heads, String> {
    fn decoder(b: &mut Blob, name: &str) -> Result<Decoder, String> {
        let mut t = |n: usize, part: &str| b.raw(n, &format!("{name} decoder {part}"));
        let (proj_in_w, proj_in_b) = (t(DD * D, "proj_in weight")?.f32(), t(DD, "proj_in bias")?.f32());
        let mut blocks = Vec::new();
        for _ in 0..2 {
            let (norm1_w, norm1_b) = (t(DD, "norm1 weight")?.f32(), t(DD, "norm1 bias")?.f32());
            let (qkv_w, qkv_b) = (t(3 * DD * DD, "qkv weight")?, t(3 * DD, "qkv bias")?.f32());
            let mut qk_norm = t(64, "query norm weight")?.f32();
            for part in ["query norm bias", "key norm weight", "key norm bias"] {
                qk_norm.extend(t(64, part)?.f32());
            }
            blocks.push(DecBlock {
                norm1_w,
                norm1_b,
                qkv_w,
                qkv_b,
                qk_norm,
                proj_w: t(DD * DD, "proj weight")?,
                proj_b: t(DD, "proj bias")?.f32(),
                norm2_w: t(DD, "norm2 weight")?.f32(),
                norm2_b: t(DD, "norm2 bias")?.f32(),
                fc1_w: t(4 * DD * DD, "fc1 weight")?,
                fc1_b: t(4 * DD, "fc1 bias")?.f32(),
                fc2_w: t(DD * 4 * DD, "fc2 weight")?,
                fc2_b: t(DD, "fc2 bias")?.f32(),
            });
        }
        Ok(Decoder { proj_in_w, proj_in_b, blocks, norm_w: t(DD, "norm weight")?.f32(), norm_b: t(DD, "norm bias")?.f32() })
    }

    let ray = decoder(b, "ray")?;
    let ray_w = b.next(6 * PATCH * PATCH * DD, "ray head weight")?;
    let ray_b = b.next(6 * PATCH * PATCH, "ray head bias")?;
    let depth = decoder(b, "depth")?;

    let mut up = Vec::new();
    let mut cin = DD;
    for (s, &out) in UP.iter().enumerate() {
        let hid = 2 * out;
        // The 3x3 filters stay as the file has them; the card reorders them.
        let mut t = |n: usize, part: &str| b.raw(n, &format!("depth head stage {s} {part}"));
        let (convt_w, convt_b) = (t((cin + 2) * out * 4, "transposed conv weight")?.f32(), t(out, "transposed conv bias")?.f32());
        let (conv_w, conv_b) = (t(out * out * 9, "conv weight")?, t(out, "conv bias")?.f32());
        let mut res = Vec::new();
        for _ in 0..2 {
            res.push(Res {
                gn1_w: t(out, "norm 1 weight")?.f32(),
                gn1_b: t(out, "norm 1 bias")?.f32(),
                conv1_w: t(hid * out * 9, "conv 1 weight")?,
                conv1_b: t(hid, "conv 1 bias")?.f32(),
                gn2_w: t(hid, "norm 2 weight")?.f32(),
                gn2_b: t(hid, "norm 2 bias")?.f32(),
                conv2_w: t(out * hid * 9, "conv 2 weight")?,
                conv2_b: t(out, "conv 2 bias")?.f32(),
            });
        }
        up.push(Up { convt_w, convt_b, conv_w, conv_b, res });
        cin = out;
    }
    let conv = ConvHead {
        up,
        out1_w: b.raw(32 * (cin + 2) * 9, "depth head output conv weight")?,
        out1_b: b.next(32, "depth head output conv bias")?,
        out2_w: b.next(2 * 32, "depth head last weight")?,
        out2_b: b.next(2, "depth head last bias")?,
    };

    // The camera head closes the file. Poses are solved from the rays
    // instead, as the CUDA engine does, so its eight tensors are passed over.
    for (n, name) in [(DD, "norm weight"), (DD, "norm bias"), (DD * DD, "fc0 weight"), (DD, "fc0 bias"), (DD * DD, "fc1 weight"), (DD, "fc1 bias"), (9 * DD, "pose weight"), (9, "pose bias")] {
        b.raw(n, &format!("camera head {name}"))?;
    }
    if b.left != 0 {
        return Err(format!("{} tensors left over after the heads", b.left));
    }
    Ok(Heads { ray, ray_w, ray_b, depth, conv })
}

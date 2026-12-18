//! Stage 2 of the network: one pair of blocks applied over and over. The
//! first of the pair looks within each photo, the second across all photos
//! at once; that second one is where the photos learn about each other.
//!
//! Follows kernels/looped_aa.cuh and DvltPipeline::run_loop step for step.

use super::gpu::{Buf, Gpu, Run};
use super::ops::{End, Ops, Weight};
use super::weights::{self, D, HEADS, REGS};

/// Norm epsilon throughout this stage.
const EPS: f32 = 1e-5;

struct Block {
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
    ls1: Vec<f32>,
    ls2: Vec<f32>,
    gate: weights::Gate,
}

impl Block {
    fn new(g: &Gpu, ops: &Ops, b: weights::LoopBlock, gate: weights::Gate, round: bool) -> Block {
        let up = |v: &[f32]| g.upload(v);
        Block {
            n1w: up(&b.norm1_w),
            n1b: up(&b.norm1_b),
            qkv_w: ops.weight(g, &b.qkv_w, 3 * D, D, round),
            qkv_b: up(&b.qkv_b),
            qk_norm: up(&b.qk_norm),
            proj_w: ops.weight(g, &b.proj_w, D, D, round),
            proj_b: up(&b.proj_b),
            n2w: up(&b.norm2_w),
            n2b: up(&b.norm2_b),
            fc1_w: ops.weight(g, &b.fc1_w, 4 * D, D, round),
            fc1_b: up(&b.fc1_b),
            fc2_w: ops.weight(g, &b.fc2_w, D, 4 * D, round),
            fc2_b: up(&b.fc2_b),
            ls1: b.ls1,
            ls2: b.ls2,
            gate,
        }
    }
}

pub struct Loop<'g> {
    g: &'g Gpu,
    ops: &'g Ops,
    frame: Block,
    global: Block,
    camera: Buf,
    register: Buf,
    rope: Buf,
    /// Photos, tokens per photo, patches per row.
    s: usize,
    p: usize,
    pw: usize,
    pub steps: usize,
    round: bool,
    gelu: End,
    // What the last block left behind, readable for checks.
    pub ln: Buf,
    pub qkv: Buf,
    pub qk: Buf,
    pub att: Buf,
    pub proj: Buf,
    pub ln2: Buf,
    pub fc1: Buf,
    pub mlp: Buf,
}

impl<'g> Loop<'g> {
    /// `s` photos on a `gh` x `gw` patch grid, looped `steps` times.
    #[allow(clippy::too_many_arguments)]
    pub fn new(g: &'g Gpu, ops: &'g Ops, w: weights::Looped, s: usize, gh: usize, gw: usize, steps: usize, round: bool, gelu: End) -> Loop<'g> {
        let p = 1 + REGS + gh * gw;
        let m = s * p;
        Loop {
            g,
            ops,
            camera: g.upload(&w.camera),
            register: g.upload(&w.register),
            rope: g.upload(&weights::rope(gh.max(gw) + 4)),
            frame: Block::new(g, ops, w.frame, w.frame_gate, round),
            global: Block::new(g, ops, w.global, w.global_gate, round),
            s,
            p,
            pw: gw,
            steps,
            round,
            gelu,
            ln: g.scratch(m * D),
            qkv: g.scratch(m * 3 * D),
            qk: g.scratch(m * 3 * D),
            att: g.scratch(m * D),
            proj: g.scratch(m * D),
            ln2: g.scratch(m * D),
            fc1: g.scratch(m * 4 * D),
            mlp: g.scratch(m * D),
        }
    }

    /// Numbers in the whole token sequence.
    pub fn len(&self) -> usize {
        self.s * self.p * D
    }

    /// The loop's starting tokens, from the encoder's output.
    pub fn start(&self, seq: &Buf) -> Buf {
        let x = self.g.scratch(self.len());
        let mut run = Run::new(self.g);
        self.ops.build(&mut run, seq, &self.camera, &self.register, &x, self.s, self.p, REGS, D);
        run.flush();
        x
    }

    /// The gains of step `i` for one block: attention branch, MLP branch, output.
    pub fn gains(&self, i: usize, global: bool) -> Vec<f32> {
        let last = (self.steps - 1) as f32;
        let now = i as f32 / last;
        let next = if i + 1 < self.steps { (i + 1) as f32 / last } else { 1.0 };
        weights::gate(if global { &self.global.gate } else { &self.frame.gate }, now, next)
    }

    /// One block of step `i`, in place on x: within each photo, or across all.
    pub fn block(&self, x: &Buf, i: usize, global: bool) {
        let (g, ops, round) = (self.g, self.ops, self.round);
        let b = if global { &self.global } else { &self.frame };
        let m = self.s * self.p;
        // Within a photo: s sequences of p tokens, rotated by patch position.
        // Across photos: one sequence of everything, no rotation.
        let (seqs, t, pw) = if global { (1, m, 0) } else { (self.s, self.p, self.pw) };
        let gains = self.gains(i, global);
        let times = |a: &[f32], b: &[f32]| -> Vec<f32> { a.iter().zip(b).map(|(x, y)| x * y).collect() };
        let attn_gain = g.upload(&times(&b.ls1, &gains[..D]));
        let mlp_gain = g.upload(&times(&b.ls2, &gains[D..2 * D]));
        let out_gain = g.upload(&gains[2 * D..]);

        let mut run = Run::new(g);
        ops.norm(&mut run, x, &b.n1w, &b.n1b, &self.ln, m, D, EPS, round);
        ops.linear(&mut run, &self.ln, &b.qkv_w, None, &self.qkv, m, D, 3 * D, End::Plain, round);
        ops.qkprep(&mut run, &self.qkv, &b.qkv_b, &b.qk_norm, &self.rope, &self.qk, m, HEADS, EPS, pw, self.p, round);
        ops.attn(&mut run, &self.qk, &self.att, seqs, t, HEADS, 0.125, round);
        ops.linear(&mut run, &self.att, &b.proj_w, None, &self.proj, m, D, D, End::Plain, round);
        ops.residual(&mut run, x, &self.proj, &b.proj_b, &attn_gain, m, D, round);

        ops.norm(&mut run, x, &b.n2w, &b.n2b, &self.ln2, m, D, EPS, round);
        ops.linear(&mut run, &self.ln2, &b.fc1_w, Some(&b.fc1_b), &self.fc1, m, D, 4 * D, self.gelu, round);
        ops.linear(&mut run, &self.fc1, &b.fc2_w, None, &self.mlp, m, 4 * D, D, End::Plain, round);
        ops.residual(&mut run, x, &self.mlp, &b.fc2_b, &mlp_gain, m, D, round);

        ops.scale(&mut run, x, &out_gain, m, D, round);
        run.flush();
    }
}

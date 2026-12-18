//! The card, as little of it as the engine needs: buffers of f32, kernels,
//! and a queue that runs them in the order they were given.
//!
//! Two ways lead to a card: wg.rs (wgpu: Vulkan, DirectX 12 or Metal, any
//! make of card) and cuda.rs (the NVIDIA driver). This file is the one face
//! both show the rest of the engine, so the model is written once. A kernel
//! is the same thing either way: eight 32-bit words of parameters, a list of
//! buffers, and a grid of work groups; ops.rs holds the shader of each and
//! kernels/engine.cu its twin.

use super::{cuda, wg};
use std::rc::Rc;

/// A storage binding: read-only or read-write. Binding 0 of every shader is
/// its parameter block and is not listed.
#[derive(Clone, Copy, PartialEq)]
pub enum B {
    Ro,
    Rw,
}

/// The two ways to a card.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Way {
    /// wgpu: Vulkan, DirectX 12 or Metal.
    Wgpu,
    /// The CUDA driver.
    Cuda,
}

impl Way {
    /// The word `--backend` and `--probe` use for it.
    pub fn word(self) -> &'static str {
        match self {
            Way::Wgpu => "builtin",
            Way::Cuda => "cuda",
        }
    }
}

/// A buffer on the card. Cloning it is another handle to the same memory.
#[derive(Clone)]
pub enum Buf {
    Wgpu(wgpu::Buffer),
    Cuda(Rc<cuda::Mem>),
}

/// One process opens one card, so a buffer never meets the other kind.
const MIXED: &str = "a buffer of one backend was handed to the other";

impl Buf {
    fn wgpu(&self) -> &wgpu::Buffer {
        match self {
            Buf::Wgpu(b) => b,
            Buf::Cuda(_) => unreachable!("{MIXED}"),
        }
    }

    fn cuda(&self) -> &cuda::Mem {
        match self {
            Buf::Cuda(b) => b,
            Buf::Wgpu(_) => unreachable!("{MIXED}"),
        }
    }
}

/// A kernel, ready to run.
pub enum Op {
    Wgpu(wg::Op),
    Cuda(cuda::Op),
}

enum Card {
    Wgpu(wg::Card),
    Cuda(cuda::Card),
}

pub struct Gpu {
    pub name: String,
    /// Tensor cores reachable: 16 x 16 tiles, f16 operands, f32 sums.
    pub tensor: bool,
    /// Threads that hold one tensor-core tile between them (wgpu).
    pub subgroup: u32,
    /// Queries one work group of the tensor-core attention kernel owns.
    pub queries: usize,
    /// Multiply-adds one tensor-core dispatch may hold. Through wgpu a short
    /// dispatch costs nothing, many go in one submission. The CUDA driver
    /// runs one launch at a time, so a launch must hold enough work groups
    /// to keep the whole card busy; still far below the two seconds after
    /// which the OS decides a GPU has hung.
    pub tensor_budget: f64,
    card: Card,
    /// Host time: (calls, megabytes, seconds) of uploads, then of readbacks.
    host: std::cell::Cell<[(u64, f64, f64); 2]>,
}

impl Gpu {
    /// Open a card one way. `tensor` allows the tensor-core kernels where
    /// the card has them.
    pub fn open(way: Way, profile: bool, tensor: bool) -> Result<Gpu, String> {
        match way {
            Way::Wgpu => {
                let o = wg::Card::open(profile, tensor)?;
                Ok(Gpu { name: o.name, tensor: o.tensor, subgroup: o.subgroup, queries: 16, tensor_budget: 1.6e10, card: Card::Wgpu(o.card), host: Default::default() })
            }
            Way::Cuda => {
                // Every card the CUDA kernels run on has tensor cores.
                let (card, name) = cuda::Card::open(profile)?;
                Ok(Gpu { name, tensor, subgroup: 32, queries: cuda::QUERIES, tensor_budget: 4.0e11, card: Card::Cuda(card), host: Default::default() })
            }
        }
    }

    /// Seconds of GPU time per kernel since the last call, longest first,
    /// with the number of dispatches. Empty unless profiling.
    pub fn profile(&self) -> Vec<(&'static str, u64, f64)> {
        let totals = match &self.card {
            Card::Wgpu(c) => c.profile(),
            Card::Cuda(c) => c.profile(),
        };
        let mut v: Vec<_> = totals.into_iter().map(|(k, (n, ns))| (k, n, ns * 1e-9)).collect();
        v.sort_by(|a, b| b.2.total_cmp(&a.2));
        v
    }

    fn note(&self, which: usize, bytes: usize, t: std::time::Instant) {
        let mut h = self.host.get();
        h[which].0 += 1;
        h[which].1 += bytes as f64 / 1e6;
        h[which].2 += t.elapsed().as_secs_f64();
        self.host.set(h);
    }

    /// (calls, megabytes, seconds) of uploads and of readbacks since the last call.
    pub fn host(&self) -> [(u64, f64, f64); 2] {
        self.host.replace(Default::default())
    }

    fn send(&self, bytes: &[u8]) -> Buf {
        match &self.card {
            Card::Wgpu(c) => Buf::Wgpu(c.send(bytes)),
            Card::Cuda(c) => Buf::Cuda(c.send(bytes)),
        }
    }

    /// A buffer holding these numbers.
    pub fn upload(&self, v: &[f32]) -> Buf {
        let t = std::time::Instant::now();
        let b = self.send(bytemuck::cast_slice(v));
        self.note(0, v.len() * 4, t);
        b
    }

    /// A buffer holding these bytes, padded with zeros to whole words.
    pub fn upload_bytes(&self, v: &[u8]) -> Buf {
        let t = std::time::Instant::now();
        let b = if v.len() % 4 == 0 {
            self.send(v)
        } else {
            let mut padded = v.to_vec();
            padded.resize(v.len().next_multiple_of(4), 0);
            self.send(&padded)
        };
        self.note(0, v.len(), t);
        b
    }

    /// A buffer with room for `n` numbers, zeroed.
    pub fn scratch(&self, n: usize) -> Buf {
        match &self.card {
            Card::Wgpu(c) => Buf::Wgpu(c.scratch(n)),
            Card::Cuda(c) => Buf::Cuda(c.scratch(n)),
        }
    }

    /// The kernel `name`. `wgsl` is its shader and `spec` lists its buffers;
    /// the CUDA driver takes the compiled twin of the same name instead.
    pub fn op(&self, name: &'static str, wgsl: &str, spec: &[B]) -> Op {
        match &self.card {
            Card::Wgpu(c) => Op::Wgpu(c.op(name, wgsl, spec)),
            Card::Cuda(c) => Op::Cuda(c.op(name, spec.len())),
        }
    }

    /// Copy `n` numbers out. Returns once everything sent before it is done.
    pub fn read(&self, src: &Buf, n: usize) -> Vec<f32> {
        let t = std::time::Instant::now();
        let v = match &self.card {
            Card::Wgpu(c) => c.read(src.wgpu(), n),
            Card::Cuda(c) => c.read(src.cuda(), n),
        };
        self.note(1, n * 4, t);
        v
    }
}

/// Dispatches in the order they are to run. Each carries its own parameters.
/// wgpu collects them and sends many at once; the CUDA driver queues each as
/// it is given.
pub struct Run<'g> {
    g: &'g Gpu,
    steps: Vec<wg::Step<'g>>,
}

impl<'g> Run<'g> {
    pub fn new(g: &'g Gpu) -> Self {
        Run { g, steps: Vec::new() }
    }

    pub fn gpu(&self) -> &'g Gpu {
        self.g
    }

    /// Queue one dispatch of `op` over `bufs` with a grid of work groups.
    pub fn step(&mut self, op: &'g Op, bufs: &[&Buf], params: [u32; 8], grid: (u32, u32)) {
        if grid.0 == 0 || grid.1 == 0 {
            return;
        }
        match (&self.g.card, op) {
            (Card::Wgpu(c), Op::Wgpu(op)) => {
                let bufs: Vec<&wgpu::Buffer> = bufs.iter().map(|b| b.wgpu()).collect();
                c.step(&mut self.steps, op, &bufs, params, grid);
            }
            (Card::Cuda(c), Op::Cuda(op)) => {
                let bufs: Vec<&cuda::Mem> = bufs.iter().map(|b| b.cuda()).collect();
                c.step(op, &bufs, params, grid);
            }
            _ => unreachable!("{MIXED}"),
        }
    }

    /// Send everything queued.
    pub fn flush(&mut self) {
        if let Card::Wgpu(c) = &self.g.card {
            c.flush(&mut self.steps);
        }
    }
}

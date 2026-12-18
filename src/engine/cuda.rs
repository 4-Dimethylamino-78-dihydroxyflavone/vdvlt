//! The card through the CUDA driver: NVIDIA cards from compute capability
//! 8.0 up. One of the two ways gpu.rs has to a card; the other is wg.rs.
//!
//! The kernels are kernels/engine.cu, compiled ahead of time into
//! kernels/engine.fatbin and carried inside this executable. The driver
//! (driver.rs) loads them from memory, so there is nothing to install and
//! nothing beside the executable: no CUDA toolkit, no cuBLAS.
//!
//! A step the card refuses ends the process with one line, as in wg.rs:
//! the model stage is a process of its own, and "out of memory" on its last
//! line is vdvlt's cue to run it again one size down.

use super::driver::{self, Addr, Context, Fault};
use std::collections::BTreeMap;
use std::ffi::{c_void, CString};
use std::rc::Rc;

#[cfg(cuda_kernels)]
static IMAGE: &[u8] = include_bytes!("../../kernels/engine.fatbin");
#[cfg(not(cuda_kernels))]
static IMAGE: &[u8] = &[];

/// The oldest cards the kernels are compiled for: they multiply f16 tiles
/// of 16 x 16 on the tensor cores, which came with compute capability 8.0.
pub const NEEDS: (i32, i32) = (8, 0);

/// Queries one block of the attention kernel owns (k_attn_tiles).
pub const QUERIES: usize = 64;

/// Threads in a block of each kernel, across and down. `Ops` gives every
/// dispatch its grid in work groups; here a work group is a block of this
/// shape. The plain kernels keep their shader's shape.
fn block(name: &str) -> (u32, u32) {
    match name {
        "linear_fast" | "conv3_fast" => (8, 8),
        "pv" => (4, 16),
        // 16 warps, each taking four rows in turn.
        "norm" => (512, 1),
        "gemm" | "attn_tiles" => (128, 1),
        _ => (64, 1),
    }
}

fn stop(what: &str, e: Fault) -> ! {
    if e.out_of_memory() {
        eprintln!("[vdvlt] engine: out of memory on the card");
    } else {
        eprintln!("[vdvlt] engine: the GPU refused a step ({what}): {e}");
    }
    std::process::exit(1);
}

/// A piece of the card's memory. Freed when the last handle to it goes.
pub struct Mem {
    ctx: Rc<Context>,
    at: Addr,
    bytes: usize,
}

impl Drop for Mem {
    fn drop(&mut self) {
        // A kernel still queued may read or write this: let the card finish
        // first. A fault in one of them is reported by the next read.
        let _ = self.ctx.wait();
        // SAFETY: allocated by this context in `Card::room`, freed here
        // once, and nothing queued uses it any more.
        unsafe { self.ctx.free(self.at) };
    }
}

pub struct Op {
    name: &'static str,
    kernel: driver::Kernel,
    block: (u32, u32),
    bindings: usize,
}

pub struct Card {
    ctx: Rc<Context>,
    /// Kept for the kernels taken from it.
    _module: driver::Module,
    /// Kernel name -> (launches, nanoseconds), when asked for: every launch
    /// is then waited for, so the stage itself runs slower.
    profile: Option<std::cell::RefCell<BTreeMap<&'static str, (u64, f64)>>>,
}

/// What this machine offers the CUDA engine: the card it would run on, or
/// the reason it cannot. Opens no context.
pub fn look() -> Result<driver::Device, String> {
    if IMAGE.is_empty() {
        return Err("this build of vdvlt carries no CUDA kernels (kernels/engine.fatbin was not there when it was built)".into());
    }
    let lib = driver::lib()?;
    let all = lib.devices().map_err(|e| format!("the NVIDIA driver lists no card: {e}"))?;
    let best = all.iter().max_by_key(|d| d.capability).ok_or("the NVIDIA driver lists no card")?;
    // The first card that will do, in the driver's order: the one every
    // other CUDA program on the machine takes too.
    all.iter().find(|d| d.capability >= NEEDS).cloned().ok_or_else(|| {
        format!(
            "{} has compute capability {}.{}, and the CUDA kernels need {}.{} (RTX 30 series) or newer",
            best.name, best.capability.0, best.capability.1, NEEDS.0, NEEDS.1
        )
    })
}

impl Card {
    /// Open the card and load the kernels. Returns it with its name.
    pub fn open(profile: bool) -> Result<(Card, String), String> {
        let device = look()?;
        let lib = driver::lib()?;
        let ctx = Context::new(lib, &device).map_err(|e| format!("{} cannot be opened: {e}", device.name))?;
        let module = ctx.load(IMAGE).map_err(|e| {
            format!("{} did not take the kernels: {e}. The driver may be older than they need (CUDA {}.{} here)", device.name, lib.version() / 1000, lib.version() % 1000 / 10)
        })?;
        let name = format!("CUDA: {}", device.name);
        Ok((Card { ctx: Rc::new(ctx), _module: module, profile: profile.then(Default::default) }, name))
    }

    /// Kernel name -> (launches, nanoseconds) since the last call.
    pub fn profile(&self) -> BTreeMap<&'static str, (u64, f64)> {
        self.profile.as_ref().map(|p| std::mem::take(&mut *p.borrow_mut())).unwrap_or_default()
    }

    fn room(&self, bytes: usize) -> Rc<Mem> {
        let bytes = bytes.max(4);
        let at = self.ctx.alloc(bytes).unwrap_or_else(|e| stop("making a buffer", e));
        Rc::new(Mem { ctx: self.ctx.clone(), at, bytes })
    }

    /// A buffer holding these bytes, padded with zeros to whole words.
    pub fn send(&self, bytes: &[u8]) -> Rc<Mem> {
        let m = self.room(bytes.len().next_multiple_of(4));
        let tail = [0u8; 4];
        // SAFETY: `m` has room for the bytes and for the padding after them.
        unsafe {
            if !bytes.is_empty() {
                self.ctx.write(m.at, bytes).unwrap_or_else(|e| stop("an upload", e));
            }
            let pad = m.bytes - bytes.len();
            if pad > 0 {
                self.ctx.write(m.at + bytes.len() as u64, &tail[..pad]).unwrap_or_else(|e| stop("an upload", e));
            }
        }
        m
    }

    /// A buffer with room for `n` numbers, zeroed.
    pub fn scratch(&self, n: usize) -> Rc<Mem> {
        let m = self.room(n * 4);
        // SAFETY: the whole of a buffer just made.
        unsafe { self.ctx.zero(m.at, m.bytes) }.unwrap_or_else(|e| stop("clearing a buffer", e));
        m
    }

    /// The kernel the shader `name` has as its twin: `k_<name>` in engine.cu.
    pub fn op(&self, name: &'static str, bindings: usize) -> Op {
        let symbol = CString::new(format!("k_{name}")).expect("a kernel name has no zero byte");
        let kernel = self.ctx.kernel(&self._module, &symbol).unwrap_or_else(|e| stop(&format!("kernel {name} of the image inside vdvlt"), e));
        Op { name, kernel, block: block(name), bindings }
    }

    /// Copy `n` numbers out. Returns once everything queued before it is done.
    pub fn read(&self, src: &Mem, n: usize) -> Vec<f32> {
        assert!(n * 4 <= src.bytes, "reading {n} numbers from a buffer of {} bytes", src.bytes);
        let mut v = vec![0f32; n];
        // SAFETY: the buffer holds at least n * 4 bytes, checked above.
        unsafe { self.ctx.read(src.at, bytemuck::cast_slice_mut(&mut v)) }.unwrap_or_else(|e| stop("a kernel before this readback", e));
        v
    }

    /// Queue one launch of `op` over `bufs`. The card runs launches in the
    /// order they are queued, so there is nothing to collect and send.
    pub fn step(&self, op: &Op, bufs: &[&Mem], mut params: [u32; 8], grid: (u32, u32)) {
        assert_eq!(bufs.len(), op.bindings, "wrong number of buffers for kernel {}", op.name);
        assert!(grid.1 <= 65535, "launch grid too large: {grid:?}");
        let t = self.profile.as_ref().map(|_| std::time::Instant::now());
        let mut at: Vec<Addr> = bufs.iter().map(|m| m.at).collect();
        let mut args: Vec<*mut c_void> = vec![params.as_mut_ptr().cast()];
        args.extend(at.iter_mut().map(|a| (a as *mut Addr).cast::<c_void>()));
        // SAFETY: every kernel in engine.cu takes eight 32-bit words by
        // value and then one address per buffer, which is what `args` holds
        // and what `bindings` counted. The sizes `Ops` asks each kernel to
        // work on are the sizes it gave the buffers, the same arithmetic
        // that serves the shaders, where the GPU checks every access; and
        // `--check` runs each kernel on buffers of exactly those sizes. The
        // driver copies the arguments before this returns, and a buffer
        // waits for the card before it is freed (`Mem::drop`).
        unsafe { self.ctx.launch(&op.kernel, grid, op.block, 0, &mut args) }.unwrap_or_else(|e| stop(op.name, e));
        if let (Some(p), Some(t)) = (&self.profile, t) {
            self.ctx.wait().unwrap_or_else(|e| stop(op.name, e));
            let mut totals = p.borrow_mut();
            let e = totals.entry(op.name).or_insert((0, 0.0));
            e.0 += 1;
            e.1 += t.elapsed().as_nanos() as f64;
        }
    }
}

#[cfg(test)]
mod tests {
    /// kernels/engine.fatbin.txt records the source the fatbin was built
    /// from. A kernel edited without running kernels/build.ps1 (or .sh)
    /// would otherwise ship old machine code under new source.
    #[test]
    fn the_fatbin_was_built_from_this_source() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
        let mut source = std::fs::read(dir.join("engine.cu")).unwrap();
        assert!(source.is_ascii(), "kernels/engine.cu has a non-ASCII byte");
        source.retain(|&b| b != b'\r');
        let mut sha = crate::sha256::Sha256::new();
        sha.update(&source);
        let hash = sha.hex();
        let Ok(note) = std::fs::read_to_string(dir.join("engine.fatbin.txt")) else {
            assert!(!dir.join("engine.fatbin").exists(), "kernels/engine.fatbin has no engine.fatbin.txt beside it");
            return; // a checkout without compiled kernels: nothing to be stale
        };
        let built = note.lines().find_map(|l| l.strip_prefix("source ")).unwrap_or("").trim();
        assert_eq!(built, hash, "kernels/engine.cu changed since kernels/engine.fatbin was built: run kernels/build.ps1 or kernels/build.sh");
    }
}

//! The CUDA driver API: the calls the engine needs, and no more.
//!
//! The library is part of the NVIDIA driver (`nvcuda.dll` on Windows,
//! `libcuda.so.1` on Linux), so every machine with a working NVIDIA card
//! has it and no other machine does. It is opened by name when first asked
//! for, never linked: on a machine without it `lib()` returns a sentence and
//! the program goes on to the other engine.
//!
//! Nothing here knows about the model. Every call returns the driver's own
//! answer; what to do about a full card or a refused kernel is decided one
//! level up, in cuda.rs.

use std::ffi::{c_char, c_void, CStr};
use std::sync::OnceLock;

/// An address in the card's memory (CUdeviceptr).
pub type Addr = u64;
type Handle = *mut c_void;

/// A call the driver refused, by its CUresult.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fault(pub i32);

impl Fault {
    pub fn out_of_memory(self) -> bool {
        self.0 == 2
    }
}

impl std::fmt::Display for Fault {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let text = match self.0 {
            1 => "a value the driver does not accept",
            2 => "out of memory",
            3 => "the driver is not initialised",
            100 => "no CUDA device",
            101 => "no such device",
            200 => "the kernel image is not valid",
            201 => "no CUDA context on this thread",
            209 => "the kernel image has no code for this card",
            214 => "an uncorrectable memory error on the card",
            218 => "the kernel image wants a newer driver",
            300 => "the kernel source is not valid",
            301 => "a file was not found",
            304 => "the operating system refused a call",
            400 => "a handle the driver does not know",
            500 => "the kernel is not in the image",
            700 => "a kernel read or wrote outside its buffers",
            701 => "a kernel asked for more than the card allows",
            702 => "a kernel ran past the time limit",
            719 => "a kernel failed while running",
            999 => "an unknown driver error",
            _ => return write!(f, "driver error {}", self.0),
        };
        write!(f, "{text} (driver error {})", self.0)
    }
}

fn ok(code: i32) -> Result<(), Fault> {
    if code == 0 {
        Ok(())
    } else {
        Err(Fault(code))
    }
}

#[cfg(windows)]
mod dl {
    use std::ffi::{c_char, c_void};
    pub const NAMES: [&str; 1] = ["nvcuda.dll\0"];
    extern "system" {
        fn LoadLibraryA(name: *const c_char) -> *mut c_void;
        fn GetProcAddress(lib: *mut c_void, name: *const c_char) -> *mut c_void;
    }
    /// # Safety
    /// `name` ends in a zero byte.
    pub unsafe fn open(name: *const c_char) -> *mut c_void {
        LoadLibraryA(name)
    }
    /// # Safety
    /// `lib` came from `open` and `name` ends in a zero byte.
    pub unsafe fn find(lib: *mut c_void, name: *const c_char) -> *mut c_void {
        GetProcAddress(lib, name)
    }
}

#[cfg(not(windows))]
mod dl {
    use std::ffi::{c_char, c_void};
    pub const NAMES: [&str; 2] = ["libcuda.so.1\0", "libcuda.so\0"];
    const RTLD_NOW: i32 = 2;
    #[cfg_attr(target_os = "linux", link(name = "dl"))]
    extern "C" {
        fn dlopen(name: *const c_char, flags: i32) -> *mut c_void;
        fn dlsym(lib: *mut c_void, name: *const c_char) -> *mut c_void;
    }
    /// # Safety
    /// `name` ends in a zero byte.
    pub unsafe fn open(name: *const c_char) -> *mut c_void {
        dlopen(name, RTLD_NOW)
    }
    /// # Safety
    /// `lib` came from `open` and `name` ends in a zero byte.
    pub unsafe fn find(lib: *mut c_void, name: *const c_char) -> *mut c_void {
        dlsym(lib, name)
    }
}

/// One field per driver call, each found by its exported name.
macro_rules! calls {
    ($($field:ident = $symbol:literal ($($arg:ty),*);)*) => {
        pub struct Lib {
            $($field: unsafe extern "system" fn($($arg),*) -> i32,)*
        }

        impl Lib {
            /// # Safety
            /// `lib` is the CUDA driver library, loaded and never unloaded.
            unsafe fn bind(lib: *mut c_void) -> Result<Lib, String> {
                Ok(Lib {
                    $($field: {
                        let at = dl::find(lib, concat!($symbol, "\0").as_ptr().cast());
                        if at.is_null() {
                            return Err(format!("the NVIDIA driver on this machine has no {}: it is older than this program needs", $symbol));
                        }
                        // SAFETY: the driver exports this name with exactly
                        // this signature (cuda.h); a data pointer and a
                        // function pointer are the same size on every system
                        // the driver exists for.
                        std::mem::transmute::<*mut c_void, unsafe extern "system" fn($($arg),*) -> i32>(at)
                    },)*
                })
            }
        }
    };
}

calls! {
    init = "cuInit"(u32);
    driver_version = "cuDriverGetVersion"(*mut i32);
    device_count = "cuDeviceGetCount"(*mut i32);
    device_get = "cuDeviceGet"(*mut i32, i32);
    device_name = "cuDeviceGetName"(*mut c_char, i32, i32);
    device_attribute = "cuDeviceGetAttribute"(*mut i32, i32, i32);
    ctx_create = "cuCtxCreate_v2"(*mut Handle, u32, i32);
    ctx_destroy = "cuCtxDestroy_v2"(Handle);
    ctx_wait = "cuCtxSynchronize"();
    module_load = "cuModuleLoadData"(*mut Handle, *const c_void);
    module_function = "cuModuleGetFunction"(*mut Handle, Handle, *const c_char);
    mem_alloc = "cuMemAlloc_v2"(*mut Addr, usize);
    mem_free = "cuMemFree_v2"(Addr);
    mem_zero = "cuMemsetD8_v2"(Addr, u8, usize);
    to_card = "cuMemcpyHtoD_v2"(Addr, *const c_void, usize);
    from_card = "cuMemcpyDtoH_v2"(*mut c_void, Addr, usize);
    launch = "cuLaunchKernel"(Handle, u32, u32, u32, u32, u32, u32, u32, Handle, *mut *mut c_void, *mut *mut c_void);
}

// SAFETY: a table of addresses of functions in a library that stays loaded
// for the life of the process; the driver's calls may be made from any thread.
unsafe impl Send for Lib {}
unsafe impl Sync for Lib {}

/// The driver library, opened once. The error is the sentence to show.
pub fn lib() -> Result<&'static Lib, String> {
    static LIB: OnceLock<Result<Lib, String>> = OnceLock::new();
    LIB.get_or_init(|| {
        // SAFETY: each name ends in a zero byte. Loading the driver's own
        // library runs its initialisers and nothing of ours.
        let handle = dl::NAMES.iter().map(|n| unsafe { dl::open(n.as_ptr().cast()) }).find(|h| !h.is_null());
        let Some(handle) = handle else {
            return Err(format!("no NVIDIA driver on this machine ({} is not found)", dl::NAMES[0].trim_end_matches('\0')));
        };
        // SAFETY: `handle` is that library, and it is never unloaded.
        let lib = unsafe { Lib::bind(handle) }?;
        // SAFETY: cuInit takes flags that must be zero, and may be called more than once.
        ok(unsafe { (lib.init)(0) }).map_err(|e| format!("the NVIDIA driver did not start: {e}"))?;
        Ok(lib)
    })
    .as_ref()
    .map_err(String::clone)
}

/// A card as the driver lists it.
#[derive(Debug, Clone)]
pub struct Device {
    pub index: i32,
    pub name: String,
    /// Compute capability: (8, 9) for an RTX 40 card.
    pub capability: (i32, i32),
}

const ATTR_CAPABILITY_MAJOR: i32 = 75;
const ATTR_CAPABILITY_MINOR: i32 = 76;

impl Lib {
    /// The CUDA version this driver implements: 12060 for 12.6.
    pub fn version(&self) -> i32 {
        let mut v = 0;
        // SAFETY: `v` is a live i32 for the driver to write.
        let _ = unsafe { (self.driver_version)(&mut v) };
        v
    }

    /// Every card the driver offers, in its own order.
    pub fn devices(&self) -> Result<Vec<Device>, Fault> {
        let mut count = 0;
        // SAFETY: `count` is a live i32 for the driver to write.
        ok(unsafe { (self.device_count)(&mut count) })?;
        (0..count).map(|i| self.device(i)).collect()
    }

    fn device(&self, ordinal: i32) -> Result<Device, Fault> {
        let (mut index, mut major, mut minor) = (0, 0, 0);
        let mut name = [0 as c_char; 128];
        // SAFETY: every pointer is to a live local of the type the call
        // writes; the name buffer is passed with its own length and the
        // driver ends what it writes with a zero byte.
        unsafe {
            ok((self.device_get)(&mut index, ordinal))?;
            ok((self.device_name)(name.as_mut_ptr(), name.len() as i32 - 1, index))?;
            ok((self.device_attribute)(&mut major, ATTR_CAPABILITY_MAJOR, index))?;
            ok((self.device_attribute)(&mut minor, ATTR_CAPABILITY_MINOR, index))?;
        }
        // SAFETY: the buffer was zeroed and its last byte was never offered
        // to the driver, so a zero byte ends it.
        let name = unsafe { CStr::from_ptr(name.as_ptr()) }.to_string_lossy().trim().to_string();
        Ok(Device { index, name, capability: (major, minor) })
    }
}

/// A context on one card: the card's memory and kernels as this process sees
/// them. It belongs to the thread that made it; the engine has one thread
/// that talks to the card, and `Context` is neither `Send` nor `Sync`, so
/// the compiler holds it there.
pub struct Context {
    lib: &'static Lib,
    raw: Handle,
}

/// Wait for the card by sleeping, not by spinning a core: the engine waits
/// seconds at a time.
const SCHED_BLOCKING_SYNC: u32 = 4;

impl Context {
    pub fn new(lib: &'static Lib, device: &Device) -> Result<Context, Fault> {
        let mut raw = std::ptr::null_mut();
        // SAFETY: `raw` is a live handle slot; the device index came from the driver.
        ok(unsafe { (lib.ctx_create)(&mut raw, SCHED_BLOCKING_SYNC, device.index) })?;
        Ok(Context { lib, raw })
    }

    /// Load a kernel image: a fatbin, as `nvcc -fatbin` writes it.
    pub fn load(&self, image: &[u8]) -> Result<Module, Fault> {
        // The driver reads the image's header as 32- and 64-bit words. A
        // copy into words gives it the alignment a byte slice does not promise.
        let mut words = vec![0u64; image.len().div_ceil(8) + 1];
        // SAFETY: `words` holds at least `image.len()` bytes, and the two do not overlap.
        unsafe { std::ptr::copy_nonoverlapping(image.as_ptr(), words.as_mut_ptr().cast::<u8>(), image.len()) };
        let mut raw = std::ptr::null_mut();
        // SAFETY: the image is whole, aligned, and outlives the call; the
        // driver copies what it keeps.
        ok(unsafe { (self.lib.module_load)(&mut raw, words.as_ptr().cast()) })?;
        Ok(Module { raw })
    }

    /// A kernel of a loaded image, by the name it has in the source.
    pub fn kernel(&self, module: &Module, name: &CStr) -> Result<Kernel, Fault> {
        let mut raw = std::ptr::null_mut();
        // SAFETY: the module came from this context and the name ends in a zero byte.
        ok(unsafe { (self.lib.module_function)(&mut raw, module.raw, name.as_ptr()) })?;
        Ok(Kernel { raw })
    }

    /// Room for `bytes` on the card, not cleared.
    pub fn alloc(&self, bytes: usize) -> Result<Addr, Fault> {
        let mut at = 0;
        // SAFETY: `at` is live for the driver to write; a size of zero is refused by the driver itself.
        ok(unsafe { (self.lib.mem_alloc)(&mut at, bytes) })?;
        Ok(at)
    }

    /// # Safety
    /// `at` came from `alloc` on this context, is not freed twice, and no
    /// kernel that uses it is still queued (`wait` first).
    pub unsafe fn free(&self, at: Addr) {
        let _ = (self.lib.mem_free)(at);
    }

    /// # Safety
    /// `at` is an allocation of this context with room for `bytes`.
    pub unsafe fn zero(&self, at: Addr, bytes: usize) -> Result<(), Fault> {
        ok((self.lib.mem_zero)(at, 0, bytes))
    }

    /// Copy to the card. Returns once the bytes are there.
    ///
    /// # Safety
    /// `at` is an allocation of this context with room for `from.len()` bytes.
    pub unsafe fn write(&self, at: Addr, from: &[u8]) -> Result<(), Fault> {
        ok((self.lib.to_card)(at, from.as_ptr().cast(), from.len()))
    }

    /// Copy from the card, after everything queued before it has run.
    ///
    /// # Safety
    /// `at` is an allocation of this context holding at least `into.len()` bytes.
    pub unsafe fn read(&self, at: Addr, into: &mut [u8]) -> Result<(), Fault> {
        ok((self.lib.from_card)(into.as_mut_ptr().cast(), at, into.len()))
    }

    /// Queue one launch of `kernel`: `grid` blocks of `block` threads, each
    /// block with `shared` bytes of shared memory beyond what the kernel
    /// declares. `args` points at the kernel's arguments, one pointer each,
    /// in the order of its parameter list.
    ///
    /// # Safety
    /// Every argument is of the type and size the kernel's source gives that
    /// parameter, every address among them is a live allocation of this
    /// context large enough for what the kernel reads and writes with these
    /// arguments, and each stays so until the launch has run.
    pub unsafe fn launch(&self, kernel: &Kernel, grid: (u32, u32), block: (u32, u32), shared: u32, args: &mut [*mut c_void]) -> Result<(), Fault> {
        ok((self.lib.launch)(kernel.raw, grid.0, grid.1, 1, block.0, block.1, 1, shared, std::ptr::null_mut(), args.as_mut_ptr(), std::ptr::null_mut()))
    }

    /// Block until everything queued has run. A fault inside a kernel is
    /// reported here, not by the launch that queued it.
    pub fn wait(&self) -> Result<(), Fault> {
        // SAFETY: no arguments; the context is current on this thread.
        ok(unsafe { (self.lib.ctx_wait)() })
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: made by ctx_create and destroyed once. The card's memory
        // and modules of this context go with it.
        let _ = unsafe { (self.lib.ctx_destroy)(self.raw) };
    }
}

/// A loaded kernel image. It lives as long as its context.
pub struct Module {
    raw: Handle,
}

/// One kernel of a module.
pub struct Kernel {
    raw: Handle,
}

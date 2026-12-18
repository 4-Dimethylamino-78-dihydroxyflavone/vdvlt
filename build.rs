//! Says whether the compiled CUDA kernels are there to be built in.
//!
//! kernels/engine.fatbin is tracked in the repository, so it normally is.
//! Where it is missing the program still builds, without a CUDA engine
//! inside, and says so when one is asked for. Nothing is compiled or
//! downloaded here: kernels/build.ps1 and kernels/build.sh make the fatbin,
//! and only for someone who changed a kernel.

fn main() {
    println!("cargo:rustc-check-cfg=cfg(cuda_kernels)");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=kernels/engine.fatbin");
    if std::path::Path::new("kernels/engine.fatbin").is_file() {
        println!("cargo:rustc-cfg=cuda_kernels");
    }
}

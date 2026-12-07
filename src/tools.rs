//! Finding the engine and everything it needs. Order for each tool: a path
//! given explicitly (flag, environment, vdvlt.cfg), then beside vdvlt, then a
//! sibling source checkout, then PATH. An explicit path that does not exist is
//! an error, never silently replaced by something else.

use crate::cfg::Settings;
use crate::plan::Route;
use std::path::{Path, PathBuf};
use std::process::Stdio;

pub const CUBLAS_DLL: &str = "cublasLt64_12.dll";

/// Which engine runs the model. Both take the same arguments and write the
/// same files; they differ in the cards they run on and in speed.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Backend {
    /// The CUDA `dvlt` binary: NVIDIA cards only, and the fast one.
    #[default]
    Cuda,
    /// `dvlt-vk`: any card with Vulkan, DirectX 12 or Metal.
    Vulkan,
}

impl Backend {
    pub fn name(self) -> &'static str {
        match self {
            Backend::Cuda => "cuda",
            Backend::Vulkan => "vulkan",
        }
    }
    fn exe(self) -> &'static str {
        match self {
            Backend::Cuda => "dvlt",
            Backend::Vulkan => "dvlt-vk",
        }
    }
    /// Source checkouts to look in, beside vdvlt's own.
    fn checkouts(self) -> &'static [&'static str] {
        match self {
            Backend::Cuda => &["dvlt.cu-windows", "dvlt.cu"],
            Backend::Vulkan => &["dvlt-vk"],
        }
    }
}

/// The backend for this run, and why. The rule is about the card, not about
/// which files happen to be present: an NVIDIA card means CUDA (far faster),
/// anything else means Vulkan. What was asked for wins over both, and an
/// engine given by path that is named dvlt-vk says so itself.
pub fn pick(want: Option<Backend>, engine: Option<&str>, nvidia: bool, macos: bool) -> (Backend, &'static str) {
    let named_vk = engine
        .and_then(|e| Path::new(e).file_stem().map(|s| s.to_string_lossy().to_ascii_lowercase()))
        .is_some_and(|s| s.starts_with("dvlt-vk"));
    match want {
        Some(b) => (b, "asked for"),
        None if named_vk => (Backend::Vulkan, "the engine given is dvlt-vk"),
        None if engine.is_some() && !macos => (Backend::Cuda, "an engine was given; --backend vulkan if it is not the CUDA one"),
        None if nvidia && !macos => (Backend::Cuda, "an NVIDIA card answers"),
        None if macos => (Backend::Vulkan, "macOS has no CUDA"),
        None => (Backend::Vulkan, "no NVIDIA card answers"),
    }
}

#[derive(Debug, Default)]
pub struct Tools {
    pub backend: Backend,
    pub engine: Option<PathBuf>,
    /// Folder holding model/ and assets/. The engine runs
    /// with this as its working directory (it reads assets/logo.txt from there).
    pub home: Option<PathBuf>,
    pub weights: Option<PathBuf>,
    /// Folder to add to the engine's PATH so Windows can load cuBLASLt.
    pub cublas_dir: Option<PathBuf>,
    pub cublas_found: bool,
    pub vsky: Option<PathBuf>,
    pub vppisp: Option<PathBuf>,
    pub vfold: Option<PathBuf>,
}

fn exe(name: &str) -> String {
    if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    }
}

fn on_path(file: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path).map(|d| d.join(file)).find(|p| p.is_file())
}

fn explicit(what: &str, p: &Option<String>) -> Result<Option<PathBuf>, String> {
    match p {
        None => Ok(None),
        Some(s) => {
            let p = PathBuf::from(s);
            if p.is_file() {
                Ok(Some(std::path::absolute(&p).unwrap_or(p)))
            } else {
                Err(format!("{what} was set to {s}, which does not exist"))
            }
        }
    }
}

/// The executable's folder and up to four folders above it, so a build run
/// from target/release still finds its neighbours.
fn roots(exe_dir: &Path) -> Vec<PathBuf> {
    exe_dir.ancestors().take(5).map(Path::to_path_buf).collect()
}

fn first_file(candidates: impl IntoIterator<Item = PathBuf>) -> Option<PathBuf> {
    candidates.into_iter().find(|p| p.is_file())
}

fn brick(name: &str, set: &Option<String>, roots: &[PathBuf], home: Option<&Path>) -> Result<Option<PathBuf>, String> {
    if let Some(p) = explicit(name, set)? {
        return Ok(Some(p));
    }
    let file = exe(name);
    let mut c = Vec::new();
    for r in roots.iter().map(PathBuf::as_path).chain(home) {
        c.push(r.join(&file));
        c.push(r.join(name).join(&file));
        c.push(r.join(name).join("target").join("release").join(&file));
    }
    Ok(first_file(c).or_else(|| on_path(&file)))
}

pub fn locate(s: &Settings, exe_dir: &Path, backend: Backend) -> Result<Tools, String> {
    let roots = roots(exe_dir);
    let mut t = Tools { backend, ..Tools::default() };

    let file = exe(backend.exe());
    t.engine = match explicit("the engine", &s.engine)? {
        Some(p) => Some(p),
        None => first_file(roots.iter().flat_map(|r| {
            let mut c = vec![r.join(&file), r.join("engine").join(&file)];
            for co in backend.checkouts() {
                c.push(r.join(co).join(&file));
                c.push(r.join(co).join("build").join(&file));
                c.push(r.join(co).join("target").join("release").join(&file));
            }
            c
        }))
        .or_else(|| on_path(&file)),
    };

    if let Some(dir) = t.engine.as_deref().and_then(Path::parent) {
        // The engine may sit in build/ or target/release/ below its home.
        t.home = dir.ancestors().take(3).find(|d| d.join("model").join("weights.dvlt").is_file()).or(Some(dir)).map(Path::to_path_buf);
    }
    let home = t.home.clone();
    let home = home.as_deref();

    t.weights = match explicit("the weights file", &s.weights)? {
        Some(p) => Some(p),
        // Beside the engine, else where vdvlt keeps its own (--fetch puts them there).
        None => first_file(home.map(|h| h.join("model").join(crate::weights::FILE)).into_iter().chain(crate::weights::homes(exe_dir).into_iter().map(|d| d.join(crate::weights::FILE)))),
    };

    if cfg!(windows) && backend == Backend::Cuda {
        let beside_engine = t.engine.as_deref().and_then(Path::parent).map(|d| d.join(CUBLAS_DLL).is_file());
        if beside_engine == Some(true) || on_path(CUBLAS_DLL).is_some() {
            t.cublas_found = true;
        } else if let Some(h) = home.filter(|h| h.join(CUBLAS_DLL).is_file()) {
            t.cublas_found = true;
            t.cublas_dir = Some(h.to_path_buf());
        }
    } else {
        t.cublas_found = true; // not needed, or the system loader resolves libcublasLt
    }

    t.vsky = brick("vsky", &s.vsky, &roots, home)?;
    t.vppisp = brick("vppisp", &s.vppisp, &roots, home)?;
    t.vfold = brick("vfold", &s.vfold, &roots, home)?;
    Ok(t)
}

/// Start a tool with a harmless argument to see that it loads at all. A
/// missing DLL kills a Windows program before it prints a word, and that is
/// better found now than after ten minutes of reconstruction.
fn starts(program: &Path, arg: &str, cwd: Option<&Path>, path_prefix: Option<&Path>, must_exit_zero: bool) -> Result<(), String> {
    let mut cmd = std::process::Command::new(program);
    cmd.arg(arg).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    if let Some(d) = cwd {
        cmd.current_dir(d);
    }
    if let Some(p) = path_prefix {
        let old = std::env::var_os("PATH").unwrap_or_default();
        if let Ok(j) = std::env::join_paths(std::iter::once(p.to_path_buf()).chain(std::env::split_paths(&old))) {
            cmd.env("PATH", j);
        }
    }
    match cmd.status() {
        Err(e) => Err(format!("cannot be started: {e}")),
        // Windows reports a loader failure as a status at or above 0xC0000000.
        Ok(s) => match s.code() {
            None => Err("was killed while starting".into()),
            Some(c) if (c as u32) >= 0xC000_0000 => Err(format!("does not load (status {:#X}): a DLL it needs is missing beside it", c as u32)),
            Some(c) if must_exit_zero && c != 0 => Err(format!("answered --help with exit code {c}")),
            Some(_) => Ok(()),
        },
    }
}

/// Everything this run needs and does not have, each with what to do about it.
pub fn missing(t: &Tools, route: &Route, s: &Settings) -> Vec<String> {
    let mut m = Vec::new();
    if cfg!(target_os = "macos") && t.backend == Backend::Cuda {
        m.push("the CUDA engine needs an NVIDIA card, which macOS does not have: use --backend vulkan with dvlt-vk".into());
        return m;
    }
    match &t.engine {
        None if t.backend == Backend::Cuda => {
            m.push("the dvlt engine (CUDA): put it beside vdvlt, or pass --engine, or set VDVLT_ENGINE; --backend vulkan uses dvlt-vk instead, more slowly".into())
        }
        None => m.push("the dvlt-vk engine (Vulkan): put it beside vdvlt, or pass --engine, or set VDVLT_ENGINE".into()),
        Some(_) if !t.cublas_found => {
            // Without it the engine dies in the Windows loader before printing a word.
            m.push(format!("{CUBLAS_DLL}: put it beside the engine (it ships in the release archive)"));
        }
        Some(e) => {
            if let Err(why) = starts(e, "-h", t.home.as_deref(), t.cublas_dir.as_deref(), false) {
                m.push(format!("the {} engine {} {why}", t.backend.name(), e.display()));
            }
        }
    }
    match &t.weights {
        None => m.push(format!("the model weights: vdvlt --fetch downloads and prepares them ({}), or pass --weights", crate::weights::ABOUT)),
        Some(w) if engine_weights_arg(w, t.home.as_deref()).is_none() => m.push(format!(
            "the weights at {} cannot be opened by the engine (letters outside ASCII or a very long path): move the engine folder to a plain path",
            w.display()
        )),
        Some(_) => {}
    }
    let mut brick = |on: bool, name: &str, flag: &str, env: &str, path: &Option<PathBuf>| {
        if !on {
            return;
        }
        match path {
            None => m.push(format!("{name} (for {flag}): put it beside vdvlt or set {env}")),
            Some(p) => {
                if let Err(why) = starts(p, "--help", None, None, true) {
                    m.push(format!("{name} at {} {why}", p.display()));
                }
            }
        }
    };
    brick(matches!(route, Route::Fold { .. }), "vfold", "sets past the one-pass limit", "VFOLD", &t.vfold);
    brick(s.sky, "vsky", "--sky", "VSKY", &t.vsky);
    brick(s.ppisp, "vppisp", "--ppisp", "VPPISP", &t.vppisp);
    m
}

/// The weights path as the engine should be given it: relative to its working
/// folder when it lies inside it (always plain), else the path itself if plain.
pub fn engine_weights_arg(weights: &Path, home: Option<&Path>) -> Option<PathBuf> {
    if let Some(rel) = home.and_then(|h| weights.strip_prefix(h).ok()) {
        if crate::stage::plain(rel) {
            return Some(rel.to_path_buf());
        }
    }
    crate::stage::plain(weights).then(|| weights.to_path_buf())
}

/// Total and free memory of the first GPU in MiB, as nvidia-smi reports them.
pub fn vram_mib() -> Option<(i64, i64)> {
    let mut candidates = vec![PathBuf::from("nvidia-smi")];
    if let Some(root) = std::env::var_os("SystemRoot") {
        candidates.push(PathBuf::from(root).join("System32").join("nvidia-smi.exe"));
    }
    for c in candidates {
        let out = std::process::Command::new(&c)
            .args(["--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits"])
            .stdin(Stdio::null())
            .output();
        if let Ok(o) = out {
            let text = String::from_utf8_lossy(&o.stdout);
            let mut n = text.lines().next().unwrap_or("").split(',').map(|v| v.trim().parse::<i64>());
            if let (Some(Ok(total)), Some(Ok(free))) = (n.next(), n.next()) {
                return Some((total, free));
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_card_decides_the_backend_unless_told() {
        use Backend::{Cuda, Vulkan};
        // (asked for, engine given, NVIDIA card answers, macOS) -> backend
        for (want, engine, nvidia, macos, expect) in [
            (None, None, true, false, Cuda),
            (None, None, false, false, Vulkan),
            (None, None, false, true, Vulkan),
            (None, None, true, true, Vulkan),
            (Some(Vulkan), None, true, false, Vulkan),
            (Some(Cuda), None, false, false, Cuda),
            (None, Some("C:/x/dvlt-vk.exe"), true, false, Vulkan),
            (None, Some("/opt/DVLT-VK"), true, false, Vulkan),
            (None, Some("C:/x/dvlt_2026-07-19.exe"), false, false, Cuda),
            (None, Some("C:/x/engine.exe"), false, true, Vulkan),
            (Some(Cuda), Some("C:/x/dvlt-vk.exe"), true, false, Cuda),
        ] {
            assert_eq!(pick(want, engine, nvidia, macos).0, expect, "{want:?} {engine:?} nvidia={nvidia} macos={macos}");
        }
    }
}

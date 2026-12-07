//! Finding the engine and everything it needs. Order for each tool: a path
//! given explicitly (flag, environment, vdvlt.cfg), then beside vdvlt, then a
//! sibling source checkout, then PATH. An explicit path that does not exist is
//! an error, never silently replaced by something else.

use crate::cfg::Settings;
use crate::plan::Route;
use std::path::{Path, PathBuf};
use std::process::Stdio;

pub const CUBLAS_DLL: &str = "cublasLt64_12.dll";

#[derive(Debug, Default)]
pub struct Tools {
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

pub fn locate(s: &Settings, exe_dir: &Path) -> Result<Tools, String> {
    let roots = roots(exe_dir);
    let mut t = Tools::default();

    let dvlt = exe("dvlt");
    t.engine = match explicit("the engine", &s.engine)? {
        Some(p) => Some(p),
        None => first_file(roots.iter().flat_map(|r| {
            [
                r.join(&dvlt),
                r.join("engine").join(&dvlt),
                r.join("dvlt.cu-windows").join(&dvlt),
                r.join("dvlt.cu-windows").join("build").join(&dvlt),
            ]
        }))
        .or_else(|| on_path(&dvlt)),
    };

    if let Some(dir) = t.engine.as_deref().and_then(Path::parent) {
        // The engine may sit in build/ one level below its home.
        let candidates = [Some(dir), dir.parent()];
        t.home = candidates
            .into_iter()
            .flatten()
            .find(|d| d.join("model").join("weights.dvlt").is_file())
            .or(Some(dir))
            .map(Path::to_path_buf);
    }
    let home = t.home.clone();
    let home = home.as_deref();

    t.weights = match explicit("the weights file", &s.weights)? {
        Some(p) => Some(p),
        None => home.map(|h| h.join("model").join("weights.dvlt")).filter(|p| p.is_file()),
    };

    if cfg!(windows) {
        let beside_engine = t.engine.as_deref().and_then(Path::parent).map(|d| d.join(CUBLAS_DLL).is_file());
        if beside_engine == Some(true) || on_path(CUBLAS_DLL).is_some() {
            t.cublas_found = true;
        } else if let Some(h) = home.filter(|h| h.join(CUBLAS_DLL).is_file()) {
            t.cublas_found = true;
            t.cublas_dir = Some(h.to_path_buf());
        }
    } else {
        t.cublas_found = true; // the system loader resolves libcublasLt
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
    if cfg!(target_os = "macos") {
        m.push("the dvlt engine needs an NVIDIA card and CUDA, which macOS does not have; \
                a second engine backend is planned but does not exist yet".into());
        return m;
    }
    match &t.engine {
        None => m.push("the dvlt engine: put it beside vdvlt, or pass --engine, or set VDVLT_ENGINE".into()),
        Some(_) if !t.cublas_found => {
            // Without it the engine dies in the Windows loader before printing a word.
            m.push(format!("{CUBLAS_DLL}: put it beside the engine (it ships in the release archive)"));
        }
        Some(e) => {
            if let Err(why) = starts(e, "-h", t.home.as_deref(), t.cublas_dir.as_deref(), false) {
                m.push(format!("the dvlt engine {} {why}", e.display()));
            }
        }
    }
    match &t.weights {
        None => m.push("model/weights.dvlt: expected beside the engine, or pass --weights".into()),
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

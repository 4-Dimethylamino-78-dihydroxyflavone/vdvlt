//! Finding what a run needs, and choosing the engine. Two engines are inside
//! vdvlt: one through the CUDA driver, for NVIDIA cards, and one through
//! Vulkan, DirectX 12 or Metal, for any card. A third way is a separate
//! engine program, used only when it is named with --engine.
//!
//! Order for every file looked for: a path given explicitly (flag,
//! environment, vdvlt.cfg), then beside vdvlt, then a sibling source
//! checkout, then PATH, then, for a sibling tool, where an earlier run put
//! it; one that is in none of those is fetched from its release when a run
//! would use it (siblings.rs). An explicit path that does not exist is an error,
//! never silently replaced by something else. A separate engine is never
//! looked for: it is the path given, or it is not used.

use crate::cfg::Settings;
use crate::plan::Route;
use std::path::{Path, PathBuf};
use std::process::Stdio;

/// The library a separate dvlt.cu engine needs beside it on Windows. The
/// CUDA engine inside vdvlt needs no library at all.
pub const CUBLAS_DLL: &str = "cublasLt64_12.dll";

/// Which engine runs the model. All are started with the same arguments and
/// write the same files (docs/BACKEND.md); they differ in the cards they run
/// on and in speed.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Backend {
    /// Inside vdvlt, through Vulkan, DirectX 12 or Metal: any card.
    #[default]
    Builtin,
    /// Inside vdvlt, through the CUDA driver: NVIDIA cards from the RTX 30
    /// series on, and the faster of the two there.
    Cuda,
    /// A separate engine program, named with --engine. Never chosen by
    /// name: `--backend` knows only the two inside.
    External,
}

impl Backend {
    pub fn name(self) -> &'static str {
        match self {
            Backend::Builtin => "built-in",
            Backend::Cuda => "cuda",
            Backend::External => "external",
        }
    }

    /// The word `vdvlt engine --backend` takes for an engine inside.
    pub fn word(self) -> &'static str {
        match self {
            Backend::Builtin => "builtin",
            Backend::Cuda | Backend::External => "cuda",
        }
    }
}

/// What this machine was found to have.
#[derive(Debug, Clone, Copy, Default)]
pub struct Seen {
    /// An NVIDIA card answers nvidia-smi.
    pub nvidia: bool,
    /// The CUDA engine inside vdvlt opened a card (`vdvlt engine --probe`).
    pub cuda: bool,
}

/// The backend for this run, and why. What was asked for wins. Left to
/// vdvlt, CUDA comes first: it runs wherever the CUDA engine inside finds a
/// card it can use. The engine for any card is the backup, for every machine
/// without an NVIDIA card and for one whose card or driver is older than the
/// CUDA kernels need. So the same file runs on any computer it is carried
/// to. A separate engine is used when its path is given, unless the engine
/// for any card was asked for by name.
pub fn pick(want: Option<Backend>, engine_given: bool, seen: Seen) -> (Backend, &'static str) {
    match want {
        Some(Backend::Builtin) => (Backend::Builtin, "asked for"),
        _ if engine_given => (Backend::External, "an engine was given by path"),
        Some(b) => (b, "asked for"),
        None if seen.cuda => (Backend::Cuda, "an NVIDIA card answers: CUDA comes first"),
        None if seen.nvidia => (Backend::Builtin, "the backup: an NVIDIA card answers, but the CUDA engine cannot use it"),
        None => (Backend::Builtin, "no NVIDIA card answers: this engine runs on any card"),
    }
}

#[derive(Debug, Default)]
pub struct Tools {
    pub backend: Backend,
    /// A separate engine, when one was named. The other two are vdvlt itself.
    pub engine: Option<PathBuf>,
    /// Folder holding a separate engine's model/ and assets/. It runs with
    /// this as its working directory (it reads assets/logo.txt from there).
    pub home: Option<PathBuf>,
    /// The weights this run uses (set by `choose`).
    pub weights: Option<PathBuf>,
    /// Weights where vdvlt keeps its own, and beside a separate engine.
    weights_own: Option<PathBuf>,
    weights_engine: Option<PathBuf>,
    /// The card the chosen engine inside vdvlt opened, or why it could not.
    pub card: Option<Result<String, String>>,
    /// Folder to add to a separate engine's PATH so Windows can load cuBLASLt.
    pub cublas_dir: Option<PathBuf>,
    pub cublas_found: bool,
    pub vsky: Option<PathBuf>,
    pub vppisp: Option<PathBuf>,
    pub vfold: Option<PathBuf>,
    /// What a plan found absent and a run would download first.
    pub pending: Vec<&'static str>,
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
    Ok(first_file(c).or_else(|| on_path(&file)).or_else(|| crate::siblings::kept(name)))
}

/// Everything that can be found, whichever engine ends up running.
pub fn locate(s: &Settings, exe_dir: &Path) -> Result<Tools, String> {
    let roots = roots(exe_dir);
    let mut t = Tools::default();

    t.engine = explicit("the engine", &s.engine)?;

    if let Some(dir) = t.engine.as_deref().and_then(Path::parent) {
        // The engine may sit in build/ below its home.
        t.home = dir.ancestors().take(3).find(|d| d.join("model").join("weights.dvlt").is_file()).or(Some(dir)).map(Path::to_path_buf);
    }
    let home = t.home.clone();
    let home = home.as_deref();

    let given = explicit("the weights file", &s.weights)?;
    // Where vdvlt keeps its own (--fetch puts them there); a build run from
    // target/release finds the model/ of its checkout.
    t.weights_own = given.clone().or_else(|| {
        first_file(crate::fetch::model_homes().into_iter().chain(roots.iter().skip(1).map(|r| r.join("model"))).map(|d| d.join(crate::weights::FILE)))
    });
    t.weights_engine = given.or_else(|| first_file(home.map(|h| h.join("model").join(crate::weights::FILE))));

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

impl Tools {
    /// Settle on a backend. Each engine prefers the weights nearest to it;
    /// either takes the other's when it has none.
    pub fn choose(&mut self, backend: Backend) {
        self.backend = backend;
        let (first, second) = match backend {
            Backend::Builtin | Backend::Cuda => (&self.weights_own, &self.weights_engine),
            Backend::External => (&self.weights_engine, &self.weights_own),
        };
        self.weights = first.clone().or_else(|| second.clone());
    }
}

/// Ask one of the engines inside vdvlt which card it would use. It is
/// started as its own process, as it is for a run: a driver that crashes
/// while it opens takes that process with it and not this one. Err is why
/// that engine has no card here, in words that can end a sentence.
pub fn probe(me: &Path, backend: Backend, tensor_cores: bool) -> Result<String, String> {
    let mut cmd = std::process::Command::new(me);
    cmd.args(["engine", "--probe", "--backend", backend.word()]).stdin(Stdio::null());
    if !tensor_cores {
        cmd.arg("--no-tensor-cores");
    }
    let out = cmd.output().map_err(|e| format!("vdvlt could not start itself again: {e}"))?;
    match read_probe(&String::from_utf8_lossy(&out.stdout), backend) {
        Some(answer) => answer,
        None => Err(format!("the engine stopped while opening the card ({})", out.status)),
    }
}

/// One backend's line of `vdvlt engine --probe`: "<word>: <card>", or
/// "<word>: not usable: <why>". None when it left no line.
fn read_probe(stdout: &str, backend: Backend) -> Option<Result<String, String>> {
    let line = stdout.lines().find_map(|l| l.trim().strip_prefix(backend.word())?.strip_prefix(": "))?;
    Some(match line.strip_prefix(crate::engine::NOT_USABLE) {
        Some(why) => Err(why.to_string()),
        None => Ok(line.to_string()),
    })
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

/// A sibling tool that is nowhere, for a run that uses it: downloaded, or in
/// a `plan` only named. `must`: the run cannot do without it, so that failing
/// to get it is an error; otherwise it is said and the run goes on. Where
/// nothing can be downloaded anyway the error is left to `missing`, which
/// names everything that is not here together, after the plan.
pub fn bring(name: &'static str, slot: &mut Option<PathBuf>, pending: &mut Vec<&'static str>, must: bool, plan: bool) -> Result<bool, String> {
    if slot.is_some() {
        return Ok(true);
    }
    let got = if plan {
        crate::siblings::would(name).map(|(_, what)| {
            say!("a run would first download {what}");
            pending.push(name);
        })
    } else {
        crate::siblings::fetch(name, false).map(|p| *slot = Some(p))
    };
    match got {
        Ok(()) => Ok(true),
        Err(_) if must && (plan || !crate::fetch::allowed()) => Ok(true),
        Err(e) if must => Err(format!("{name} is needed and is not beside vdvlt or on PATH ({} names it); {e}", name.to_ascii_uppercase())),
        Err(e) => {
            say!("going on without {name}: {}", e.lines().next().unwrap_or_default());
            Ok(false)
        }
    }
}

/// Drop a sibling nobody asked for by name that does not start: the run does
/// without it. Returns whether it is still used.
pub fn fit(name: &str, path: &Option<PathBuf>) -> bool {
    match path.as_deref().map(|p| starts(p, "--help", None, None, true)) {
        Some(Err(why)) => {
            say!("going on without {name}: {} {why}", path.as_deref().unwrap_or(Path::new("")).display());
            false
        }
        _ => true,
    }
}

/// Everything this run needs and does not have, each with what to do about it.
pub fn missing(t: &Tools, route: &Route, s: &Settings) -> Vec<String> {
    let mut m = Vec::new();
    match t.backend {
        Backend::Builtin => {
            if let Some(Err(why)) = &t.card {
                m.push(format!("a graphics card the engine can use: {why}. It needs Vulkan, DirectX 12 or Metal; a current graphics driver brings one"));
            }
        }
        Backend::Cuda => {
            if let Some(Err(why)) = &t.card {
                m.push(format!("a card for the CUDA engine: {why}. Leave --backend out and vdvlt takes the engine this machine can run"));
            }
        }
        Backend::External => match &t.engine {
            // `pick` gives this backend only when a path was given.
            None => m.push("the engine named with --engine".into()),
            Some(_) if !t.cublas_found => {
                // Without it the engine dies in the Windows loader before printing a word.
                m.push(format!("{CUBLAS_DLL}: put it beside the engine given with --engine (it ships in that engine's release archive). Without --engine the engines inside vdvlt run, and need no library"));
            }
            Some(e) => {
                if let Err(why) = starts(e, "-h", t.home.as_deref(), t.cublas_dir.as_deref(), false) {
                    m.push(format!("the engine {} {why}", e.display()));
                }
            }
        },
    }
    match &t.weights {
        None if t.pending.contains(&"weights") => {}
        None if !crate::fetch::allowed() => m.push(crate::weights::by_hand()),
        None => m.push(format!("the model weights: vdvlt --fetch downloads and prepares them ({}), or pass --weights", crate::weights::ABOUT)),
        Some(w) if t.backend == Backend::External && engine_weights_arg(w, t.home.as_deref()).is_none() => m.push(format!(
            "the weights at {} cannot be opened by the engine given with --engine (letters outside ASCII or a very long path): move them to a plain path, or leave --engine out",
            w.display()
        )),
        Some(_) => {}
    }
    let mut brick = |on: bool, name: &str, flag: &str, env: &str, path: &Option<PathBuf>| {
        if !on || t.pending.contains(&name) {
            return;
        }
        match path {
            None => {
                let how = crate::siblings::would(name).err().map_or(String::new(), |e| format!("; {e}"));
                m.push(format!("{name} (for {flag}): put it beside vdvlt or set {env}{how}"))
            }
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

/// The weights path as a separate engine should be given it: relative to its
/// working folder when it lies inside it (always plain), else the path itself
/// if plain. The engines inside vdvlt open any path.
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
    fn the_machine_decides_the_backend_unless_told() {
        use Backend::{Builtin, Cuda, External};
        let seen = |nvidia, cuda| Seen { nvidia, cuda };
        // (asked for, engine given by path, nvidia-smi answers, the CUDA engine inside has a card) -> backend
        for (want, given, nvidia, cuda, expect) in [
            (None, false, true, true, Cuda),
            // A card older than the CUDA kernels: nvidia-smi answers, the engine does not.
            (None, false, true, false, Builtin),
            // nvidia-smi is not installed everywhere the driver is.
            (None, false, false, true, Cuda),
            (None, false, false, false, Builtin),
            // A separate engine only ever by its path.
            (None, true, true, true, External),
            (None, true, false, false, External),
            (Some(Cuda), true, true, true, External),
            (Some(Builtin), true, true, true, Builtin),
            (Some(Builtin), false, true, true, Builtin),
            // Asked for by name where it cannot run: said so, not swapped.
            (Some(Cuda), false, false, false, Cuda),
        ] {
            assert_eq!(pick(want, given, seen(nvidia, cuda)).0, expect, "{want:?} given={given} nvidia={nvidia} cuda={cuda}");
        }
    }

    #[test]
    fn a_probe_line_is_read_for_the_backend_asked_about() {
        let out = "cuda: not usable: no NVIDIA driver on this machine (nvcuda.dll is not found)\nbuiltin: Vulkan: Some Card, tensor cores\n";
        assert_eq!(read_probe(out, Backend::Builtin), Some(Ok("Vulkan: Some Card, tensor cores".to_string())));
        assert_eq!(read_probe(out, Backend::Cuda), Some(Err("no NVIDIA driver on this machine (nvcuda.dll is not found)".to_string())));
        // A driver that took the process down before it could answer.
        assert_eq!(read_probe("", Backend::Cuda), None);
        assert_eq!(read_probe("builtin: Vulkan: Some Card\n", Backend::Cuda), None);
    }

    #[test]
    fn each_engine_takes_the_weights_nearest_to_it() {
        let (own, theirs) = (PathBuf::from("vdvlt/model/weights.dvlt"), PathBuf::from("engine/model/weights.dvlt"));
        let mut t = Tools { weights_own: Some(own.clone()), weights_engine: Some(theirs.clone()), ..Tools::default() };
        for inside in [Backend::Builtin, Backend::Cuda] {
            t.choose(inside);
            assert_eq!(t.weights.as_ref(), Some(&own));
        }
        t.choose(Backend::External);
        assert_eq!(t.weights.as_ref(), Some(&theirs));
        t.weights_engine = None;
        t.choose(Backend::External);
        assert_eq!(t.weights.as_ref(), Some(&own), "one copy serves all");
    }
}

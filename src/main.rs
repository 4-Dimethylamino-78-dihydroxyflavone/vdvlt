//! vdvlt: photos in, point cloud and camera poses out. NVIDIA's DVLT as one
//! executable: the pipeline (this file), the model (src/engine) and every
//! export, with nothing else to install.
//!
//! stdout carries the answer (the output folder); everything else goes to
//! stderr with a `[vdvlt]` prefix. Exit 0 on success, 1 on any failure.
//! Every message is plain ASCII, so it reads the same in any console, with
//! any font and any code page.

macro_rules! say {
    ($($a:tt)*) => { eprintln!("[vdvlt] {}", format_args!($($a)*)) };
}

mod args;
mod cfg;
mod engine;
mod export;
mod fetch;
mod frames;
mod fsx;
mod img;
mod json;
mod m3;
mod plan;
mod ply;
mod pose;
mod post;
mod run;
mod scan;
mod sha256;
mod siblings;
mod stage;
mod tools;
mod weights;
mod win;

use plan::{Existing, Route};
use scan::Input;
use std::cell::Cell;
use std::ffi::OsString;
use std::io::{BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;
use tools::Backend;

fn main() -> ExitCode {
    // Started by a drop or a double-click: the window closes when we exit,
    // so wait for a key unless --yes says nobody is watching.
    let mut wait = win::owns_console();
    let code = match real_main(&mut wait) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            if !e.is_empty() {
                say!("error: {e}");
            }
            ExitCode::FAILURE
        }
    };
    if wait {
        eprint!("[vdvlt] press Enter to close ");
        let _ = std::io::stderr().flush();
        let _ = std::io::stdin().lock().read_line(&mut String::new());
    }
    code
}

fn os(s: impl Into<OsString>) -> OsString {
    s.into()
}

fn real_main(wait: &mut bool) -> Result<(), String> {
    // args() panics on an argument that is not Unicode; say so instead.
    let argv: Vec<String> = std::env::args_os()
        .skip(1)
        .map(|a| a.into_string().map_err(|a| format!("an argument is not valid Unicode: {}", a.to_string_lossy())))
        .collect::<Result<_, _>>()?;
    // The model stage: this same program, started again by the pipeline below.
    if argv.first().map(String::as_str) == Some("engine") {
        *wait = false;
        return engine::main(&argv[1..]);
    }
    let cli = args::parse(argv)?;
    if cli.yes {
        *wait = false;
    }
    if cli.no_fetch {
        fetch::turn_off();
        // The siblings a run starts may download too.
        std::env::set_var("V_NO_FETCH", "1");
    }
    if cli.help {
        print!("{}", args::USAGE);
        return Ok(());
    }
    if cli.version {
        println!("vdvlt {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    let exe = std::env::current_exe().map_err(|e| format!("cannot find my own path: {e}"))?;
    let exe_dir = exe.parent().unwrap_or(Path::new(".")).to_path_buf();
    if cli.init {
        let path = exe_dir.join("vdvlt.cfg");
        if path.exists() {
            return Err(format!("{} already exists; edit it or delete it first", path.display()));
        }
        fsx::write_text(&path, cfg::TEMPLATE)?;
        say!("wrote {}", path.display());
        return Ok(());
    }
    if cli.check {
        return engine::main(&["--check".to_string()]);
    }
    if let Some(src) = &cli.convert {
        println!("{}", weights::convert_local(&scan::absolute(src)?)?.display());
        return Ok(());
    }
    let have_input = cli.input.is_some() || !cli.images.is_empty();
    if !have_input && cli.post.is_none() && !cli.fetch {
        eprint!("{}", args::USAGE);
        return Err(String::new());
    }

    // Settings.
    let cfg_path = cfg::locate(cli.config.as_deref(), &exe_dir)?;
    let file = match &cfg_path {
        Some(p) => cfg::parse(&std::fs::read_to_string(p).map_err(|e| format!("cannot read {}: {e}", p.display()))?),
        None => cfg::File::new(),
    };
    let env = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    let mut s = cfg::merge(&cli, &file, &env)?;
    // A misspelt format is found now, not after the reconstruction.
    let want = post::parse_formats(s.formats.as_deref().unwrap_or(post::DEFAULT_FORMATS))?;

    if cli.fetch && !have_input && cli.post.is_none() {
        // Everything a run can come to need, unless the settings leave it out,
        // in this folder when it can be written to: also what this machine has
        // elsewhere, so that the folder can be copied to one with no network.
        let mut t = tools::locate(&s, &exe_dir)?;
        t.choose(s.backend.unwrap_or_default());
        let path = weights::gather(t.weights.as_deref())?;
        say!("weights: {}", path.display());
        if cfg!(windows) {
            for (name, on, here) in [("vsky", s.sky, t.vsky), ("vppisp", s.ppisp, t.vppisp), ("vfold", true, t.vfold)] {
                if on {
                    say!("{name}: {}", siblings::gather(name, here)?.display());
                }
            }
        } else {
            say!("the sibling tools are fetched on Windows only");
        }
        if path.starts_with(&exe_dir) {
            say!("this folder can be copied as it is to a machine with no network");
        } else {
            say!("this folder cannot be written to, so all of it is in the user's cache and not in the folder");
        }
        println!("{}", path.display());
        return Ok(());
    }

    if let Some(dir) = &cli.post {
        // Exports again from a finished run; no engine involved.
        let out = scan::absolute(dir)?;
        if !out.join("scene.ply").is_file() {
            return Err(format!("{} holds no finished run (no scene.ply in it)", out.display()));
        }
        // The camera exports pair each pose with its photo. A colour-corrected
        // run used corrected, upright copies that are gone with the working
        // folder; the original photos would be the wrong partners.
        if !have_input && out.join("ppisp.json").is_file() && want.iter().any(|f| *f == "colmap" || *f == "transforms") {
            return Err(format!(
                "{} was colour-corrected (--ppisp) and its corrected frames were not kept, so colmap and transforms cannot be written again from it. Other formats can (-f glb,las,...). For the camera exports, run again with --keep-prep, or name the corrected frames: vdvlt <frames> --post <output>",
                out.display()
            ));
        }
        let images = if have_input {
            Some(frames::resolve(&scan::classify(cli.input.as_deref(), &cli.images)?)?)
        } else {
            match frames::from_list(&out.join("frames.txt")) {
                Ok(v) => Some(v),
                Err(e) => {
                    say!("note: the source frames are not known ({e}): camera exports will assume the working resolution");
                    None
                }
            }
        };
        post::run(&post::Job { out: &out, images: images.as_deref(), formats: s.formats.as_deref() })?;
        println!("{}", out.display());
        return Ok(());
    }

    // What we were given and where it goes.
    let input = scan::classify(cli.input.as_deref(), &cli.images)?;
    let all = frames::resolve(&input)?;
    let count = all.len();
    if count == 0 {
        return Err(match &input {
            Input::Dir(d) => format!("no jpg, jpeg or png directly in {}{}", d.display(), scan::empty_dir_hint(d)),
            Input::List(l) => format!("{} lists no images", l.display()),
            Input::Files(_) => "no images given".into(),
        });
    }
    // Look at the machine, then choose the engine: the same file has to run
    // on whatever computer it is carried to. CUDA comes first wherever the
    // CUDA engine inside finds a card it can use, so it is asked first,
    // unless the choice was taken away by name or by an engine's path.
    let smi = tools::vram_mib();
    let mut t = tools::locate(&s, &exe_dir)?;
    let nvidia = smi.is_some() && !cfg!(target_os = "macos");
    let auto = s.backend.is_none() && s.engine.is_none();
    let cuda = (s.engine.is_none() && s.backend != Some(Backend::Builtin)).then(|| tools::probe(&exe, Backend::Cuda, s.tensor_cores));
    let seen = tools::Seen { nvidia, cuda: matches!(cuda, Some(Ok(_))) };
    let (backend, backend_why) = tools::pick(s.backend, s.engine.is_some(), seen);
    t.choose(backend);
    // An NVIDIA machine on the backup is told why.
    let cuda_gap = match (&cuda, backend) {
        (Some(Err(why)), Backend::Builtin) if nvidia => Some(why.clone()),
        _ => None,
    };
    t.card = match backend {
        Backend::Cuda => cuda,
        Backend::Builtin => Some(tools::probe(&exe, Backend::Builtin, s.tensor_cores)),
        Backend::External => None,
    };
    // Only a separate engine is limited to short names of plain letters.
    let narrow = backend == Backend::External;
    let (vram, vram_note) = match &cli.vram {
        Some(v) => (v.parse::<i64>().map_err(|_| format!("--vram must be a whole number of MiB, got: {v}"))?, " (--vram)".to_string()),
        None => match smi {
            // Plan for what is free now, not for the size on the box: another
            // program holding half the card would otherwise end the run with
            // an out-of-memory error ten minutes in. About 1 GiB of use is
            // what an idle desktop holds, and the limits were tuned with it.
            Some((total, free)) if free + 1024 < total => (free + 1024, format!(" usable of {total} (other programs hold {} MiB)", total - free)),
            Some((total, _)) => (total, String::new()),
            None if backend != Backend::Builtin => (16_384, " (assumed: nvidia-smi did not answer)".to_string()),
            // Any card at all: guess low, and say that it is a guess.
            None => (8_192, " (assumed: this card's memory is not known; pass --vram <MiB>)".to_string()),
        },
    };
    let limits = plan::limits(vram);
    let route = plan::route(count, &limits, s.fold);
    let interactive = !cli.yes && std::io::stdin().is_terminal() && std::io::stderr().is_terminal();

    let explicit = cli.out.is_some();
    let mut out = match &cli.out {
        Some(o) => scan::absolute(o)?,
        None => {
            let in_image_folder = matches!(&input, Input::List(l) if l.parent().map(scan::dir_has_images).unwrap_or(false));
            plan::default_output(&input, in_image_folder)
        }
    };
    if out.is_file() {
        return Err(format!(
            "the output {} is a file, not a folder{}",
            out.display(),
            if cli.out_positional { ". A folder and loose files cannot be given together: give the folder alone, or the photos alone" } else { "" }
        ));
    }
    if cli.out_positional && scan::dir_has_images(&out) {
        // Two folders dropped at once: the second would silently become the output.
        return Err(format!(
            "{} holds photos, so it looks like a second input, not an output. Give one input at a time; to write into that folder on purpose, use -o",
            out.display()
        ));
    }
    let mut existing_note = None;
    if out.join("scene.ply").is_file() {
        match plan::on_existing_output(&out, explicit, interactive) {
            Existing::Reuse => existing_note = Some("already holds a run: it will be written over".to_string()),
            Existing::Sibling(p) => {
                existing_note = Some(format!("{} already holds a run: writing beside it", out.display()));
                out = p;
            }
            Existing::Refuse(why) => return Err(why),
        }
    }

    let fold = matches!(route, Route::Fold { .. });
    // What this run needs and this machine does not have yet is downloaded
    // now, and said so; a plan only says it. Not for a run that cannot go
    // ahead anyway: what stops it is told below.
    let stuck = matches!(route, Route::Refuse(_)) || matches!(t.card, Some(Err(_)));
    if !stuck {
        // With downloading turned off they are named after the plan, with all else that is missing.
        if t.weights.is_none() && fetch::allowed() {
            if !cli.plan {
                t.weights = Some(weights::fetch(cli.fetch || cli.yes)?);
            } else {
                say!("a run would first download the model weights ({})", weights::ABOUT);
                t.pending.push("weights");
            }
        }
        if fold {
            tools::bring("vfold", &mut t.vfold, &mut t.pending, true, cli.plan)?;
        }
        if s.sky {
            s.sky = tools::bring("vsky", &mut t.vsky, &mut t.pending, !s.sky_auto, cli.plan)?;
        }
        // Photos shot at one exposure leave vppisp nothing to do: not worth a download.
        if s.ppisp {
            s.ppisp = !(s.ppisp_auto && t.vppisp.is_none() && one_exposure(&all)) && tools::bring("vppisp", &mut t.vppisp, &mut t.pending, !s.ppisp_auto, cli.plan)?;
        }
    } else {
        s.sky &= !s.sky_auto || t.vsky.is_some();
        s.ppisp &= !s.ppisp_auto || t.vppisp.is_some();
    }
    // One that nobody asked for and that crashes as it starts is done without.
    s.sky &= !s.sky_auto || tools::fit("vsky", &t.vsky);
    s.ppisp &= !s.ppisp_auto || tools::fit("vppisp", &t.vppisp);
    let why_stage = stage::why_stage(&all, s.sky || s.ppisp, narrow);
    // vfold reads a folder. A plain folder is handed over as it is; a list,
    // loose files or odd names go through numbered links.
    let folder = match &input {
        Input::Dir(d) if why_stage.is_none() => Some(d.as_path()),
        _ => None,
    };
    let staged = why_stage.is_some() || (fold && folder.is_none());

    // The plan, before anything runs.
    let kind = match &input {
        Input::Dir(_) => "folder",
        Input::List(_) => "list",
        Input::Files(_) => "image files",
    };
    let shown = match &input {
        Input::Dir(p) | Input::List(p) => p.display().to_string(),
        Input::Files(v) => format!("{} ...", v[0].display()),
    };
    let show = |p: &Option<PathBuf>| p.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| "not here yet".into());
    let formats = s.formats.as_deref().unwrap_or(post::DEFAULT_FORMATS);
    say!("input    {shown}  ({count} images, {kind})");
    if let Some(why) = &why_stage {
        say!("         {why}: they are linked under plain names for the run (no copies, the originals are untouched)");
    }
    say!("output   {}", out.display());
    if let Some(n) = &existing_note {
        say!("         {n}");
    }
    if narrow && !stage::plain_dir(&out) {
        say!("         the engine given with --engine cannot write to this path (letters outside ASCII, or very long): it works in a plain folder and the result is moved here");
    }
    say!(
        "settings conf {}, loop_steps {}, formats {formats}, sky {}, ppisp {}{}",
        s.conf,
        s.k,
        if s.sky { "on" } else { "off" },
        if s.ppisp { "on" } else { "off" },
        if s.preset { "  (-d preset)" } else { "" }
    );
    say!(
        "gpu      {vram} MiB{vram_note}: 504 px to {} frames, 448 to {}, 392 to {}, 336 to {}",
        limits.n504, limits.n448, limits.n392, limits.nmax
    );
    match &route {
        Route::Direct { size } => say!("route    one pass at {size} px"),
        Route::Fold { keep, size } => {
            say!("route    {count} frames are more than one pass holds ({}): vfold picks the {keep} views", limits.nmax);
            say!("         that cover the set best, then one pass at {size} px (--fold changes the number)");
        }
        Route::Refuse(_) => {}
    }
    say!("backend  {} ({backend_why})", backend.name());
    if let Some(gap) = &cuda_gap {
        say!("         CUDA is the faster one on an NVIDIA card, and is not used here: {gap}");
    }
    match (backend, &t.card) {
        (Backend::External, _) => say!("engine   {}", show(&t.engine)),
        (_, Some(Ok(card))) => say!("engine   inside vdvlt, on {card}"),
        (_, _) => say!("engine   inside vdvlt: no card it can use"),
    }
    say!("weights  {}", show(&t.weights));
    for (on, name, path) in [(fold, "vfold   ", &t.vfold), (s.sky, "vsky    ", &t.vsky), (s.ppisp, "vppisp  ", &t.vppisp)] {
        if on {
            say!("{name} {}", show(path));
            let fetched = t.pending.contains(&name.trim_end()).then(|| siblings::would(name.trim_end()).ok()).flatten().map(|w| w.0);
            if path.as_ref().or(fetched.as_ref()).is_some_and(|p| siblings::on_cpu(p)) {
                say!("         {}", siblings::ON_CPU);
            }
        }
    }
    say!("config   {}", cfg_path.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| "none (built-in defaults; vdvlt --init writes one)".into()));
    if s.k > 16 {
        say!("warning  loop_steps {} is past the trained range 8-16: poses get worse beyond 16", s.k);
    }

    if let Route::Refuse(why) = &route {
        return Err(why.clone());
    }
    let missing = tools::missing(&t, &route, &s);
    if !missing.is_empty() {
        for m in &missing {
            say!("missing  {m}");
        }
        return Err(format!("{} thing(s) missing; nothing was run", missing.len()));
    }
    if cli.plan {
        println!("{}", out.display());
        return Ok(());
    }
    if interactive {
        eprint!("[vdvlt] Enter to run, q then Enter to quit: ");
        let _ = std::io::stderr().flush();
        let mut line = String::new();
        let _ = std::io::stdin().lock().read_line(&mut line);
        if line.trim().eq_ignore_ascii_case("q") {
            return Err("cancelled".into());
        }
    }

    // Run.
    let t0 = Instant::now();
    std::fs::create_dir_all(&out).map_err(|e| format!("cannot create the output folder {}: {}", out.display(), fsx::explain(&e)))?;
    let header = format!(
        "input   {shown} ({count} images)\noutput  {}\nconf {}  loop_steps {}  formats {formats}  sky {}  ppisp {}  vram {vram} MiB  backend {}",
        out.display(),
        s.conf,
        s.k,
        s.sky,
        s.ppisp,
        backend.name()
    );
    let mut r = run::Runner::new(&out, &header)?;
    r.path_prefix = t.cublas_dir.clone();
    let (work, stand_in) = stage::work_dir(&out, narrow)?;
    std::fs::create_dir_all(&work).map_err(|e| format!("cannot create the working folder {}: {}", work.display(), fsx::explain(&e)))?;

    let job = Job { all: &all, folder, staged, route: &route, limits: &limits, s: &s, t: &t, out: &out, work: &work, stand_in, me: &exe, backend: Cell::new(backend), auto };
    if let Err(e) = pipeline(&job, &mut r) {
        r.note(&format!("\nFAILED: {e}"));
        say!("the working folder is kept for a look: {}", work.display());
        return Err(e);
    }
    if s.keep_prep {
        say!("working folder kept: {}", work.display());
    } else {
        let _ = std::fs::remove_dir_all(&work);
    }

    let secs = t0.elapsed().as_secs_f32();
    r.note(&format!("\ndone in {secs:.1} s"));
    say!("done in {secs:.1} s");
    println!("{}", out.display());
    Ok(())
}

struct Job<'a> {
    all: &'a [PathBuf],
    /// The input folder, when vfold can read it directly.
    folder: Option<&'a Path>,
    /// Frames are handed over as numbered links, not under their own names.
    staged: bool,
    route: &'a Route,
    limits: &'a plan::Limits,
    s: &'a cfg::Settings,
    t: &'a tools::Tools,
    out: &'a Path,
    work: &'a Path,
    stand_in: bool,
    /// This executable: the engine inside it is started as `<me> engine ...`.
    me: &'a Path,
    /// The engine in use. A run that chose CUDA by itself moves to the
    /// engine for any card if CUDA turns out not to work here.
    backend: Cell<Backend>,
    /// The backend was left to vdvlt.
    auto: bool,
}

/// The model stage, stepping down the resolution ladder when the card runs
/// out of memory after all (another program took some since the plan was
/// made). Every engine takes the same arguments; the ones inside vdvlt are
/// this executable started again with `engine --backend <name>` in front.
fn engine(j: &Job, r: &mut run::Runner, label: &str, into: &Path, conf: &str, size: &mut u32, list: &Path) -> Result<(), String> {
    std::fs::create_dir_all(into).map_err(|e| format!("cannot create {}: {}", into.display(), fsx::explain(&e)))?;
    let all_weights = j.t.weights.as_deref().unwrap();
    loop {
        let backend = j.backend.get();
        let own = backend != Backend::External;
        let (exe, home) = if own { (j.me, None) } else { (j.t.engine.as_deref().unwrap(), j.t.home.as_deref()) };
        let mut a = Vec::new();
        if own {
            a.extend([os("engine"), os("--backend"), os(backend.word())]);
            if !j.s.tensor_cores {
                a.push(os("--no-tensor-cores"));
            }
        }
        let weights = if own { all_weights.to_path_buf() } else { tools::engine_weights_arg(all_weights, home).unwrap() };
        a.extend([os("-b"), os("-w"), os(&weights), os("-o"), os(into), os("-c"), os(conf), os("-s"), os(size.to_string()), os("-k"), os(j.s.k.to_string()), os(list)]);
        let Err(e) = r.stage(label, exe, &a, home) else {
            return Ok(());
        };
        if !out_of_memory(&r.last_stderr) {
            // The card opened and took the kernels when the plan was made; a
            // driver that then refuses a step is found only by running.
            if backend == Backend::Cuda && j.auto {
                say!("the CUDA engine did not finish on this machine: going on with the engine for any card");
                r.note("the CUDA engine failed: going on with the engine for any card");
                j.backend.set(Backend::Builtin);
                continue;
            }
            return Err(e);
        }
        match plan::smaller(*size) {
            Some(next) => {
                say!("the card ran out of memory at {size} px: trying again at {next} px");
                r.note(&format!("out of memory at {size} px: retrying at {next} px"));
                *size = next;
            }
            None => return Err(format!("{e}: the card ran out of memory even at 336 px. Close other programs that use the GPU, or give fewer frames")),
        }
    }
}

/// A separate dvlt.cu engine says the card is full in three ways: CUDA's own
/// error string, its arena refusing to start, and its arena running over.
/// The engines inside vdvlt say "out of memory" (src/engine/wg.rs,
/// src/engine/cuda.rs). All mean the same thing: fewer pixels.
fn out_of_memory(stderr: &str) -> bool {
    let s = stderr.to_ascii_lowercase();
    ["out of memory", "arena overflow", "arena: could not allocate"].iter().any(|m| s.contains(m))
}

/// The frames a brick wrote, checked: same count, and (`narrow`: a separate
/// engine runs) names that engine can open.
fn brick_frames(dir: &Path, who: &str, want: usize, narrow: bool) -> Result<PathBuf, String> {
    let list = dir.join("images.txt");
    let v = frames::from_list(&list).map_err(|e| format!("{who} did not leave a usable images.txt: {e}"))?;
    if v.len() != want {
        return Err(format!("{who} returned {} frames for {want}: poses pair with frames by position, so the run stops here", v.len()));
    }
    if let Some(bad) = v.iter().find(|p| narrow && !stage::plain(p)) {
        return Err(format!("{who} wrote a frame the engine given with --engine cannot open: {}", bad.display()));
    }
    Ok(list)
}

/// Whether EXIF says every photo had the same shutter, aperture and ISO.
/// Photos that do not say (video frames, PNGs) are taken to differ.
fn one_exposure(photos: &[PathBuf]) -> bool {
    let (mut lo, mut hi) = (f32::MAX, f32::MIN);
    for p in photos {
        let Some(ev) = img::exposure(p) else { return false };
        (lo, hi) = (lo.min(ev), hi.max(ev));
    }
    hi - lo < 0.05
}

fn pipeline(j: &Job, r: &mut run::Runner) -> Result<(), String> {
    let (s, t, out, work) = (j.s, j.t, j.out, j.work);
    // Decided before the first stage: a later move to the other engine keeps the plain names.
    let narrow = j.backend.get() == Backend::External;
    let linked = work.join("frames");
    let mut current: Vec<PathBuf> = if j.staged { stage::link_frames(j.all, &linked)? } else { j.all.to_vec() };
    let mut size = match j.route {
        Route::Direct { size } | Route::Fold { size, .. } => *size,
        Route::Refuse(_) => unreachable!(),
    };
    if let Route::Fold { keep, .. } = j.route {
        let list = work.join("fold.txt");
        let a = [os(j.folder.unwrap_or(&linked)), os("-k"), os(keep.to_string()), os("--out"), os(&list), os("--json"), os(out.join("vfold.json"))];
        r.stage("choosing the views that cover the set best (vfold)", t.vfold.as_deref().unwrap(), &a, None)?;
        current = frames::from_list(&list).map_err(|e| format!("vfold did not leave a usable list: {e}"))?;
        if let Some(odd) = current.iter().find(|p| !j.staged && !j.all.contains(p)) {
            return Err(format!("vfold chose {}, which is not one of the frames vdvlt counted", odd.display()));
        }
        if current.len() < 2 {
            return Err(format!("vfold kept {} frame(s): too few to reconstruct (its report is vfold.json in the output folder)", current.len()));
        }
        size = plan::size_for(current.len(), j.limits);
        say!("vfold kept {} of {} frames", current.len(), j.all.len());
    }

    // Which source file each pose belongs to: poses.json has no names.
    let used: Vec<PathBuf> = if j.staged {
        let index = |p: &PathBuf| p.file_stem().and_then(|s| s.to_str()).and_then(|s| s.parse::<usize>().ok()).and_then(|i| j.all.get(i));
        current.iter().map(|p| index(p).cloned().ok_or_else(|| format!("unexpected frame name from vfold: {}", p.display()))).collect::<Result<_, _>>()?
    } else {
        current.clone()
    };
    if let Err(e) = stage::write_list(&out.join("frames.txt"), &used) {
        say!("note: frames.txt (which photo each pose belongs to) was not written: {e}");
    }

    let list = work.join("frames.txt");
    stage::write_list(&list, &current)?;
    let n = current.len();
    // `imgs` is what the engine reconstructs from; `color` is what the camera
    // exports refer to: corrected but never keyed, because a trainer must not
    // learn a black sky.
    let mut imgs = list.clone();
    // Left to vdvlt, the colour step costs a second engine pass: not for photos
    // that were all exposed alike.
    let ppisp = s.ppisp && !(s.ppisp_auto && one_exposure(&used));
    if s.ppisp && !ppisp {
        say!("every photo was shot at one exposure: the colour step is left out (--ppisp runs it anyway)");
    }
    let mut color = used;
    let mut sky = s.sky;
    let mut evened_out = false;
    // A step nobody asked for by name costs itself when it fails, not the run.
    let done = |r: &mut run::Runner, auto: bool, name: &str, left: &str, got: Result<PathBuf, String>| match got {
        Ok(p) => Ok(Some(p)),
        Err(e) if auto => {
            say!("{name} did not do it ({e}): {left}");
            r.note(&format!("{name} failed: {left}"));
            Ok(None)
        }
        Err(e) => Err(e),
    };
    if ppisp {
        let mut pass1 = list.clone();
        if sky {
            let a = [os(&list), os("--masks"), os(work.join("masks")), os("--key"), os(work.join("keyed_raw"))];
            let got = r.stage("sky keying for the first pass (vsky)", t.vsky.as_deref().unwrap(), &a, None).and_then(|_| brick_frames(&work.join("keyed_raw"), "vsky", n, narrow));
            match done(r, s.sky_auto, "vsky", "the sky stays in", got)? {
                Some(keyed) => pass1 = keyed,
                None => sky = false,
            }
        }
        // The first pass only supplies correspondences, and vppisp
        // z-buffers this cloud: conf 0.1 keeps occluders whole.
        engine(j, r, "first pass for photometric calibration", &work.join("pass1"), "0.1", &mut size, &pass1)?;
        let a = [os(&list), os("--recon"), os(work.join("pass1")), os("--size"), os(size.to_string()), os("--out"), os(work.join("ppisp"))];
        let got = r.stage("photometric compensation (vppisp)", t.vppisp.as_deref().unwrap(), &a, None).and_then(|_| brick_frames(&work.join("ppisp"), "vppisp", n, narrow));
        if let Some(evened) = done(r, s.ppisp_auto, "vppisp", "colours stay as shot", got)? {
            imgs = evened;
            color = frames::from_list(&imgs)?;
            evened_out = true;
        }
    }
    if sky {
        let a = [os(&imgs), os("--masks"), os(work.join("masks")), os("--key"), os(work.join("keyed"))];
        let got = r.stage("sky keying (vsky)", t.vsky.as_deref().unwrap(), &a, None).and_then(|_| brick_frames(&work.join("keyed"), "vsky", n, narrow));
        match done(r, s.sky_auto, "vsky", "the sky stays in", got)? {
            Some(keyed) => imgs = keyed,
            None => sky = false,
        }
    }
    let into = if j.stand_in { work.join("out") } else { out.to_path_buf() };
    engine(j, r, "reconstruction", &into, &s.conf, &mut size, &imgs)?;
    if j.stand_in {
        fsx::move_into(&into, out)?;
    }
    if sky {
        let got = r.stage("sky strip (vsky)", t.vsky.as_deref().unwrap(), &[os("--strip"), os(out)], None).map(|_| out.to_path_buf());
        done(r, s.sky_auto, "vsky", "the painted-out sky stays in the cloud as black points", got)?;
    }
    post::run(&post::Job { out, images: Some(&color), formats: s.formats.as_deref() })?;

    // The working folder is scaffolding. ppisp.json (every fitted parameter,
    // a few KB) is the run's record.
    let fitted = work.join("ppisp").join("ppisp.json");
    if evened_out && fitted.is_file() {
        let _ = std::fs::copy(&fitted, out.join("ppisp.json"));
    } else {
        // A run without colour correction into a folder that had one: the old
        // record would describe frames this run never used.
        let _ = std::fs::remove_file(out.join("ppisp.json"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    /// The engine's words, copied from its source. If it rewords them, the
    /// step down to a smaller size stops working: this is where to look.
    #[test]
    fn the_engines_three_ways_of_saying_the_card_is_full() {
        for line in [
            "cuda error dvlt.cu:250: out of memory",
            "arena: cudaMalloc(13181255680) failed: out of memory",
            "arena: could not allocate 128 MB (90 MB free) - lower --img-size or use a gpu with more vram",
            "arena overflow: this alloc needs 900 MB but only 12 MB left (cap 12163 MB). fewer frames / lower --img-size, or more vram.",
        ] {
            assert!(super::out_of_memory(line), "{line}");
        }
        for line in ["", "cuda error dvlt.cu:99: invalid argument", "cannot open weights.dvlt", "note: arena capped to 12163 MB (ideal 12571, 12931 free)"] {
            assert!(!super::out_of_memory(line), "{line}");
        }
    }

    /// Console fonts and code pages differ between machines; ASCII is the
    /// only text that looks the same on all of them. Every source file, and
    /// so every message, stays ASCII.
    #[test]
    fn every_source_file_is_ascii() {
        fn walk(dir: &std::path::Path) {
            for e in std::fs::read_dir(dir).unwrap().flatten() {
                if e.path().is_dir() {
                    walk(&e.path());
                    continue;
                }
                let text = std::fs::read(e.path()).unwrap();
                let at = text.iter().position(|b| !b.is_ascii());
                assert!(at.is_none(), "{} has a non-ASCII byte at offset {}", e.path().display(), at.unwrap());
            }
        }
        walk(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src"));
    }
}

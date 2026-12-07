//! vdvlt: the dvlt engine as one command.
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
mod export;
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
mod stage;
mod tools;
mod weights;
mod win;

use plan::{Existing, Route};
use scan::Input;
use std::ffi::OsString;
use std::io::{BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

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
    let cli = args::parse(argv)?;
    if cli.yes {
        *wait = false;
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
    if let Some(src) = &cli.convert {
        println!("{}", weights::convert_local(&scan::absolute(src)?, &exe_dir)?.display());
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
    let s = cfg::merge(&cli, &file, &env)?;
    // A misspelt format is found now, not after the reconstruction.
    let want = post::parse_formats(s.formats.as_deref().unwrap_or(post::DEFAULT_FORMATS))?;

    if cli.fetch && !have_input && cli.post.is_none() {
        // Only the weights were asked for.
        let (backend, _) = tools::pick(s.backend, s.engine.as_deref(), tools::vram_mib().is_some(), cfg!(target_os = "macos"));
        let path = match tools::locate(&s, &exe_dir, backend)?.weights {
            Some(p) => {
                say!("the weights are already here: {}", p.display());
                p
            }
            None => weights::fetch(&exe_dir)?,
        };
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
    let smi = tools::vram_mib();
    let (backend, backend_why) = tools::pick(s.backend, s.engine.as_deref(), smi.is_some(), cfg!(target_os = "macos"));
    let (vram, vram_note) = match &cli.vram {
        Some(v) => (v.parse::<i64>().map_err(|_| format!("--vram must be a whole number of MiB, got: {v}"))?, " (--vram)".to_string()),
        None => match smi {
            // Plan for what is free now, not for the size on the box: another
            // program holding half the card would otherwise end the run with
            // an out-of-memory error ten minutes in. About 1 GiB of use is
            // what an idle desktop holds, and the limits were tuned with it.
            Some((total, free)) if free + 1024 < total => (free + 1024, format!(" usable of {total} (other programs hold {} MiB)", total - free)),
            Some((total, _)) => (total, String::new()),
            None if backend == tools::Backend::Cuda => (16_384, " (assumed: nvidia-smi did not answer)".to_string()),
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

    let mut t = tools::locate(&s, &exe_dir, backend)?;
    if t.weights.is_none() {
        // First run on this machine. Asked for, or offered to a person; never silently.
        let mut go = cli.fetch;
        if !go && interactive {
            say!("the model weights are not on this machine yet ({})", weights::ABOUT);
            eprint!("[vdvlt] Enter to download them now, q then Enter to skip: ");
            let _ = std::io::stderr().flush();
            let mut line = String::new();
            let _ = std::io::stdin().lock().read_line(&mut line);
            go = !line.trim().eq_ignore_ascii_case("q");
        }
        if go {
            weights::fetch(&exe_dir)?;
            t = tools::locate(&s, &exe_dir, backend)?;
        }
    }
    let fold = matches!(route, Route::Fold { .. });
    let why_stage = stage::why_stage(&all, s.sky || s.ppisp);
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
    let show = |p: &Option<PathBuf>| p.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| "not found".into());
    let formats = s.formats.as_deref().unwrap_or(post::DEFAULT_FORMATS);
    say!("input    {shown}  ({count} images, {kind})");
    if let Some(why) = &why_stage {
        say!("         {why}: they are linked under plain names for the run (no copies, the originals are untouched)");
    }
    say!("output   {}", out.display());
    if let Some(n) = &existing_note {
        say!("         {n}");
    }
    if !stage::plain_dir(&out) {
        say!("         the engine cannot write to this path (letters outside ASCII, or very long): it works in a plain folder and the result is moved here");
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
    say!("engine   {}", show(&t.engine));
    say!("weights  {}", show(&t.weights));
    for (on, name, path) in [(fold, "vfold   ", &t.vfold), (s.sky, "vsky    ", &t.vsky), (s.ppisp, "vppisp  ", &t.vppisp)] {
        if on {
            say!("{name} {}", show(path));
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
    let (work, stand_in) = stage::work_dir(&out)?;
    std::fs::create_dir_all(&work).map_err(|e| format!("cannot create the working folder {}: {}", work.display(), fsx::explain(&e)))?;

    let job = Job { all: &all, folder, staged, route: &route, limits: &limits, s: &s, t: &t, out: &out, work: &work, stand_in };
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
}

/// The engine, stepping down the resolution ladder when the card runs out of
/// memory after all (another program took some since the plan was made).
fn engine(j: &Job, r: &mut run::Runner, label: &str, into: &Path, conf: &str, size: &mut u32, list: &Path) -> Result<(), String> {
    let (exe, home) = (j.t.engine.as_deref().unwrap(), j.t.home.as_deref());
    let weights = tools::engine_weights_arg(j.t.weights.as_deref().unwrap(), home).unwrap();
    std::fs::create_dir_all(into).map_err(|e| format!("cannot create {}: {}", into.display(), fsx::explain(&e)))?;
    loop {
        let a = [os("-b"), os("-w"), os(&weights), os("-o"), os(into), os("-c"), os(conf), os("-s"), os(size.to_string()), os("-k"), os(j.s.k.to_string()), os(list)];
        let Err(e) = r.stage(label, exe, &a, home) else {
            return Ok(());
        };
        if !out_of_memory(&r.last_stderr) {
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

/// The engine says the card is full in three ways: CUDA's own error string,
/// its arena refusing to start, and its arena running over (include/arena.h,
/// include/cuda_util.h). All three mean the same thing: fewer pixels.
fn out_of_memory(stderr: &str) -> bool {
    let s = stderr.to_ascii_lowercase();
    ["out of memory", "arena overflow", "arena: could not allocate"].iter().any(|m| s.contains(m))
}

/// The frames a brick wrote, checked: same count, and names the engine can open.
fn brick_frames(dir: &Path, who: &str, want: usize) -> Result<PathBuf, String> {
    let list = dir.join("images.txt");
    let v = frames::from_list(&list).map_err(|e| format!("{who} did not leave a usable images.txt: {e}"))?;
    if v.len() != want {
        return Err(format!("{who} returned {} frames for {want}: poses pair with frames by position, so the run stops here", v.len()));
    }
    if let Some(bad) = v.iter().find(|p| !stage::plain(p)) {
        return Err(format!("{who} wrote a frame the engine cannot open: {}", bad.display()));
    }
    Ok(list)
}

fn pipeline(j: &Job, r: &mut run::Runner) -> Result<(), String> {
    let (s, t, out, work) = (j.s, j.t, j.out, j.work);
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
    let mut color = used;
    if s.ppisp {
        let mut pass1 = list.clone();
        if s.sky {
            let a = [os(&list), os("--masks"), os(work.join("masks")), os("--key"), os(work.join("keyed_raw"))];
            r.stage("sky keying for the first pass (vsky)", t.vsky.as_deref().unwrap(), &a, None)?;
            pass1 = brick_frames(&work.join("keyed_raw"), "vsky", n)?;
        }
        // The first pass only supplies correspondences, and vppisp
        // z-buffers this cloud: conf 0.1 keeps occluders whole.
        engine(j, r, "first pass for photometric calibration", &work.join("pass1"), "0.1", &mut size, &pass1)?;
        let a = [os(&list), os("--recon"), os(work.join("pass1")), os("--size"), os(size.to_string()), os("--out"), os(work.join("ppisp"))];
        r.stage("photometric compensation (vppisp)", t.vppisp.as_deref().unwrap(), &a, None)?;
        imgs = brick_frames(&work.join("ppisp"), "vppisp", n)?;
        color = frames::from_list(&imgs)?;
    }
    if s.sky {
        let a = [os(&imgs), os("--masks"), os(work.join("masks")), os("--key"), os(work.join("keyed"))];
        r.stage("sky keying (vsky)", t.vsky.as_deref().unwrap(), &a, None)?;
        imgs = brick_frames(&work.join("keyed"), "vsky", n)?;
    }
    let into = if j.stand_in { work.join("out") } else { out.to_path_buf() };
    engine(j, r, "reconstruction", &into, &s.conf, &mut size, &imgs)?;
    if j.stand_in {
        fsx::move_into(&into, out)?;
    }
    if s.sky {
        r.stage("sky strip (vsky)", t.vsky.as_deref().unwrap(), &[os("--strip"), os(out)], None)?;
    }
    post::run(&post::Job { out, images: Some(&color), formats: s.formats.as_deref() })?;

    // The working folder is scaffolding. ppisp.json (every fitted parameter,
    // a few KB) is the run's record.
    let fitted = work.join("ppisp").join("ppisp.json");
    if fitted.is_file() {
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
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            let text = std::fs::read(e.path()).unwrap();
            let at = text.iter().position(|b| !b.is_ascii());
            assert!(at.is_none(), "{} has a non-ASCII byte at offset {}", e.path().display(), at.unwrap());
        }
    }
}

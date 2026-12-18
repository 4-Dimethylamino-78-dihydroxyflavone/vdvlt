//! The engine: NVIDIA's DVLT on a graphics card, two ways. Through wgpu, as
//! compute shaders on Vulkan, DirectX 12 or Metal, for any make of card; and
//! through the CUDA driver, for NVIDIA cards, where it is several times
//! quicker. The model is written once (encoder.rs, looped.rs, heads.rs over
//! ops.rs); gpu.rs is where the two ways part. The shaders are dvlt-vk's,
//! which is a port of yassa9's dvlt.cu; the CUDA kernels are their twins,
//! kernels/engine.cu; photo.rs is the one part dvlt-vk does not have.
//!
//! vdvlt starts this as a stage of its own (`vdvlt engine ...`): the same
//! executable, a second process. So a fault on the card ends a stage and not
//! the run, the card is empty again before the next tool wants it, and the
//! stage can be repeated by hand from run.txt like every other.
//!
//! The command is the one docs/BACKEND.md asks of any engine, so this and
//! a separate `dvlt` binary are driven the same way.

mod check;
mod cuda;
mod driver;
mod encoder;
mod gpu;
mod heads;
mod looped;
mod ops;
mod out;
mod photo;
mod pose;
mod weights;
mod wg;

use gpu::{Gpu, Way};
use ops::{End, Ops};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const USAGE: &str = "\
vdvlt engine - the model alone: photos in, scene.ply and poses.json out

USAGE
  vdvlt engine [options] <list.txt | image...>
  vdvlt engine --probe            say which backends can use this machine's GPU, one
                                  line each, the one that would be taken first
  vdvlt engine --check            run every kernel against the same maths on the CPU,
                                  on every backend that has a card here
  vdvlt engine --soak <seconds>   repeat the heavy kernels that long each and compare
                                  every result with the first

OPTIONS
  -w, --weights <path>    weights.dvlt (default model/weights.dvlt)
  -o, --output <dir>      where scene.ply and poses.json go (default out)
  -c, --conf <0-1>        drop this fraction of lowest-confidence points (default 0)
  -s, --img-size <N>      long side in pixels (default 504)
  -k, --loop-steps <N>    transformer iterations, 2 or more (default 12)
      --backend <name>    auto, cuda or builtin (default auto). cuda is the CUDA
                          driver: NVIDIA cards from the RTX 30 series on. builtin
                          is Vulkan, DirectX 12 or Metal: any card. auto takes
                          cuda where it has a card, else builtin
      --no-tensor-cores   plain arithmetic even where the card offers tensor cores
      --profile           print the GPU time of every kernel
  -b                      accepted and ignored (the CUDA engine's no-banner flag)
  -h, --help              this text

A list holds one photo per line; relative lines are taken from the list's folder.
When the card is full the last line on stderr contains \"out of memory\" and the exit code is 1.
";

#[derive(Default)]
struct Cli {
    photos: Vec<PathBuf>,
    weights: Option<PathBuf>,
    out: Option<PathBuf>,
    conf: f32,
    size: Option<usize>,
    steps: Option<usize>,
    /// None: left to the machine.
    backend: Option<Way>,
    plain: bool,
    profile: bool,
    probe: bool,
    check: bool,
    soak: Option<f64>,
    help: bool,
}

fn parse(args: &[String]) -> Result<Cli, String> {
    let mut c = Cli::default();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = || it.next().ok_or_else(|| format!("{a} needs a value"));
        match a.as_str() {
            "-h" | "--help" => c.help = true,
            "-b" | "--no-banner" => {}
            "--probe" => c.probe = true,
            "--check" => c.check = true,
            "--soak" => c.soak = Some(value()?.parse().ok().filter(|s| *s > 0.0).ok_or("--soak wants a number of seconds")?),
            "--backend" => {
                c.backend = match value()?.to_ascii_lowercase().as_str() {
                    "auto" => None,
                    "cuda" => Some(Way::Cuda),
                    "builtin" | "built-in" | "vulkan" => Some(Way::Wgpu),
                    other => return Err(format!("--backend must be auto, cuda or builtin, got: \"{other}\"")),
                }
            }
            "--no-tensor-cores" => c.plain = true,
            "--profile" => c.profile = true,
            "-w" | "--weights" => c.weights = Some(PathBuf::from(value()?)),
            "-o" | "--output" => c.out = Some(PathBuf::from(value()?)),
            "-c" | "--conf" => c.conf = value()?.parse().ok().filter(|d| (0.0..=1.0).contains(d)).ok_or("-c wants a share from 0 to 1")?,
            "-s" | "--img-size" => c.size = Some(value()?.parse().ok().filter(|s| (weights::PATCH..=4096).contains(s)).ok_or("-s wants the long side in pixels")?),
            "-k" | "--loop-steps" => c.steps = Some(value()?.parse().ok().filter(|&k| (2..=64).contains(&k)).ok_or("-k wants a whole number, 2 to 64")?),
            _ if a.starts_with('-') && a.len() > 1 => return Err(format!("unknown engine option: {a}")),
            _ if a.to_ascii_lowercase().ends_with(".txt") => c.photos.extend(crate::frames::from_list(Path::new(a))?),
            _ => c.photos.push(PathBuf::from(a)),
        }
    }
    Ok(c)
}

/// `vdvlt engine ...`
pub fn main(args: &[String]) -> Result<(), String> {
    let c = parse(args)?;
    if c.help {
        print!("{USAGE}");
        return Ok(());
    }
    if c.probe {
        // One line per backend, the one `auto` takes first on top. vdvlt
        // reads these (tools::probe), and so can a person.
        let mut any = false;
        for &way in ways(c.backend) {
            match Gpu::open(way, false, !c.plain) {
                Ok(g) => {
                    any = true;
                    println!("{}: {}", way.word(), named(&g));
                }
                Err(e) => println!("{}: {NOT_USABLE}{e}", way.word()),
            }
        }
        return if any { Ok(()) } else { Err("no usable GPU".into()) };
    }
    if c.check || c.soak.is_some() {
        let (mut ok, mut ran) = (true, 0);
        for &way in ways(c.backend) {
            let g = match Gpu::open(way, false, !c.plain) {
                Ok(g) => g,
                Err(e) => {
                    say!("{}: not checked: {e}", way.word());
                    continue;
                }
            };
            ran += 1;
            println!("{}: {}", way.word(), named(&g));
            if c.check {
                let good = check::check(&g);
                println!("{}", if good { "all checks ok" } else { "CHECKS FAILED" });
                ok &= good;
            }
            if let Some(secs) = c.soak.filter(|_| ok) {
                let good = check::soak(&g, secs, "all");
                println!("{}", if good { "soak ok" } else { "SOAK FAILED" });
                ok &= good;
            }
        }
        if ran == 0 {
            return Err("no usable GPU".into());
        }
        return if ok { Ok(()) } else { Err("this card and driver do not compute what the model needs: try --no-tensor-cores, the other --backend, or another driver version".into()) };
    }
    if c.photos.len() < 2 {
        return Err(format!("{} photo(s) given: the model needs at least 2 (vdvlt engine --help)", c.photos.len()));
    }
    run(&c)
}

/// What follows a backend's word on a `--probe` line when it has no card.
pub const NOT_USABLE: &str = "not usable: ";

/// The backends to try, in the order they are tried. Left to the machine,
/// the CUDA driver comes first: it is the quicker one wherever it has a card
/// (docs/BACKEND.md has the numbers). wgpu is there for every other machine.
fn ways(want: Option<Way>) -> &'static [Way] {
    match want {
        Some(Way::Cuda) => &[Way::Cuda],
        Some(Way::Wgpu) => &[Way::Wgpu],
        None => &[Way::Cuda, Way::Wgpu],
    }
}

fn named(g: &Gpu) -> String {
    format!("{}{}", g.name, if g.tensor { ", tensor cores" } else { "" })
}

/// Open the first backend that has a card.
fn open(c: &Cli) -> Result<Gpu, String> {
    let mut why = Vec::new();
    for &way in ways(c.backend) {
        match Gpu::open(way, c.profile, !c.plain) {
            Ok(g) => return Ok(g),
            Err(e) => why.push(format!("{}: {e}", way.word())),
        }
    }
    Err(format!("no usable GPU ({})", why.join("; ")))
}

/// Photos in, point cloud and cameras out: every stage in turn.
fn run(c: &Cli) -> Result<(), String> {
    let (size, steps) = (c.size.unwrap_or(504), c.steps.unwrap_or(12));
    let wpath = c.weights.clone().unwrap_or_else(|| PathBuf::from("model").join(crate::weights::FILE));
    let out = c.out.clone().unwrap_or_else(|| PathBuf::from("out"));
    let o = encoder::Opts { round: true, gelu: End::GeluTanh };
    let t0 = Instant::now();

    // The photos are read on the other cores while the card is opened and
    // its kernels are made ready: neither waits for the other.
    let (frames, g) = std::thread::scope(|scope| {
        let reader = scope.spawn(|| photo::read(&c.photos, size));
        let g = open(c);
        (reader.join().unwrap_or_else(|_| Err("reading the photos stopped unexpectedly".into())), g)
    });
    let g = g?;
    let frames = frames?;
    let (s, h, w) = (frames.s, frames.h, frames.w);
    let (gh, gw) = (h / weights::PATCH, w / weights::PATCH);
    say!("{}", named(&g));
    say!("{s} photos at {w}x{h}, {steps} loop steps");

    let mut times: Vec<(&str, f64)> = vec![("photos and shaders", t0.elapsed().as_secs_f64())];
    let mut kernels: Vec<(&str, Vec<(&str, u64, f64)>)> = Vec::new();
    let mut t = Instant::now();
    let mut lap = |name: &'static str| {
        times.push((name, t.elapsed().as_secs_f64()));
        kernels.push((name, g.profile()));
        g.host();
        t = Instant::now();
    };

    let mut blob = weights::Blob::open(&wpath)?;
    let (enc_w, loop_w, head_w) = (weights::encoder(&mut blob)?, weights::looped(&mut blob)?, weights::heads(&mut blob)?);
    let ops = Ops::new(&g);
    lap("weights");

    let x = {
        let seq = encoder::encode(&g, &ops, &enc_w, &frames, o);
        g.read(&seq, 1); // wait for the card, so the time lands on the right line
        lap("encoder");
        let lp = looped::Loop::new(&g, &ops, loop_w, s, gh, gw, steps, o.round, o.gelu);
        let x = lp.start(&seq);
        for i in 0..steps {
            lp.block(&x, i, false);
            lp.block(&x, i, true);
        }
        g.read(&x, 1);
        x
    };
    lap("loop");

    let hd = heads::Heads::new(&g, &ops, head_w, s, gh, gw, o.round, o.gelu);
    let rays = hd.rays(&hd.ray_normed(&x), o.round);
    lap("ray head");
    let depth_out = hd.depth(&hd.depth_tokens(&x));
    lap("depth head");

    let sc = heads::finalize(&rays, &depth_out, s, h, w);
    let poses = pose::solve(&sc.rays, s, h, w);
    lap("points and poses");

    std::fs::create_dir_all(&out).map_err(|e| format!("cannot create {}: {}", out.display(), crate::fsx::explain(&e)))?;
    let mask = out::keep(&sc, c.conf);
    let kept = out::write_ply(&out.join("scene.ply"), &sc, &mask, &frames)?;
    out::write_poses(&out.join("poses.json"), &poses)?;
    lap("output");

    say!("{}", times.iter().map(|(name, secs)| format!("{name} {secs:.2} s")).collect::<Vec<_>>().join(", "));
    for (stage, list) in kernels.iter().filter(|k| !k.1.is_empty()) {
        say!("GPU time inside \"{stage}\" (every submission is waited for, so the stage itself runs slower):");
        for (name, n, secs) in list {
            say!("  {name:<14} {n:6} dispatches {:9.1} ms", secs * 1e3);
        }
    }
    say!("{kept} points ({:.0}% kept), {s} cameras, {:.2} s", 100.0 * kept as f64 / mask.len().max(1) as f64, t0.elapsed().as_secs_f64());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(s: &str) -> Result<Cli, String> {
        parse(&s.split_whitespace().map(String::from).collect::<Vec<_>>())
    }

    #[test]
    fn the_command_docs_backend_md_describes_parses() {
        let c = p("-b -w model/weights.dvlt -o out -c 0.5 -s 448 -k 16 a.jpg b.png").unwrap();
        assert_eq!((c.conf, c.size, c.steps, c.photos.len()), (0.5, Some(448), Some(16), 2));
        assert_eq!((c.weights.as_deref(), c.out.as_deref()), (Some(Path::new("model/weights.dvlt")), Some(Path::new("out"))));
        assert!(p("-h").unwrap().help && p("--probe --no-tensor-cores").unwrap().plain);
        assert_eq!(p("--backend cuda --check").unwrap().backend, Some(Way::Cuda));
        assert_eq!(p("--backend vulkan a.jpg b.jpg").unwrap().backend, Some(Way::Wgpu));
        assert_eq!(p("--backend auto --probe").unwrap().backend, None);
        // One loop step divides by zero in the model's own schedule.
        for bad in ["-k 1 a.jpg b.jpg", "-c 1.5 a.jpg b.jpg", "-s 3 a.jpg b.jpg", "--nope", "-o", "--soak 0", "--backend metal", "--backend"] {
            assert!(p(bad).is_err(), "{bad}");
        }
    }
}

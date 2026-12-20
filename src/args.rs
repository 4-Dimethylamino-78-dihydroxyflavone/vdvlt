//! Command line. Same grammar as reconstruct.bat, so existing invocations keep
//! working: `<input> [output] [conf] [loop_steps] [formats]`, flags anywhere.

pub const FORMATS: [&str; 9] =
    ["ply", "glb", "las", "xyz", "pcd", "npz", "colmap", "transforms", "all"];

pub const USAGE: &str = "\
vdvlt - photos in, point cloud and camera poses out

USAGE
  vdvlt <folder | list.txt | image...> [output] [conf] [loop_steps] [formats]
  vdvlt --post <output folder> [-f formats]      write exports again from a finished run
  vdvlt --fetch                                  gather all it can need beside it and exit
  vdvlt --check                                  test this card and driver against the CPU
  Drop a folder, a list or a set of photos on the executable to run with your defaults.

OPTIONS
  -o, --out <dir>         output folder (default: beside the input, <input>_out_dvlt)
  -c, --conf <0-1>        drop this fraction of lowest-confidence points (default 0.5)
  -k, --loop-steps <N>    transformer iterations, trained range 8-16 (default 16)
  -f, --formats <list>    ply,glb,las,xyz,pcd,npz,colmap,transforms or all
                          (default ply,glb,las,colmap,transforms)
      --sky / --no-sky    key the sky out before reconstruction and strip it after
      --ppisp / --no-ppisp  even out exposure and colour across frames first
                          Neither typed: each runs when its tool (vsky, vppisp) is
                          found or, on Windows, can be downloaded; the colour step
                          is left out for photos shot at one exposure. Typed
                          --sky / --ppisp need the tool.
      --keep-prep         keep the working folder instead of deleting it after a good run
  -d, --default           fill every option not typed from the preset.* keys in vdvlt.cfg
  -y, --yes               do not ask before running, do not wait at the end
      --plan              show what would run, and be downloaded first, and exit
      --backend <name>    auto, cuda or builtin. Both engines are inside vdvlt:
                          cuda for NVIDIA cards (RTX 30 series and later),
                          builtin for any card (Vulkan, DirectX 12, Metal).
                          Default auto: cuda first, wherever it finds a card
                          it can use; builtin as the backup everywhere else
      --no-tensor-cores   plain arithmetic even where the card offers tensor
                          cores (slower; for a faulty driver)
      --engine <path>     run a separate dvlt engine instead of the ones
                          inside (env VDVLT_ENGINE)
      --weights <path>    weights.dvlt               (env VDVLT_WEIGHTS)
      --fetch             make the folder vdvlt is in complete, and exit: weights.dvlt
                          (made from a 468 MB checkpoint) and the sibling tools are
                          put there, copied or downloaded, also where this machine
                          has them elsewhere. The folder then works on a machine
                          with no network. A run by itself downloads only what it
                          needs and finds nowhere; a person is asked before the
                          weights, unless --yes or --fetch is given
      --no-fetch          download nothing (env V_NO_FETCH=1). V_FETCH_FROM names a
                          folder or an address that holds the files instead
      --convert <file>    make weights.dvlt from a model.safetensors already on disk
      --fold <N>          past the one-pass limit, let vfold pick this many views (default 64)
      --vram <MiB>        plan for this much video memory instead of asking the card
      --config <path>     settings file (default: vdvlt.cfg beside the executable)
      --init              write a commented vdvlt.cfg beside the executable and exit
  -h, --help              this text
  -V, --version           version
  --                      everything after this is a path, even if it starts with -

vdvlt engine ... runs the model alone, as vdvlt itself does for that stage
(vdvlt engine --help). A folder that is called engine is given as ./engine.

A bare number is never the output folder: 0.3 is conf, 12 is loop_steps.
A bare format name (glb, or colmap,glb) is never the output folder either. Use -o for those.

OUTPUT
  stdout  the output folder, one line, on success
  stderr  everything else, prefixed [vdvlt]
  exit    0 on success, 1 on any failure
";

#[derive(Default, Debug, PartialEq)]
pub struct Cli {
    pub input: Option<String>,
    /// Image files given directly (several photos dropped on the executable).
    pub images: Vec<String>,
    pub out: Option<String>,
    pub conf: Option<String>,
    pub k: Option<String>,
    pub formats: Option<String>,
    pub sky: Option<bool>,
    pub ppisp: Option<bool>,
    pub keep_prep: bool,
    pub preset: bool,
    pub yes: bool,
    pub plan: bool,
    pub init: bool,
    pub fetch: bool,
    pub no_fetch: bool,
    /// A checkpoint on disk to make the weights from.
    pub convert: Option<String>,
    pub help: bool,
    pub version: bool,
    pub engine: Option<String>,
    pub backend: Option<String>,
    pub no_tensor_cores: bool,
    /// Test the card and its driver, and exit.
    pub check: bool,
    pub weights: Option<String>,
    pub fold: Option<String>,
    /// Re-export this finished output folder instead of reconstructing.
    pub post: Option<String>,
    /// The output came as a bare argument, not with -o.
    pub out_positional: bool,
    pub vram: Option<String>,
    pub config: Option<String>,
}

fn is_format_list(a: &str) -> bool {
    !a.is_empty() && a.split(',').all(|p| FORMATS.contains(&p.to_ascii_lowercase().as_str()))
}

fn is_number(a: &str) -> bool {
    a.chars().all(|c| c.is_ascii_digit() || c == '.') && a.chars().any(|c| c.is_ascii_digit())
}

pub fn is_image_name(a: &str) -> bool {
    let l = a.to_ascii_lowercase();
    l.ends_with(".jpg") || l.ends_with(".jpeg") || l.ends_with(".png")
}

fn add_formats(slot: &mut Option<String>, more: &str) {
    match slot {
        Some(s) if !s.is_empty() => {
            s.push(',');
            s.push_str(more);
        }
        _ => *slot = Some(more.to_string()),
    }
}

pub fn parse<I: IntoIterator<Item = String>>(args: I) -> Result<Cli, String> {
    let mut c = Cli::default();
    let mut it = args.into_iter();
    while let Some(arg) = it.next() {
        // --flag=value and -f=value are the same as --flag value.
        let (a, mut inline) = match arg.split_once('=') {
            Some((f, v)) if f.starts_with('-') && f.len() > 1 && f != "--" => (f.to_string(), Some(v.to_string())),
            _ => (arg, None),
        };
        let mut value = |flag: &str| -> Result<String, String> {
            if let Some(v) = inline.take() {
                return Ok(v);
            }
            let v = it.next().ok_or(format!("{flag} needs a value"))?;
            // `-o -y` is a forgotten value, not a folder called -y.
            if v.starts_with('-') && v.len() > 1 && !is_number(&v[1..]) {
                return Err(format!("{flag} needs a value, but {v} follows it (if {v} really is the value, write {flag}={v})"));
            }
            Ok(v)
        };
        match a.as_str() {
            "-h" | "--help" | "/?" => c.help = true,
            "-V" | "--version" => c.version = true,
            "-f" | "--formats" => add_formats(&mut c.formats, &value(&a)?),
            "-c" | "--conf" => c.conf = Some(value(&a)?),
            "-k" | "--loop-steps" => c.k = Some(value(&a)?),
            "-o" | "--out" => c.out = Some(value(&a)?),
            "--engine" => c.engine = Some(value(&a)?),
            "--backend" => c.backend = Some(value(&a)?),
            "--weights" => c.weights = Some(value(&a)?),
            "--fold" => c.fold = Some(value(&a)?),
            "--post" => c.post = Some(value(&a)?),
            "--vram" => c.vram = Some(value(&a)?),
            "--config" => c.config = Some(value(&a)?),
            "--sky" => c.sky = Some(true),
            "--no-sky" => c.sky = Some(false),
            "--ppisp" => c.ppisp = Some(true),
            "--no-ppisp" => c.ppisp = Some(false),
            "--keep-prep" => c.keep_prep = true,
            "-d" | "--default" => c.preset = true,
            "-y" | "--yes" => c.yes = true,
            "--plan" => c.plan = true,
            "--init" => c.init = true,
            "--fetch" => c.fetch = true,
            "--no-fetch" => c.no_fetch = true,
            "--check" => c.check = true,
            "--no-tensor-cores" => c.no_tensor_cores = true,
            "--convert" => c.convert = Some(value(&a)?),
            "--" => {
                for rest in it.by_ref() {
                    positional(&mut c, rest)?;
                }
            }
            _ if a.starts_with('-') && a.len() > 1 => {
                return Err(format!("unknown flag: {a} (run vdvlt --help; a path that starts with - goes after --)"));
            }
            _ => {
                positional(&mut c, a)?;
                continue;
            }
        }
        if inline.is_some() {
            return Err(format!("{a} takes no value"));
        }
    }
    if c.input.is_some() && !c.images.is_empty() {
        return Err("give either a folder, a list, or image files, not a mix".into());
    }
    Ok(c)
}

fn positional(c: &mut Cli, a: String) -> Result<(), String> {
    let have_input = c.input.is_some() || !c.images.is_empty();
    // PowerShell turns `-f colmap,glb` into two arguments, so a bare format
    // list joins the formats wherever it stands after the input or -f.
    if is_format_list(&a) && (have_input || c.formats.is_some()) {
        add_formats(&mut c.formats, &a);
        return Ok(());
    }
    // Several photos dropped at once arrive as several arguments.
    if is_image_name(&a) && c.input.is_none() {
        c.images.push(a);
        return Ok(());
    }
    if !have_input {
        c.input = Some(a);
        return Ok(());
    }
    if is_number(&a) {
        let is_conf = a.contains('.') || a == "0" || a == "1";
        if is_conf && c.conf.is_none() {
            c.conf = Some(a);
        } else if !is_conf && c.k.is_none() {
            c.k = Some(a);
        } else {
            return Err(format!(
                "unexpected number: {a} (conf and loop_steps are already set; a folder named like a number needs -o)"
            ));
        }
        return Ok(());
    }
    if c.out.is_none() {
        c.out = Some(a);
        c.out_positional = true;
        return Ok(());
    }
    Err(format!(
        "unexpected argument: {a} (one input and one output at a time; only jpg and png photos can be given several at once; conf and loop_steps are numbers)"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(s: &str) -> Result<Cli, String> {
        parse(s.split_whitespace().map(String::from))
    }

    #[test]
    fn positionals_fill_slots_left_to_right() {
        let c = p("scene out 0.2 12").unwrap();
        assert_eq!(c.input.as_deref(), Some("scene"));
        assert_eq!(c.out.as_deref(), Some("out"));
        assert_eq!(c.conf.as_deref(), Some("0.2"));
        assert_eq!(c.k.as_deref(), Some("12"));
    }

    #[test]
    fn a_bare_number_is_never_the_output() {
        let c = p("scene 0.3 12").unwrap();
        assert_eq!(c.out, None);
        assert_eq!(c.conf.as_deref(), Some("0.3"));
        assert_eq!(c.k.as_deref(), Some("12"));
        assert_eq!(p("scene 1").unwrap().conf.as_deref(), Some("1"));
        assert!(p("scene 0.3 0.4").is_err());
    }

    #[test]
    fn a_bare_format_list_joins_formats() {
        let c = p("scene -f colmap glb").unwrap();
        assert_eq!(c.formats.as_deref(), Some("colmap,glb"));
        assert_eq!(c.out, None);
        assert_eq!(p("scene all").unwrap().formats.as_deref(), Some("all"));
        // Before any input a format name is still the input.
        assert_eq!(p("glb").unwrap().input.as_deref(), Some("glb"));
    }

    #[test]
    fn flags_are_accepted_anywhere() {
        let c = p("--formats colmap,glb scene -c 0.1 out --sky -y").unwrap();
        assert_eq!(c.input.as_deref(), Some("scene"));
        assert_eq!(c.out.as_deref(), Some("out"));
        assert_eq!(c.conf.as_deref(), Some("0.1"));
        assert_eq!(c.sky, Some(true));
        assert!(c.yes);
        assert!(p("scene --nope").is_err());
        assert!(p("scene -o").is_err());
    }

    #[test]
    fn dropped_photos_become_an_image_set() {
        let c = p("a.JPG b.jpg c.png").unwrap();
        assert_eq!(c.images.len(), 3);
        assert_eq!(c.input, None);
        assert!(p("scene a.jpg").unwrap().out.as_deref() == Some("a.jpg"));
    }

    fn v(a: &[&str]) -> Result<Cli, String> {
        parse(a.iter().map(|s| s.to_string()))
    }

    #[test]
    fn flag_values_inline_missing_and_dashed() {
        let c = p("scene --out=o --conf=0.2 --formats=glb,las").unwrap();
        assert_eq!((c.out.as_deref(), c.conf.as_deref(), c.formats.as_deref()), (Some("o"), Some("0.2"), Some("glb,las")));
        assert!(!c.out_positional);
        // A path with = in it is not split; an = on a switch is refused.
        assert_eq!(p("a=b").unwrap().input.as_deref(), Some("a=b"));
        assert_eq!(v(&["scene", "-o", "x=1 (final)"]).unwrap().out.as_deref(), Some("x=1 (final)"));
        assert!(p("scene --sky=on").is_err());
        // A flag where a value belongs is a forgotten value.
        assert!(p("scene -o -y").unwrap_err().contains("needs a value"));
        assert!(p("scene --engine --plan").is_err());
        assert_eq!(p("scene --out=-odd").unwrap().out.as_deref(), Some("-odd"));
        assert_eq!(p("scene -o=-odd -c=0.1").unwrap().out.as_deref(), Some("-odd"));
        assert!(p("scene -y=1").is_err() && p("scene --=x").is_err() && p("scene -=x").is_err());
        assert_eq!(p("scene -c -0.5").unwrap().conf.as_deref(), Some("-0.5"), "left for validation to refuse");
        assert!(p("scene -o").is_err());
        assert!(p("scene --out=").unwrap().out.as_deref() == Some(""));
        assert!(v(&["/?"]).unwrap().help);
    }

    #[test]
    fn dashed_and_odd_paths() {
        let c = v(&["--", "-dash.jpg", "-b.png"]).unwrap();
        assert_eq!(c.images, ["-dash.jpg", "-b.png"]);
        let c = v(&["-y", "--", "-scene", "-out"]).unwrap();
        assert_eq!((c.input.as_deref(), c.out.as_deref(), c.plan, c.yes), (Some("-scene"), Some("-out"), false, true));
        assert!(v(&["--", "a", "b", "--plan"]).is_err(), "after -- everything is a path");
        assert!(v(&["-scene"]).unwrap_err().contains("--"));
        // Spaces, quotes-safe symbols and Unicode pass through untouched.
        let odd = "C:\\My Photos (2026) & co\\f\u{ea}te 100% #1";
        assert_eq!(v(&[odd]).unwrap().input.as_deref(), Some(odd));
        assert_eq!(v(&["12"]).unwrap().input.as_deref(), Some("12"), "the first path is the input even when it is a number");
        assert_eq!(v(&[""]).unwrap().input.as_deref(), Some(""));
    }

    #[test]
    fn several_things_dropped_at_once() {
        // Three folders: the third is refused instead of landing in a number's slot.
        assert!(p("a b c").unwrap_err().contains("one input"));
        let c = p("a b").unwrap();
        assert!(c.out_positional && c.out.as_deref() == Some("b"));
        // Photos then a folder, a folder then photos, photos and a list.
        assert_eq!(p("a.jpg b.jpg out").unwrap().out.as_deref(), Some("out"));
        assert!(p("a.jpg b.jpg out more").is_err());
        assert!(p("list.txt a.jpg b.jpg").is_err());
        assert!(p("a.jpg list.txt b.jpg").unwrap().images.len() == 2);
    }

    /// Any sequence of plausible arguments either parses or is refused with a
    /// message: never a panic, never a hang. 20,000 random command lines.
    #[test]
    fn random_command_lines_never_panic() {
        let pool = [
            "scene", "out", "a.jpg", "B.PNG", "list.txt", "0.3", "12", "0", "1", "1.5", "017", "1e3", ".", "..", "", " ", "-", "--", "---", "-o", "--out", "--out=x", "--out=", "-c", "-k", "-f", "--formats", "glb",
            "all", "colmap,glb", "glb,", ",", "-d", "-y", "--yes", "--plan", "--init", "--sky", "--no-sky", "--ppisp", "--fold", "--fold=9", "--post", "--vram", "--config", "--engine", "--weights", "-h", "-V", "--backend", "--backend=vulkan", "cuda", "--fetch", "--no-fetch", "--convert", "--check", "--no-tensor-cores", "engine",
            "/?", "--nope", "-x", "=", "--=", "--=x", "-=", "\"", "a\"b", "C:\\x\\", "f\u{ea}te", "\u{65e5}\u{672c}.jpg", "\u{1f600}", "-0.5", "-12", "9999999999999999999999", "0.0000000000000000001",
        ];
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut next = |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as usize
        };
        let (mut ok, mut refused) = (0, 0);
        for _ in 0..20_000 {
            let line: Vec<String> = (0..next(9)).map(|_| pool[next(pool.len())].to_string()).collect();
            match parse(line.clone()) {
                Ok(c) => {
                    ok += 1;
                    // What parses must also survive validation without panicking.
                    let _ = crate::cfg::merge(&c, &crate::cfg::File::new(), &|_| None);
                }
                Err(e) => {
                    refused += 1;
                    assert!(!e.is_empty(), "{line:?}");
                }
            }
        }
        assert!(ok > 1000 && refused > 1000, "{ok} parsed, {refused} refused");
    }
}

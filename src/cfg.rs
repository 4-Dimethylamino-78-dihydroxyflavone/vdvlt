//! Settings. Precedence: command line, then environment (tool paths only),
//! then the preset.* keys when -d is given, then vdvlt.cfg, then built-ins.

use crate::args::Cli;
use crate::tools::Backend;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub const TEMPLATE: &str = "\
# vdvlt settings. Lines are `key = value`; `#` starts a comment.
# Anything typed on the command line wins over this file.

# Fraction of lowest-confidence points to drop, 0-1. Lower keeps more of
# low-texture ground (water, shadow); higher removes more sky and haze.
conf = 0.5

# Transformer iterations. Trained range is 8-16; above 16 poses get worse.
loop_steps = 16

# Outputs: ply,glb,las,xyz,pcd,npz,colmap,transforms or all. The default is
# what the tools around vdvlt read; xyz, pcd and npz are large and optional.
formats = ply,glb,las,colmap,transforms

# Preparation steps: on, off or auto. auto uses vsky / vppisp when they are
# beside vdvlt or on PATH, and leaves the colour step (a second engine pass)
# out when every photo was shot at one exposure. on fails if the tool is missing.
sky = auto
ppisp = auto
keep_prep = off

# More frames than one pass can hold: vfold picks this many views that cover
# the set best, and those are reconstructed (needs vfold beside vdvlt or on PATH).
fold = 64

# The -d preset: used for every option you did not type when you pass -d.
preset.conf = 0.1
preset.loop_steps = 16
preset.formats = all
preset.sky = on
preset.ppisp = on

# Which engine runs the model: auto, cuda or builtin. Both are inside vdvlt:
# cuda for NVIDIA cards (RTX 30 series and later), builtin for any card
# (Vulkan, DirectX 12 or Metal). auto looks at the machine: cuda first,
# wherever it finds a card it can use; builtin as the backup everywhere else.
backend = auto

# Both engines use a card's tensor cores where they are offered. off makes
# them use plain arithmetic, several times slower: for a driver whose tensor
# cores give wrong results (vdvlt --check tells).
tensor_cores = on

# Tool locations. Leave commented to let vdvlt look beside itself and on PATH.
# engine names a separate dvlt engine to run instead of the ones inside.
# engine  = C:\\path\\to\\dvlt.exe
# weights = C:\\path\\to\\model\\weights.dvlt
# vsky    = C:\\path\\to\\vsky.exe
# vppisp  = C:\\path\\to\\vppisp.exe
# vfold   = C:\\path\\to\\vfold.exe
";

pub type File = BTreeMap<String, String>;

pub fn parse(text: &str) -> File {
    let mut m = File::new();
    for line in text.trim_start_matches('\u{feff}').lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = line.split_once('=') {
            m.insert(k.trim().to_ascii_lowercase(), v.trim().trim_matches('"').to_string());
        }
    }
    m
}

/// `--config`, else vdvlt.cfg beside the executable, else the user config folder.
pub fn locate(explicit: Option<&str>, exe_dir: &Path) -> Result<Option<PathBuf>, String> {
    if let Some(p) = explicit {
        let p = PathBuf::from(p);
        return if p.is_file() { Ok(Some(p)) } else { Err(format!("--config not found: {}", p.display())) };
    }
    let mut candidates = vec![exe_dir.join("vdvlt.cfg")];
    if let Some(d) = user_dir() {
        candidates.push(d.join("vdvlt.cfg"));
    }
    Ok(candidates.into_iter().find(|p| p.is_file()))
}

fn user_dir() -> Option<PathBuf> {
    let var = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    if cfg!(windows) {
        var("APPDATA").map(|d| d.join("vdvlt"))
    } else {
        var("XDG_CONFIG_HOME").or_else(|| var("HOME").map(|h| h.join(".config"))).map(|d| d.join("vdvlt"))
    }
}

fn truthy(v: &str) -> Result<bool, String> {
    match v.to_ascii_lowercase().as_str() {
        "1" | "on" | "true" | "yes" => Ok(true),
        "0" | "off" | "false" | "no" | "" => Ok(false),
        other => Err(format!("expected on or off, got: {other}")),
    }
}

#[derive(Debug)]
pub struct Settings {
    pub conf: String,
    pub k: u32,
    pub formats: Option<String>,
    pub sky: bool,
    pub ppisp: bool,
    /// The step was not asked for by name: it runs where it can and is worth it.
    pub sky_auto: bool,
    pub ppisp_auto: bool,
    pub keep_prep: bool,
    pub preset: bool,
    pub engine: Option<String>,
    /// None: decided by the machine (tools::pick).
    pub backend: Option<Backend>,
    /// The engine inside vdvlt may use tensor cores.
    pub tensor_cores: bool,
    pub weights: Option<String>,
    pub fold: usize,
    pub vsky: Option<String>,
    pub vppisp: Option<String>,
    pub vfold: Option<String>,
}

const PRESET: [(&str, &str); 5] =
    [("conf", "0.1"), ("loop_steps", "16"), ("formats", "all"), ("sky", "on"), ("ppisp", "on")];

pub fn merge(cli: &Cli, file: &File, env: &dyn Fn(&str) -> Option<String>) -> Result<Settings, String> {
    // One option: typed value, else preset (with -d), else file, else built-in.
    let pick = |typed: Option<String>, key: &str, builtin: Option<&str>| -> Option<String> {
        typed
            .or_else(|| {
                if !cli.preset {
                    return None;
                }
                file.get(&format!("preset.{key}"))
                    .cloned()
                    .or_else(|| PRESET.iter().find(|(k, _)| *k == key).map(|(_, v)| v.to_string()))
            })
            .or_else(|| file.get(key).cloned())
            .or_else(|| builtin.map(String::from))
    };
    let onoff = |b: Option<bool>| b.map(|b| if b { "on" } else { "off" }.to_string());
    let tool = |typed: &Option<String>, env_key: &str, key: &str| {
        typed.clone().or_else(|| env(env_key)).or_else(|| file.get(key).cloned())
    };

    let conf = pick(cli.conf.clone(), "conf", Some("0.5")).unwrap();
    let k = pick(cli.k.clone(), "loop_steps", Some("16")).unwrap();
    let keep = if cli.keep_prep { Some("on".to_string()) } else { None };
    // on, off or auto: (does it run, was that left to vdvlt).
    let step = |typed: Option<bool>, key: &str| -> Result<(bool, bool), String> {
        let v = pick(onoff(typed), key, Some("auto")).unwrap();
        if v.trim().eq_ignore_ascii_case("auto") {
            return Ok((true, true));
        }
        truthy(&v).map(|on| (on, false)).map_err(|e| format!("{key}: {e} (or auto)"))
    };
    let ((sky, sky_auto), (ppisp, ppisp_auto)) = (step(cli.sky, "sky")?, step(cli.ppisp, "ppisp")?);
    Ok(Settings {
        k: check_k(&k)?,
        conf: check_conf(&conf)?,
        formats: pick(cli.formats.clone(), "formats", None).filter(|f| !f.is_empty()),
        sky,
        ppisp,
        sky_auto,
        ppisp_auto,
        keep_prep: truthy(&keep.or_else(|| file.get("keep_prep").cloned()).unwrap_or_default())
            .map_err(|e| format!("keep_prep: {e}"))?,
        preset: cli.preset,
        engine: tool(&cli.engine, "VDVLT_ENGINE", "engine"),
        backend: check_backend(&cli.backend.clone().or_else(|| file.get("backend").cloned()).unwrap_or_default())?,
        tensor_cores: !cli.no_tensor_cores && truthy(file.get("tensor_cores").map(String::as_str).unwrap_or("on")).map_err(|e| format!("tensor_cores: {e}"))?,
        weights: tool(&cli.weights, "VDVLT_WEIGHTS", "weights"),
        fold: check_fold(&pick(cli.fold.clone(), "fold", Some("64")).unwrap())?,
        vsky: tool(&None, "VSKY", "vsky"),
        vppisp: tool(&None, "VPPISP", "vppisp"),
        vfold: tool(&None, "VFOLD", "vfold"),
    })
}

/// 2-64, no leading zero: far past the trained 8-16 is wasted compute, and a
/// single step divides by zero in the model's own schedule.
fn check_k(k: &str) -> Result<u32, String> {
    let ok = !k.is_empty() && k.chars().all(|c| c.is_ascii_digit()) && !k.starts_with('0');
    match k.parse::<u32>() {
        Ok(n) if ok && (2..=64).contains(&n) => Ok(n),
        _ => Err(format!("loop_steps / -k must be a whole number 2-64, got: \"{k}\"")),
    }
}

fn check_backend(v: &str) -> Result<Option<Backend>, String> {
    match v.to_ascii_lowercase().as_str() {
        "" | "auto" => Ok(None),
        "cuda" => Ok(Some(Backend::Cuda)),
        // vulkan: what this engine was called while it was a separate program.
        "builtin" | "built-in" | "vulkan" | "vk" => Ok(Some(Backend::Builtin)),
        _ => Err(format!("backend / --backend must be auto, builtin or cuda, got: \"{v}\"")),
    }
}

fn check_fold(n: &str) -> Result<usize, String> {
    match n.parse::<usize>() {
        Ok(v) if v >= 2 && n.bytes().all(|b| b.is_ascii_digit()) => Ok(v),
        _ => Err(format!("fold / --fold must be a whole number of views, 2 or more, got: \"{n}\"")),
    }
}

fn check_conf(c: &str) -> Result<String, String> {
    let plain = !c.is_empty() && c.chars().all(|ch| ch.is_ascii_digit() || ch == '.');
    match c.parse::<f32>() {
        Ok(v) if plain && (0.0..=1.0).contains(&v) => Ok(c.to_string()),
        _ => Err(format!("conf / -c must be a number in 0-1, got: \"{c}\"")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::args;

    fn cli(s: &str) -> Cli {
        args::parse(s.split_whitespace().map(String::from)).unwrap()
    }
    fn none(_: &str) -> Option<String> {
        None
    }

    #[test]
    fn typed_beats_preset_beats_file_beats_builtin() {
        let file = parse("conf = 0.4\nformats = glb\npreset.conf = 0.2\n");
        let s = merge(&cli("scene"), &file, &none).unwrap();
        assert_eq!((s.conf.as_str(), s.k, s.formats.as_deref(), s.sky, s.sky_auto), ("0.4", 16, Some("glb"), true, true));
        let s = merge(&cli("scene -d"), &file, &none).unwrap();
        assert_eq!((s.conf.as_str(), s.formats.as_deref(), s.sky, s.ppisp), ("0.2", Some("all"), true, true));
        assert!(!s.sky_auto && !s.ppisp_auto, "the preset asks for both by name");
        let s = merge(&cli("scene -d -c 0.3 --no-sky"), &file, &none).unwrap();
        assert_eq!((s.conf.as_str(), s.sky, s.ppisp), ("0.3", false, true));
    }

    #[test]
    fn the_template_parses_to_the_builtin_defaults() {
        let s = merge(&cli("scene"), &parse(TEMPLATE), &none).unwrap();
        assert_eq!((s.conf.as_str(), s.k, s.formats.as_deref(), s.sky, s.ppisp), ("0.5", 16, Some(crate::post::DEFAULT_FORMATS), true, true));
        assert!(s.sky_auto && s.ppisp_auto, "out of the box both steps are left to vdvlt");
        let s = merge(&cli("scene --no-sky"), &parse("ppisp = on\n"), &none).unwrap();
        assert_eq!((s.sky, s.sky_auto, s.ppisp, s.ppisp_auto), (false, false, true, false));
        assert!(merge(&cli("scene"), &parse("sky = maybe\n"), &none).is_err());
        assert!(s.engine.is_none() && s.backend.is_none());
        assert_eq!(s.fold, 64);
    }

    #[test]
    fn numbers_are_validated_here_not_by_the_engine() {
        for bad in ["scene -k 0", "scene -k 1", "scene -k 65", "scene -k 017", "scene -c 1.5", "scene -c x", "scene --fold 1", "scene --fold +5", "scene --fold many"] {
            assert!(merge(&cli(bad), &File::new(), &none).is_err(), "{bad}");
        }
        assert!(merge(&cli("scene -k 64 -c 1.0"), &File::new(), &none).is_ok());
    }

    #[test]
    fn tool_paths_take_typed_then_environment_then_file() {
        let file = parse("engine = from_file\nvsky = sky_file\n");
        let env = |k: &str| (k == "VDVLT_ENGINE").then(|| "from_env".to_string());
        let s = merge(&cli("scene"), &file, &env).unwrap();
        assert_eq!((s.engine.as_deref(), s.vsky.as_deref()), (Some("from_env"), Some("sky_file")));
        let s = merge(&cli("scene --engine typed"), &file, &env).unwrap();
        assert_eq!(s.engine.as_deref(), Some("typed"));
        // The backend: typed, then the file, then the machine decides.
        let file = parse("backend = vulkan\ntensor_cores = off\n");
        let s = merge(&cli("scene"), &file, &none).unwrap();
        assert_eq!((s.backend, s.tensor_cores), (Some(Backend::Builtin), false));
        assert_eq!(merge(&cli("scene --backend builtin"), &File::new(), &none).unwrap().backend, Some(Backend::Builtin));
        let s = merge(&cli("scene --no-tensor-cores"), &File::new(), &none).unwrap();
        assert!(!s.tensor_cores && merge(&cli("scene"), &File::new(), &none).unwrap().tensor_cores);
        assert_eq!(merge(&cli("scene --backend cuda"), &file, &none).unwrap().backend, Some(Backend::Cuda));
        assert_eq!(merge(&cli("scene --backend auto"), &file, &none).unwrap().backend, None);
        assert!(merge(&cli("scene --backend metal"), &File::new(), &none).is_err());
    }
}

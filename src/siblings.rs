//! The sibling tools' published Windows releases, for a machine that has the
//! run's own executable and nothing else. The table below is the one place
//! that names a version. vloopmap and vdvlt carry this file word for word:
//! change it in both.
//!
//! To move a pin to a newer release:
//! 1. Put its version, and the size and SHA-256 of its zip as published, in
//!    the table. The version is in the folder's name, so what an older pin
//!    brought is left alone and never mixed with the new.
//! 2. Look at the zip. It has one folder on top, and the executable straight
//!    inside that, or `fetch` has to learn otherwise.
//! 3. 0.1.0 of vsky and vfold do not fetch the network they run, so theirs is
//!    listed here and put where they look, model/ beside them. A release that
//!    fetches its own needs `&[]` there.
//!
//! 0.1.0 of vsky and vfold use an NVIDIA card only where the CUDA 12 toolkit
//! and cuDNN 9 are on PATH: their zips do not carry those libraries. Elsewhere
//! they say that CUDA is unavailable and do the same work on the CPU, slower
//! (`on_cpu`). vppisp reaches any card through its graphics driver.

use crate::fetch::{self, Item};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

struct Sibling {
    name: &'static str,
    /// What its release is unpacked as.
    folder: &'static str,
    exe: &'static str,
    zip: Item,
    models: &'static [Item],
}

macro_rules! release {
    ($name:literal, $version:literal, $does:literal, $bytes:literal, $sha256:literal, $models:expr) => {
        Sibling {
            name: $name,
            folder: concat!($name, "-", $version),
            exe: concat!($name, ".exe"),
            zip: Item {
                what: concat!($name, " ", $version, ", which ", $does),
                name: concat!($name, "-", $version, "-windows-x64.zip"),
                url: concat!("https://github.com/4-Dimethylamino-78-dihydroxyflavone/", $name, "/releases/download/v", $version, "/", $name, "-", $version, "-windows-x64.zip"),
                bytes: $bytes,
                sha256: $sha256,
                licence: "Apache-2.0; the libraries with it under their own, named in its folder",
            },
            models: $models,
        }
    };
}

const SIBLINGS: [Sibling; 3] = [
    release!(
        "vsky",
        "0.1.0",
        "finds the sky",
        75_236_684,
        "e82ebb56e54c8d944d162ccc6fb3de5bff2d9b66804b3346a02806246f8ad3b3",
        &[Item {
            what: "the network vsky runs (SegFormer-B0)",
            name: "segformer-b0-ade.onnx",
            url: "https://huggingface.co/Xenova/segformer-b0-finetuned-ade-512-512/resolve/d3e5499fa8701ff0453ca940a8dfeae39b2f1504/onnx/model.onnx",
            bytes: 15_335_446,
            sha256: "3e5c18a4be395f16646438d54c42377ddc202edfa33d5eced0c9506de75c44c2",
            licence: "NVIDIA's for SegFormer: non-commercial use only",
        }]
    ),
    release!("vppisp", "0.1.0", "evens out exposure and colour", 2_993_448, "063c384335d6200de987df2963b492bcd1429769dac4b94085cec6735f7d6643", &[]),
    release!(
        "vfold",
        "0.1.0",
        "picks the views that cover a set",
        75_399_277,
        "8c8d2620934bbf222d52d040d7098f40bfa07b17c86650a498c5e8e8fd4e0070",
        // The graph last: vfold takes it for a sign that the numbers are there.
        &[
            Item {
                what: "the network vfold runs (DINOv3 ViT-S/16), its numbers",
                name: "model.onnx_data",
                url: "https://huggingface.co/onnx-community/dinov3-vits16-pretrain-lvd1689m-ONNX/resolve/48988dfe73065df8d6f5ccc0edc7c8bcf307de41/onnx/model.onnx_data",
                bytes: 86_347_776,
                sha256: "1eff0bb9f4fdef831ca61c8bc2b5c88d8cc21ef4756d3b483d9b9c15d8d5d27f",
                licence: "Meta's DINOv3 License",
            },
            Item {
                what: "the network vfold runs, its graph",
                name: "model.onnx",
                url: "https://huggingface.co/onnx-community/dinov3-vits16-pretrain-lvd1689m-ONNX/resolve/48988dfe73065df8d6f5ccc0edc7c8bcf307de41/onnx/model.onnx",
                bytes: 137_969,
                sha256: "bb75e9e30ff382ecdbd150266445ab41272be4acc85fd3563218dd89781e36da",
                licence: "Meta's DINOv3 License",
            },
        ]
    ),
];

impl Sibling {
    fn model(&self, home: &Path, i: &Item) -> PathBuf {
        home.join(self.folder).join("model").join(i.name)
    }

    /// The folders its network may already be in: its own in `home`, then that
    /// of another copy, and the one it keeps when it is used by itself.
    fn model_homes(&self, home: &Path) -> Vec<PathBuf> {
        let others = fetch::runtime_homes().into_iter().flat_map(|h| [h.join(self.folder).join("model"), h.with_file_name(self.name)]);
        std::iter::once(home.join(self.folder).join("model")).chain(others).collect()
    }

    /// What is still to be downloaded for a whole copy in `home`.
    fn lacks(&self, home: &Path) -> Vec<Item> {
        let zip = (!home.join(self.folder).join(self.exe).is_file() && !home.join(self.zip.name).is_file()).then_some(self.zip);
        zip.into_iter().chain(self.models.iter().filter(|m| !self.model(home, m).is_file()).copied()).collect()
    }

    /// The executable in `home`, when all it needs is there with it.
    fn whole(&self, home: &Path) -> Option<PathBuf> {
        Some(home.join(self.folder).join(self.exe)).filter(|p| p.is_file() && self.lacks(home).is_empty())
    }
}

/// The sibling `name`, if it may be fetched here. An error says why not, on one line.
fn published(name: &str) -> Result<&'static Sibling, String> {
    let s = SIBLINGS.iter().find(|s| s.name == name).ok_or_else(|| format!("{name} has no public release to fetch"))?;
    if !cfg!(windows) {
        return Err(format!("{name} is published for Windows only: build it from {}", s.zip.url.split("/releases").next().unwrap_or_default()));
    }
    if !fetch::allowed() {
        let models: Vec<String> = s.models.iter().map(|m| format!(", with {} as {name}/model/{}", m.url, m.name)).collect();
        return Err(format!("it is not here and downloading is turned off (--no-fetch or V_NO_FETCH). By hand: {} unpacked beside this program as the folder {name}{}", s.zip.url, models.concat()));
    }
    Ok(s)
}

/// One an earlier run fetched.
pub fn kept(name: &str) -> Option<PathBuf> {
    let s = SIBLINGS.iter().find(|s| s.name == name)?;
    fetch::runtime_homes().iter().find_map(|h| s.whole(h))
}

/// Whether `exe` is a fetched one that has to do without the card here.
pub fn on_cpu(exe: &Path) -> bool {
    let fetched = fetch::runtime_homes().iter().any(|h| SIBLINGS.iter().any(|s| !s.models.is_empty() && exe.starts_with(h.join(s.folder))));
    let path = std::env::var_os("PATH").unwrap_or_default();
    let has = |dll: &str| std::env::split_paths(&path).any(|d| d.join(dll).is_file());
    fetched && !(has("cublasLt64_12.dll") && has("cudnn64_9.dll"))
}

/// What a person is told of one that is `on_cpu`.
pub const ON_CPU: &str = "it works on the CPU here, which is slower: the release that is fetched uses an NVIDIA card only with the CUDA 12 toolkit and cuDNN 9 on PATH";

/// What `fetch` would bring, for a plan: where its executable would be, and
/// what that takes in words. Nothing is written.
pub fn would(name: &str) -> Result<(PathBuf, String), String> {
    let s = published(name)?;
    let home = fetch::runtime_homes().into_iter().next().ok_or("no folder to keep it in")?;
    let bytes: u64 = s.lacks(&home).iter().map(|i| i.bytes).sum();
    let with = if s.models.is_empty() { "" } else { " and the network it runs" };
    Ok((home.join(s.folder).join(s.exe), format!("{}{with} ({:.0} MB)", s.zip.what.split(',').next().unwrap_or(name), bytes as f64 / 1e6)))
}

/// Download the sibling `name` and what it needs. Returns its executable.
pub fn fetch(name: &str, asked_for: bool) -> Result<PathBuf, String> {
    let s = published(name)?;
    let home = fetch::writable(&fetch::runtime_homes())?;
    let homes = s.model_homes(&home);
    let near = |i: &Item| homes.iter().any(|d| std::fs::metadata(d.join(i.name)).is_ok_and(|m| m.len() == i.bytes));
    let lacks: Vec<Item> = s.lacks(&home).into_iter().filter(|i| !near(i)).collect();
    if !lacks.is_empty() {
        fetch::consent(&lacks, &home, asked_for)?;
    }
    let dir = fetch::unpack(&s.zip, &home, s.folder, &[], 1, s.exe)?;
    for m in s.models {
        fetch::gather(m, &homes)?;
    }
    Ok(dir.join(s.exe))
}

/// What --fetch does: the sibling ends up in the folder of this program, whole,
/// whatever copy (`found`) a run on this machine would use. One that was put
/// in that folder by hand travels with it and is the one a run takes, so it is
/// asked to bring what it lacks itself.
pub fn gather(name: &str, found: Option<PathBuf>) -> Result<PathBuf, String> {
    let homes = fetch::runtime_homes();
    let by_hand = |p: &PathBuf| fetch::exe_dir().is_some_and(|d| p.starts_with(d)) && !homes.iter().any(|h| p.starts_with(h));
    let Some(exe) = found.filter(by_hand) else {
        // One that is there needs no network, and so no leave to use it.
        let home = fetch::writable(&homes)?;
        let here = SIBLINGS.iter().find(|s| s.name == name).and_then(|s| s.whole(&home));
        return here.map_or_else(|| fetch(name, true), Ok);
    };
    let help = Command::new(&exe).arg("--help").stdin(Stdio::null()).output().map_err(|e| format!("could not start {}: {e}", exe.display()))?;
    if [help.stdout, help.stderr].iter().any(|t| String::from_utf8_lossy(t).contains("--fetch")) {
        let done = Command::new(&exe).arg("--fetch").stdin(Stdio::null()).stdout(std::io::stderr()).status();
        if !done.is_ok_and(|s| s.success()) {
            return Err(format!("{} --fetch failed", exe.display()));
        }
    } else if SIBLINGS.iter().any(|s| s.name == name && !s.models.is_empty()) {
        eprintln!("[{}] {} is used as it is: it knows no --fetch, so whether the network it runs is in this folder too is for you to see", env!("CARGO_PKG_NAME"), exe.display());
    }
    Ok(exe)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_copy_is_whole_only_with_the_network_it_runs() {
        let home = std::env::temp_dir().join(format!("{}-siblings-{}", env!("CARGO_PKG_NAME"), std::process::id()));
        for s in &SIBLINGS {
            assert_eq!(s.lacks(&home).len(), 1 + s.models.len(), "{}", s.name);
            let dir = home.join(s.folder);
            std::fs::create_dir_all(dir.join("model")).unwrap();
            std::fs::write(dir.join(s.exe), b"x").unwrap();
            assert_eq!(s.lacks(&home).len(), s.models.len());
            assert_eq!(s.whole(&home).is_some(), s.models.is_empty());
            for m in s.models {
                std::fs::write(s.model(&home, m), b"x").unwrap();
            }
            assert_eq!(s.whole(&home), Some(dir.join(s.exe)));
        }
        std::fs::remove_dir_all(&home).unwrap();
    }

    #[test]
    fn only_a_fetched_one_is_held_to_the_cpu() {
        assert!(!on_cpu(Path::new("vsky.exe")));
        for (s, home) in SIBLINGS.iter().zip(fetch::runtime_homes().iter().cycle()) {
            let exe = home.join(s.folder).join(s.exe);
            assert!(!s.models.is_empty() || !on_cpu(&exe), "{} needs no CUDA library", s.name);
        }
    }

    #[test]
    fn what_is_not_published_is_said_to_be() {
        assert!(published("vmask").err().unwrap().contains("no public release"));
        assert!(kept("vmask").is_none() && would("vmask").is_err());
    }
}

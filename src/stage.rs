//! Paths a separate engine can open.
//!
//! A dvlt.cu engine given with --engine opens files through the narrow C
//! runtime: on Windows a path with characters outside the system code page,
//! or longer than 260 bytes, cannot be opened, and its list files are plain
//! bytes with one path per line. vdvlt and the engines inside it have
//! neither limit. So when a separate engine runs (`narrow`), everything it
//! touches is given a plain name:
//! printable ASCII and short. Frames that do not have one are hard-linked
//! (copied when the file system cannot link) under numbered names; an output
//! folder that does not have one is replaced by a plain working folder whose
//! contents are moved into place afterwards.

use crate::fsx;
use std::path::{Path, PathBuf};

/// Longest path handed to the engine: Windows' limit of 260, with room to spare.
const MAX_LEN: usize = 240;
/// Room the engine and the long-sequence route need below an output folder
/// (`chunks/chunk_0000/scene.ply` and the like).
const ROOM: usize = 60;

pub fn plain(p: &Path) -> bool {
    p.to_str().is_some_and(|s| s.len() <= MAX_LEN && s.bytes().all(|b| (0x20..0x7F).contains(&b)))
}

pub fn plain_dir(p: &Path) -> bool {
    plain(p) && p.as_os_str().len() + ROOM <= MAX_LEN
}

/// Why these frames cannot be handed over as they are, if they cannot.
/// `narrow`: a separate engine runs, which opens plain names only.
/// `by_stem`: vsky and vppisp name their outputs `<stem>.jpg`, so two frames
/// with one stem would overwrite each other there.
pub fn why_stage(frames: &[PathBuf], by_stem: bool, narrow: bool) -> Option<String> {
    let odd = frames.iter().filter(|p| narrow && !plain(p)).count();
    if odd > 0 {
        return Some(format!("{odd} of {} frames have names the engine cannot open (letters outside ASCII, or very long paths)", frames.len()));
    }
    if by_stem {
        let mut stems: Vec<String> = frames.iter().map(|p| p.file_stem().unwrap_or_default().to_string_lossy().to_lowercase()).collect();
        stems.sort_unstable();
        if stems.windows(2).any(|w| w[0] == w[1]) {
            return Some("some frames share a name (for example a.jpg and a.png): the sky and colour steps need each frame to have its own".into());
        }
    }
    None
}

/// Link every frame into `dir` as 000000.jpg, 000001.png, ... and return the
/// new paths, in order. A link costs no disk space; where the file system
/// cannot link (another drive, FAT), the frame is copied instead.
pub fn link_frames(frames: &[PathBuf], dir: &Path) -> Result<Vec<PathBuf>, String> {
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    let (mut out, mut copied) = (Vec::with_capacity(frames.len()), 0usize);
    for (i, src) in frames.iter().enumerate() {
        let ext = src.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
        let dst = dir.join(format!("{i:06}.{ext}"));
        if std::fs::hard_link(src, &dst).is_err() {
            std::fs::copy(src, &dst).map_err(|e| format!("cannot copy {} to {}: {}", src.display(), dst.display(), fsx::explain(&e)))?;
            copied += 1;
        }
        out.push(dst);
    }
    if copied > 0 {
        say!("         {copied} frames were copied, not linked (the working folder is on another drive or cannot hold links)");
    }
    Ok(out)
}

/// One path per line. Every tool reads this format; the paths are absolute,
/// so nothing depends on where the list sits.
pub fn write_list(list: &Path, frames: &[PathBuf]) -> Result<(), String> {
    let mut text = String::new();
    for f in frames {
        let s = f.to_str().ok_or_else(|| format!("{} is not valid Unicode and cannot be written to a list", f.display()))?;
        if s.contains(['\n', '\r']) || s.starts_with('#') || s != s.trim() {
            return Err(format!("{:?} cannot be written to a list (line break, leading # or outer spaces in the name)", s));
        }
        text.push_str(s);
        text.push('\n');
    }
    fsx::write_text(list, &text)
}

/// A folder for everything read and written on the way. Returns the folder
/// and whether it is a stand-in (true: a separate engine runs and the output
/// folder is not plain, so it must write here and the results get moved).
pub fn work_dir(out: &Path, narrow: bool) -> Result<(PathBuf, bool), String> {
    if !narrow || plain_dir(out) {
        return Ok((out.join("prep"), false));
    }
    let name = format!("vdvlt-work-{}", std::process::id());
    // Prefer the nearest plain folder above the output: same drive, so the
    // move at the end is a rename, not a copy.
    let near = out.ancestors().skip(1).find(|a| plain_dir(a) && a.is_dir()).map(|a| a.join(&name));
    for c in near.into_iter().chain([std::env::temp_dir().join(&name)]) {
        if plain_dir(&c) && std::fs::create_dir_all(&c).is_ok() {
            return Ok((c, true));
        }
    }
    Err(format!(
        "the output folder {} has letters outside ASCII or a very long path, which the engine given with --engine cannot write to, and no plain folder was found to work in instead; pass -o with a short path of plain letters, or leave --engine out",
        out.display()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_means_ascii_and_short() {
        assert!(plain(Path::new(r"C:\Photos\a b (1) & 100%.jpg")));
        assert!(!plain(Path::new("C:/Photos/f\u{ea}te/a.jpg")));
        assert!(!plain(Path::new("C:/Photos/\u{65e5}\u{672c}/a.jpg")));
        assert!(!plain(Path::new("a\tb.jpg")));
        assert!(!plain(&PathBuf::from(format!("C:/{}/a.jpg", "x".repeat(250)))));
        assert!(plain_dir(Path::new("C:/out")) && !plain_dir(&PathBuf::from(format!("C:/{}", "x".repeat(200)))));
    }

    #[test]
    fn odd_names_are_linked_in_order_and_listed() {
        let d = fsx::test_dir("stage");
        let src = d.join("f\u{ea}te \u{65e5}\u{672c}");
        std::fs::create_dir_all(&src).unwrap();
        let frames: Vec<PathBuf> = ["b \u{1f600}.JPG", "a.png"].iter().map(|n| src.join(n)).collect();
        for (i, f) in frames.iter().enumerate() {
            std::fs::write(f, [i as u8; 4]).unwrap();
        }
        assert!(why_stage(&frames, false, true).unwrap().contains("2 of 2"));
        assert!(why_stage(&frames, false, false).is_none(), "the engine inside vdvlt opens any name");
        let linked = link_frames(&frames, &d.join("frames")).unwrap();
        assert_eq!(linked.iter().map(|p| p.file_name().unwrap().to_str().unwrap()).collect::<Vec<_>>(), ["000000.jpg", "000001.png"]);
        assert_eq!(std::fs::read(&linked[1]).unwrap(), [1; 4]);
        let list = d.join("frames.txt");
        write_list(&list, &linked).unwrap();
        assert_eq!(crate::frames::from_list(&list).unwrap(), linked);
        assert!(write_list(&list, &[PathBuf::from("#x.jpg")]).is_err());
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn shared_stems_matter_only_to_the_stem_named_tools() {
        let f = [PathBuf::from("C:/a/x.jpg"), PathBuf::from("C:/b/X.png")];
        assert!(why_stage(&f, false, true).is_none());
        assert!(why_stage(&f, true, true).is_some() && why_stage(&f, true, false).is_some());
    }

    #[test]
    fn an_output_with_odd_letters_gets_a_plain_stand_in() {
        let d = fsx::test_dir("workdir");
        let (w, stand_in) = work_dir(&d.join("out"), true).unwrap();
        assert_eq!((w, stand_in), (d.join("out").join("prep"), false));
        let odd = d.join("sortie \u{e9}t\u{e9}");
        assert_eq!(work_dir(&odd, false).unwrap(), (odd.join("prep"), false), "only a separate engine needs a stand-in");
        let (w, stand_in) = work_dir(&odd, true).unwrap();
        assert!(stand_in && plain(&w) && w.is_dir(), "{}", w.display());
        let _ = std::fs::remove_dir_all(w);
        let _ = std::fs::remove_dir_all(d);
    }
}

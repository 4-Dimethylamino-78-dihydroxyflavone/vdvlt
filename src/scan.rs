//! What the input is: a folder, a list, or image files given one by one.

use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq)]
pub enum Input {
    Dir(PathBuf),
    List(PathBuf),
    Files(Vec<PathBuf>),
}

pub fn absolute(p: &str) -> Result<PathBuf, String> {
    // cmd.exe reads the last backslash of "C:\dir\" as escaping the quote:
    // the path then arrives with a stray quote at its end.
    let p = p.strip_suffix('"').unwrap_or(p);
    if p.contains('"') {
        return Err(format!(
            "the path {p:?} has a quote inside it: a quoted folder typed with a backslash at its end swallows what follows; drop that last backslash"
        ));
    }
    if p.is_empty() {
        return Err("an empty path was given".into());
    }
    let abs = std::path::absolute(p).map_err(|e| format!("bad path {p}: {e}"))?;
    // Re-collecting drops a trailing separator: "scene\" must not put the
    // default output inside the input.
    Ok(abs.components().collect())
}

pub fn classify(input: Option<&str>, images: &[String]) -> Result<Input, String> {
    if !images.is_empty() {
        let mut v = Vec::new();
        for i in images {
            let p = absolute(i)?;
            if !p.is_file() {
                return Err(format!("image not found: {}", p.display()));
            }
            v.push(p);
        }
        if v.len() < 2 {
            return Err("one image is not enough: give a folder, a list, or at least two images".into());
        }
        return Ok(Input::Files(v));
    }
    let p = absolute(input.ok_or("no input given (run vdvlt --help)")?)?;
    if p.is_dir() {
        Ok(Input::Dir(p))
    } else if p.is_file() && has_ext(&p, "txt") {
        Ok(Input::List(p))
    } else if is_one_of(&p, &VIDEO) {
        Err(format!(
            "{} is a video: vfold picks the sharpest frames out of one (vfold --help); give vdvlt the folder of frames it writes",
            p.display()
        ))
    } else if is_one_of(&p, &OTHER_PHOTOS) {
        Err(format!("{} is not a jpg or png, the two kinds the engine reads: convert the photos first", p.display()))
    } else if p.exists() {
        Err(format!("not a folder, a .txt list or an image: {}", p.display()))
    } else {
        Err(format!("input not found: {}", p.display()))
    }
}

const VIDEO: [&str; 9] = ["mp4", "mov", "m4v", "avi", "mkv", "webm", "mts", "insv", "wmv"];
/// Photo formats people have and the engine does not read.
const OTHER_PHOTOS: [&str; 17] =
    ["heic", "heif", "tif", "tiff", "webp", "bmp", "gif", "avif", "jxl", "dng", "cr2", "cr3", "nef", "arw", "raf", "orf", "rw2"];

fn has_ext(p: &Path, ext: &str) -> bool {
    p.extension().map(|e| e.eq_ignore_ascii_case(ext)).unwrap_or(false)
}

fn is_one_of(p: &Path, exts: &[&str]) -> bool {
    p.is_file() && exts.iter().any(|e| has_ext(p, e))
}

/// Why a folder that holds no frames might have been given: what is in it
/// instead. Empty when nothing in it explains the mistake.
pub fn empty_dir_hint(dir: &Path) -> String {
    let (mut other, mut video, mut sub) = (0, 0, None);
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let p = e.path();
        if is_one_of(&p, &OTHER_PHOTOS) {
            other += 1;
        } else if is_one_of(&p, &VIDEO) {
            video += 1;
        } else if sub.is_none() && p.is_dir() && dir_has_images(&p) {
            sub = Some(p);
        }
    }
    if let Some(s) = sub {
        format!("; its sub-folder {} holds photos: give that one", s.display())
    } else if other > 0 {
        format!("; it holds {other} photos of other kinds (heic, tif, raw...): convert them to jpg or png first")
    } else if video > 0 {
        format!("; it holds {video} videos: vfold picks frames out of those (vfold --help)")
    } else {
        String::new()
    }
}

pub fn dir_has_images(dir: &Path) -> bool {
    crate::frames::from_dir(dir).map(|v| !v.is_empty()).unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths_survive_the_shell() {
        let a = absolute("some dir/scene/").unwrap();
        assert!(a.is_absolute() && a.ends_with("some dir/scene"));
        // The stray quote cmd.exe leaves behind is dropped; one in the middle is refused.
        assert_eq!(absolute("some dir\"").unwrap(), absolute("some dir").unwrap());
        assert!(absolute("some dir\" -y").unwrap_err().contains("quote"));
        assert!(absolute("").is_err());
    }

    #[test]
    fn wrong_inputs_are_named_for_what_they_are() {
        let d = crate::fsx::test_dir("scan");
        let sub = d.join("day 1");
        std::fs::create_dir_all(&sub).unwrap();
        for n in ["clip.MP4", "a.heic", "b.HEIC", "notes.docx"] {
            std::fs::write(d.join(n), b"x").unwrap();
        }
        let input = |n: &str| classify(Some(d.join(n).to_str().unwrap()), &[]).unwrap_err();
        assert!(input("clip.MP4").contains("is a video"));
        assert!(input("a.heic").contains("not a jpg or png"));
        assert!(input("notes.docx").starts_with("not a folder"));
        assert!(input("gone").starts_with("input not found"));
        assert!(empty_dir_hint(&d).contains("2 photos of other kinds"));
        // Photos one level down are the likeliest mistake, so they are named first.
        std::fs::write(sub.join("a.jpg"), b"x").unwrap();
        assert!(empty_dir_hint(&d).contains("day 1"));
        assert_eq!(empty_dir_hint(&sub), "");
        // One photo is not a reconstruction.
        assert!(classify(None, &[sub.join("a.jpg").to_str().unwrap().to_string()]).unwrap_err().contains("not enough"));
        let _ = std::fs::remove_dir_all(d);
    }
}

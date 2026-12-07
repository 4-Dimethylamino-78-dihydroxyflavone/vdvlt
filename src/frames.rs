//! The frames of a run, in order. poses.json pairs with images by position
//! and carries no names, so this list is the one definition of that order:
//! vdvlt resolves it once and hands every tool an explicit list.
//!
//! A folder: jpg/jpeg/png directly inside it, sorted by name bytes (what the
//! engine's std::sort does). A list: the order written, line 1 = reference
//! camera, relative lines resolved against the list's own folder.

use crate::args::is_image_name;
use crate::scan::Input;
use std::path::{Path, PathBuf};

pub fn resolve(input: &Input) -> Result<Vec<PathBuf>, String> {
    match input {
        Input::Dir(d) => from_dir(d),
        Input::List(l) => from_list(l),
        Input::Files(v) => Ok(v.clone()),
    }
}

pub fn from_dir(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let rd = std::fs::read_dir(dir).map_err(|e| format!("cannot read {}: {e}", dir.display()))?;
    let mut names = Vec::new();
    for e in rd {
        let e = e.map_err(|e| format!("cannot read {}: {e}", dir.display()))?;
        // metadata() follows links, so a linked photo counts as the engine counts it.
        let is_file = std::fs::metadata(e.path()).map(|m| m.is_file()).unwrap_or(false);
        if is_file && is_image_name(&e.file_name().to_string_lossy()) {
            names.push(e.file_name());
        }
    }
    names.sort_by(|a, b| a.as_encoded_bytes().cmp(b.as_encoded_bytes()));
    Ok(names.into_iter().map(|n| dir.join(n)).collect())
}

/// The engine's own test: rooted, or a drive colon in second place.
pub fn list_is_abs(s: &str) -> bool {
    let b = s.as_bytes();
    matches!(b[0], b'/' | b'\\') || (b.len() > 1 && b[1] == b':')
}

pub fn from_list(list: &Path) -> Result<Vec<PathBuf>, String> {
    let bytes = std::fs::read(list).map_err(|e| format!("cannot read the list {}: {e}", list.display()))?;
    let utf16 = bytes.starts_with(&[0xFF, 0xFE]) || bytes.starts_with(&[0xFE, 0xFF]) || bytes.contains(&0);
    let text = match std::str::from_utf8(&bytes) {
        Ok(t) if !utf16 => t,
        _ => {
            return Err(format!(
                "the list {} is not UTF-8{}. Save it again as UTF-8 (PowerShell: Out-File -Encoding utf8)",
                list.display(),
                if utf16 { " (it looks like UTF-16)" } else { "" }
            ))
        }
    };
    let dir = list.parent().unwrap_or(Path::new("."));
    let mut out = Vec::new();
    for (i, line) in text.trim_start_matches('\u{feff}').lines().enumerate() {
        let s = line.trim();
        if s.is_empty() || s.starts_with('#') {
            continue;
        }
        let p = if list_is_abs(s) { PathBuf::from(s) } else { dir.join(s) };
        if !p.is_file() {
            return Err(format!("{} line {}: file not found: {}", list.display(), i + 1, p.display()));
        }
        out.push(p);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fsx;

    #[test]
    fn folder_order_is_bytewise_and_flat() {
        let d = fsx::test_dir("frames-dir");
        for n in ["b.jpg", "B.JPG", "a.png", "10.jpeg", "9.jpg", "notes.txt", "a b (1) & 100%.jpg"] {
            std::fs::write(d.join(n), b"x").unwrap();
        }
        std::fs::create_dir(d.join("sub.jpg")).unwrap(); // a folder named like a photo
        std::fs::create_dir(d.join("deeper")).unwrap();
        std::fs::write(d.join("deeper").join("z.jpg"), b"x").unwrap();
        let got: Vec<String> = from_dir(&d).unwrap().iter().map(|p| p.file_name().unwrap().to_string_lossy().into_owned()).collect();
        // Case-insensitive file systems hold only one of b.jpg / B.JPG.
        let want: Vec<&str> = ["10.jpeg", "9.jpg", "B.JPG", "a b (1) & 100%.jpg", "a.png", "b.jpg"].into_iter().filter(|n| got.iter().any(|g| g == n)).collect();
        assert_eq!(got, want);
        assert!(got.len() >= 5);
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn list_keeps_order_and_names_the_bad_line() {
        let d = fsx::test_dir("frames-list");
        std::fs::create_dir(d.join("sub")).unwrap();
        for n in ["z.jpg", "a.jpg", "sub/m.png"] {
            std::fs::write(d.join(n), b"x").unwrap();
        }
        let l = d.join("list.txt");
        let abs = d.join("a.jpg");
        std::fs::write(&l, format!("\u{feff}# first\n  z.jpg  \r\n\n{}\nsub/m.png\n", abs.display())).unwrap();
        let got = from_list(&l).unwrap();
        assert_eq!(got, vec![d.join("z.jpg"), abs, d.join("sub/m.png")]);

        std::fs::write(&l, "z.jpg\nmissing.jpg\n").unwrap();
        assert!(from_list(&l).unwrap_err().contains("line 2"));

        let utf16: Vec<u8> = [0xFF, 0xFE].into_iter().chain("z.jpg\n".encode_utf16().flat_map(u16::to_le_bytes)).collect();
        std::fs::write(&l, utf16).unwrap();
        assert!(from_list(&l).unwrap_err().contains("UTF-16"));
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn absolute_test_matches_the_engine() {
        for (s, abs) in [("/a", true), ("\\a", true), ("C:\\a", true), ("c:a", true), ("a/b", false), ("a", false), ("ab:c", false)] {
            assert_eq!(list_is_abs(s), abs, "{s}");
        }
    }
}

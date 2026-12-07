//! File writing that cannot leave a half-written result looking finished.

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

fn partial(path: &Path) -> PathBuf {
    let mut s = path.as_os_str().to_owned();
    s.push(".partial");
    PathBuf::from(s)
}

/// Write to `<path>.partial`, then rename over `path`. A full disk, a crash
/// or Ctrl+C leaves the old file (or none) and a `.partial`, never a
/// truncated file under the real name.
pub fn write_atomic(path: &Path, body: impl FnOnce(&mut BufWriter<File>) -> io::Result<()>) -> Result<(), String> {
    let tmp = partial(path);
    let run = || -> io::Result<()> {
        let mut w = BufWriter::with_capacity(1 << 20, File::create(&tmp)?);
        body(&mut w)?;
        w.flush()?;
        drop(w);
        replace(&tmp, path)
    };
    run().map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("cannot write {}: {}", path.display(), explain(&e))
    })
}

/// Rename, retrying briefly: on Windows a viewer or a virus scanner that has
/// the old file open makes the first attempt fail.
fn replace(from: &Path, to: &Path) -> io::Result<()> {
    let mut last = None;
    for attempt in 0..5 {
        match std::fs::rename(from, to) {
            Ok(()) => return Ok(()),
            Err(e) => last = Some(e),
        }
        std::thread::sleep(std::time::Duration::from_millis(200 << attempt));
    }
    Err(last.unwrap())
}

/// The two failures people actually meet, in plain words.
pub fn explain(e: &io::Error) -> String {
    match e.kind() {
        io::ErrorKind::StorageFull => "the disk is full".into(),
        io::ErrorKind::PermissionDenied => format!("{e} (open in another program, or read-only?)"),
        _ => e.to_string(),
    }
}

/// Move everything inside `from` into `to` (created if needed), replacing
/// files of the same name, then remove `from`. A rename where possible; a
/// copy when the two are on different drives.
pub fn move_into(from: &Path, to: &Path) -> Result<(), String> {
    let fail = |p: &Path, e: io::Error| format!("cannot move {} into {}: {}", p.display(), to.display(), explain(&e));
    std::fs::create_dir_all(to).map_err(|e| fail(from, e))?;
    for e in std::fs::read_dir(from).map_err(|e| fail(from, e))? {
        let e = e.map_err(|e| fail(from, e))?;
        let (src, dst) = (e.path(), to.join(e.file_name()));
        let is_dir = e.file_type().map(|t| t.is_dir()).unwrap_or(false);
        if is_dir && dst.is_dir() {
            move_into(&src, &dst)?;
        } else if std::fs::rename(&src, &dst).is_err() {
            if is_dir {
                move_into(&src, &dst)?;
            } else {
                std::fs::copy(&src, &dst).map_err(|e| fail(&src, e))?;
                std::fs::remove_file(&src).map_err(|e| fail(&src, e))?;
            }
        }
    }
    std::fs::remove_dir(from).map_err(|e| fail(from, e))
}

pub fn write_text(path: &Path, text: &str) -> Result<(), String> {
    write_atomic(path, |w| w.write_all(text.as_bytes()))
}

/// A fresh folder for one test.
#[cfg(test)]
pub fn test_dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("vdvlt-test-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn move_into_merges_and_replaces() {
        let dir = test_dir("move");
        let (a, b) = (dir.join("a"), dir.join("b \u{e9}"));
        std::fs::create_dir_all(a.join("sub")).unwrap();
        std::fs::create_dir_all(b.join("sub")).unwrap();
        std::fs::write(a.join("scene.ply"), "new").unwrap();
        std::fs::write(a.join("sub").join("x"), "x").unwrap();
        std::fs::write(b.join("scene.ply"), "old").unwrap();
        std::fs::write(b.join("sub").join("kept"), "k").unwrap();
        move_into(&a, &b).unwrap();
        assert_eq!(std::fs::read_to_string(b.join("scene.ply")).unwrap(), "new");
        assert!(b.join("sub").join("x").is_file() && b.join("sub").join("kept").is_file());
        assert!(!a.exists());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_failed_write_keeps_the_old_file() {
        let dir = test_dir("fsx");
        let p = dir.join("out.bin");
        write_text(&p, "old").unwrap();
        let r = write_atomic(&p, |w| {
            w.write_all(b"half")?;
            Err(io::Error::new(io::ErrorKind::StorageFull, "x"))
        });
        assert!(r.unwrap_err().contains("disk is full"));
        assert_eq!(std::fs::read_to_string(&p).unwrap(), "old");
        assert!(!partial(&p).exists());
        let _ = std::fs::remove_dir_all(dir);
    }
}

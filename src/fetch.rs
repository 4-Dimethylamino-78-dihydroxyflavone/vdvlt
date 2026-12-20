//! Getting what this tool needs onto a machine that does not have it.
//!
//! The executable is meant to be copied alone to any machine and run. What is
//! too large to carry inside it, or is not ours to hand out, is looked for and,
//! when it is nowhere, downloaded once from where its makers publish it:
//!
//! - every file is pinned by size and SHA-256, never "latest": one that changed
//!   under the same name is refused, not trusted;
//! - it is kept beside the executable when that folder can be written to, else
//!   in the user's cache. --fetch makes the folder a package, whatever the
//!   cache already holds: copied whole, it needs no network on the next machine;
//! - a download that was cut off goes on where it stopped;
//! - two runs at once do not trip over each other: the second waits.
//!
//! V_NO_FETCH=1 (or --no-fetch) turns all downloading off. V_FETCH_FROM names a
//! folder, or the address of one, that holds the files under their own names:
//! for machines with no way out, and for tests.
//!
//! The same file serves every v-tool that downloads; change it in all of them.
//! std only. The transfer is curl's and the unpacking tar's, which Windows has
//! carried since 10 (1803), as do macOS and nearly every Linux.
#![allow(dead_code)]

use crate::sha256;
use std::fs::{self, File};
use std::io::{BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::Duration;

const TOOL: &str = env!("CARGO_PKG_NAME");

/// One published file.
#[derive(Debug, Clone, Copy)]
pub struct Item {
    /// What it is, for a person: "the sky model (SegFormer-B0)".
    pub what: &'static str,
    /// The name it is kept under, unique among everything the v-tools fetch.
    pub name: &'static str,
    pub url: &'static str,
    pub bytes: u64,
    /// Lower-case hex.
    pub sha256: &'static str,
    /// The terms it comes under, in a few words.
    pub licence: &'static str,
}

static OFF: AtomicBool = AtomicBool::new(false);
/// Hosts this run could not reach: each is waited for once, not once a file.
static DEAD: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// What --no-fetch does.
pub fn turn_off() {
    OFF.store(true, Ordering::Relaxed);
}

pub fn allowed() -> bool {
    !OFF.load(Ordering::Relaxed) && std::env::var("V_NO_FETCH").map_or(true, |v| matches!(v.trim(), "" | "0"))
}

// -- where things are kept --

fn var(k: &str) -> Option<PathBuf> {
    std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from)
}

pub fn exe_dir() -> Option<PathBuf> {
    std::env::current_exe().ok()?.parent().map(Path::to_path_buf)
}

fn cache() -> Option<PathBuf> {
    let home = || var("HOME").map(|h| h.join(".cache"));
    if cfg!(windows) {
        // Not LOCALAPPDATA: a program started by a packaged (Store) app sees a
        // private copy of that folder, and what it keeps there nobody else finds.
        var("USERPROFILE").map(|h| h.join(".cache")).or_else(home)
    } else {
        var("XDG_CACHE_HOME").or_else(home)
    }
}

/// Where this tool's models live: model/ beside the executable, then the cache.
pub fn model_homes() -> Vec<PathBuf> {
    exe_dir().map(|d| d.join("model")).into_iter().chain(cache().map(|c| c.join(TOOL))).collect()
}

/// Where programs and libraries live, which the v-tools share: runtime/ beside
/// the executable, then one folder in the cache.
pub fn runtime_homes() -> Vec<PathBuf> {
    exe_dir().map(|d| d.join("runtime")).into_iter().chain(cache().map(|c| c.join("v-tools"))).collect()
}

/// The first of `homes` that holds `rel`.
pub fn find(homes: &[PathBuf], rel: &str) -> Option<PathBuf> {
    homes.iter().map(|h| h.join(rel)).find(|p| p.is_file())
}

/// The first of `homes` that can be written to.
pub fn writable(homes: &[PathBuf]) -> Result<PathBuf, String> {
    for d in homes {
        let probe = d.join(format!(".write-test-{}", std::process::id()));
        // Only what this call made is taken away again when it turns out unusable.
        let fresh = !d.exists();
        if fs::create_dir_all(d).is_ok() {
            if fs::write(&probe, b"").is_ok() {
                let _ = fs::remove_file(&probe);
                return Ok(d.clone());
            }
            if fresh {
                let _ = fs::remove_dir(d);
            }
        }
    }
    Err(format!("none of these folders can be written to: {}", list(homes)))
}

pub fn list(homes: &[PathBuf]) -> String {
    homes.iter().map(|h| h.display().to_string()).collect::<Vec<_>>().join(", ")
}

// -- asking --

/// Whether a person is asked before this much is downloaded. What is asked for
/// by name (--fetch) never asks, and neither does a run with nobody at the
/// keyboard: both say what they fetch, how large it is and its terms.
fn asks(bytes: u64, person: bool) -> bool {
    person && bytes > 256 << 20
}

fn size(bytes: u64) -> String {
    match bytes {
        b if b >= 1_000_000_000 => format!("{:.1} GB", b as f64 / 1e9),
        b if b >= 1_000_000 => format!("{:.0} MB", b as f64 / 1e6),
        b => format!("{:.0} kB", (b as f64 / 1e3).max(1.0)),
    }
}

/// Say what is about to be downloaded, and ask first where `asks` says so.
/// An error means do not download, and says how to get by without.
pub fn consent(items: &[Item], into: &Path, asked_for: bool) -> Result<(), String> {
    if !allowed() {
        let names: Vec<String> = items.iter().map(|i| format!("{} from {}", i.name, i.url)).collect();
        return Err(format!("downloading is turned off (--no-fetch or V_NO_FETCH); by hand: put {} into {}", names.join(", "), into.display()));
    }
    for i in items {
        eprintln!("[{TOOL}] fetching {}: {} from {}", i.what, size(i.bytes), source(i, var("V_FETCH_FROM").as_deref()));
        eprintln!("[{TOOL}]   terms: {}", i.licence);
    }
    eprintln!("[{TOOL}]   into {} (once; --no-fetch or V_NO_FETCH=1 turns this off)", into.display());
    let person = std::io::stdin().is_terminal() && std::io::stderr().is_terminal();
    if !asked_for && asks(items.iter().map(|i| i.bytes).sum(), person) {
        eprint!("[{TOOL}] Enter to download, q then Enter to leave it: ");
        let _ = std::io::stderr().flush();
        let mut line = String::new();
        let _ = std::io::stdin().lock().read_line(&mut line);
        if line.trim().eq_ignore_ascii_case("q") {
            return Err("not downloaded, as asked".into());
        }
    }
    Ok(())
}

/// Where it comes from, for a person: the host, or the mirror that stands in.
fn source(item: &Item, mirror: Option<&Path>) -> String {
    match mirror {
        Some(m) => m.display().to_string(),
        None => host(item.url).to_string(),
    }
}

fn host(url: &str) -> &str {
    url.split("://").nth(1).and_then(|r| r.split('/').next()).filter(|h| !h.is_empty()).unwrap_or(url)
}

// -- fetching --

/// Download `item` into `dir`, or find it already there. Returns its path.
pub fn get(item: &Item, dir: &Path) -> Result<PathBuf, String> {
    get_from(item, dir, var("V_FETCH_FROM").as_deref())
}

fn get_from(item: &Item, dir: &Path, mirror: Option<&Path>) -> Result<PathBuf, String> {
    let dst = dir.join(item.name);
    // The length tells a file put there by hand and cut short from a whole one.
    let whole = || fs::metadata(&dst).is_ok_and(|m| m.is_file() && m.len() == item.bytes);
    if whole() {
        return Ok(dst);
    }
    fs::create_dir_all(dir).map_err(|e| format!("cannot make {}: {e}", dir.display()))?;
    let _lock = Lock::take(dir, item.name)?;
    if whole() {
        return Ok(dst); // another run brought it while this one waited
    }
    let part = dir.join(format!("{}.part", item.name));
    if dst.is_file() {
        settle(&dst, &part)?; // what is right in it is kept, the rest fetched
    }
    download(item, &part, mirror).map_err(|e| format!("{e}\n  by hand: get {} and save it as {}", item.url, dst.display()))?;
    settle(&part, &dst)?;
    Ok(dst)
}

fn download(item: &Item, part: &Path, mirror: Option<&Path>) -> Result<(), String> {
    let held = |p: &Path| fs::metadata(p).map_or(0, |m| m.len());
    loop {
        let before = held(part);
        if before > item.bytes {
            // Longer than the file itself: whatever follows it was appended later.
            File::options().write(true).open(part).and_then(|f| f.set_len(item.bytes)).map_err(|e| format!("{}: {e}", part.display()))?;
        }
        if before < item.bytes {
            transfer(item, part, mirror)?;
        }
        let got = held(part);
        if got == item.bytes && sha256::of_file(part)? == item.sha256 {
            return Ok(());
        }
        let _ = fs::remove_file(part);
        if before == 0 {
            return Err(format!(
                "{} is not the file this version was made for ({got} bytes against {}, or another SHA-256), so it was not kept. What is published there may have changed: look for a newer {TOOL}",
                item.name, item.bytes
            ));
        }
        // The front half was left by an earlier run and did not fit: once more, whole.
    }
}

fn transfer(item: &Item, part: &Path, mirror: Option<&Path>) -> Result<(), String> {
    if let Some(folder) = mirror.filter(|m| m.is_dir()) {
        let from = folder.join(item.name);
        return fs::copy(&from, part).map(|_| ()).map_err(|e| format!("{} (V_FETCH_FROM): {e}", from.display()));
    }
    if !allowed() {
        return Err("downloading is turned off (--no-fetch or V_NO_FETCH)".into());
    }
    let url = match mirror {
        Some(m) if !m.to_string_lossy().contains("://") => return Err(format!("V_FETCH_FROM names {}, which is not a folder on this machine", m.display())),
        Some(m) => format!("{}/{}", m.to_string_lossy().trim_end_matches('/'), item.name),
        None => item.url.to_string(),
    };
    let dead = || DEAD.lock().unwrap_or_else(|e| e.into_inner());
    if dead().iter().any(|h| h == host(&url)) {
        return Err(format!("no connection to {}, which this run has already tried", host(&url)));
    }
    let mut c = Command::new(system_tool("curl"));
    c.args(["-L", "--fail", "--retry", "2", "--retry-delay", "2", "--connect-timeout", "10", "-C", "-", "-o"]).arg(part);
    // A stalled line counts as a broken one: under 1 kB/s for a minute.
    c.args(["--speed-limit", "1000", "--speed-time", "60"]);
    c.arg(if std::io::stderr().is_terminal() { "--progress-bar" } else { "-sS" });
    let status = c.arg(&url).stdin(Stdio::null()).stdout(Stdio::null()).status();
    match status {
        Ok(s) if s.success() => Ok(()),
        // The server cannot go on from the middle: once more from the start.
        Ok(s) if matches!(s.code(), Some(33 | 36)) && part.is_file() => {
            fs::remove_file(part).map_err(|e| format!("{}: {e}", part.display()))?;
            transfer(item, part, mirror)
        }
        Ok(s) if matches!(s.code(), Some(5 | 6 | 7)) || (s.code() == Some(28) && !part.is_file()) => {
            dead().push(host(&url).to_string());
            Err(format!("the download of {url} did not start (no connection to it)"))
        }
        Ok(s) => Err(format!("the download of {url} stopped ({}); run again to go on from there", curl_says(s.code()))),
        Err(e) => Err(format!("curl could not be started ({e}): it does the downloading")),
    }
}

fn curl_says(code: Option<i32>) -> String {
    match code {
        Some(5 | 6 | 7) => "no connection to it".into(),
        Some(22) => "the server refused it".into(),
        Some(23) => "it could not be written: is the disk full?".into(),
        Some(28) => "the line stalled".into(),
        Some(35 | 58 | 60 | 77) => "no secure connection: a proxy, or the clock, may be wrong".into(),
        Some(c) => format!("curl exit code {c}"),
        None => "curl was stopped".into(),
    }
}

/// What --fetch does with one file: it ends up in the first of `homes` that can
/// be written to, so that the folder of the executable is whole and can be
/// copied, even where this machine already holds the file further down the list.
pub fn gather(item: &Item, homes: &[PathBuf]) -> Result<PathBuf, String> {
    let to = writable(homes)?;
    let here = to.join(item.name);
    if here.is_file() && !good(item, &here) {
        // Damaged, whatever its length: out of the way of a good copy.
        fs::remove_file(&here).map_err(|e| format!("cannot replace the damaged {}: {e}", here.display()))?;
    }
    for from in homes.iter().filter(|h| **h != to).map(|h| h.join(item.name)) {
        if !to.join(item.name).exists() && good(item, &from) {
            let part = to.join(format!("{}.part", item.name));
            let _lock = Lock::take(&to, item.name)?;
            eprintln!("[{TOOL}] copying {} from {}", item.what, from.display());
            fs::copy(&from, &part).map_err(|e| format!("cannot copy {} to {}: {e}", from.display(), part.display()))?;
            settle(&part, &to.join(item.name))?;
        }
    }
    get(item, &to)
}

/// Whether `path` is this very file, by length and then by SHA-256.
pub fn good(item: &Item, path: &Path) -> bool {
    fs::metadata(path).is_ok_and(|m| m.is_file() && m.len() == item.bytes) && sha256::of_file(path).is_ok_and(|h| h == item.sha256)
}

/// Download an archive and unpack it as `<home>/<folder>`, which appears only
/// when it is whole. `members` picks what to take out (all of it when empty),
/// `strip` drops leading folders, `proof` is a file that must be there after.
pub fn unpack(item: &Item, home: &Path, folder: &str, members: &[&str], strip: u32, proof: &str) -> Result<PathBuf, String> {
    let dst = home.join(folder);
    if dst.join(proof).is_file() {
        return Ok(dst);
    }
    let mut archive = get(item, home)?;
    if !good(item, &archive) {
        // Put there by hand, of the right length and still not the file.
        let _ = fs::remove_file(&archive);
        archive = get(item, home)?;
    }
    let _lock = Lock::take(home, folder)?;
    if dst.join(proof).is_file() {
        return Ok(dst);
    }
    let tmp = home.join(format!("{folder}.unpacking"));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).map_err(|e| format!("cannot make {}: {e}", tmp.display()))?;
    // Windows' own tar reads zip too; a GNU tar earlier on PATH does not.
    let out = Command::new(system_tool("tar"))
        .arg("-xf")
        .arg(&archive)
        .arg("-C")
        .arg(&tmp)
        .arg(format!("--strip-components={strip}"))
        .args(members)
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("tar could not be started ({e}): it does the unpacking"))?;
    if !out.status.success() || !tmp.join(proof).is_file() {
        let _ = fs::remove_dir_all(&tmp);
        return Err(format!("{} did not unpack as expected: {}", archive.display(), String::from_utf8_lossy(&out.stderr).trim()));
    }
    let _ = fs::remove_dir_all(&dst); // one without its proof: never whole
    settle(&tmp, &dst)?;
    let _ = fs::remove_file(&archive);
    Ok(dst)
}

/// Rename, with patience: a virus scanner may hold a new file for a moment.
fn settle(from: &Path, to: &Path) -> Result<(), String> {
    let mut last = String::new();
    for wait in [0, 100, 400, 1500, 3000] {
        std::thread::sleep(Duration::from_millis(wait));
        match fs::rename(from, to) {
            Ok(()) => return Ok(()),
            Err(e) => last = e.to_string(),
        }
    }
    Err(format!("cannot rename {} to {}: {last}", from.display(), to.display()))
}

/// Held while one run brings one thing; the others wait for it. The system
/// lets go of it when the run ends, however it ends.
struct Lock {
    file: Option<File>,
    path: PathBuf,
}

impl Lock {
    fn take(dir: &Path, name: &str) -> Result<Lock, String> {
        let path = dir.join(format!(".{name}.lock"));
        let file = File::options().create(true).truncate(false).write(true).open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        if file.try_lock().is_err() {
            eprintln!("[{TOOL}] another run is fetching {name}: waiting for it");
            file.lock().map_err(|e| format!("{}: {e}", path.display()))?;
        }
        Ok(Lock { file: Some(file), path })
    }
}

impl Drop for Lock {
    fn drop(&mut self) {
        drop(self.file.take());
        let _ = fs::remove_file(&self.path);
    }
}

/// The system's own copy of a tool on Windows, so a Git or MSYS one earlier on
/// PATH cannot change what happens; elsewhere the one on PATH.
pub fn system_tool(name: &str) -> PathBuf {
    if cfg!(windows) {
        if let Some(p) = var("SystemRoot").map(|r| r.join("System32").join(format!("{name}.exe"))).filter(|p| p.is_file()) {
            return p;
        }
    }
    PathBuf::from(name)
}

#[cfg(test)]
mod tests {
    use super::*;

    // SHA-256 of "abcdef"
    const ABCDEF: &str = "bef57ec7f53a6d40beb640a780a639c83bc29ac8a9816f1fc6c5c6dcd93c4721";
    const IT: Item = Item { what: "a test", name: "t.bin", url: "https://nowhere.invalid/t.bin", bytes: 6, sha256: ABCDEF, licence: "none" };

    fn room(name: &str) -> (PathBuf, PathBuf) {
        let root = std::env::temp_dir().join(format!("{TOOL}-fetch-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let (from, to) = (root.join("from"), root.join("to"));
        fs::create_dir_all(&from).unwrap();
        fs::create_dir_all(&to).unwrap();
        (from, to)
    }

    #[test]
    fn a_good_file_is_kept_and_a_changed_one_is_not() {
        let (from, to) = room("good");
        fs::write(from.join("t.bin"), b"abcdeX").unwrap();
        assert!(get_from(&IT, &to, Some(&from)).unwrap_err().contains("not the file"));
        assert!(!to.join("t.bin").exists() && !to.join("t.bin.part").exists());
        fs::write(from.join("t.bin"), b"abcdef").unwrap();
        assert_eq!(fs::read(get_from(&IT, &to, Some(&from)).unwrap()).unwrap(), b"abcdef");
        // Nothing is left beside it, and the second time needs no source.
        assert_eq!(fs::read_dir(&to).unwrap().count(), 1);
        assert!(get_from(&IT, &to, None).is_ok());
        let _ = fs::remove_dir_all(to.parent().unwrap());
    }

    #[test]
    fn what_an_earlier_run_left_is_used_or_thrown_away() {
        let (from, to) = room("left");
        fs::write(from.join("t.bin"), b"abcdef").unwrap();
        // Whole, with something appended after it: cut back, no transfer.
        fs::write(to.join("t.bin.part"), b"abcdef and more").unwrap();
        assert!(get_from(&IT, &to, Some(Path::new("no-such-folder"))).is_ok());
        fs::remove_file(to.join("t.bin")).unwrap();
        // The right length and the wrong bytes: fetched again.
        fs::write(to.join("t.bin.part"), b"XXXXXX").unwrap();
        assert_eq!(fs::read(get_from(&IT, &to, Some(&from)).unwrap()).unwrap(), b"abcdef");
        let _ = fs::remove_dir_all(to.parent().unwrap());
    }

    #[test]
    fn a_file_put_there_by_hand_is_checked() {
        let (from, to) = room("hand");
        fs::write(from.join("t.bin"), b"abcdef").unwrap();
        fs::write(to.join("t.bin"), b"abc").unwrap(); // cut short
        assert_eq!(fs::read(get_from(&IT, &to, Some(&from)).unwrap()).unwrap(), b"abcdef");
        assert!(good(&IT, &to.join("t.bin")));
        fs::write(to.join("t.bin"), b"abcdeX").unwrap();
        assert!(!good(&IT, &to.join("t.bin")));
        let _ = fs::remove_dir_all(to.parent().unwrap());
    }

    #[test]
    fn what_the_cache_holds_is_copied_beside_the_executable() {
        let (cache, beside) = room("gather");
        fs::write(cache.join("t.bin"), b"abcdef").unwrap();
        assert_eq!(gather(&IT, &[beside.clone(), cache.clone()]).unwrap(), beside.join("t.bin"));
        assert!(good(&IT, &beside.join("t.bin")) && cache.join("t.bin").is_file());
        fs::write(beside.join("t.bin"), b"abcdeX").unwrap(); // the right length, damaged
        assert!(good(&IT, &gather(&IT, &[beside.clone(), cache.clone()]).unwrap()));
        let _ = fs::remove_dir_all(beside.parent().unwrap());
    }

    #[test]
    fn a_mirror_that_is_not_there_is_named() {
        let (_, to) = room("mirror");
        assert!(get_from(&IT, &to, Some(Path::new("Q:/no-such-folder"))).unwrap_err().contains("not a folder"));
        assert_eq!(source(&IT, None), "nowhere.invalid");
        assert_eq!(source(&IT, Some(Path::new("file:///x"))), "file:///x");
        let _ = fs::remove_dir_all(to.parent().unwrap());
    }

    #[test]
    fn a_person_is_asked_only_before_a_large_download() {
        assert!(!asks(200 << 20, true));
        assert!(asks(468_000_000, true));
        assert!(!asks(3_000_000_000, false));
    }

    #[test]
    fn says_sizes_as_people_do() {
        assert_eq!(size(2_770_232_576), "2.8 GB");
        assert_eq!(size(12_594_863), "13 MB");
        assert_eq!(size(137_969), "138 kB");
    }
}

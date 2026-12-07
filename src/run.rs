//! Running stages. Every command is printed before it runs and written to
//! run.txt with its exit code and time, so a run can be repeated by hand.

use std::ffi::{OsStr, OsString};
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

pub struct Runner {
    log: File,
    /// Prepended to PATH for every stage (cuBLASLt on Windows).
    pub path_prefix: Option<PathBuf>,
    /// The last few kilobytes the most recent stage wrote to stderr.
    pub last_stderr: String,
}

fn quote(a: &OsStr) -> String {
    let s = a.to_string_lossy();
    // Quote anything a shell could read as more than one plain word.
    let word = |c: char| c.is_ascii_alphanumeric() || "_-./:\\=,+".contains(c);
    if s.is_empty() || !s.chars().all(word) {
        format!("\"{s}\"")
    } else {
        s.into_owned()
    }
}

/// Child output turned into plain ASCII as it streams. Consoles differ in
/// font and code page; a table drawn with box characters or a logo made of
/// blocks comes out as garbage on some of them, and ASCII never does.
#[derive(Default)]
struct Plain {
    /// The start of a multi-byte character cut off by the end of a read.
    carry: Vec<u8>,
}

impl Plain {
    fn feed(&mut self, chunk: &[u8]) -> Vec<u8> {
        let mut buf = std::mem::take(&mut self.carry);
        buf.extend_from_slice(chunk);
        let mut out = Vec::with_capacity(buf.len());
        let mut rest = &buf[..];
        while !rest.is_empty() {
            // The valid text at the front, then either an invalid byte run
            // (`bad`), or a character cut short by the end of this read.
            let (good, bad) = match std::str::from_utf8(rest) {
                Ok(s) => (s.len(), 0),
                Err(e) => (e.valid_up_to(), e.error_len().unwrap_or(0)),
            };
            for c in String::from_utf8_lossy(&rest[..good]).chars() {
                match c {
                    c if c.is_ascii() => out.push(c as u8),
                    '\u{2500}' | '\u{2501}' | '\u{2550}' | '\u{2010}'..='\u{2015}' | '\u{2212}' => out.push(b'-'),
                    '\u{2502}' | '\u{2503}' | '\u{2551}' => out.push(b'|'),
                    '\u{250c}'..='\u{254b}' | '\u{2552}'..='\u{256c}' => out.push(b'+'),
                    '\u{2580}'..='\u{259f}' | '\u{25a0}' => out.push(b'#'),
                    '\u{2026}' => out.extend(b"..."),
                    '\u{2192}' => out.extend(b"->"),
                    '\u{d7}' => out.push(b'x'),
                    '\u{b0}' => out.extend(b" deg"),
                    '\u{2018}' | '\u{2019}' => out.push(b'\''),
                    '\u{201c}' | '\u{201d}' => out.push(b'"'),
                    _ => out.push(b'?'),
                }
            }
            rest = &rest[good..];
            if bad > 0 {
                out.push(b'?');
                rest = &rest[bad..];
            } else if !rest.is_empty() {
                self.carry = rest.to_vec();
                break;
            }
        }
        out
    }
}

/// Copy a child's stream to our stderr as plain ASCII; return its last few kilobytes.
fn relay(mut pipe: impl Read) -> Vec<u8> {
    let (mut buf, mut plain, mut tail) = ([0u8; 4096], Plain::default(), Vec::new());
    while let Ok(n) = pipe.read(&mut buf) {
        if n == 0 {
            break;
        }
        let text = plain.feed(&buf[..n]);
        let _ = std::io::stderr().write_all(&text);
        tail.extend_from_slice(&text);
        if tail.len() > 16_384 {
            tail.drain(..tail.len() - 8192);
        }
    }
    tail
}

impl Runner {
    pub fn new(out_dir: &Path, header: &str) -> Result<Runner, String> {
        let path = out_dir.join("run.txt");
        let mut log = File::create(&path).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
        let _ = writeln!(log, "vdvlt {}  {}\n{header}", env!("CARGO_PKG_VERSION"), utc_now());
        Ok(Runner { log, path_prefix: None, last_stderr: String::new() })
    }

    pub fn note(&mut self, line: &str) {
        let _ = writeln!(self.log, "{line}");
    }

    pub fn stage(&mut self, label: &str, program: &Path, args: &[OsString], cwd: Option<&Path>) -> Result<(), String> {
        let line = std::iter::once(program.as_os_str()).chain(args.iter().map(OsString::as_os_str)).map(quote).collect::<Vec<_>>().join(" ");
        say!("{label}");
        say!("$ {line}");
        let mut cmd = Command::new(program);
        // A child's stdout goes to our stderr: vdvlt's own stdout carries only the answer.
        cmd.args(args).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
        if let Some(d) = cwd {
            cmd.current_dir(d);
        }
        if let Some(p) = &self.path_prefix {
            let old = std::env::var_os("PATH").unwrap_or_default();
            let joined = std::env::join_paths(std::iter::once(p.clone()).chain(std::env::split_paths(&old)));
            if let Ok(j) = joined {
                cmd.env("PATH", j);
            }
        }
        let t0 = Instant::now();
        let mut child = cmd.spawn().map_err(|e| format!("{label}: could not start {}: {e}", program.display()))?;
        // Both streams pass through as they come. The tail of stderr is kept:
        // the reason for a failure (out of memory, a missing file) is in there.
        let (stdout, stderr) = (child.stdout.take(), child.stderr.take());
        let tail = std::thread::scope(|s| {
            let other = stdout.map(|p| s.spawn(move || relay(p)));
            let tail = stderr.map(relay).unwrap_or_default();
            if let Some(h) = other {
                let _ = h.join();
            }
            tail
        });
        self.last_stderr = String::from_utf8_lossy(&tail).into_owned();
        let status = child.wait().map_err(|e| format!("{label}: lost track of {}: {e}", program.display()))?;
        let secs = t0.elapsed().as_secs_f32();
        // A crash or a loader failure prints nothing of its own: always record how it ended.
        let code = status.code().map(|c| c.to_string()).unwrap_or_else(|| "killed".into());
        let _ = writeln!(self.log, "\n[{label}]\n$ {line}\nexit {code}  {secs:.1} s");
        if status.success() {
            Ok(())
        } else {
            let last: Vec<&str> = self.last_stderr.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
            let _ = writeln!(self.log, "last lines:\n{}", last[last.len().saturating_sub(12)..].join("\n"));
            Err(format!("{label} failed with exit code {code}"))
        }
    }
}

pub fn utc_now() -> String {
    let s = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let (y, m, d) = civil((s / 86_400) as i64);
    let r = s % 86_400;
    format!("{y:04}-{m:02}-{d:02} {:02}:{:02}:{:02} UTC", r / 3600, r % 3600 / 60, r % 60)
}

/// Days since 1970-01-01 to a calendar date (proleptic Gregorian).
pub fn civil(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + i64::from(m <= 2), m, d)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn child_output_becomes_ascii_even_when_cut_mid_character() {
        let text = "ok \u{2500}\u{2500} \u{2588}\u{2588} 3\u{d7}4 90\u{b0} \u{65e5}\u{672c} done\r\n";
        let want = b"ok -- ## 3x4 90 deg ?? done\r\n".to_vec();
        let bytes = text.as_bytes();
        // Every possible split point, including inside a multi-byte character.
        for cut in 0..=bytes.len() {
            let mut p = Plain::default();
            let mut got = p.feed(&bytes[..cut]);
            got.extend(p.feed(&bytes[cut..]));
            assert_eq!(got, want, "cut at {cut}");
        }
        // Bytes that are not UTF-8 at all (a code-page console) do not stall the stream.
        let mut p = Plain::default();
        assert_eq!(p.feed(&[b'a', 0xE9, b'b', 0xFF, b'\n']), b"a?b?\n");
    }

    #[test]
    fn calendar_dates() {
        assert_eq!(civil(0), (1970, 1, 1));
        assert_eq!(civil(19_782), (2024, 2, 29));
        assert_eq!(civil(20_794), (2026, 12, 7));
    }
}

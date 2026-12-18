//! Image headers: pixel size and JPEG EXIF orientation, read without decoding.
//! The orientation walk mirrors the engine's (first Exif APP1, IFD0 tag
//! 0x0112, JPEG only, anything unexpected means upright), because the engine
//! loads frames upright and everything downstream must agree with it.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

pub struct Info {
    /// Stored size, before any EXIF rotation.
    pub w: u32,
    pub h: u32,
    /// 1..=8; 1 for PNG and for anything unreadable.
    pub orientation: u8,
    /// File offset of the 2-byte orientation value and its byte order.
    orient_at: Option<(u64, bool)>,
}

impl Info {
    /// Size as the engine sees it.
    pub fn upright(&self) -> (u32, u32) {
        if self.orientation >= 5 {
            (self.h, self.w)
        } else {
            (self.w, self.h)
        }
    }
}

pub fn info(path: &Path) -> Result<Info, String> {
    let bad = |what: &str| format!("{}: {what}", path.display());
    let mut f = File::open(path).map_err(|e| bad(&format!("cannot open: {e}")))?;
    let mut head = [0u8; 24];
    let n = read_up_to(&mut f, &mut head);
    if n >= 24 && head.starts_with(b"\x89PNG\r\n\x1a\n") && &head[12..16] == b"IHDR" {
        let w = u32::from_be_bytes([head[16], head[17], head[18], head[19]]);
        let h = u32::from_be_bytes([head[20], head[21], head[22], head[23]]);
        return Ok(Info { w, h, orientation: 1, orient_at: None });
    }
    if n < 2 || head[0] != 0xFF || head[1] != 0xD8 {
        return Err(bad("neither a JPEG nor a PNG"));
    }
    let (mut size, mut orient, mut orient_at) = (None, 1u8, None);
    let mut pos = 2u64;
    // A JPEG has a handful of segments before its pixels; the cap is for corrupt files.
    for _ in 0..4096 {
        let mut m = [0u8; 4];
        if f.seek(SeekFrom::Start(pos)).is_err() || f.read_exact(&mut m).is_err() || m[0] != 0xFF {
            break;
        }
        if m[1] == 0xDA || m[1] == 0xD9 {
            break;
        }
        let len = (u16::from_be_bytes([m[2], m[3]]) as u64).saturating_sub(2);
        let body = pos + 4;
        pos = body + len;
        match m[1] {
            // Start of frame (all coding modes); C4, C8 and CC are tables, not frames.
            0xC0..=0xCF if !matches!(m[1], 0xC4 | 0xC8 | 0xCC) => {
                let mut s = [0u8; 5];
                if f.read_exact(&mut s).is_ok() {
                    size = Some((u16::from_be_bytes([s[3], s[4]]) as u32, u16::from_be_bytes([s[1], s[2]]) as u32));
                }
            }
            0xE1 if orient_at.is_none() && orient == 1 => {
                let mut seg = vec![0u8; len as usize];
                if f.read_exact(&mut seg).is_err() {
                    break;
                }
                if let Some((off, le, v)) = exif_orientation(&seg) {
                    orient_at = Some((body + off as u64, le));
                    orient = if (1..=8).contains(&v) { v as u8 } else { 1 };
                }
            }
            _ => {}
        }
    }
    let (w, h) = size.ok_or_else(|| bad("JPEG without a frame header (truncated?)"))?;
    Ok(Info { w, h, orientation: orient, orient_at })
}

/// The exposure a JPEG's EXIF records, in stops: log2(time x ISO / aperture^2).
/// Two photos with the same number were exposed alike. None when the file
/// does not say (a PNG, a JPEG whose EXIF was stripped).
pub fn exposure(path: &Path) -> Option<f32> {
    let mut f = File::open(path).ok()?;
    // EXIF sits at the front of the file, before any thumbnail's worth of pixels.
    let mut head = vec![0u8; 1 << 17];
    let n = read_up_to(&mut f, &mut head);
    let head = &head[..n];
    let at = head.windows(6).position(|w| w == b"Exif\0\0")?;
    let t = &head[at + 6..];
    let le = match t.get(..2)? {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    let u16at = |o: usize| t.get(o..o.checked_add(2)?).map(|b| if le { u16::from_le_bytes([b[0], b[1]]) } else { u16::from_be_bytes([b[0], b[1]]) });
    let u32at = |o: usize| t.get(o..o.checked_add(4)?).map(|b| if le { u32::from_le_bytes([b[0], b[1], b[2], b[3]]) } else { u32::from_be_bytes([b[0], b[1], b[2], b[3]]) });
    // The entry of `tag` in the directory at `ifd`.
    let entry = |ifd: usize, tag: u16| (0..u16at(ifd)? as usize).map(|i| ifd + 2 + i * 12).find(|e| u16at(*e) == Some(tag));
    let ratio = |e: usize| {
        let o = u32at(e + 8)? as usize;
        Some(u32at(o)? as f32 / u32at(o + 4)? as f32)
    };
    let sub = u32at(entry(u32at(4)? as usize, 0x8769)? + 8)? as usize;
    let (time, stop) = (ratio(entry(sub, 0x829A)?)?, ratio(entry(sub, 0x829D)?)?);
    let iso = entry(sub, 0x8827)?;
    // The sensitivity is a short or a long, by the writer's taste.
    let iso = if u16at(iso + 2)? == 4 { u32at(iso + 8)? as f32 } else { u16at(iso + 8)? as f32 };
    let ev = (time * iso / (stop * stop)).log2();
    ev.is_finite().then_some(ev)
}

fn read_up_to(f: &mut File, buf: &mut [u8]) -> usize {
    let mut n = 0;
    while n < buf.len() {
        match f.read(&mut buf[n..]) {
            Ok(0) | Err(_) => break,
            Ok(k) => n += k,
        }
    }
    n
}

/// In an APP1 body: (offset of the orientation value, little-endian?, value).
fn exif_orientation(seg: &[u8]) -> Option<(usize, bool, u16)> {
    if seg.len() < 14 || &seg[..6] != b"Exif\0\0" {
        return None;
    }
    let t = &seg[6..];
    let le = match &t[..2] {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    let u16at = |o: usize| t.get(o..o + 2).map(|b| if le { u16::from_le_bytes([b[0], b[1]]) } else { u16::from_be_bytes([b[0], b[1]]) });
    let u32at = |o: usize| t.get(o..o + 4).map(|b| if le { u32::from_le_bytes([b[0], b[1], b[2], b[3]]) } else { u32::from_be_bytes([b[0], b[1], b[2], b[3]]) });
    let ifd = u32at(4)? as usize;
    let count = u16at(ifd)? as usize;
    for i in 0..count {
        let e = ifd.checked_add(2 + i * 12)?;
        if u16at(e)? == 0x0112 {
            return Some((6 + e + 8, le, u16at(e + 8)?));
        }
    }
    None
}

/// Set a copied JPEG's orientation tag to "upright" in place, so that readers
/// which honour EXIF and readers which ignore it see the same pixels.
pub fn clear_orientation(path: &Path) -> Result<(), String> {
    let bad = |e: std::io::Error| format!("{}: cannot reset the orientation tag: {e}", path.display());
    let Some((at, le)) = info(path)?.orient_at else {
        return Ok(());
    };
    let mut f = std::fs::OpenOptions::new().write(true).open(path).map_err(bad)?;
    f.seek(SeekFrom::Start(at)).map_err(bad)?;
    f.write_all(&if le { 1u16.to_le_bytes() } else { 1u16.to_be_bytes() }).map_err(bad)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fsx;

    /// A structurally valid JPEG head: SOI, APP0, Exif APP1 with the given
    /// orientation, a frame header for w x h, then the scan marker.
    pub fn jpeg(w: u16, h: u16, orientation: Option<u16>, le: bool) -> Vec<u8> {
        let mut b = vec![0xFF, 0xD8, 0xFF, 0xE0, 0, 4, b'J', b'F'];
        if let Some(o) = orientation {
            let u16b = |v: u16| if le { v.to_le_bytes() } else { v.to_be_bytes() };
            let u32b = |v: u32| if le { v.to_le_bytes() } else { v.to_be_bytes() };
            let mut t = Vec::new();
            t.extend(if le { *b"II" } else { *b"MM" });
            t.extend(u16b(42));
            t.extend(u32b(8));
            t.extend(u16b(2)); // two entries
            t.extend(u16b(0x010F)); // Make: skipped
            t.extend(u16b(2));
            t.extend(u32b(1));
            t.extend(u32b(0));
            t.extend(u16b(0x0112));
            t.extend(u16b(3));
            t.extend(u32b(1));
            t.extend(u16b(o));
            t.extend(u16b(0));
            t.extend(u32b(0));
            let len = (2 + 6 + t.len()) as u16;
            b.extend([0xFF, 0xE1]);
            b.extend(len.to_be_bytes());
            b.extend(b"Exif\0\0");
            b.extend(t);
        }
        b.extend([0xFF, 0xC2, 0, 11, 8]);
        b.extend(h.to_be_bytes());
        b.extend(w.to_be_bytes());
        b.extend([3, 0, 0, 0, 0, 0, 0xFF, 0xDA]);
        b
    }

    #[test]
    fn sizes_orientation_and_reset() {
        let d = fsx::test_dir("img");
        let p = d.join("a.jpg");
        for le in [true, false] {
            std::fs::write(&p, jpeg(4000, 3000, Some(6), le)).unwrap();
            let i = info(&p).unwrap();
            assert_eq!((i.w, i.h, i.orientation, i.upright()), (4000, 3000, 6, (3000, 4000)));
            clear_orientation(&p).unwrap();
            let i = info(&p).unwrap();
            assert_eq!((i.orientation, i.upright()), (1, (4000, 3000)));
        }
        std::fs::write(&p, jpeg(640, 480, None, true)).unwrap();
        assert_eq!(info(&p).unwrap().orientation, 1);
        std::fs::write(&p, jpeg(640, 480, Some(99), true)).unwrap();
        assert_eq!(info(&p).unwrap().orientation, 1);

        let mut png = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR".to_vec();
        png.extend(800u32.to_be_bytes());
        png.extend(600u32.to_be_bytes());
        std::fs::write(&p, &png).unwrap(); // PNG content under a .jpg name: content wins
        let i = info(&p).unwrap();
        assert_eq!((i.w, i.h, i.orientation), (800, 600, 1));

        // Truncated and hostile input: an error or "upright", never a panic.
        let full = jpeg(10, 10, Some(8), false);
        for cut in 0..full.len() {
            std::fs::write(&p, &full[..cut]).unwrap();
            let _ = info(&p);
        }
        std::fs::write(&p, b"GIF89a").unwrap();
        assert!(info(&p).is_err());
        let _ = std::fs::remove_dir_all(d);
    }
}

//! Point clouds as the engine writes them: binary little-endian PLY, one
//! `vertex` element with float x y z and uchar red green blue.

use crate::fsx;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;

#[derive(Default, Debug)]
pub struct Cloud {
    pub xyz: Vec<[f32; 3]>,
    pub rgb: Vec<[u8; 3]>,
}

fn type_size(t: &str) -> Option<usize> {
    Some(match t {
        "char" | "uchar" | "int8" | "uint8" => 1,
        "short" | "ushort" | "int16" | "uint16" => 2,
        "int" | "uint" | "float" | "int32" | "uint32" | "float32" => 4,
        "double" | "float64" => 8,
        _ => return None,
    })
}

/// Reserve room for `n` items or say plainly that memory ran out, instead of
/// aborting the process.
pub fn reserve<T>(v: &mut Vec<T>, n: usize, what: &str) -> Result<(), String> {
    v.try_reserve_exact(n).map_err(|_| {
        format!("not enough memory for {what} ({n} items, {} MB)", n.saturating_mul(std::mem::size_of::<T>()) >> 20)
    })
}

pub fn read(path: &Path) -> Result<Cloud, String> {
    let bad = |what: &str| format!("{}: {what}", path.display());
    let file = std::fs::File::open(path).map_err(|e| bad(&format!("cannot open: {e}")))?;
    let size = file.metadata().map(|m| m.len()).unwrap_or(0);
    let mut r = BufReader::with_capacity(1 << 20, file);

    // Header: lines until end_header. Bounded, so a file that is not a PLY
    // cannot make us read gigabytes looking for a newline.
    let (mut n, mut stride, mut header_len) = (None::<usize>, 0usize, 0u64);
    let (mut off_xyz, mut off_rgb) = ([None::<usize>; 3], [None::<usize>; 3]);
    let (mut in_vertex, mut binary, mut first) = (false, false, true);
    loop {
        let mut line = Vec::new();
        let got = r.by_ref().take(1024).read_until(b'\n', &mut line).map_err(|e| bad(&format!("read failed: {e}")))?;
        if got == 0 || !line.ends_with(b"\n") || header_len > 65_536 {
            return Err(bad("not a PLY file (no end_header)"));
        }
        header_len += got as u64;
        let line = String::from_utf8_lossy(&line);
        let w: Vec<&str> = line.split_whitespace().collect();
        if first {
            if w != ["ply"] {
                return Err(bad("not a PLY file"));
            }
            first = false;
            continue;
        }
        match w.as_slice() {
            ["end_header"] => break,
            ["format", f, ..] => binary = *f == "binary_little_endian",
            ["element", name, count] => {
                in_vertex = *name == "vertex";
                if in_vertex {
                    n = count.parse().ok();
                } else if n.is_none() {
                    return Err(bad("an element comes before vertex: not an engine point cloud"));
                }
            }
            ["property", "list", ..] if in_vertex => return Err(bad("list property in vertex")),
            ["property", t, name] if in_vertex => {
                let sz = type_size(t).ok_or_else(|| bad(&format!("unknown property type {t}")))?;
                let float = matches!(*t, "float" | "float32");
                let byte = matches!(*t, "uchar" | "uint8");
                match *name {
                    "x" | "y" | "z" if float => off_xyz[(name.as_bytes()[0] - b'x') as usize] = Some(stride),
                    "red" if byte => off_rgb[0] = Some(stride),
                    "green" if byte => off_rgb[1] = Some(stride),
                    "blue" if byte => off_rgb[2] = Some(stride),
                    _ => {}
                }
                stride += sz;
            }
            _ => {}
        }
    }
    if !binary {
        return Err(bad("only binary_little_endian PLY is read"));
    }
    let n = n.ok_or_else(|| bad("no vertex element"))?;
    let [Some(ox), Some(oy), Some(oz)] = off_xyz else {
        return Err(bad("vertex has no float x y z"));
    };
    let need = (n as u64).saturating_mul(stride as u64);
    if size < header_len + need {
        return Err(bad(&format!("truncated: header promises {n} points, file holds {}", (size - header_len.min(size)) / stride.max(1) as u64)));
    }

    let mut c = Cloud::default();
    reserve(&mut c.xyz, n, "the point cloud")?;
    reserve(&mut c.rgb, n, "the point colours")?;
    let f = |b: &[u8], o: usize| f32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
    let mut buf = vec![0u8; stride * 4096.min(n.max(1))];
    let mut left = n;
    while left > 0 {
        let take = left.min(4096);
        let chunk = &mut buf[..take * stride];
        r.read_exact(chunk).map_err(|e| bad(&format!("read failed: {e}")))?;
        for p in chunk.chunks_exact(stride) {
            c.xyz.push([f(p, ox), f(p, oy), f(p, oz)]);
            c.rgb.push(match off_rgb {
                [Some(r), Some(g), Some(b)] => [p[r], p[g], p[b]],
                _ => [0, 0, 0],
            });
        }
        left -= take;
    }
    Ok(c)
}

/// Same layout as the engine's scene.ply, so every reader of one reads the other.
pub fn write(path: &Path, n: usize, points: impl Iterator<Item = ([f32; 3], [u8; 3])>) -> Result<(), String> {
    fsx::write_atomic(path, |w| {
        write!(
            w,
            "ply
format binary_little_endian 1.0
element vertex {n}
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
end_header
"
        )?;
        for (p, c) in points {
            let mut rec = [0u8; 15];
            rec[0..4].copy_from_slice(&p[0].to_le_bytes());
            rec[4..8].copy_from_slice(&p[1].to_le_bytes());
            rec[8..12].copy_from_slice(&p[2].to_le_bytes());
            rec[12..15].copy_from_slice(&c);
            w.write_all(&rec)?;
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_and_extra_properties() {
        let dir = fsx::test_dir("ply");
        let p = dir.join("a.ply");
        let xyz = vec![[1.0, -2.0, 3.5], [0.0, 0.25, -9.0]];
        let rgb = vec![[1, 2, 3], [250, 128, 0]];
        write(&p, xyz.len(), xyz.iter().copied().zip(rgb.iter().copied())).unwrap();
        let c = read(&p).unwrap();
        assert_eq!((c.xyz, c.rgb), (xyz.clone(), rgb.clone()));

        // A PLY with an alpha byte and a leading comment, as other tools write.
        let mut b = b"ply\nformat binary_little_endian 1.0\ncomment hi\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nproperty uchar alpha\nend_header\n".to_vec();
        for v in [7.0f32, 8.0, 9.0] {
            b.extend(v.to_le_bytes());
        }
        b.extend([10, 20, 30, 255]);
        std::fs::write(&p, &b).unwrap();
        let c = read(&p).unwrap();
        assert_eq!((c.xyz, c.rgb), (vec![[7.0, 8.0, 9.0]], vec![[10, 20, 30]]));

        // Cut short: refused, not read as garbage.
        std::fs::write(&p, &b[..b.len() - 3]).unwrap();
        assert!(read(&p).err().unwrap().contains("truncated"));
        std::fs::write(&p, b"not a ply at all").unwrap();
        assert!(read(&p).is_err());
        let _ = std::fs::remove_dir_all(dir);
    }
}

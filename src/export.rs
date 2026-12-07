//! Point-cloud and camera file formats, each written directly and streamed:
//! no exporter holds a second copy of the cloud.

use crate::fsx;
use crate::json;
use crate::m3::{self, M3, V3};
use std::io::{self, Write};
use std::path::Path;

/// A cloud seen through a rotation: `at(i)` is point i in the rotated frame.
pub struct Pts<'a> {
    pub xyz: &'a [[f32; 3]],
    pub rgb: &'a [[u8; 3]],
    pub r: M3,
}

impl Pts<'_> {
    pub fn len(&self) -> usize {
        self.xyz.len()
    }
    pub fn at(&self, i: usize) -> V3 {
        let p = self.xyz[i];
        m3::mulv(&self.r, [p[0] as f64, p[1] as f64, p[2] as f64])
    }
    pub fn at32(&self, i: usize) -> [f32; 3] {
        let p = self.at(i);
        [p[0] as f32, p[1] as f32, p[2] as f32]
    }
}

fn too_big(what: &str, n: usize) -> io::Error {
    io::Error::other(format!("{n} points are more than one {what} file can hold"))
}

/// Point-cloud GLB. glTF defines COLOR_0 as linear, so the photos' sRGB bytes
/// are linearised (spec-following viewers would otherwise brighten every
/// point twice) and kept as 16-bit, because 8-bit linear bands the shadows.
/// VEC4, not VEC3: vertex attributes need 4-byte strides.
pub fn glb(path: &Path, p: &Pts) -> Result<(), String> {
    let n = p.len();
    let (pb, cb) = (n as u64 * 12, n as u64 * 8);
    let mut lin = [0u16; 256];
    for (i, v) in lin.iter_mut().enumerate() {
        let c = i as f64 / 255.0;
        let l = if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) };
        *v = (l * 65535.0).round_ties_even() as u16;
    }
    let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for i in 0..n {
        let v = p.at32(i);
        for k in 0..3 {
            lo[k] = lo[k].min(v[k]);
            hi[k] = hi[k].max(v[k]);
        }
    }
    let list = |v: [f32; 3]| format!("[{},{},{}]", json::num(v[0] as f64), json::num(v[1] as f64), json::num(v[2] as f64));
    let bounds = if n > 0 { format!(",\"min\":{},\"max\":{}", list(lo), list(hi)) } else { String::new() };
    let mut js = format!(
        "{{\"asset\":{{\"version\":\"2.0\",\"generator\":\"vdvlt\"}},\"scene\":0,\"scenes\":[{{\"nodes\":[0]}}],\"nodes\":[{{\"mesh\":0}}],\
         \"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":0,\"COLOR_0\":1}},\"mode\":0}}]}}],\
         \"buffers\":[{{\"byteLength\":{}}}],\
         \"bufferViews\":[{{\"buffer\":0,\"byteOffset\":0,\"byteLength\":{pb},\"target\":34962}},{{\"buffer\":0,\"byteOffset\":{pb},\"byteLength\":{cb},\"target\":34962}}],\
         \"accessors\":[{{\"bufferView\":0,\"componentType\":5126,\"count\":{n},\"type\":\"VEC3\"{bounds}}},\
         {{\"bufferView\":1,\"componentType\":5123,\"normalized\":true,\"count\":{n},\"type\":\"VEC4\"}}]}}",
        pb + cb
    );
    while js.len() % 4 != 0 {
        js.push(' ');
    }
    let total = 28 + js.len() as u64 + pb + cb;
    fsx::write_atomic(path, |w| {
        if total > u32::MAX as u64 {
            return Err(too_big("GLB", n));
        }
        w.write_all(&0x46546C67u32.to_le_bytes())?;
        w.write_all(&2u32.to_le_bytes())?;
        w.write_all(&(total as u32).to_le_bytes())?;
        w.write_all(&(js.len() as u32).to_le_bytes())?;
        w.write_all(&0x4E4F534Au32.to_le_bytes())?;
        w.write_all(js.as_bytes())?;
        w.write_all(&((pb + cb) as u32).to_le_bytes())?;
        w.write_all(&0x004E4942u32.to_le_bytes())?;
        for i in 0..n {
            for v in p.at32(i) {
                w.write_all(&v.to_le_bytes())?;
            }
        }
        for c in p.rgb {
            for v in [lin[c[0] as usize], lin[c[1] as usize], lin[c[2] as usize], 65535] {
                w.write_all(&v.to_le_bytes())?;
            }
        }
        Ok(())
    })
}

/// LAS 1.2, point format 2 (XYZ + RGB). Stored Z-up as (x, -z, y), a rotation
/// of the Y-up frame, because every LAS tool reads Z as height. LAS keeps
/// i32 = (v - offset) / scale; the scale is the largest power of ten no
/// coarser than float32 at this extent, so nothing is lost and i32 keeps
/// headroom. `date` is (year, day of year).
pub fn las(path: &Path, p: &Pts, date: (u16, u16)) -> Result<(), String> {
    let n = p.len();
    let zup = |i: usize| {
        let v = p.at(i);
        [v[0], -v[2], v[1]]
    };
    let (mut lo, mut hi) = ([0.0f64; 3], [0.0f64; 3]);
    if n > 0 {
        (lo, hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for i in 0..n {
            let v = zup(i);
            for k in 0..3 {
                lo[k] = lo[k].min(v[k]);
                hi[k] = hi[k].max(v[k]);
            }
        }
    }
    let extent = (0..3).map(|k| hi[k] - lo[k]).fold(0.0f64, f64::max);
    let scale = if extent > 0.0 { 10f64.powf((extent / 16_777_216.0).log10().floor()) } else { 1e-3 };
    let offset = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, (lo[2] + hi[2]) / 2.0];
    let q = |v: f64, k: usize| ((v - offset[k]) / scale).round_ties_even();
    // Bounds as stored, so header and points agree to the last digit.
    let stored = |b: [f64; 3]| [0, 1, 2].map(|k| offset[k] + q(b[k], k) * scale);
    let (lo, hi) = (stored(lo), stored(hi));

    fsx::write_atomic(path, |w| {
        if n > u32::MAX as usize {
            return Err(too_big("LAS 1.2", n));
        }
        let name = |s: &str| {
            let mut b = [0u8; 32];
            b[..s.len()].copy_from_slice(s.as_bytes());
            b
        };
        w.write_all(b"LASF")?;
        w.write_all(&[0; 20])?; // source id, encoding, project GUID
        w.write_all(&[1, 2])?; // version 1.2
        w.write_all(&name("OTHER"))?;
        w.write_all(&name("vdvlt"))?;
        w.write_all(&date.1.to_le_bytes())?;
        w.write_all(&date.0.to_le_bytes())?;
        w.write_all(&227u16.to_le_bytes())?; // header size
        w.write_all(&227u32.to_le_bytes())?; // offset to points
        w.write_all(&0u32.to_le_bytes())?; // no variable-length records
        w.write_all(&[2])?; // point format
        w.write_all(&26u16.to_le_bytes())?; // record length
        w.write_all(&(n as u32).to_le_bytes())?;
        w.write_all(&(n as u32).to_le_bytes())?; // all are return 1
        w.write_all(&[0; 16])?;
        for v in [scale, scale, scale, offset[0], offset[1], offset[2], hi[0], lo[0], hi[1], lo[1], hi[2], lo[2]] {
            w.write_all(&v.to_le_bytes())?;
        }
        for i in 0..n {
            let v = zup(i);
            let mut rec = [0u8; 26];
            for k in 0..3 {
                rec[k * 4..k * 4 + 4].copy_from_slice(&(q(v[k], k) as i32).to_le_bytes());
            }
            rec[14] = 0b001001; // return 1 of 1
            for k in 0..3 {
                rec[20 + k * 2..22 + k * 2].copy_from_slice(&(p.rgb[i][k] as u16 * 257).to_le_bytes());
            }
            w.write_all(&rec)?;
        }
        Ok(())
    })
}

/// Space-separated "x y z r g b" text.
pub fn xyz(path: &Path, p: &Pts) -> Result<(), String> {
    fsx::write_atomic(path, |w| {
        for i in 0..p.len() {
            let (v, c) = (p.at(i), p.rgb[i]);
            writeln!(w, "{:.6} {:.6} {:.6} {} {} {}", v[0], v[1], v[2], c[0], c[1], c[2])?;
        }
        Ok(())
    })
}

/// Binary PCD 0.7. rgb is PCL's packed float: the bits of 0x00RRGGBB.
pub fn pcd(path: &Path, p: &Pts) -> Result<(), String> {
    let n = p.len();
    fsx::write_atomic(path, |w| {
        write!(
            w,
            "VERSION 0.7\nFIELDS x y z rgb\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\nWIDTH {n}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n}\nDATA binary\n"
        )?;
        for i in 0..n {
            for v in p.at32(i) {
                w.write_all(&v.to_le_bytes())?;
            }
            let c = p.rgb[i];
            w.write_all(&((c[0] as u32) << 16 | (c[1] as u32) << 8 | c[2] as u32).to_le_bytes())?;
        }
        Ok(())
    })
}

// --- npz: a zip of .npy arrays, stored uncompressed -------------------------

struct Crc {
    table: [u32; 256],
    crc: u32,
    len: u64,
}

impl Crc {
    fn new() -> Crc {
        let mut table = [0u32; 256];
        for (i, t) in table.iter_mut().enumerate() {
            let mut c = i as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
            }
            *t = c;
        }
        Crc { table, crc: !0, len: 0 }
    }
}

impl Write for Crc {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        for &b in buf {
            self.crc = self.table[((self.crc ^ b as u32) & 0xFF) as usize] ^ (self.crc >> 8);
        }
        self.len += buf.len() as u64;
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn npy_header(w: &mut dyn Write, descr: &str, shape: &[usize]) -> io::Result<()> {
    let dims: String = shape.iter().map(|d| format!("{d}, ")).collect();
    let mut h = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': ({}), }}", dims.trim_end());
    // Magic (6) + version (2) + length (2) + header, padded to a multiple of 64, newline last.
    while (10 + h.len() + 1) % 64 != 0 {
        h.push(' ');
    }
    h.push('\n');
    w.write_all(b"\x93NUMPY\x01\x00")?;
    w.write_all(&(h.len() as u16).to_le_bytes())?;
    w.write_all(h.as_bytes())
}

fn f32s(w: &mut dyn Write, v: impl Iterator<Item = f64>) -> io::Result<()> {
    for x in v {
        w.write_all(&(x as f32).to_le_bytes())?;
    }
    Ok(())
}

/// numpy archive: xyz [N,3] f32, rgb [N,3] u8, poses_c2w [M,4,4] f32,
/// intrinsics_K [M,3,3] f32, upright_R [3,3] f32 (the rotation applied).
/// Stored, not deflated: float coordinates barely compress, and stored needs
/// no compressor here. numpy reads both the same way.
pub fn npz(path: &Path, p: &Pts, c2w: &[[f64; 16]], k: &[[f64; 9]], r_fix: &M3) -> Result<(), String> {
    type Body<'a> = Box<dyn Fn(&mut dyn Write) -> io::Result<()> + 'a>;
    let (n, m) = (p.len(), c2w.len());
    let entries: Vec<(&str, Body)> = vec![
        ("xyz.npy", Box::new(move |w| {
            npy_header(w, "<f4", &[n, 3])?;
            for i in 0..n {
                for v in p.at32(i) {
                    w.write_all(&v.to_le_bytes())?;
                }
            }
            Ok(())
        })),
        ("rgb.npy", Box::new(move |w| {
            npy_header(w, "|u1", &[n, 3])?;
            p.rgb.iter().try_for_each(|c| w.write_all(c))
        })),
        ("poses_c2w.npy", Box::new(move |w| {
            npy_header(w, "<f4", &[m, 4, 4])?;
            f32s(w, c2w.iter().flatten().copied())
        })),
        ("intrinsics_K.npy", Box::new(move |w| {
            npy_header(w, "<f4", &[m, 3, 3])?;
            f32s(w, k.iter().flatten().copied())
        })),
        ("upright_R.npy", Box::new(move |w| {
            npy_header(w, "<f4", &[3, 3])?;
            f32s(w, r_fix.iter().flatten().copied())
        })),
    ];
    fsx::write_atomic(path, |w| {
        let mut dir = Vec::new();
        let mut at = 0u64;
        for (name, body) in &entries {
            // Sizes and checksum go in front of the data, so each body runs
            // twice: once into the checksum, once into the file.
            let mut crc = Crc::new();
            body(&mut crc)?;
            let (sum, len) = (!crc.crc, crc.len);
            if len > u32::MAX as u64 || at > u32::MAX as u64 {
                return Err(too_big("npz", n));
            }
            let mut head = Vec::new();
            head.extend(20u16.to_le_bytes()); // version needed
            head.extend([0u8; 2]); // flags
            head.extend([0u8; 2]); // method: stored
            head.extend(0u16.to_le_bytes()); // time
            head.extend(0x21u16.to_le_bytes()); // date: 1980-01-01
            head.extend(sum.to_le_bytes());
            head.extend((len as u32).to_le_bytes());
            head.extend((len as u32).to_le_bytes());
            head.extend((name.len() as u16).to_le_bytes());
            head.extend(0u16.to_le_bytes()); // extra length
            w.write_all(&0x0403_4B50u32.to_le_bytes())?;
            w.write_all(&head)?;
            w.write_all(name.as_bytes())?;
            body(w)?;
            dir.extend(0x0201_4B50u32.to_le_bytes());
            dir.extend(20u16.to_le_bytes()); // version made by
            dir.extend(&head);
            dir.extend([0u8; 2 + 2 + 2 + 4]); // comment, disk, internal and external attributes
            dir.extend((at as u32).to_le_bytes());
            dir.extend(name.as_bytes());
            at += 30 + name.len() as u64 + len;
        }
        if at > u32::MAX as u64 {
            return Err(too_big("npz", n));
        }
        w.write_all(&dir)?;
        w.write_all(&0x0605_4B50u32.to_le_bytes())?;
        w.write_all(&[0u8; 4])?;
        w.write_all(&(entries.len() as u16).to_le_bytes())?;
        w.write_all(&(entries.len() as u16).to_le_bytes())?;
        w.write_all(&(dir.len() as u32).to_le_bytes())?;
        w.write_all(&(at as u32).to_le_bytes())?;
        w.write_all(&[0u8; 2])
    })
}

// --- cameras ---------------------------------------------------------------

/// One camera as a trainer wants it: pose and pinhole intrinsics in the pixel
/// frame of the image file named `name`.
pub struct Cam {
    pub name: String,
    pub c2w: [f64; 16],
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    pub w: u32,
    pub h: u32,
}

/// COLMAP text model: cameras.txt, images.txt, points3D.txt in `sparse`.
/// The cloud is thinned to about 300,000 points: trainers use it only to start from.
pub fn colmap(sparse: &Path, cams: &[Cam], p: &Pts) -> Result<usize, String> {
    fsx::write_atomic(&sparse.join("cameras.txt"), |w| {
        writeln!(w, "# CAMERA_ID MODEL WIDTH HEIGHT fx fy cx cy")?;
        for (i, c) in cams.iter().enumerate() {
            writeln!(w, "{} PINHOLE {} {} {:.6} {:.6} {:.6} {:.6}", i + 1, c.w, c.h, c.fx, c.fy, c.cx, c.cy)?;
        }
        Ok(())
    })?;
    fsx::write_atomic(&sparse.join("images.txt"), |w| {
        writeln!(w, "# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME")?;
        for (i, c) in cams.iter().enumerate() {
            let m = &c.c2w;
            // World-to-camera: R^T and -R^T t.
            let rw: M3 = [[m[0], m[4], m[8]], [m[1], m[5], m[9]], [m[2], m[6], m[10]]];
            let t = m3::scale(m3::mulv(&rw, [m[3], m[7], m[11]]), -1.0);
            let q = m3::quat(&rw);
            writeln!(w, "{} {:.9} {:.9} {:.9} {:.9} {:.9} {:.9} {:.9} {} {}\n", i + 1, q[0], q[1], q[2], q[3], t[0], t[1], t[2], i + 1, c.name)?;
        }
        Ok(())
    })?;
    let step = (p.len() / 300_000).max(1);
    let mut kept = 0;
    fsx::write_atomic(&sparse.join("points3D.txt"), |w| {
        writeln!(w, "# POINT3D_ID X Y Z R G B ERROR TRACK[]")?;
        for i in (0..p.len()).step_by(step) {
            let (v, c) = (p.at32(i), p.rgb[i]);
            kept += 1;
            writeln!(w, "{kept} {:.6} {:.6} {:.6} {} {} {} 0.0", v[0], v[1], v[2], c[0], c[1], c[2])?;
        }
        Ok(())
    })?;
    Ok(kept)
}

/// transforms.json for Nerfstudio, instant-ngp and the trainers that read it.
/// Camera axes go from OpenCV to OpenGL (Y up, -Z forward) by negating the Y
/// and Z columns. Intrinsics are written once when every camera shares a
/// pixel frame, and per frame when some are stored rotated.
pub fn transforms(path: &Path, cams: &[Cam], per_frame: bool) -> Result<(), String> {
    let intr = |c: &Cam, pad: &str| {
        format!(
            "{pad}\"fl_x\": {},\n{pad}\"fl_y\": {},\n{pad}\"cx\": {},\n{pad}\"cy\": {},\n{pad}\"w\": {},\n{pad}\"h\": {},\n",
            json::num(c.fx),
            json::num(c.fy),
            json::num(c.cx),
            json::num(c.cy),
            c.w,
            c.h
        )
    };
    let mut s = String::from("{\n  \"camera_model\": \"OPENCV\",\n");
    s.push_str(&intr(&cams[0], "  "));
    s.push_str("  \"_convention\": \"OpenGL (Y-up, -Z forward); DVLT c2w flipped via diag(1,-1,-1,1)\",\n  \"_colmap_compatible\": true,\n  \"frames\": [\n");
    for (i, c) in cams.iter().enumerate() {
        s.push_str(&format!("    {{\n      \"file_path\": {},\n", json::quote(&format!("colmap/images/{}", c.name))));
        if per_frame {
            s.push_str(&intr(c, "      "));
        }
        s.push_str("      \"transform_matrix\": [\n");
        for r in 0..4 {
            let m = &c.c2w[r * 4..r * 4 + 4];
            s.push_str(&format!("        [{}, {}, {}, {}]{}\n", json::num(m[0]), json::num(-m[1]), json::num(-m[2]), json::num(m[3]), if r < 3 { "," } else { "" }));
        }
        s.push_str(&format!("      ]\n    }}{}\n", if i + 1 < cams.len() { "," } else { "" }));
    }
    s.push_str("  ]\n}\n");
    fsx::write_text(path, &s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_matches_the_standard_check_value() {
        let mut c = Crc::new();
        c.write_all(b"123456789").unwrap();
        assert_eq!(!c.crc, 0xCBF4_3926);
    }

    #[test]
    fn npy_headers_are_64_byte_aligned() {
        for shape in [vec![0, 3], vec![486_865, 3], vec![3, 3], vec![58, 4, 4]] {
            let mut b = Vec::new();
            npy_header(&mut b, "<f4", &shape).unwrap();
            assert_eq!(b.len() % 64, 0);
            assert!(b.ends_with(b"\n"));
            assert_eq!(u16::from_le_bytes([b[8], b[9]]) as usize, b.len() - 10);
        }
    }

    #[test]
    fn las_header_is_227_bytes_and_bounds_hold_every_point() {
        let dir = fsx::test_dir("las");
        let xyz = vec![[0.0f32, 1.0, 2.0], [-3.5, 0.25, 7.0], [10.0, -2.0, 0.5]];
        let rgb = vec![[255u8, 0, 128]; 3];
        let p = Pts { xyz: &xyz, rgb: &rgb, r: m3::IDENT };
        let path = dir.join("a.las");
        las(&path, &p, (2026, 341)).unwrap();
        let b = std::fs::read(&path).unwrap();
        assert_eq!(b.len(), 227 + 3 * 26);
        let f = |o: usize| f64::from_le_bytes(b[o..o + 8].try_into().unwrap());
        let (scale, off) = (f(131), [f(155), f(163), f(171)]);
        let (max, min) = ([f(179), f(195), f(211)], [f(187), f(203), f(219)]);
        for i in 0..3 {
            let rec = &b[227 + i * 26..];
            let want = [xyz[i][0] as f64, -(xyz[i][2] as f64), xyz[i][1] as f64];
            for k in 0..3 {
                let v = i32::from_le_bytes(rec[k * 4..k * 4 + 4].try_into().unwrap()) as f64 * scale + off[k];
                assert!((v - want[k]).abs() <= scale, "{v} vs {}", want[k]);
                assert!(v >= min[k] - 1e-12 && v <= max[k] + 1e-12);
            }
            assert_eq!(u16::from_le_bytes([rec[20], rec[21]]), 65535);
        }
        // An empty cloud and a single point still give a valid file.
        las(&path, &Pts { xyz: &[], rgb: &[], r: m3::IDENT }, (2026, 1)).unwrap();
        assert_eq!(std::fs::read(&path).unwrap().len(), 227);
        las(&path, &Pts { xyz: &xyz[..1], rgb: &rgb[..1], r: m3::IDENT }, (2026, 1)).unwrap();
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn glb_lengths_add_up() {
        let dir = fsx::test_dir("glb");
        let xyz = vec![[0.0f32, 1.0, 2.0], [-3.5, 0.25, 7.0]];
        let rgb = vec![[255u8, 0, 128], [1, 2, 3]];
        let path = dir.join("a.glb");
        glb(&path, &Pts { xyz: &xyz, rgb: &rgb, r: m3::IDENT }).unwrap();
        let b = std::fs::read(&path).unwrap();
        let u = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
        assert_eq!((u(0), u(4), u(8)), (0x46546C67, 2, b.len()));
        let jl = u(12);
        assert_eq!(jl % 4, 0);
        let doc = json::parse(std::str::from_utf8(&b[20..20 + jl]).unwrap()).unwrap();
        assert_eq!(doc.get("accessors").unwrap().arr().unwrap()[0].get("max").unwrap().nums(3).unwrap(), vec![0.0, 1.0, 7.0]);
        assert_eq!(u(20 + jl), 2 * 20);
        assert_eq!(b.len(), 28 + jl + 40);
        // White stays full scale, black stays zero.
        let col = &b[28 + jl + 24..];
        assert_eq!(u16::from_le_bytes([col[0], col[1]]), 65535);
        assert_eq!(u16::from_le_bytes([col[2], col[3]]), 0);
        let _ = std::fs::remove_dir_all(dir);
    }
}

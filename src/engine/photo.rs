//! Photos to the tensor the network takes: decode, turn upright by the EXIF
//! tag, resize so the long side is the working size, cut to whole patches,
//! normalise, and pad every photo to the largest of the set.
//!
//! The arithmetic follows dvlt.cu's include/dvlt_preprocess.h step for step
//! (itself a port of the reference loader), so the model sees the pixels it
//! was trained on. What differs is the JPEG decoder: a pixel can come out a
//! level or two of 255 apart, which is far below what moves the result.

use super::encoder::Frames;
use super::out::{MEAN, STD};
use super::weights::PATCH;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// One photo as stored: rows of r, g, b.
struct Pixels {
    rgb: Vec<u8>,
    w: usize,
    h: usize,
}

/// A photo at the working size: [h, w, 3] in 0..1.
struct Small {
    rgb: Vec<f32>,
    w: usize,
    h: usize,
}

/// The size a `w` x `h` photo is resized to, then the size it is cut to.
/// The long side becomes `size`; each side is then cut down to whole patches.
pub fn sizes(w: usize, h: usize, size: usize) -> ((usize, usize), (usize, usize)) {
    let scale = size as f32 / w.max(h) as f32;
    let (nw, nh) = ((w as f32 * scale).round() as usize, (h as f32 * scale).round() as usize);
    ((nw, nh), (nw / PATCH * PATCH, nh / PATCH * PATCH))
}

fn decode(path: &Path) -> Result<Pixels, String> {
    let bad = |what: String| format!("{}: {what}", path.display());
    let bytes = std::fs::read(path).map_err(|e| bad(format!("cannot read: {e}")))?;
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        let mut d = png::Decoder::new(&bytes[..]);
        // Palettes become colours and 16-bit samples lose their low byte.
        d.set_transformations(png::Transformations::normalize_to_color8());
        let mut r = d.read_info().map_err(|e| bad(format!("not a readable PNG: {e}")))?;
        let mut buf = vec![0u8; r.output_buffer_size()];
        let f = r.next_frame(&mut buf).map_err(|e| bad(format!("not a readable PNG: {e}")))?;
        let (w, h) = (f.width as usize, f.height as usize);
        // Transparency is dropped, not blended: the colour under it is kept.
        let n = match f.color_type {
            png::ColorType::Grayscale => 1,
            png::ColorType::GrayscaleAlpha => 2,
            png::ColorType::Rgb => 3,
            png::ColorType::Rgba => 4,
            png::ColorType::Indexed => return Err(bad("a PNG palette that did not expand".into())),
        };
        let rgb = buf[..w * h * n].chunks_exact(n).flat_map(|p| if n < 3 { [p[0], p[0], p[0]] } else { [p[0], p[1], p[2]] }).collect();
        return Ok(Pixels { rgb, w, h });
    }
    if !bytes.starts_with(&[0xFF, 0xD8]) {
        return Err(bad("neither a JPEG nor a PNG".into()));
    }
    let mut d = jpeg_decoder::Decoder::new(&bytes[..]);
    let px = d.decode().map_err(|e| bad(format!("not a readable JPEG: {e}")))?;
    let info = d.info().ok_or_else(|| bad("a JPEG without a header".into()))?;
    let (w, h) = (info.width as usize, info.height as usize);
    let rgb: Vec<u8> = match info.pixel_format {
        jpeg_decoder::PixelFormat::RGB24 => px,
        jpeg_decoder::PixelFormat::L8 => px.iter().flat_map(|&v| [v, v, v]).collect(),
        jpeg_decoder::PixelFormat::L16 => px.chunks_exact(2).flat_map(|p| [(u16::from_ne_bytes([p[0], p[1]]) >> 8) as u8; 3]).collect(),
        // Ink to light: each colour is what its ink and the black leave.
        jpeg_decoder::PixelFormat::CMYK32 => px
            .chunks_exact(4)
            .flat_map(|p| {
                let k = 255 - p[3] as u32;
                [0, 1, 2].map(|c| ((255 - p[c] as u32) * k / 255) as u8)
            })
            .collect(),
    };
    if rgb.len() != w * h * 3 {
        return Err(bad("the JPEG's pixels do not match its header".into()));
    }
    Ok(Pixels { rgb, w, h })
}

/// Undo a stored EXIF orientation (2..=8). Orientations 5 to 8 swap the sides.
fn upright(p: Pixels, orientation: u8) -> Pixels {
    if !(2..=8).contains(&orientation) {
        return p;
    }
    let (w, h) = (p.w, p.h);
    let (nw, nh) = if orientation >= 5 { (h, w) } else { (w, h) };
    let mut out = vec![0u8; nw * nh * 3];
    for dy in 0..nh {
        for dx in 0..nw {
            let (sx, sy) = match orientation {
                2 => (w - 1 - dx, dy),
                3 => (w - 1 - dx, h - 1 - dy),
                4 => (dx, h - 1 - dy),
                5 => (dy, dx),
                6 => (dy, h - 1 - dx),
                7 => (w - 1 - dy, h - 1 - dx),
                _ => (w - 1 - dy, dx),
            };
            out[(dy * nw + dx) * 3..][..3].copy_from_slice(&p.rgb[(sy * w + sx) * 3..][..3]);
        }
    }
    Pixels { rgb: out, w: nw, h: nh }
}

/// One side of the resize. For every output pixel: where its window starts
/// in the source, how long it is, and the weights across it (a triangle,
/// widened when shrinking so that every source pixel is counted).
struct Axis {
    start: Vec<usize>,
    len: Vec<usize>,
    weights: Vec<f32>,
    /// Weights kept per output pixel.
    k: usize,
}

fn axis(from: usize, to: usize) -> Axis {
    let scale = from as f32 / to as f32;
    let wide = scale.max(1.0);
    let k = wide.ceil() as usize * 2 + 1;
    let mut a = Axis { start: vec![0; to], len: vec![0; to], weights: vec![0.0; to * k], k };
    for i in 0..to {
        let centre = (i as f32 + 0.5) * scale;
        let s = ((centre - wide + 0.5).floor() as i64).max(0) as usize;
        let e = ((centre + wide + 0.5).floor() as i64).min(from as i64).max(s as i64) as usize;
        let w = &mut a.weights[i * k..][..e - s];
        let mut sum = 0f32;
        for (j, w) in w.iter_mut().enumerate() {
            *w = (1.0 - (((s + j) as f32 + 0.5 - centre) / wide).abs()).max(0.0);
            sum += *w;
        }
        if sum > 0.0 {
            w.iter_mut().for_each(|w| *w /= sum);
        }
        (a.start[i], a.len[i]) = (s, e - s);
    }
    a
}

/// Resize to `nw` x `nh`, across then down, in 0..1.
fn resize(p: &Pixels, nw: usize, nh: usize) -> Vec<f32> {
    let (ax, ay) = (axis(p.w, nw), axis(p.h, nh));
    // A level of 255 as the number it stands for, looked up rather than divided.
    let level: [f32; 256] = std::array::from_fn(|v| v as f32 / 255.0);
    let mut across = vec![0f32; p.h * nw * 3];
    for (src, dst) in p.rgb.chunks_exact(p.w * 3).zip(across.chunks_exact_mut(nw * 3)) {
        for (x, o) in dst.chunks_exact_mut(3).enumerate() {
            let w = &ax.weights[x * ax.k..][..ax.len[x]];
            let mut acc = [0f32; 3];
            for (px, &wk) in src[ax.start[x] * 3..].chunks_exact(3).zip(w) {
                acc[0] += level[px[0] as usize] * wk;
                acc[1] += level[px[1] as usize] * wk;
                acc[2] += level[px[2] as usize] * wk;
            }
            o.copy_from_slice(&acc);
        }
    }
    let row = nw * 3;
    let mut out = vec![0f32; nh * row];
    for (y, o) in out.chunks_exact_mut(row).enumerate() {
        let w = &ay.weights[y * ay.k..][..ay.len[y]];
        for (src, &wk) in across[ay.start[y] * row..].chunks_exact(row).zip(w) {
            for (o, &v) in o.iter_mut().zip(src) {
                *o += v * wk;
            }
        }
    }
    out
}

fn load(path: &Path, size: usize) -> Result<Small, String> {
    // The tag is read as the camera exports read it: JPEG only, upright when in doubt.
    let orientation = crate::img::info(path).map(|i| i.orientation).unwrap_or(1);
    let p = upright(decode(path)?, orientation);
    let ((nw, nh), (cw, ch)) = sizes(p.w, p.h, size);
    if cw == 0 || ch == 0 {
        return Err(format!("{}: {} x {} is too narrow a strip to work with at {size} px", path.display(), p.w, p.h));
    }
    let full = resize(&p, nw, nh);
    let (top, left) = ((nh - ch) / 2, (nw - cw) / 2);
    let mut rgb = Vec::with_capacity(ch * cw * 3);
    for y in 0..ch {
        rgb.extend_from_slice(&full[((y + top) * nw + left) * 3..][..cw * 3]);
    }
    Ok(Small { rgb, w: cw, h: ch })
}

/// Every photo, in order, as the network's input: [S, 3, H, W], normalised,
/// each photo centred in the largest size of the set with zeros around it.
/// Photos are decoded on every core; a decoded photo is held only while it
/// is being resized.
pub fn read(paths: &[PathBuf], size: usize) -> Result<Frames, String> {
    let slots: Vec<Mutex<Option<Result<Small, String>>>> = paths.iter().map(|_| Mutex::new(None)).collect();
    let next = AtomicUsize::new(0);
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    std::thread::scope(|scope| {
        for _ in 0..cores.min(paths.len()) {
            scope.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(path) = paths.get(i) else { break };
                *slots[i].lock().unwrap() = Some(load(path, size));
            });
        }
    });
    let small: Vec<Small> = slots.into_iter().map(|s| s.into_inner().unwrap().unwrap_or_else(|| Err("a photo was not read".into()))).collect::<Result<_, _>>()?;

    let (h, w) = small.iter().fold((0, 0), |(h, w), f| (h.max(f.h), w.max(f.w)));
    let mut data = vec![0f32; small.len() * 3 * h * w];
    for (f, out) in small.iter().zip(data.chunks_exact_mut(3 * h * w)) {
        let (top, left) = ((h - f.h) / 2, (w - f.w) / 2);
        for (i, px) in f.rgb.chunks_exact(3).enumerate() {
            let at = (i / f.w + top) * w + i % f.w + left;
            for c in 0..3 {
                out[c * h * w + at] = (px[c] - MEAN[c]) / STD[c];
            }
        }
    }
    Ok(Frames { s: small.len(), h, w, data })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_working_size_is_whole_patches_with_the_long_side_at_most_the_size() {
        // 3:2 and 4:3 cameras, wide and upright, and a square.
        assert_eq!(sizes(6000, 4000, 504), ((504, 336), (504, 336)));
        assert_eq!(sizes(4000, 6000, 504), ((336, 504), (336, 504)));
        assert_eq!(sizes(4032, 3024, 504), ((504, 378), (504, 378)));
        assert_eq!(sizes(4288, 2848, 504), ((504, 335), (504, 322)), "a side just under a patch loses the whole patch");
        assert_eq!(sizes(1000, 1000, 336), ((336, 336), (336, 336)));
        assert_eq!(sizes(5000, 100, 504).1, (504, 0), "a strip thinner than a patch has nothing left");
    }

    #[test]
    fn weights_cover_the_source_and_sum_to_one() {
        for (from, to) in [(6000, 504), (504, 504), (300, 504), (4000, 336), (15, 14), (1, 14)] {
            let a = axis(from, to);
            let mut seen = vec![false; from];
            for i in 0..to {
                let w = &a.weights[i * a.k..][..a.len[i]];
                assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-5, "{from} to {to}, pixel {i}");
                assert!(a.start[i] + a.len[i] <= from);
                (a.start[i]..a.start[i] + a.len[i]).for_each(|j| seen[j] = true);
            }
            assert!(seen.iter().all(|&s| s) || from < to, "{from} to {to}: a source pixel is never read");
        }
    }

    #[test]
    fn a_flat_picture_stays_flat_and_an_edge_stays_put() {
        let flat = Pixels { rgb: vec![200; 90 * 60 * 3], w: 90, h: 60 };
        let out = resize(&flat, 42, 28);
        assert!(out.iter().all(|v| (v - 200.0 / 255.0).abs() < 1e-5));
        // Left half black, right half white: the middle column of the result is the step.
        let mut rgb = vec![0u8; 80 * 8 * 3];
        rgb.chunks_exact_mut(80 * 3).for_each(|row| row[40 * 3..].fill(255));
        let out = resize(&Pixels { rgb, w: 80, h: 8 }, 20, 2);
        assert!(out[9 * 3] < 0.2 && out[10 * 3] > 0.8, "{} {}", out[9 * 3], out[10 * 3]);
    }

    #[test]
    fn the_eight_orientations_put_the_marked_corner_where_exif_says() {
        // A 3 x 2 picture with one bright pixel at the stored top-left.
        let stored = || {
            let mut rgb = vec![0u8; 3 * 2 * 3];
            rgb[0] = 255;
            Pixels { rgb, w: 3, h: 2 }
        };
        // (orientation, upright width, upright height, where the pixel lands as x, y)
        for (o, w, h, x, y) in [(1, 3, 2, 0, 0), (2, 3, 2, 2, 0), (3, 3, 2, 2, 1), (4, 3, 2, 0, 1), (5, 2, 3, 0, 0), (6, 2, 3, 1, 0), (7, 2, 3, 1, 2), (8, 2, 3, 0, 2)] {
            let p = upright(stored(), o);
            assert_eq!((p.w, p.h), (w, h), "orientation {o}");
            assert_eq!(p.rgb.iter().position(|&v| v == 255), Some((y * w + x) * 3), "orientation {o}");
        }
    }

    /// The same photos through the CUDA engine's own reader (dvlt.cu's
    /// include/dvlt_preprocess.h, dumped by dvlt-vk's tools/dump_frames).
    /// The two decode JPEG with different libraries, so they agree to a
    /// fraction of one grey level, not to the bit. Needs files that are not
    /// in this repository:
    ///   VDVLT_PHOTOS=<folder> VDVLT_FRAMES=<frames.bin> cargo test --release -- --ignored reader
    #[test]
    #[ignore = "needs VDVLT_PHOTOS and VDVLT_FRAMES"]
    fn the_reader_agrees_with_the_cuda_engines() {
        let var = |k: &str| PathBuf::from(std::env::var_os(k).unwrap_or_else(|| panic!("set {k}")));
        let want = super::super::encoder::read_frames(&var("VDVLT_FRAMES")).unwrap();
        let got = read(&crate::frames::from_dir(&var("VDVLT_PHOTOS")).unwrap(), want.w.max(want.h)).unwrap();
        assert_eq!((got.s, got.h, got.w), (want.s, want.h, want.w));
        // One step of an 8-bit channel after normalising: 1/255 over the largest deviation divisor.
        let level = 1.0 / 255.0 / STD[0];
        let diff: Vec<f32> = got.data.iter().zip(&want.data).map(|(a, b)| (a - b).abs() / level).collect();
        let (worst, mean) = (diff.iter().fold(0f32, |m, &d| m.max(d)), diff.iter().sum::<f32>() / diff.len() as f32);
        let over = diff.iter().filter(|&&d| d > 1.0).count() as f32 / diff.len() as f32;
        eprintln!("worst {worst:.3} levels, mean {mean:.4} levels, {:.4}% over one level", over * 100.0);
        assert!(mean < 0.25 && worst < 4.0, "worst {worst} levels, mean {mean} levels");
    }
}

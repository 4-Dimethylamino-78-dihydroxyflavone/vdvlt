//! What a run leaves on disk, in the CUDA build's formats: scene.ply (one
//! coloured point per kept pixel) and poses.json (a camera per photo). Each
//! is written under a temporary name and renamed when it is complete.

use super::encoder::Frames;
use super::heads::Scene;
use super::pose::Poses;
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::Path;

pub const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
pub const STD: [f32; 3] = [0.229, 0.224, 0.225];

/// Which pixels become points: finite, at a sane depth, and not among the
/// least confident `drop` share (0 keeps everything).
pub fn keep(sc: &Scene, drop: f32) -> Vec<bool> {
    let sane = |i: usize| sc.depth[i] > 0.0 && sc.depth[i] < 1e4;
    let mut floor = -1e30f32;
    if drop > 0.0 {
        let mut cv: Vec<f32> = (0..sc.conf.len()).filter(|&i| sc.conf[i].is_finite() && sane(i)).map(|i| sc.conf[i]).collect();
        if !cv.is_empty() {
            let k = ((drop * cv.len() as f32) as usize).min(cv.len() - 1);
            cv.select_nth_unstable_by(k, f32::total_cmp);
            floor = cv[k];
        }
    }
    (0..sc.depth.len()).map(|i| sc.world[i * 3..i * 3 + 3].iter().all(|v| v.is_finite()) && sane(i) && sc.conf[i] >= floor).collect()
}

/// scene.ply: x y z as f32 and the pixel's colour, for every kept pixel.
/// Returns how many points went in.
pub fn write_ply(path: &Path, sc: &Scene, mask: &[bool], f: &Frames) -> Result<usize, String> {
    let px = f.h * f.w;
    let count = mask.iter().filter(|&&m| m).count();
    crate::fsx::write_atomic(path, |w| {
        write!(
            w,
            "ply\nformat binary_little_endian 1.0\nelement vertex {count}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
        )?;
        let mut point = [0u8; 15];
        for i in (0..mask.len()).filter(|&i| mask[i]) {
            let (frame, at) = (i / px, i % px);
            for k in 0..3 {
                point[k * 4..][..4].copy_from_slice(&sc.world[i * 3 + k].to_le_bytes());
            }
            for c in 0..3 {
                let v = (f.data[(frame * 3 + c) * px + at] * STD[c] + MEAN[c]).clamp(0.0, 1.0);
                point[12 + c] = (v * 255.0 + 0.5) as u8;
            }
            w.write_all(&point)?;
        }
        Ok(())
    })?;
    Ok(count)
}

/// poses.json: camera-to-world 4x4 and 3x3 intrinsics per photo.
pub fn write_poses(path: &Path, p: &Poses) -> Result<(), String> {
    let list = |v: &[f32]| v.iter().map(|x| format!("{x:.6}")).collect::<Vec<_>>().join(", ");
    let n = p.extr.len() / 16;
    let mut s = String::from("{\n  \"frames\": [\n");
    for i in 0..n {
        let _ = write!(
            s,
            "    {{\n      \"extrinsics_c2w\": [{}],\n      \"intrinsics\": [{}]\n    }}{}\n",
            list(&p.extr[i * 16..(i + 1) * 16]),
            list(&p.intr[i * 9..(i + 1) * 9]),
            if i + 1 < n { "," } else { "" }
        );
    }
    s.push_str("  ]\n}\n");
    crate::fsx::write_text(path, &s)
}

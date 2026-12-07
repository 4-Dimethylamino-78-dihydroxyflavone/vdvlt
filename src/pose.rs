//! Camera poses as the engine writes them: per frame a row-major 4x4
//! camera-to-world matrix (OpenCV axes: +X right, +Y down, +Z forward) and a
//! row-major 3x3 intrinsics matrix at the working resolution.

use crate::json;
use std::path::Path;

#[derive(Clone, Debug, PartialEq)]
pub struct Pose {
    pub c2w: [f64; 16],
    pub k: [f64; 9],
}

pub fn load(path: &Path) -> Result<Vec<Pose>, String> {
    let bad = |what: &str| format!("{}: {what}", path.display());
    let text = std::fs::read_to_string(path).map_err(|e| bad(&format!("cannot read: {e}")))?;
    let doc = json::parse(&text).map_err(|e| bad(&e))?;
    let frames = doc.get("frames").and_then(json::Json::arr).ok_or_else(|| bad("no \"frames\" array"))?;
    let mut out = Vec::with_capacity(frames.len());
    for (i, f) in frames.iter().enumerate() {
        let c2w = f.get("extrinsics_c2w").and_then(|v| v.nums(16)).ok_or_else(|| bad(&format!("frame {i}: extrinsics_c2w is not 16 numbers")))?;
        let k = f.get("intrinsics").and_then(|v| v.nums(9)).ok_or_else(|| bad(&format!("frame {i}: intrinsics is not 9 numbers")))?;
        if c2w.iter().chain(&k).any(|v| !v.is_finite()) {
            return Err(bad(&format!("frame {i} holds a number that is not finite: the reconstruction diverged")));
        }
        out.push(Pose { c2w: c2w.try_into().unwrap(), k: k.try_into().unwrap() });
    }
    if out.is_empty() {
        return Err(bad("no frames"));
    }
    Ok(out)
}

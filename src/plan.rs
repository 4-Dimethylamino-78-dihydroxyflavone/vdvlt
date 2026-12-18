//! From a frame count and the card's memory to a route, and from the input
//! to an output folder. Pure functions: no engine, no GPU, so they run in CI.

use crate::scan::Input;
use std::ffi::OsString;
use std::path::{Path, PathBuf};

/// Frame limits for one card. Tuned on 16 GB with the CUDA engine and scaled
/// by the memory left after a fixed ~2 GB (measured: 36 frames at 504 px =
/// 6.0 GB, 80 = 11.6 GB).
///
/// The engine inside vdvlt needs less, so the same limits hold for it with
/// room to spare. Measured 2026-12-18 on an RTX 4060 Ti, 4:3 photos (the
/// heaviest shape), 16 loop steps, peak over what the card held before:
///
///     6 at 504   1.0 GiB      80 at 504   6.3 GiB
///    24 at 504   2.4 GiB     110 at 448   7.0 GiB
///    56 at 504   4.9 GiB     120 at 336   4.7 GiB
///
/// which is about 0.6 GiB and 78 KiB a token. How far past these limits it
/// could go has not been tried.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Limits {
    pub n504: i64,
    pub n448: i64,
    pub n392: i64,
    pub nmax: i64,
}

pub fn limits(vram_mib: i64) -> Limits {
    // Snap to whole GiB first: drivers report a little under the card's size,
    // and every 16 GB card should get exactly 80 / 110 / 140 / 150.
    let v = (vram_mib + 512) / 1024 * 1024 - 2000;
    let n = |frames_at_16gb: i64| (frames_at_16gb * v + 7192) / 14384;
    Limits { n504: n(80), n448: n(110), n392: n(140), nmax: n(150) }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Route {
    /// One global-attention pass at this working resolution.
    Direct { size: u32 },
    /// Too many frames for one pass: vfold picks `keep` views that cover the
    /// set best, and those are reconstructed in one pass at `size`.
    Fold { keep: usize, size: u32 },
    Refuse(String),
}

/// The working resolution for this many frames in one pass.
pub fn size_for(count: usize, l: &Limits) -> u32 {
    let c = count as i64;
    if c > l.n392 {
        336
    } else if c > l.n448 {
        392
    } else if c > l.n504 {
        448
    } else {
        504
    }
}

/// The next step down the ladder, for a run that did not fit after all.
pub fn smaller(size: u32) -> Option<u32> {
    match size {
        504 => Some(448),
        448 => Some(392),
        392 => Some(336),
        _ => None,
    }
}

pub fn route(count: usize, l: &Limits, fold: usize) -> Route {
    if count < 2 {
        return Route::Refuse(format!("{count} image(s) found: reconstruction needs at least 2"));
    }
    if count as i64 <= l.nmax {
        return Route::Direct { size: size_for(count, l) };
    }
    let keep = fold.min(l.nmax.max(0) as usize);
    if keep < 2 {
        return Route::Refuse(format!("{count} frames, and this card has room for {} in one pass: too little video memory to reconstruct", l.nmax.max(0)));
    }
    Route::Fold { keep, size: size_for(keep, l) }
}

fn with_suffix(base: &Path, suffix: &str) -> PathBuf {
    let mut s: OsString = base.as_os_str().to_owned();
    s.push(suffix);
    PathBuf::from(s)
}

/// No output given: a sibling of the input, never inside an image folder
/// (a COLMAP or splat trainer pointed at that folder would ingest it).
pub fn default_output(input: &Input, list_folder_has_images: bool) -> PathBuf {
    match input {
        Input::Dir(d) => with_suffix(d, "_out_dvlt"),
        Input::Files(v) => {
            let folder = v[0].parent().unwrap_or(Path::new("."));
            with_suffix(folder, "_selection_out_dvlt")
        }
        Input::List(l) => {
            let stem = l.file_stem().unwrap_or_default().to_string_lossy();
            let folder = l.parent().unwrap_or(Path::new("."));
            if list_folder_has_images {
                // scene\vfold-60.txt -> scene_vfold-60_out_dvlt, beside scene.
                with_suffix(folder, &format!("_{stem}_out_dvlt"))
            } else {
                folder.join(format!("{stem}_out_dvlt"))
            }
        }
    }
}

/// The first of `out-2`, `out-3`, ... that does not exist yet.
#[allow(dead_code)] // for on_existing_output, once its policy is written
pub fn next_free_sibling(out: &Path) -> PathBuf {
    (2..).map(|n| with_suffix(out, &format!("-{n}"))).find(|p| !p.exists()).unwrap()
}

/// What to do when the output folder already holds a finished run.
#[derive(Debug, PartialEq)]
#[allow(dead_code)] // for on_existing_output, once its policy is written
pub enum Existing {
    /// Write into it again; the old scene is replaced file by file.
    Reuse,
    /// Leave it alone and write to this folder instead.
    Sibling(PathBuf),
    /// Stop and say why.
    Refuse(String),
}

/// Decide what happens when `out` already contains a `scene.ply`.
///
/// `explicit`    the user typed the folder with -o (or as a positional);
///               false means vdvlt derived it from the input's name.
/// `interactive` a person is at the keyboard (no --yes, stdin is a terminal).
///
/// Helpers: `next_free_sibling(out)` gives `<out>-2`, `<out>-3`, ...
pub fn on_existing_output(out: &Path, explicit: bool, interactive: bool) -> Existing {
    // TODO(human): choose the policy. Until then this matches reconstruct.bat:
    // always write into the existing folder.
    let _ = (out, explicit, interactive);
    Existing::Reuse
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_16_gb_card_keeps_the_tuned_numbers() {
        let want = Limits { n504: 80, n448: 110, n392: 140, nmax: 150 };
        assert_eq!(limits(16384), want);
        assert_eq!(limits(16380), want, "drivers report a little under 16 GiB");
        assert_eq!(limits(16384).nmax, 150);
        assert!(limits(24576).nmax > 150 && limits(8192).nmax < 150);
    }

    #[test]
    fn the_ladder_steps_down_then_folds() {
        let l = limits(16384);
        let r = |n| route(n, &l, 64);
        assert_eq!(r(6), Route::Direct { size: 504 });
        assert_eq!(r(80), Route::Direct { size: 504 });
        assert_eq!(r(81), Route::Direct { size: 448 });
        assert_eq!(r(111), Route::Direct { size: 392 });
        assert_eq!(r(141), Route::Direct { size: 336 });
        assert_eq!(r(150), Route::Direct { size: 336 });
        assert_eq!(r(151), Route::Fold { keep: 64, size: 504 });
        assert_eq!(route(5000, &l, 120), Route::Fold { keep: 120, size: 392 });
        assert_eq!(route(5000, &l, 900), Route::Fold { keep: 150, size: 336 }, "never more than one pass holds");
        assert!(matches!(r(1), Route::Refuse(_)) && matches!(r(0), Route::Refuse(_)));
        assert_eq!((smaller(504), smaller(392), smaller(336)), (Some(448), Some(336), None));
    }

    #[test]
    fn a_card_too_small_for_two_frames_is_refused() {
        let l = limits(2048);
        assert!(l.nmax < 2);
        assert!(matches!(route(500, &l, 64), Route::Refuse(_)));
        // A negative budget (a card smaller than the fixed overhead) must not wrap around.
        assert!(matches!(route(500, &limits(512), 64), Route::Refuse(_)));
    }

    #[test]
    fn the_default_output_is_a_sibling_of_the_input() {
        let d = |s: &str| PathBuf::from(s);
        assert_eq!(default_output(&Input::Dir(d("photos/scene.v2")), false), d("photos/scene.v2_out_dvlt"));
        assert_eq!(default_output(&Input::List(d("lists/vfold-60.txt")), false), d("lists/vfold-60_out_dvlt"));
        assert_eq!(default_output(&Input::List(d("photos/scene/vfold-60.txt")), true), d("photos/scene_vfold-60_out_dvlt"));
        assert_eq!(
            default_output(&Input::Files(vec![d("photos/scene/a.jpg"), d("photos/scene/b.jpg")]), false),
            d("photos/scene_selection_out_dvlt")
        );
    }
}

//! Camera poses from the rays the network predicted, on the host: it is a
//! few hundred points per photo and a handful of 9x9 problems.
//!
//! A pinhole camera sends pixel (x, y) to the ray direction K^-1 [x y 1]
//! turned by its rotation. So the map from a pixel to where its ray pierces
//! the plane z = 1 is a homography, and that homography holds the rotation
//! and the lens. Per photo: fit it on random 8-point samples, keep the fit
//! most points agree with, refit on those points, split it into rotation and
//! intrinsics. The camera position is the mean of the ray origins.
//!
//! Follows kernels/ransac_pose.cuh, in f32 like it.

use super::weights::PATCH;

const ITERS: usize = 100;
/// How far a point may land from its target and still agree with a fit.
const THR: f32 = 0.2;

pub struct Poses {
    /// Camera to world, row-major 4x4 per photo.
    pub extr: Vec<f32>,
    /// Row-major 3x3 per photo, in pixels.
    pub intr: Vec<f32>,
}

/// The Mersenne Twister the CUDA build draws its samples with (seed 42).
struct Mt {
    s: [u32; 624],
    i: usize,
}

impl Mt {
    fn new(seed: u32) -> Mt {
        let mut s = [0u32; 624];
        s[0] = seed;
        for i in 1..624 {
            s[i] = 1812433253u32.wrapping_mul(s[i - 1] ^ (s[i - 1] >> 30)).wrapping_add(i as u32);
        }
        Mt { s, i: 624 }
    }

    fn next(&mut self) -> u32 {
        if self.i == 624 {
            for k in 0..624 {
                let y = (self.s[k] & 0x8000_0000) | (self.s[(k + 1) % 624] & 0x7fff_ffff);
                self.s[k] = self.s[(k + 397) % 624] ^ (y >> 1) ^ if y & 1 != 0 { 0x9908_b0df } else { 0 };
            }
            self.i = 0;
        }
        let mut y = self.s[self.i];
        self.i += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    /// A whole number in lo..=hi, the way the CUDA build's C++ library turns
    /// 32 random bits into one (see `draws` for how that was pinned down).
    fn within(&mut self, lo: u32, hi: u32) -> u32 {
        let range = hi - lo + 1;
        let mut m = self.next() as u64 * range as u64;
        if (m as u32) < range {
            let floor = range.wrapping_neg() % range;
            while (m as u32) < floor {
                m = self.next() as u64 * range as u64;
            }
        }
        lo + (m >> 32) as u32
    }
}

/// Which 8 of the `n_sample` candidates each of the 100 tries uses: the
/// first 8 of a fresh shuffle, [ITERS, 8].
pub fn draws(n_sample: usize) -> Vec<usize> {
    let mut g = Mt::new(42);
    let mut out = Vec::with_capacity(ITERS * 8);
    for _ in 0..ITERS {
        let mut perm: Vec<usize> = (0..n_sample).collect();
        for k in 0..8 {
            let j = g.within(k as u32, n_sample as u32 - 1) as usize;
            perm.swap(k, j);
            out.push(perm[k]);
        }
    }
    out
}

/// Eigenvectors of a symmetric 9x9 by Jacobi rotations; they end up in v's
/// columns and the eigenvalues on a's diagonal.
fn jacobi9(a: &mut [f32; 81], v: &mut [f32; 81]) {
    for (i, e) in v.iter_mut().enumerate() {
        *e = if i / 9 == i % 9 { 1.0 } else { 0.0 };
    }
    for _ in 0..24 {
        let mut off = 0f32;
        for p in 0..9 {
            for q in p + 1..9 {
                off += a[p * 9 + q] * a[p * 9 + q];
            }
        }
        if off < 1e-22 {
            break;
        }
        for p in 0..9 {
            for q in p + 1..9 {
                let apq = a[p * 9 + q];
                if apq.abs() < 1e-22 {
                    continue;
                }
                let phi = 0.5 * (a[q * 9 + q] - a[p * 9 + p]) / apq;
                let t = (if phi >= 0.0 { 1.0 } else { -1.0 }) / (phi.abs() + (phi * phi + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..9 {
                    let (akp, akq) = (a[k * 9 + p], a[k * 9 + q]);
                    a[k * 9 + p] = c * akp - s * akq;
                    a[k * 9 + q] = s * akp + c * akq;
                }
                for k in 0..9 {
                    let (apk, aqk) = (a[p * 9 + k], a[q * 9 + k]);
                    a[p * 9 + k] = c * apk - s * aqk;
                    a[q * 9 + k] = s * apk + c * aqk;
                }
                for k in 0..9 {
                    let (vkp, vkq) = (v[k * 9 + p], v[k * 9 + q]);
                    v[k * 9 + p] = c * vkp - s * vkq;
                    v[k * 9 + q] = s * vkp + c * vkq;
                }
            }
        }
    }
}

/// The homography a set of point pairs agrees on best: the eigenvector of
/// the smallest eigenvalue, scaled so its last entry is 1.
fn homography(mut ata: [f32; 81]) -> [f32; 9] {
    let mut v = [0f32; 81];
    jacobi9(&mut ata, &mut v);
    let (mut mn, mut best) = (0, ata[0]);
    for k in 1..9 {
        if ata[k * 9 + k] < best {
            best = ata[k * 9 + k];
            mn = k;
        }
    }
    let mut h22 = v[8 * 9 + mn];
    if h22.abs() < 1e-30 {
        h22 = 1e-30;
    }
    std::array::from_fn(|k| v[k * 9 + mn] / h22)
}

/// Add one point pair (x, y) -> (u, v) to the 9x9 system, weighted.
fn add_pair(ata: &mut [f32; 81], x: f32, y: f32, u: f32, v: f32, ww: f32) {
    let a1 = [-x * ww, -y * ww, -ww, 0.0, 0.0, 0.0, x * u * ww, y * u * ww, u * ww];
    let a2 = [0.0, 0.0, 0.0, -x * ww, -y * ww, -ww, x * v * ww, y * v * ww, v * ww];
    for r in 0..9 {
        for c in 0..9 {
            ata[r * 9 + c] += a1[r] * a1[c] + a2[r] * a2[c];
        }
    }
}

/// How far h sends (x, y) from (u, v).
fn miss(h: &[f32; 9], x: f32, y: f32, u: f32, v: f32) -> f32 {
    let px = h[0] * x + h[1] * y + h[2];
    let py = h[3] * x + h[4] * y + h[5];
    let pz = (h[6] * x + h[7] * y + h[8]).max(1e-8);
    let (ex, ey) = (px / pz - u, py / pz - v);
    (ex * ex + ey * ey).sqrt()
}

/// Split A into a rotation R and a lower-triangular L with A = R L, both
/// row-major, L's diagonal made positive.
fn ql3(a: &[f32; 9]) -> ([f32; 9], [f32; 9]) {
    let mut at = [0f32; 9];
    for i in 0..3 {
        for j in 0..3 {
            at[i * 3 + j] = a[i * 3 + (2 - j)];
        }
    }
    let (mut q, mut r) = ([0f32; 9], [0f32; 9]);
    for j in 0..3 {
        let mut vv = [at[j], at[3 + j], at[6 + j]];
        for i in 0..j {
            let dot = q[i] * vv[0] + q[3 + i] * vv[1] + q[6 + i] * vv[2];
            r[i * 3 + j] = dot;
            vv[0] -= dot * q[i];
            vv[1] -= dot * q[3 + i];
            vv[2] -= dot * q[6 + i];
        }
        let nrm = (vv[0] * vv[0] + vv[1] * vv[1] + vv[2] * vv[2]).sqrt() + 1e-30;
        r[j * 3 + j] = nrm;
        q[j] = vv[0] / nrm;
        q[3 + j] = vv[1] / nrm;
        q[6 + j] = vv[2] / nrm;
    }
    let (mut rot, mut low) = ([0f32; 9], [0f32; 9]);
    for i in 0..3 {
        for j in 0..3 {
            rot[i * 3 + j] = q[i * 3 + (2 - j)];
            low[i * 3 + j] = r[(2 - i) * 3 + (2 - j)];
        }
    }
    for i in 0..3 {
        let sgn = if low[i * 3 + i] >= 0.0 { 1.0 } else { -1.0 };
        for k in 0..3 {
            rot[k * 3 + i] *= sgn;
            low[i * 3 + k] *= sgn;
        }
    }
    (rot, low)
}

fn det3(a: &[f32; 9]) -> f32 {
    a[0] * (a[4] * a[8] - a[5] * a[7]) - a[1] * (a[3] * a[8] - a[5] * a[6]) + a[2] * (a[3] * a[7] - a[4] * a[6])
}

/// Poses of `s` photos from their rays [S, H, W, 6] (direction, origin).
pub fn solve(rays: &[f32], s: usize, h: usize, w: usize) -> Poses {
    let (ph, pw) = (h / PATCH, w / PATCH);
    let n = ph * pw;
    let n_sample = 8.max((n as f32 * 0.3) as usize);
    let rand = draws(n_sample);

    // Where each patch sits in the picture, in -1..1.
    let mut src = vec![0f32; n * 2];
    for i in 0..ph {
        let yp = if ph > 1 { i as f32 * (h - 1) as f32 / (ph - 1) as f32 } else { (h - 1) as f32 / 2.0 };
        for j in 0..pw {
            let xp = if pw > 1 { j as f32 * (w - 1) as f32 / (pw - 1) as f32 } else { (w - 1) as f32 / 2.0 };
            src[(i * pw + j) * 2] = (xp + 0.5) * 2.0 / w as f32 - 1.0;
            src[(i * pw + j) * 2 + 1] = (yp + 0.5) * 2.0 / h as f32 - 1.0;
        }
    }

    let mut out = Poses { extr: vec![0.0; s * 16], intr: vec![0.0; s * 9] };
    for b in 0..s {
        let frame = &rays[b * h * w * 6..(b + 1) * h * w * 6];

        // One ray per patch: the picture shrunk to the patch grid, corners on corners.
        let mut rp = vec![0f32; n * 6];
        for i in 0..ph {
            let sy = if ph > 1 { i as f32 * (h - 1) as f32 / (ph - 1) as f32 } else { 0.0 };
            let (y0, wy) = (sy.floor() as usize, sy - sy.floor());
            let y1 = (y0 + 1).min(h - 1);
            for j in 0..pw {
                let sx = if pw > 1 { j as f32 * (w - 1) as f32 / (pw - 1) as f32 } else { 0.0 };
                let (x0, wx) = (sx.floor() as usize, sx - sx.floor());
                let x1 = (x0 + 1).min(w - 1);
                for c in 0..6 {
                    let at = |y: usize, x: usize| frame[(y * w + x) * 6 + c];
                    let top = at(y0, x0) * (1.0 - wx) + at(y0, x1) * wx;
                    let bot = at(y1, x0) * (1.0 - wx) + at(y1, x1) * wx;
                    rp[(i * pw + j) * 6 + c] = top * (1.0 - wy) + bot * wy;
                }
            }
        }

        // Where each ray pierces z = 1, and whether it can be trusted to.
        // Every pixel carries the same confidence here (the CUDA build's
        // default), so the candidates for sampling are the first n_sample
        // patches, as its stable sort of equal weights leaves them.
        let mut dst = vec![0f32; n * 2];
        let mut wt = vec![0f32; n];
        for k in 0..n {
            let (d0, d1, d2) = (rp[k * 6], rp[k * 6 + 1], rp[k * 6 + 2]);
            let norm = (d0 * d0 + d1 * d1 + d2 * d2).sqrt() + 1e-20;
            if (d2 / norm).abs() > 1e-4 {
                (dst[k * 2], dst[k * 2 + 1], wt[k]) = (d0 / d2, d1 / d2, 1.0);
            } else {
                (dst[k * 2], dst[k * 2 + 1]) = (d0 / norm, d1 / norm);
            }
        }
        let mut cand: Vec<usize> = (0..n).collect();
        cand.sort_by(|&a, &c| wt[c].partial_cmp(&wt[a]).unwrap_or(std::cmp::Ordering::Equal));
        cand.truncate(n_sample);

        // 100 tries: fit on 8 points, count the weight of the points that agree.
        let (mut best_h, mut best_score) = ([0f32; 9], f32::MIN);
        for it in 0..ITERS {
            let mut ata = [0f32; 81];
            for k in 0..8 {
                let p = cand[rand[it * 8 + k]];
                add_pair(&mut ata, src[p * 2], src[p * 2 + 1], dst[p * 2], dst[p * 2 + 1], wt[p].sqrt());
            }
            let hm = homography(ata);
            let score: f32 = (0..n).filter(|&k| miss(&hm, src[k * 2], src[k * 2 + 1], dst[k * 2], dst[k * 2 + 1]) < THR).map(|k| wt[k]).sum();
            if score > best_score {
                (best_h, best_score) = (hm, score);
            }
        }

        // Refit on everything that agreed with the best try.
        let (mut ata, mut count) = ([0f32; 81], 0);
        let (mut t, mut csum) = ([0f32; 3], 0f32);
        for k in 0..n {
            for a in 0..3 {
                t[a] += rp[k * 6 + 3 + a];
            }
            csum += 1.0;
            if miss(&best_h, src[k * 2], src[k * 2 + 1], dst[k * 2], dst[k * 2 + 1]) < THR {
                add_pair(&mut ata, src[k * 2], src[k * 2 + 1], dst[k * 2], dst[k * 2 + 1], wt[k].sqrt());
                count += 1;
            }
        }
        let mut hf = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        if count >= 4 {
            hf = homography(ata);
            if det3(&hf) < 0.0 {
                hf.iter_mut().for_each(|v| *v = -*v);
            }
        }

        let (rot, mut low) = ql3(&hf);
        let l22 = if low[8].abs() < 1e-30 { 1e-30 } else { low[8] };
        low.iter_mut().for_each(|v| *v /= l22);
        let fx = 1.0 / low[0].clamp(0.1, 10.0) * w as f32 / 2.0;
        let fy = 1.0 / low[4].clamp(0.1, 10.0) * h as f32 / 2.0;
        let cx = (low[6] + 1.0) * w as f32 / 2.0;
        let cy = (low[7] + 1.0) * h as f32 / 2.0;
        csum += 1e-8;

        let e = &mut out.extr[b * 16..(b + 1) * 16];
        for i in 0..3 {
            e[i * 4..i * 4 + 3].copy_from_slice(&rot[i * 3..i * 3 + 3]);
            e[i * 4 + 3] = t[i] / csum;
        }
        e[15] = 1.0;
        let k = &mut out.intr[b * 9..(b + 1) * 9];
        (k[0], k[4], k[2], k[5], k[8]) = (fx, fy, cx, cy, 1.0);
    }
    out
}

#[cfg(test)]
mod tests {
    /// The first three tries and a running hash of all 100, as printed by
    /// the same C++ (std::mt19937(42), std::uniform_int_distribution) built
    /// with the compiler the CUDA build uses on Windows.
    #[test]
    fn draws_match_the_cuda_builds() {
        let d = super::draws(248);
        assert_eq!(d[..24], [92, 197, 235, 47, 182, 194, 150, 6, 38, 111, 40, 27, 18, 116, 215, 87, 149, 36, 176, 162, 9, 18, 240, 181]);
        let sum = d.iter().fold(0u64, |s, &v| s.wrapping_mul(1000003).wrapping_add(v as u64));
        assert_eq!(sum, 4544932422705290727);
    }
}

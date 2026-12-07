//! 3-vectors and 3x3 matrices in f64. Matrices are row-major: m[row][col].

pub type V3 = [f64; 3];
pub type M3 = [[f64; 3]; 3];

pub const IDENT: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

pub fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
pub fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}
pub fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
pub fn mulv(m: &M3, v: V3) -> V3 {
    [dot(m[0], v), dot(m[1], v), dot(m[2], v)]
}
pub fn mul(a: &M3, b: &M3) -> M3 {
    let mut o = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            o[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
    }
    o
}
#[cfg(test)]
pub fn transpose(m: &M3) -> M3 {
    [[m[0][0], m[1][0], m[2][0]], [m[0][1], m[1][1], m[2][1]], [m[0][2], m[1][2], m[2][2]]]
}

/// Sum of outer products v v^T: the 3x3 matrix whose eigenvectors are the
/// right singular vectors of the N x 3 matrix with the `v` as rows, and whose
/// eigenvalues are its squared singular values.
pub fn gram(rows: impl Iterator<Item = V3>) -> M3 {
    let mut g = [[0.0; 3]; 3];
    for v in rows {
        for r in 0..3 {
            for c in 0..3 {
                g[r][c] += v[r] * v[c];
            }
        }
    }
    g
}

/// Eigen-decomposition of a symmetric matrix by cyclic Jacobi rotations.
/// Returns eigenvalues ascending and the matching unit eigenvectors as rows.
pub fn eig_sym(mut a: M3) -> ([f64; 3], M3) {
    let mut v = IDENT; // columns are eigenvectors
    for _ in 0..64 {
        let off = a[0][1].abs() + a[0][2].abs() + a[1][2].abs();
        let diag = a[0][0].abs() + a[1][1].abs() + a[2][2].abs();
        if off <= 1e-300 || off <= diag * 1e-17 {
            break;
        }
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if a[p][q] == 0.0 {
                continue;
            }
            let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
            let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            for k in 0..3 {
                let (akp, akq) = (a[k][p], a[k][q]);
                a[k][p] = c * akp - s * akq;
                a[k][q] = s * akp + c * akq;
            }
            for k in 0..3 {
                let (apk, aqk) = (a[p][k], a[q][k]);
                a[p][k] = c * apk - s * aqk;
                a[q][k] = s * apk + c * aqk;
            }
            for row in &mut v {
                let (vp, vq) = (row[p], row[q]);
                row[p] = c * vp - s * vq;
                row[q] = s * vp + c * vq;
            }
        }
    }
    let mut order = [0, 1, 2];
    order.sort_by(|&i, &j| a[i][i].total_cmp(&a[j][j]));
    let vals = order.map(|i| a[i][i]);
    let vecs = order.map(|i| [v[0][i], v[1][i], v[2][i]]);
    (vals, vecs)
}

/// The rotation that takes unit vector `src` onto unit vector `tgt`.
pub fn rodrigues(src: V3, tgt: V3) -> M3 {
    let v = cross(src, tgt);
    let (c, s) = (dot(src, tgt), norm(v));
    if s < 1e-8 {
        return if c > 0.0 { IDENT } else { [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]] };
    }
    let vx: M3 = [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]];
    let vx2 = mul(&vx, &vx);
    let k = (1.0 - c) / (s * s);
    let mut o = IDENT;
    for r in 0..3 {
        for col in 0..3 {
            o[r][col] += vx[r][col] + vx2[r][col] * k;
        }
    }
    o
}

/// Rotation angle of a rotation matrix, in degrees.
pub fn angle_deg(r: &M3) -> f64 {
    (((r[0][0] + r[1][1] + r[2][2]) - 1.0) / 2.0).clamp(-1.0, 1.0).acos().to_degrees()
}

/// Rotation matrix to quaternion [w, x, y, z] (Shepperd).
pub fn quat(r: &M3) -> [f64; 4] {
    let tr = r[0][0] + r[1][1] + r[2][2];
    if tr > 0.0 {
        let s = 0.5 / (tr + 1.0).sqrt();
        [0.25 / s, (r[2][1] - r[1][2]) * s, (r[0][2] - r[2][0]) * s, (r[1][0] - r[0][1]) * s]
    } else if r[0][0] > r[1][1] && r[0][0] > r[2][2] {
        let s = 2.0 * (1.0 + r[0][0] - r[1][1] - r[2][2]).sqrt();
        [(r[2][1] - r[1][2]) / s, 0.25 * s, (r[0][1] + r[1][0]) / s, (r[0][2] + r[2][0]) / s]
    } else if r[1][1] > r[2][2] {
        let s = 2.0 * (1.0 + r[1][1] - r[0][0] - r[2][2]).sqrt();
        [(r[0][2] - r[2][0]) / s, (r[0][1] + r[1][0]) / s, 0.25 * s, (r[1][2] + r[2][1]) / s]
    } else {
        let s = 2.0 * (1.0 + r[2][2] - r[0][0] - r[1][1]).sqrt();
        [(r[1][0] - r[0][1]) / s, (r[0][2] + r[2][0]) / s, (r[1][2] + r[2][1]) / s, 0.25 * s]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn eigen_of_a_known_matrix() {
        // Eigenvalues 1, 2, 4 with a rotated basis.
        let q = rodrigues([0.0, 0.0, 1.0], [0.6, 0.0, 0.8]);
        let d: M3 = [[4.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]];
        let a = mul(&mul(&q, &d), &transpose(&q));
        let (vals, vecs) = eig_sym(a);
        assert!(close(vals[0], 1.0) && close(vals[1], 2.0) && close(vals[2], 4.0), "{vals:?}");
        for i in 0..3 {
            let av = mulv(&a, vecs[i]);
            for k in 0..3 {
                assert!(close(av[k], vals[i] * vecs[i][k]));
            }
            assert!(close(norm(vecs[i]), 1.0));
        }
        // Degenerate and zero matrices must not loop or produce NaN.
        let (v0, e0) = eig_sym([[0.0; 3]; 3]);
        assert_eq!(v0, [0.0; 3]);
        assert!(e0.iter().flatten().all(|x| x.is_finite()));
        let (v1, _) = eig_sym(IDENT);
        assert_eq!(v1, [1.0; 3]);
    }

    #[test]
    fn rodrigues_maps_src_to_tgt() {
        let src = scale([1.0, 2.0, -0.5], 1.0 / norm([1.0, 2.0, -0.5]));
        let r = rodrigues(src, [0.0, 1.0, 0.0]);
        let got = mulv(&r, src);
        assert!(close(got[0], 0.0) && close(got[1], 1.0) && close(got[2], 0.0));
        assert_eq!(rodrigues([0.0, 1.0, 0.0], [0.0, 1.0, 0.0]), IDENT);
        assert_eq!(mulv(&rodrigues([0.0, -1.0, 0.0], [0.0, 1.0, 0.0]), [0.0, -1.0, 0.0]), [0.0, 1.0, 0.0]);
        // A quaternion of a rotation is unit length and reproduces its angle.
        let q = quat(&r);
        assert!(close(q.iter().map(|x| x * x).sum::<f64>(), 1.0));
        assert!(close(2.0 * q[0].abs().acos().to_degrees(), angle_deg(&r)));
    }
}

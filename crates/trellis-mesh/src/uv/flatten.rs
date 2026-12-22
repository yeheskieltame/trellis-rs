//! Lays one chart flat: projection along its mean normal, then "as rigid as possible" iterations
//! (Liu et al. 2008, "A Local/Global Approach to Mesh Parameterization"), which keep lengths and
//! with them the texel density. Written from the paper.

type P2 = [f64; 2];

/// Largest accepted distortion: area-weighted mean of `(s1 - 1)^2 + (s2 - 1)^2`, with `s1`, `s2` the
/// longest and shortest scale of a triangle.
const MAX_ENERGY: f64 = 0.02;
/// Flat enough to skip the iterations.
const FLAT: f64 = 2e-4;
const ITERATIONS: usize = 12;
const CG_ITERATIONS: usize = 40;

/// A triangle laid out in its own plane: corners `(0, 0)`, `(x1, 0)`, `(x2, y2)`.
struct Tri {
    x1: f64,
    x2: f64,
    y2: f64,
    /// Half cotangents of the angles opposite edges `(0,1)`, `(1,2)`, `(2,0)`.
    w: [f64; 3],
    area: f64,
}

fn sub3(a: [f32; 3], b: [f32; 3]) -> [f64; 3] {
    std::array::from_fn(|k| a[k] as f64 - b[k] as f64)
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

impl Tri {
    fn new([a, b, c]: [[f32; 3]; 3]) -> Self {
        let (e1, e2) = (sub3(b, a), sub3(c, a));
        let n = cross3(e1, e2);
        let double = dot3(n, n).sqrt();
        let x1 = dot3(e1, e1).sqrt().max(1e-30);
        let (x2, y2) = (dot3(e1, e2) / x1, double / x1);
        // Slivers get bounded weights, so the system stays well conditioned.
        let cot = |u: [f64; 3], v: [f64; 3]| (0.5 * dot3(u, v) / double.max(1e-30)).clamp(0.01, 20.0);
        let w = [cot(sub3(a, c), sub3(b, c)), cot(sub3(b, a), sub3(c, a)), cot(sub3(a, b), sub3(c, b))];
        Self { x1, x2, y2, w, area: 0.5 * double }
    }

    /// Edge vectors `(0,1)`, `(1,2)`, `(2,0)` in the triangle's plane.
    fn edges(&self) -> [P2; 3] {
        [[self.x1, 0.0], [self.x2 - self.x1, self.y2], [-self.x2, -self.y2]]
    }

    /// Distortion of the triangle in `p`, and whether it is flipped.
    fn energy(&self, p: [P2; 3]) -> (f64, f64) {
        if self.area < 1e-20 {
            return (0.0, 0.0);
        }
        let (u, v) = ([p[1][0] - p[0][0], p[1][1] - p[0][1]], [p[2][0] - p[0][0], p[2][1] - p[0][1]]);
        let jx = [u[0] / self.x1, u[1] / self.x1];
        let jy = [(v[0] - jx[0] * self.x2) / self.y2, (v[1] - jx[1] * self.x2) / self.y2];
        let det = jx[0] * jy[1] - jx[1] * jy[0];
        // (s1 - 1)^2 + (s2 - 1)^2 with s2 signed: |J|^2 - 2 (s1 + s2) + 2.
        let sum = ((jx[0] + jy[1]).powi(2) + (jx[1] - jy[0]).powi(2)).sqrt();
        let e = jx[0] * jx[0] + jx[1] * jx[1] + jy[0] * jy[0] + jy[1] * jy[1] - 2.0 * sum + 2.0;
        (e * self.area, if det <= 0.0 { self.area } else { 0.0 })
    }
}

fn corners(uv: &[P2], f: &[u32; 3]) -> [P2; 3] {
    f.map(|i| uv[i as usize])
}

/// Mean distortion, or infinity if part of the chart is flipped.
fn quality(uv: &[P2], faces: &[[u32; 3]], tris: &[Tri]) -> f64 {
    let (mut e, mut flipped, mut area) = (0.0, 0.0, 0.0);
    for (f, t) in faces.iter().zip(tris) {
        let (te, tf) = t.energy(corners(uv, f));
        e += te;
        flipped += tf;
        area += t.area;
    }
    // Slivers may flip: they cover no texel.
    if flipped > 1e-4 * area {
        return f64::INFINITY;
    }
    e / area.max(1e-30)
}

/// `out = L uv` for the cotangent Laplacian of the chart.
fn laplacian(uv: &[P2], faces: &[[u32; 3]], tris: &[Tri], out: &mut [P2]) {
    out.fill([0.0; 2]);
    for (f, t) in faces.iter().zip(tris) {
        for k in 0..3 {
            let (i, j) = (f[k] as usize, f[(k + 1) % 3] as usize);
            for c in 0..2 {
                let d = t.w[k] * (uv[i][c] - uv[j][c]);
                out[i][c] += d;
                out[j][c] -= d;
            }
        }
    }
}

fn arap(uv: &mut [P2], faces: &[[u32; 3]], tris: &[Tri]) {
    let n = uv.len();
    let mut diag = vec![1e-12f64; n];
    for (f, t) in faces.iter().zip(tris) {
        for k in 0..3 {
            diag[f[k] as usize] += t.w[k];
            diag[f[(k + 1) % 3] as usize] += t.w[k];
        }
    }
    let (mut b, mut r, mut d, mut q) = (vec![[0f64; 2]; n], vec![[0f64; 2]; n], vec![[0f64; 2]; n], vec![[0f64; 2]; n]);
    let mut last = f64::INFINITY;
    for _ in 0..ITERATIONS {
        // Local step: the rotation closest to each triangle's current map. Global step: fit all edges to
        // their rotated originals.
        b.fill([0.0; 2]);
        let mut energy = 0.0;
        for (f, t) in faces.iter().zip(tris) {
            let p = corners(uv, f);
            energy += t.energy(p).0;
            let e = t.edges();
            let (mut c, mut s) = (0.0, 0.0);
            for k in 0..3 {
                let u = [p[(k + 1) % 3][0] - p[k][0], p[(k + 1) % 3][1] - p[k][1]];
                c += t.w[k] * (u[0] * e[k][0] + u[1] * e[k][1]);
                s += t.w[k] * (u[1] * e[k][0] - u[0] * e[k][1]);
            }
            let l = (c * c + s * s).sqrt();
            let (c, s) = if l > 0.0 { (c / l, s / l) } else { (1.0, 0.0) };
            for k in 0..3 {
                let v = [t.w[k] * (c * e[k][0] - s * e[k][1]), t.w[k] * (s * e[k][0] + c * e[k][1])];
                let (i, j) = (f[k] as usize, f[(k + 1) % 3] as usize);
                for a in 0..2 {
                    b[i][a] -= v[a];
                    b[j][a] += v[a];
                }
            }
        }
        if energy > 0.99 * last {
            break;
        }
        last = energy;

        // Conjugate gradients, both coordinates at once, from the current layout. The matrix is singular
        // (translations), the right hand side sums to zero, so that does no harm.
        laplacian(uv, faces, tris, &mut q);
        let mut rz = [0.0; 2];
        for i in 0..n {
            for a in 0..2 {
                r[i][a] = b[i][a] - q[i][a];
                d[i][a] = r[i][a] / diag[i];
                rz[a] += r[i][a] * d[i][a];
            }
        }
        let first = rz;
        for _ in 0..CG_ITERATIONS {
            if (0..2).all(|a| rz[a] <= 1e-6 * first[a]) {
                break;
            }
            laplacian(&d, faces, tris, &mut q);
            let mut dq = [0.0; 2];
            for i in 0..n {
                for a in 0..2 {
                    dq[a] += d[i][a] * q[i][a];
                }
            }
            let alpha: P2 = std::array::from_fn(|a| if dq[a] > 0.0 { rz[a] / dq[a] } else { 0.0 });
            let mut next = [0.0; 2];
            for i in 0..n {
                for a in 0..2 {
                    uv[i][a] += alpha[a] * d[i][a];
                    r[i][a] -= alpha[a] * q[i][a];
                    next[a] += r[i][a] * r[i][a] / diag[i];
                }
            }
            for i in 0..n {
                for a in 0..2 {
                    d[i][a] = r[i][a] / diag[i] + if rz[a] > 0.0 { next[a] / rz[a] * d[i][a] } else { 0.0 };
                }
            }
            rz = next;
        }
    }
}

/// Whether parts of the chart lie on top of each other, judged on a grid of cell centres.
fn overlaps(uv: &[P2], faces: &[[u32; 3]]) -> bool {
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for p in uv {
        for a in 0..2 {
            lo[a] = lo[a].min(p[a]);
            hi[a] = hi[a].max(p[a]);
        }
    }
    let ext = [(hi[0] - lo[0]).max(1e-30), (hi[1] - lo[1]).max(1e-30)];
    let cells = (16.0 * faces.len() as f64).clamp(256.0, 262_144.0);
    let cell = (ext[0] * ext[1] / cells).sqrt().max(ext[0].max(ext[1]) / 4096.0);
    let (w, h) = ((ext[0] / cell).ceil() as usize + 1, (ext[1] / cell).ceil() as usize + 1);
    let mut seen = vec![false; w * h];
    let (mut covered, mut double) = (0usize, 0usize);
    // The odd offset keeps grid-aligned edges off the centres.
    let to = |p: P2| [(p[0] - lo[0]) / cell + 0.013, (p[1] - lo[1]) / cell + 0.017];
    for f in faces {
        let p = corners(uv, f).map(to);
        let range = |a: usize, n: usize| {
            let (x0, x1) = (p[0][a].min(p[1][a]).min(p[2][a]), p[0][a].max(p[1][a]).max(p[2][a]));
            ((x0 - 0.5).ceil().max(0.0) as usize, ((x1 + 0.5).floor().max(0.0) as usize).min(n))
        };
        let ((x0, x1), (y0, y1)) = (range(0, w), range(1, h));
        for y in y0..y1 {
            for x in x0..x1 {
                let c = [x as f64 + 0.5, y as f64 + 0.5];
                let side = |a: P2, b: P2| (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
                if side(p[0], p[1]) > 0.0 && side(p[1], p[2]) > 0.0 && side(p[2], p[0]) > 0.0 {
                    covered += 1;
                    double += std::mem::replace(&mut seen[y * w + x], true) as usize;
                }
            }
        }
    }
    double > covered / 20_000
}

/// Flattens a connected chart without folds or overlaps, at its real size and unmirrored. `None` if it
/// has to be cut first.
pub fn flatten(positions: &[[f32; 3]], faces: &[[u32; 3]]) -> Option<Vec<[f32; 2]>> {
    let tris: Vec<Tri> = faces.iter().map(|f| Tri::new(f.map(|i| positions[i as usize]))).collect();
    let mut n = [0f64; 3];
    for f in faces {
        let [a, b, c] = f.map(|i| positions[i as usize]);
        let x = cross3(sub3(b, a), sub3(c, a));
        n = std::array::from_fn(|k| n[k] + x[k]);
    }
    let l = dot3(n, n).sqrt();
    if !(l > 0.0) {
        // Only triangles without area: any place will do.
        return (faces.len() == 1).then(|| vec![[0.0; 2]; positions.len()]);
    }
    let n = n.map(|x| x / l);
    let k = (0..3).min_by(|&a, &b| n[a].abs().total_cmp(&n[b].abs())).unwrap();
    let u = cross3(n, std::array::from_fn(|i| (i == k) as u8 as f64));
    let l = dot3(u, u).sqrt();
    let u = u.map(|x| x / l);
    let v = cross3(n, u);
    let mut uv: Vec<P2> = positions
        .iter()
        .map(|&p| {
            let d = sub3(p, positions[0]);
            [dot3(d, u), dot3(d, v)]
        })
        .collect();
    let mut q = quality(&uv, faces, &tris);
    if q > FLAT {
        arap(&mut uv, faces, &tris);
        q = quality(&uv, faces, &tris);
    }
    (q <= MAX_ENERGY && (faces.len() == 1 || !overlaps(&uv, faces))).then(|| uv.iter().map(|p| p.map(|x| x as f32)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A strip of `n` quads rolled around the z axis over `angle` radians.
    fn roll(n: u32, angle: f32) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
        let mut v = Vec::new();
        for i in 0..=n {
            let t = i as f32 / n as f32;
            let (s, c) = (t * angle).sin_cos();
            v.extend([[c, s, 0.0], [c, s, 1.0]]);
        }
        let f = (0..n).flat_map(|i| [[2 * i, 2 * i + 2, 2 * i + 3], [2 * i, 2 * i + 3, 2 * i + 1]]).collect();
        (v, f)
    }

    #[test]
    fn unrolls_a_half_cylinder_at_its_real_size() {
        let (v, f) = roll(64, 2.8);
        let uv = flatten(&v, &f).expect("developable");
        let d = |a: usize, b: usize| ((uv[a][0] - uv[b][0]).powi(2) + (uv[a][1] - uv[b][1]).powi(2)).sqrt();
        assert!((d(0, 128) - 2.8).abs() < 0.05, "length {}", d(0, 128));
        assert!((d(0, 1) - 1.0).abs() < 0.02);
    }

    #[test]
    fn refuses_what_would_fold_or_overlap() {
        // A closed ring cannot lie flat without a cut.
        let (v, f) = roll(64, std::f32::consts::TAU);
        let f: Vec<[u32; 3]> = f.iter().map(|t| t.map(|i| i % 128)).collect();
        assert!(flatten(&v, &f).is_none());
        // A flat spiral staircase that passes over itself.
        let mut v = Vec::new();
        for i in 0..=96 {
            let t = i as f32 / 96.0 * 9.0;
            v.extend([[t.cos(), t.sin(), 0.001 * t], [2.0 * t.cos(), 2.0 * t.sin(), 0.001 * t]]);
        }
        let f: Vec<[u32; 3]> = (0..96u32).flat_map(|i| [[2 * i, 2 * i + 1, 2 * i + 3], [2 * i, 2 * i + 3, 2 * i + 2]]).collect();
        assert!(flatten(&v, &f).is_none());
    }
}

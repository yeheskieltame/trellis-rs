//! How close is a generated model to the real object? `compare_shape <truth.glb> <generated.glb>...`
//!
//! Generators choose their own size, position and heading, so each model is first fitted to the
//! truth (rotation, uniform scale, translation). Only the surface that can be seen from outside
//! counts, in both directions. Units: the longest side of the real object is 1.
use rayon::prelude::*;
use std::path::Path;
use trellis_mesh::{bvh::Bvh, hidden, mesh::*, model::Model};

type V = [f32; 3];

/// x -> s R x + t
#[derive(Clone, Copy)]
struct Sim {
    r: [[f64; 3]; 3], // rows
    s: f64,
    t: [f64; 3],
}

impl Sim {
    fn apply(&self, p: V) -> V {
        std::array::from_fn(|i| (self.s * (0..3).map(|k| self.r[i][k] * p[k] as f64).sum::<f64>() + self.t[i]) as f32)
    }
    fn inverse(&self, q: V) -> V {
        std::array::from_fn(|i| ((0..3).map(|k| self.r[k][i] * (q[k] as f64 - self.t[k])).sum::<f64>() / self.s) as f32)
    }
    fn turn(&self, n: V) -> V {
        std::array::from_fn(|i| (0..3).map(|k| self.r[i][k] * n[k] as f64).sum::<f64>() as f32)
    }
}

/// Best similarity taking the first points to the second (Horn 1987).
fn fit(pairs: &[(V, V)]) -> Sim {
    let n = pairs.len() as f64;
    let mean = |f: &dyn Fn(&(V, V)) -> V| -> [f64; 3] { std::array::from_fn(|i| pairs.iter().map(|p| f(p)[i] as f64).sum::<f64>() / n) };
    let (a, b) = (mean(&|p| p.0), mean(&|p| p.1));
    let (mut m, mut va, mut vb) = ([[0.0; 3]; 3], 0.0, 0.0);
    for (p, q) in pairs {
        for i in 0..3 {
            let x = p[i] as f64 - a[i];
            va += x * x;
            vb += (q[i] as f64 - b[i]).powi(2);
            for j in 0..3 {
                m[i][j] += x * (q[j] as f64 - b[j]);
            }
        }
    }
    let mut k = [
        [m[0][0] + m[1][1] + m[2][2], m[1][2] - m[2][1], m[2][0] - m[0][2], m[0][1] - m[1][0]],
        [0.0, m[0][0] - m[1][1] - m[2][2], m[0][1] + m[1][0], m[2][0] + m[0][2]],
        [0.0, 0.0, m[1][1] - m[0][0] - m[2][2], m[1][2] + m[2][1]],
        [0.0, 0.0, 0.0, m[2][2] - m[0][0] - m[1][1]],
    ];
    for i in 0..4 {
        for j in 0..i {
            k[i][j] = k[j][i];
        }
    }
    // Jacobi eigenvectors; the one with the largest eigenvalue is the rotation quaternion.
    let mut e: [[f64; 4]; 4] = std::array::from_fn(|i| std::array::from_fn(|j| (i == j) as u8 as f64));
    for _ in 0..30 {
        for p in 0..3 {
            for q in p + 1..4 {
                if k[p][q].abs() < 1e-300 {
                    continue;
                }
                let th = 0.5 * (2.0 * k[p][q]).atan2(k[q][q] - k[p][p]);
                let (s, c) = th.sin_cos();
                for i in 0..4 {
                    let (x, y) = (k[i][p], k[i][q]);
                    (k[i][p], k[i][q]) = (c * x - s * y, s * x + c * y);
                }
                for i in 0..4 {
                    let (x, y) = (k[p][i], k[q][i]);
                    (k[p][i], k[q][i]) = (c * x - s * y, s * x + c * y);
                    let (x, y) = (e[i][p], e[i][q]);
                    (e[i][p], e[i][q]) = (c * x - s * y, s * x + c * y);
                }
            }
        }
    }
    let top = (0..4).max_by(|&i, &j| k[i][i].total_cmp(&k[j][j])).unwrap();
    let [w, x, y, z] = std::array::from_fn(|i| e[i][top]);
    let r = [
        [w * w + x * x - y * y - z * z, 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), w * w - x * x + y * y - z * z, 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), w * w - x * x - y * y + z * z],
    ];
    let s = (vb / va).sqrt();
    let t = std::array::from_fn(|i| b[i] - s * (0..3).map(|j| r[i][j] * a[j]).sum::<f64>());
    Sim { r, s, t }
}

struct Shape {
    mesh: Mesh,
    bvh: Bvh,
    normals: Vec<V>,
    points: Vec<(V, V)>,
}

impl Shape {
    fn load(path: &Path, samples: usize) -> Self {
        let mut mesh = Model::load(path).unwrap().mesh;
        let (lo, hi) = mesh.bounds();
        let s = 1.0 / (0..3).map(|i| hi[i] - lo[i]).fold(0.0, f32::max);
        mesh.vertices.iter_mut().for_each(|v| *v = std::array::from_fn(|i| (v[i] - (lo[i] + hi[i]) / 2.0) * s));
        let all = Bvh::new(&mesh);
        hidden::remove_hidden(&mut mesh, &all, 1e-5, true);
        let cr: Vec<V> = mesh
            .faces
            .iter()
            .map(|f| {
                let [a, b, c] = f.map(|i| mesh.vertices[i as usize]);
                cross(sub(b, a), sub(c, a))
            })
            .collect();
        let total: f64 = cr.iter().map(|&c| norm(c) as f64).sum();
        // Evenly spread by area, with a low-discrepancy position inside each triangle.
        let (mut points, mut at, mut sum) = (Vec::with_capacity(samples), 0usize, 0.0);
        for (f, &c) in mesh.faces.iter().zip(&cr) {
            sum += norm(c) as f64 / total * samples as f64;
            while (at as f64) + 0.5 < sum && at < samples {
                let (mut u, mut v) = ((at as f32 * 0.754_877_7).fract(), (at as f32 * 0.569_840_3).fract());
                if u + v > 1.0 {
                    (u, v) = (1.0 - u, 1.0 - v);
                }
                let [a, b, d] = f.map(|i| mesh.vertices[i as usize]);
                points.push((add(a, add(scale(sub(b, a), u), scale(sub(d, a), v))), scale(c, 1.0 / norm(c))));
                at += 1;
            }
        }
        // Shuffle by stride so that any prefix covers the whole surface.
        let n = points.len();
        let step = (n as f64 * 0.618) as usize | 1;
        let step = (step..).find(|s| gcd(*s, n) == 1).unwrap();
        let points = (0..n).map(|i| points[i * step % n]).collect();
        let normals = cr.iter().map(|&c| scale(c, 1.0 / norm(c).max(1e-30))).collect();
        Shape { bvh: Bvh::new(&mesh), mesh, normals, points }
    }

    fn closest_point(&self, p: V) -> V {
        let h = self.bvh.closest(p);
        let t = self.mesh.faces[h.face as usize].map(|i| self.mesh.vertices[i as usize]);
        std::array::from_fn(|i| (0..3).map(|k| t[k][i] * h.uvw[k]).sum())
    }
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

/// Symmetric ICP on the first `n` samples. Returns the fit and its mean distance.
fn icp(truth: &Shape, made: &Shape, mut sim: Sim, n: usize, rounds: usize) -> (Sim, f64) {
    let mut err = f64::INFINITY;
    for _ in 0..rounds {
        let a = made.points.iter().take(n).map(|&(p, _)| (p, truth.closest_point(sim.apply(p))));
        let b = truth.points.iter().take(n).map(|&(q, _)| (made.closest_point(sim.inverse(q)), q));
        let pairs: Vec<(V, V)> = a.chain(b).collect();
        let next = pairs.iter().map(|&(p, q)| norm(sub(sim.apply(p), q)) as f64).sum::<f64>() / pairs.len() as f64;
        if next > err * 0.9999 {
            break;
        }
        err = next;
        sim = fit(&pairs);
    }
    (sim, err)
}

fn align(truth: &Shape, made: &Shape) -> Sim {
    let mut starts = Vec::new();
    for pitch in [-20f64, 0.0, 20.0] {
        for yaw in 0..24 {
            let ((sy, cy), (sp, cp)) = ((yaw as f64 * 15.0).to_radians().sin_cos(), pitch.to_radians().sin_cos());
            starts.push(Sim { r: [[cy, 0.0, sy], [sp * sy, cp, -sp * cy], [-cp * sy, sp, cp * cy]], s: 1.0, t: [0.0; 3] });
        }
    }
    let mut c: Vec<_> = starts.par_iter().map(|&s| icp(truth, made, s, 800, 25)).collect();
    c.sort_by(|a, b| a.1.total_cmp(&b.1));
    c[..6].par_iter().map(|c| icp(truth, made, c.0, 6000, 100)).min_by(|a, b| a.1.total_cmp(&b.1)).unwrap().0
}

fn score(truth: &Shape, made: &Shape, sim: &Sim) -> serde_json::Value {
    // Distance and agreement of the surface direction, sample by sample. Winding is ignored.
    let to_truth: Vec<(f32, f32)> = made
        .points
        .par_iter()
        .map(|&(p, n)| {
            let h = truth.bvh.closest(sim.apply(p));
            (h.dist, dot(sim.turn(n), truth.normals[h.face as usize]).abs())
        })
        .collect();
    let to_made: Vec<(f32, f32)> = truth
        .points
        .par_iter()
        .map(|&(q, n)| {
            let h = made.bvh.closest(sim.inverse(q));
            (h.dist * sim.s as f32, dot(sim.turn(made.normals[h.face as usize]), n).abs())
        })
        .collect();
    let mean = |v: &[(f32, f32)], f: fn(&(f32, f32)) -> f32| v.iter().map(|x| f(x) as f64).sum::<f64>() / v.len() as f64;
    let within = |v: &[(f32, f32)], d: f32| v.iter().filter(|x| x.0 < d).count() as f64 / v.len() as f64;
    let f = |d: f32| {
        let (p, r) = (within(&to_truth, d), within(&to_made, d));
        if p + r > 0.0 {
            2.0 * p * r / (p + r)
        } else {
            0.0
        }
    };
    serde_json::json!({
        "distance": (mean(&to_truth, |x| x.0) + mean(&to_made, |x| x.0)) / 2.0,
        "f_0.005": f(0.005), "f_0.01": f(0.01), "f_0.02": f(0.02),
        "normals": (mean(&to_truth, |x| x.1) + mean(&to_made, |x| x.1)) / 2.0,
    })
}

/// Writes the shape moved by `sim` as Z-up STL (glTF x, -z, y), for renderers that read Z up.
fn write_fitted(shape: &Shape, sim: &Sim, out: &Path) {
    let vertices = shape
        .mesh
        .vertices
        .iter()
        .map(|&p| {
            let q = sim.apply(p);
            [q[0], -q[2], q[1]]
        })
        .collect();
    trellis_mesh::model::write_stl(&Mesh::new(vertices, shape.mesh.faces.clone()), out).unwrap();
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    // --fitted DIR: also write the truth and every fitted shape as DIR/<model dir>_<name>.stl
    let fitted = args.iter().position(|a| a == "--fitted").map(|i| {
        args.remove(i);
        args.remove(i)
    });
    assert!(args.len() >= 2, "usage: compare_shape [--fitted DIR] <truth.glb> <generated>...");
    let truth = Shape::load(args[0].as_ref(), 60_000);
    let stl = |path: &str| {
        let p = Path::new(path);
        let dir = p.parent().and_then(|d| d.file_name()).map_or(String::new(), |d| format!("{}_", d.to_string_lossy()));
        Path::new(fitted.as_deref().unwrap()).join(format!("{dir}{}.stl", p.file_stem().unwrap().to_string_lossy()))
    };
    if fitted.is_some() {
        write_fitted(&truth, &Sim { r: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], s: 1.0, t: [0.0; 3] }, &stl(&args[0]));
    }
    for path in &args[1..] {
        let made = Shape::load(path.as_ref(), 60_000);
        let sim = align(&truth, &made);
        if fitted.is_some() {
            write_fitted(&made, &sim, &stl(path));
        }
        let mut v = score(&truth, &made, &sim);
        v["file"] = path.as_str().into();
        v["rotation"] = serde_json::json!(sim.r);
        v["scale"] = sim.s.into();
        v["translation"] = serde_json::json!(sim.t);
        println!("{v}");
    }
}

#[test]
fn horn_recovers_a_known_pose() {
    let (s, c) = 0.7f64.sin_cos();
    let want = Sim { r: [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], s: 1.7, t: [0.1, -0.2, 0.3] };
    let pts = [[0.0, 0.0, 0.0], [1.0, 0.2, 0.0], [0.0, 1.0, 0.5], [0.3, 0.0, 1.0], [0.5, -0.7, 0.2f32]];
    let got = fit(&pts.map(|p| (p, want.apply(p))));
    for p in pts {
        assert!(norm(sub(got.apply(p), want.apply(p))) < 1e-5);
        assert!(norm(sub(got.inverse(want.apply(p)), p)) < 1e-5);
    }
}

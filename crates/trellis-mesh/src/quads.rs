//! Quad meshes: closes, straightens and judges a layout of four sided faces. Hullyeah makes the layout
//! (`trellis-cli/src/quads.rs`); it only takes light meshes, so its points are pulled back onto the full
//! surface here.
//!
//! A quad travels through the rest of the program as two triangles in a row, `[a, b, c]` and `[a, c, d]`.

use std::collections::{HashMap, HashSet};

use anyhow::{ensure, Context, Result};
use rayon::prelude::*;
use serde::Serialize;

use crate::bvh::Bvh;
use crate::mesh::{add, cross, dot, norm, scale, sub, Mesh};

type P3 = [f32; 3];

#[derive(Clone, Debug, Default)]
pub struct Quads {
    pub vertices: Vec<P3>,
    pub faces: Vec<[u32; 4]>,
}

/// How good a layout is.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Quality {
    pub quads: usize,
    /// Share of the points where not exactly four edges meet. Fewer means longer, straighter loops.
    pub irregular: f32,
    /// Share of the quads with a corner below 30 or above 150 degrees.
    pub skewed: f32,
    pub open_edges: usize,
}

/// Edges sharper than this many degrees keep their place.
const CREASE: f32 = 50.0;

fn unit(a: P3) -> P3 {
    scale(a, 1.0 / norm(a).max(1e-20))
}

impl Quads {
    /// Reads an OBJ that holds nothing but quads.
    pub fn from_obj(text: &str) -> Result<Self> {
        let mut out = Self::default();
        for line in text.lines() {
            let mut words = line.split_whitespace();
            match words.next() {
                Some("v") => {
                    let p: Vec<f32> = words.take(3).map(str::parse).collect::<Result<_, _>>().context("a bad vertex")?;
                    out.vertices.push(p.try_into().ok().context("a vertex without three numbers")?);
                }
                Some("f") => {
                    let f: Vec<u32> = words
                        .map(|w| w.split('/').next().unwrap_or("").parse::<u32>().ok().and_then(|i| i.checked_sub(1)))
                        .collect::<Option<_>>()
                        .context("a bad face")?;
                    ensure!(f.iter().all(|&i| (i as usize) < out.vertices.len()), "a face without its vertex");
                    out.faces.push(f.try_into().ok().context("a face that is no quad")?);
                }
                _ => {}
            }
        }
        ensure!(!out.faces.is_empty(), "no quads");
        ensure!(out.vertices.iter().flatten().all(|x| x.is_finite()), "invalid positions");
        Ok(out)
    }

    /// Two triangles per quad. The cut goes where it folds the quad least and where no edge is yet, the shorter
    /// way if both are fine.
    pub fn triangles(&self) -> Mesh {
        let mut taken: HashSet<(u32, u32)> = self.edges().into_keys().collect();
        let mut faces = Vec::with_capacity(self.faces.len() * 2);
        for &[a, b, c, d] in &self.faces {
            let score = |[a, b, c, d]: [u32; 4]| {
                let p = [a, b, c, d].map(|i| self.vertices[i as usize]);
                let n = cross(sub(p[1], p[0]), sub(p[2], p[0]));
                let m = cross(sub(p[2], p[0]), sub(p[3], p[0]));
                let folds = dot(unit(n), unit(m)) < 0.5;
                let double = taken.contains(&(a.min(c), a.max(c)));
                (folds as u8 as f32 + double as u8 as f32) * 1e6 + norm(sub(p[2], p[0]))
            };
            let turned = [b, c, d, a];
            let [a, b, c, d] = if score([a, b, c, d]) <= score(turned) { [a, b, c, d] } else { turned };
            taken.insert((a.min(c), a.max(c)));
            faces.extend([[a, b, c], [a, c, d]]);
        }
        Mesh::new(self.vertices.clone(), faces)
    }

    /// The faces at each edge, by its lower and higher point.
    fn edges(&self) -> HashMap<(u32, u32), Vec<u32>> {
        let mut out: HashMap<(u32, u32), Vec<u32>> = HashMap::with_capacity(self.faces.len() * 2);
        for (i, f) in self.faces.iter().enumerate() {
            for k in 0..4 {
                let (a, b) = (f[k], f[(k + 1) % 4]);
                out.entry((a.min(b), a.max(b))).or_default().push(i as u32);
            }
        }
        out
    }

    pub fn quality(&self) -> Quality {
        let edges = self.edges();
        let mut valence = vec![0u32; self.vertices.len()];
        for &(a, b) in edges.keys() {
            valence[a as usize] += 1;
            valence[b as usize] += 1;
        }
        let used = valence.iter().filter(|v| **v > 0).count().max(1);
        let odd = valence.iter().filter(|v| **v > 0 && **v != 4).count();
        let skewed = self.faces.iter().filter(|f| {
            let p = f.map(|i| self.vertices[i as usize]);
            (0..4).any(|k| {
                let c = dot(unit(sub(p[(k + 1) % 4], p[k])), unit(sub(p[(k + 3) % 4], p[k])));
                c.abs() > 30f32.to_radians().cos()
            })
        });
        Quality {
            quads: self.faces.len(),
            irregular: odd as f32 / used as f32,
            skewed: skewed.count() as f32 / self.faces.len().max(1) as f32,
            open_edges: edges.values().filter(|f| f.len() == 1).count(),
        }
    }

    /// Takes out faces that share an edge with more than one other and fills the gaps with quads.
    pub fn close(&mut self) {
        // Points in the same place are one point.
        let mut first: HashMap<[u32; 3], u32> = HashMap::new();
        let one: Vec<u32> =
            self.vertices.iter().enumerate().map(|(i, p)| *first.entry(p.map(|x| (x + 0.0).to_bits())).or_insert(i as u32)).collect();
        self.faces.iter_mut().flatten().for_each(|v| *v = one[*v as usize]);
        for _ in 0..4 {
            // A quad that uses a point twice is only a line.
            let mut bad: Vec<bool> = self.faces.iter().map(|f| (0..4).any(|k| f[..k].contains(&f[k]))).collect();
            for faces in self.edges().values().filter(|f| f.len() > 2) {
                faces.iter().for_each(|&f| bad[f as usize] = true);
            }
            let mut keep = bad.iter();
            self.faces.retain(|_| !keep.next().unwrap());

            let ways: HashSet<(u32, u32)> = self.faces.iter().flat_map(|f| (0..4).map(|k| (f[k], f[(k + 1) % 4]))).collect();
            // Around a gap, against the direction of the faces beside it.
            let mut next: HashMap<u32, Vec<u32>> = HashMap::new();
            let mut open: Vec<(u32, u32)> = ways.iter().filter(|(a, b)| !ways.contains(&(*b, *a))).copied().collect();
            if open.is_empty() {
                break;
            }
            open.sort_unstable();
            open.iter().for_each(|&(a, b)| next.entry(b).or_default().push(a));
            for (_, start) in open {
                let mut ring = vec![start];
                while let Some(to) = next.get_mut(ring.last().unwrap()).and_then(Vec::pop) {
                    // Gaps that touch in one point are rings of their own.
                    if let Some(at) = ring.iter().position(|v| *v == to) {
                        self.fill(&ring.split_off(at));
                        if at == 0 {
                            break;
                        }
                    }
                    ring.push(to);
                }
            }
        }
        while self.join_doublets() {}
        self.faces.retain(|f| !(0..4).any(|k| f[..k].contains(&f[k])));
        // Points no face uses any more.
        let mut used = vec![u32::MAX; self.vertices.len()];
        let mut kept = Vec::new();
        for v in self.faces.iter_mut().flatten() {
            if used[*v as usize] == u32::MAX {
                used[*v as usize] = kept.len() as u32;
                kept.push(self.vertices[*v as usize]);
            }
            *v = used[*v as usize];
        }
        self.vertices = kept;
    }

    /// Two quads with two edges in common are folded onto each other at the point between those: one quad
    /// takes the place of both.
    fn join_doublets(&mut self) -> bool {
        let mut at: Vec<Vec<u32>> = vec![Vec::new(); self.vertices.len()];
        for (i, f) in self.faces.iter().enumerate() {
            f.iter().for_each(|&v| at[v as usize].push(i as u32));
        }
        let mut gone = vec![false; self.faces.len()];
        let mut touched = vec![false; self.faces.len()];
        let mut any = false;
        for (v, faces) in at.iter().enumerate() {
            let [f, g] = faces[..] else { continue };
            if f == g || touched[f as usize] || touched[g as usize] {
                continue;
            }
            // Turned so that the point comes first: [v, a, x, b] and [v, b, y, a].
            let turned = |f: u32| {
                let f = self.faces[f as usize];
                let k = f.iter().position(|&i| i as usize == v).unwrap_or(0);
                [f[k], f[(k + 1) % 4], f[(k + 2) % 4], f[(k + 3) % 4]]
            };
            let ([_, a, x, b], [_, c, y, d]) = (turned(f), turned(g));
            if (a, b) != (d, c) || x == y {
                continue;
            }
            self.faces[f as usize] = [a, x, b, y];
            (gone[g as usize], touched[f as usize], touched[g as usize], any) = (true, true, true, true);
        }
        let mut gone = gone.iter();
        self.faces.retain(|_| !gone.next().unwrap());
        any
    }

    fn fill(&mut self, ring: &[u32]) {
        // The rim of a hole in a surface of quads has an even number of edges.
        if ring.len() < 4 || ring.len() % 2 == 1 || ring.len() > 64 {
            return;
        }
        for k in (1..ring.len() - 2).step_by(2) {
            self.faces.push([ring[0], ring[k], ring[k + 1], ring[k + 2]]);
        }
    }

    /// Takes over new positions, except where they would make a poor quad poorer.
    fn accept(&mut self, mut moved: Vec<P3>) {
        // Sine of the tightest corner; below 0 when the quad folds over.
        let shape = |v: &[P3], f: &[u32; 4]| {
            let p = f.map(|i| v[i as usize]);
            let n = unit(cross(sub(p[2], p[0]), sub(p[3], p[1])));
            let corner = |k: usize| dot(cross(unit(sub(p[(k + 1) % 4], p[k])), unit(sub(p[(k + 3) % 4], p[k]))), n);
            (0..4).map(corner).fold(1.0, f32::min)
        };
        let old: Vec<f32> = self.faces.iter().map(|f| shape(&self.vertices, f)).collect();
        // Holding a point changes the quads around it, which may then want to hold theirs.
        for _ in 0..10 {
            let worse = |(f, old): (&[u32; 4], &f32)| shape(&moved, f) < old.min(0.5);
            let held: Vec<u32> = self.faces.iter().zip(&old).filter(|x| worse(*x)).flat_map(|x| *x.0).collect();
            if held.is_empty() {
                break;
            }
            held.iter().for_each(|&i| moved[i as usize] = self.vertices[i as usize]);
        }
        self.vertices = moved;
    }

    /// Evens out the quads while every point stays on `surface`. Points on a crease move along it, corners not
    /// at all.
    pub fn straighten(&mut self, surface: &Mesh, bvh: &Bvh, passes: usize) {
        let normal = |v: &[P3], f: &[u32; 4]| {
            let p = f.map(|i| v[i as usize]);
            cross(sub(p[2], p[0]), sub(p[3], p[1]))
        };
        let flat: Vec<P3> = self.faces.iter().map(|f| unit(normal(&self.vertices, f))).collect();
        let n = self.vertices.len();
        let (mut around, mut sharp, mut rim) = (vec![Vec::new(); n], vec![Vec::new(); n], vec![false; n]);
        let mut edges: Vec<_> = self.edges().into_iter().collect();
        edges.sort_unstable();
        for ((a, b), faces) in edges {
            let crease = match faces[..] {
                [f, g] => dot(flat[f as usize], flat[g as usize]) < CREASE.to_radians().cos(),
                _ => {
                    rim[a as usize] = true;
                    rim[b as usize] = true;
                    true
                }
            };
            for (a, b) in [(a, b), (b, a)] {
                around[a as usize].push(b);
                if crease {
                    sharp[a as usize].push(b);
                }
            }
        }
        for pass in 0..=passes {
            let v = &self.vertices;
            let mut normals = vec![[0.0; 3]; n];
            for f in &self.faces {
                let m = normal(v, f);
                f.iter().for_each(|&i| normals[i as usize] = add(normals[i as usize], m));
            }
            let moved: Vec<P3> = (0..n)
                .into_par_iter()
                .map(|i| {
                    let p = v[i];
                    let ring = if sharp[i].is_empty() { &around[i] } else { &sharp[i] };
                    // The first pass only puts the points onto the surface.
                    if rim[i] || ring.is_empty() || (pass > 0 && !sharp[i].is_empty() && sharp[i].len() != 2) {
                        return p;
                    }
                    let mut to = p;
                    if pass > 0 {
                        let middle = scale(ring.iter().fold([0.0; 3], |s, &j| add(s, v[j as usize])), 1.0 / ring.len() as f32);
                        to = add(p, scale(sub(middle, p), 0.5));
                    }
                    let reach = ring.iter().map(|&j| norm(sub(v[j as usize], p))).fold(0.0, f32::max);
                    let Some(hit) = bvh.closest_within(to, reach.max(1e-6)) else { return p };
                    let t = surface.faces[hit.face as usize].map(|k| surface.vertices[k as usize]);
                    // Not onto the far side of something thin.
                    if dot(cross(sub(t[1], t[0]), sub(t[2], t[0])), normals[i]) <= 0.0 {
                        return p;
                    }
                    std::array::from_fn(|k| (0..3).map(|c| t[c][k] * hit.uvw[c]).sum())
                })
                .collect();
            self.accept(moved);
        }
    }
}

/// The quads of a mesh in which every two triangles in a row are one, `None` for a pair that is not.
pub fn pairs(faces: &[[u32; 3]]) -> impl Iterator<Item = Option<[u32; 4]>> + '_ {
    faces.chunks(2).map(|p| match p {
        [[a, b, c], [d, e, f]] if a == d && c == e => Some([*a, *b, *c, *f]),
        _ => None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A cube of `n` by `n` quads per side.
    fn cube(n: usize) -> Quads {
        let mut q = Quads::default();
        let mut at: HashMap<[i32; 3], u32> = HashMap::new();
        for side in 0..6 {
            let axis = side / 2;
            for (i, j) in (0..n * n).map(|k| (k % n, k / n)) {
                let mut f = [[0, 0], [1, 0], [1, 1], [0, 1]].map(|[a, b]| {
                    let mut p = [0i32; 3];
                    p[axis] = if side % 2 == 0 { n as i32 } else { 0 };
                    p[(axis + 1) % 3] = (i + a) as i32;
                    p[(axis + 2) % 3] = (j + b) as i32;
                    *at.entry(p).or_insert_with(|| {
                        q.vertices.push(p.map(|x| x as f32 / n as f32 - 0.5));
                        q.vertices.len() as u32 - 1
                    })
                });
                if side % 2 == 1 {
                    f.reverse();
                }
                q.faces.push(f);
            }
        }
        q
    }

    #[test]
    fn gaps_are_closed_with_quads() {
        let mut q = cube(6);
        let whole = q.quality();
        assert_eq!((whole.quads, whole.open_edges, whole.skewed), (216, 0, 0.0));
        // Two neighbours, one alone, and a fin standing on an edge.
        q.faces.drain(14..16);
        q.faces.remove(80);
        let [a, b, ..] = q.faces[100];
        let n = q.vertices.len() as u32;
        q.vertices.extend([[2.0; 3], [2.0, 2.0, 2.5]]);
        q.faces.push([a, b, n, n + 1]);
        q.close();
        assert_eq!(q.quality().open_edges, 0);
        let m = q.triangles();
        assert_eq!(m.faces.len(), 2 * q.faces.len());
        assert!((crate::clean::signed_volume(&m) - 1.0).abs() < 1e-3);
        assert!(pairs(&m.faces).all(|p| p.is_some()));
    }

    #[test]
    fn a_doublet_becomes_one_quad() {
        let mut q = cube(3);
        // Put a point into a face and cut it into two that share two edges.
        let [a, b, c, d] = q.faces[4];
        let v = q.vertices.len() as u32;
        let middle = scale(add(q.vertices[a as usize], q.vertices[c as usize]), 0.5);
        q.vertices.push(middle);
        q.faces[4] = [a, b, c, v];
        q.faces.push([a, v, c, d]);
        q.close();
        assert_eq!((q.faces.len(), q.vertices.len(), q.quality().open_edges), (54, 56, 0));
        assert!((crate::clean::signed_volume(&q.triangles()) - 1.0).abs() < 1e-4);
    }

    #[test]
    fn straightening_stays_on_the_surface_and_keeps_edges() {
        let surface = cube(2).triangles();
        let mut q = cube(8);
        for (i, p) in q.vertices.iter_mut().enumerate() {
            // Only points inside a side may be shaken.
            let inside = p.iter().filter(|x| x.abs() == 0.5).count() == 1;
            for k in 0..3 {
                if inside && p[k].abs() != 0.5 {
                    p[k] += 0.05 * ((i * 7 + k * 3) as f32).sin();
                }
            }
        }
        let angle = |q: &Quads| {
            let worst = q.faces.iter().map(|f| {
                let p = f.map(|i| q.vertices[i as usize]);
                dot(unit(sub(p[1], p[0])), unit(sub(p[3], p[0]))).abs()
            });
            worst.fold(0.0, f32::max)
        };
        let before = angle(&q);
        q.straighten(&surface, &Bvh::new(&surface), 20);
        assert!(angle(&q) < before / 3.0, "{} from {before}", angle(&q));
        assert!((crate::clean::signed_volume(&q.triangles()) - 1.0).abs() < 1e-4);
    }

    #[test]
    fn only_quads_are_read() {
        let v = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n";
        assert_eq!(Quads::from_obj(&format!("{v}f 1/1 2/2 3/3 4/4\n")).unwrap().faces, [[0, 1, 2, 3]]);
        for bad in ["", "f 1 2 3\n", "f 1 2 3 9\n", "f 0 1 2 3\n"] {
            assert!(Quads::from_obj(&format!("{v}{bad}")).is_err(), "{bad}");
        }
    }
}

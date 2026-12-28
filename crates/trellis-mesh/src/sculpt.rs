//! `trellis sculpt`: organic shapes from a short JSON text. Balls and paths of changing thickness melt
//! into one closed surface, which is what faces, hands and hair need and hard surface modellers lack.
//!
//! Lengths are metres, Z is up and the figure faces -Y, like Sculta, so the parts of both fit together.
//! The file written is glTF (Y up, facing +Z).

use std::path::Path;

use anyhow::{ensure, Context, Result};
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::json;

use crate::glb::File;
use crate::mesh::{add, dot, norm, scale, sub, Mesh};

type P3 = [f32; 3];

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sculpture {
    pub parts: Vec<Part>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Part {
    pub name: String,
    /// Linear RGB, as glTF wants.
    pub color: P3,
    #[serde(default = "half")]
    pub roughness: f32,
    #[serde(default)]
    pub metallic: f32,
    /// Size of a grid cell: the smallest detail that survives.
    pub cell: f32,
    /// Triangle budget.
    pub faces: usize,
    /// Applied in order, so a cut only bites into what stands before it.
    pub shapes: Vec<Shape>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Shape {
    /// Centre of an ellipsoid with radii `size`, turned by `turn` degrees around X, Y, then Z.
    pub ball: Option<P3>,
    pub size: P3,
    pub turn: P3,
    /// `[x, y, z, radius]` along a smooth curve.
    pub path: Option<Vec<[f32; 4]>>,
    /// Squeezes a path along a direction: `[share left, x, y, z]`.
    pub flat: Option<[f32; 4]>,
    /// Tapered locks lying on an ellipsoid like shingles: hair, feathers, leaves.
    pub locks: Option<Locks>,
    /// Width of the soft seam to what stands before it. 0 is a hard crease.
    pub blend: f32,
    /// Takes the shape away instead of adding it.
    pub cut: bool,
    /// Adds the shape a second time with x negated.
    pub mirror: bool,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Locks {
    pub center: P3,
    pub size: P3,
    /// Each `[around, down, turn, reach, radius, lift]`: where the root sits (degrees around from the
    /// front towards +X, degrees down from the top), how far the tip goes in both angles, thickness, and how
    /// far the tip stands off (share of `size`).
    pub list: Vec<[f32; 6]>,
}

fn half() -> f32 {
    0.5
}

/// One finished part, in the file's own frame.
pub struct Sculpted {
    pub name: String,
    pub mesh: Mesh,
}

pub(crate) enum Prim {
    Ball {
        c: P3,
        r: P3,
        axes: [P3; 3],
    },
    Path {
        pts: Vec<[f32; 4]>,
        flat: Option<(f32, P3)>,
        lo: P3,
        hi: P3,
    },
    /// Cut out by the outlines in pictures (`carve`).
    Hull(crate::carve::Hull),
}

pub(crate) struct Op {
    pub prim: Prim,
    pub blend: f32,
    pub cut: bool,
}

/// Points on a Catmull-Rom curve through the given ones.
fn curve(p: &[[f32; 4]]) -> Vec<[f32; 4]> {
    const STEPS: usize = 6;
    if p.len() < 3 {
        return p.to_vec();
    }
    let at = |i: isize| p[i.clamp(0, p.len() as isize - 1) as usize];
    let mut out = vec![p[0]];
    for i in 0..p.len() as isize - 1 {
        let [a, b, c, d] = [at(i - 1), at(i), at(i + 1), at(i + 2)];
        for s in 1..=STEPS {
            let t = s as f32 / STEPS as f32;
            out.push(std::array::from_fn(|k| {
                let v = 0.5
                    * (2.0 * b[k]
                        + (c[k] - a[k]) * t
                        + (2.0 * a[k] - 5.0 * b[k] + 4.0 * c[k] - d[k]) * t * t
                        + (3.0 * b[k] - a[k] - 3.0 * c[k] + d[k]) * t * t * t);
                if k == 3 {
                    v.max(1e-5)
                } else {
                    v
                }
            }));
        }
    }
    out
}

impl Prim {
    fn path(pts: &[[f32; 4]], flat: Option<(f32, P3)>) -> Self {
        let pts = curve(pts);
        let lo = std::array::from_fn(|k| pts.iter().map(|p| p[k] - p[3]).fold(f32::INFINITY, f32::min));
        let hi = std::array::from_fn(|k| pts.iter().map(|p| p[k] + p[3]).fold(f32::NEG_INFINITY, f32::max));
        Prim::Path { pts, flat, lo, hi }
    }

    /// Distance to the surface, negative inside. Close to exact near the surface.
    fn distance(&self, p: P3) -> f32 {
        match self {
            Prim::Hull(h) => h.distance(p),
            Prim::Ball { c, r, axes } => {
                let q = sub(p, *c);
                let q: P3 = std::array::from_fn(|k| dot(q, axes[k]));
                let (a, b): (P3, P3) = (std::array::from_fn(|k| q[k] / r[k]), std::array::from_fn(|k| q[k] / (r[k] * r[k])));
                let (k0, k1) = (norm(a), norm(b));
                if k1 < 1e-9 {
                    -r[0].min(r[1]).min(r[2])
                } else {
                    k0 * (k0 - 1.0) / k1
                }
            }
            Prim::Path { pts, flat, .. } => {
                let mut best = f32::INFINITY;
                for s in pts.windows(2) {
                    let (a, b) = ([s[0][0], s[0][1], s[0][2]], [s[1][0], s[1][1], s[1][2]]);
                    let (ab, ap) = (sub(b, a), sub(p, a));
                    let t = (dot(ap, ab) / dot(ab, ab).max(1e-12)).clamp(0.0, 1.0);
                    let (v, r) = (sub(ap, scale(ab, t)), s[0][3] + (s[1][3] - s[0][3]) * t);
                    let d = match flat {
                        None => norm(v) - r,
                        Some((f, n)) => {
                            let along = dot(v, *n);
                            let w = add(v, scale(*n, along * (1.0 / f - 1.0)));
                            let len = norm(w).max(1e-9);
                            let g = along / f / len;
                            (len - r) / (1.0 + (1.0 / (f * f) - 1.0) * g * g).sqrt()
                        }
                    };
                    best = best.min(d);
                }
                best
            }
        }
    }

    /// Never more than the true distance: decides which shapes a block of the grid can forget.
    fn at_least(&self, p: P3) -> f32 {
        match self {
            Prim::Ball { c, r, axes } => {
                let q = sub(p, *c);
                let a: P3 = std::array::from_fn(|k| dot(q, axes[k]) / r[k]);
                (norm(a) - 1.0) * r[0].min(r[1]).min(r[2])
            }
            Prim::Path { .. } | Prim::Hull(_) => {
                let (lo, hi) = self.bounds();
                norm(std::array::from_fn(|k| (lo[k] - p[k]).max(p[k] - hi[k]).max(0.0)))
            }
        }
    }

    fn bounds(&self) -> (P3, P3) {
        match self {
            Prim::Ball { c, r, axes } => {
                let half: P3 = std::array::from_fn(|k| (0..3).map(|a| (axes[a][k] * r[a]).powi(2)).sum::<f32>().sqrt());
                (sub(*c, half), add(*c, half))
            }
            Prim::Path { lo, hi, .. } => (*lo, *hi),
            Prim::Hull(h) => h.bounds(),
        }
    }
}

/// Union with a soft seam `k` wide.
fn soft_min(a: f32, b: f32, k: f32) -> f32 {
    if k <= 0.0 {
        return a.min(b);
    }
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

fn field(ops: &[&Op], p: P3) -> f32 {
    ops.iter().fold(1.0, |d, op| {
        let s = op.prim.distance(p);
        if op.cut {
            -soft_min(-d, s, op.blend)
        } else {
            soft_min(d, s, op.blend)
        }
    })
}

fn gradient(ops: &[&Op], p: P3, h: f32) -> P3 {
    std::array::from_fn(|k| {
        let (mut a, mut b) = (p, p);
        a[k] += h;
        b[k] -= h;
        (field(ops, a) - field(ops, b)) / (2.0 * h)
    })
}

impl Locks {
    fn paths(&self) -> impl Iterator<Item = Prim> + '_ {
        self.list.iter().map(|&[around, down, turn, reach, r, lift]| {
            let on = |a: f32, d: f32, s: f32| -> P3 {
                let (a, d) = (a.to_radians(), d.to_radians());
                add(self.center, [self.size[0] * s * d.sin() * a.sin(), -self.size[1] * s * d.sin() * a.cos(), self.size[2] * s * d.cos()])
            };
            let step = |t: f32, s: f32, w: f32| {
                let [x, y, z] = on(around + turn * t, down + reach * t, s);
                [x, y, z, r * w]
            };
            let pts = [step(0.0, 0.97, 0.55), step(0.3, 1.0, 1.0), step(0.65, 1.0 + 0.4 * lift, 0.85), step(1.0, 1.0 + lift, 0.08)];
            let out = sub(on(around + turn * 0.5, down + reach * 0.5, 1.0), self.center);
            Prim::path(&pts, Some((0.6, scale(out, 1.0 / norm(out).max(1e-9)))))
        })
    }
}

fn rotation(turn: P3) -> [P3; 3] {
    let [(sx, cx), (sy, cy), (sz, cz)] = turn.map(|a| a.to_radians().sin_cos());
    let turn = |[x, y, z]: P3| {
        let (y, z) = (y * cx - z * sx, y * sx + z * cx);
        let (x, z) = (x * cy + z * sy, -x * sy + z * cy);
        [x * cz - y * sz, x * sz + y * cz, z]
    };
    [turn([1.0, 0.0, 0.0]), turn([0.0, 1.0, 0.0]), turn([0.0, 0.0, 1.0])]
}

fn ops(shape: &Shape) -> Result<Vec<Op>> {
    let mut prims = Vec::new();
    match (&shape.ball, &shape.path, &shape.locks) {
        (Some(c), None, None) => {
            ensure!(shape.size.iter().all(|r| *r > 0.0), "a ball needs `size`: three radii above 0");
            prims.push(Prim::Ball { c: *c, r: shape.size, axes: rotation(shape.turn) });
        }
        (None, Some(p), None) => {
            ensure!(p.len() > 1 && p.iter().all(|p| p[3] > 0.0), "a path needs two points or more, with radii above 0");
            let flat = shape.flat.map(|[f, x, y, z]| (f.clamp(0.05, 1.0), scale([x, y, z], 1.0 / norm([x, y, z]).max(1e-9))));
            prims.push(Prim::path(p, flat));
        }
        (None, None, Some(l)) => {
            ensure!(l.size.iter().all(|r| *r > 0.0) && l.list.iter().all(|l| l[4] > 0.0), "locks need `size` and radii above 0");
            prims.extend(l.paths());
        }
        _ => anyhow::bail!("a shape is exactly one of `ball`, `path` or `locks`"),
    }
    if shape.mirror {
        let twins: Vec<Prim> = prims.iter().map(mirrored).collect();
        prims.extend(twins);
    }
    Ok(prims.into_iter().map(|prim| Op { prim, blend: shape.blend, cut: shape.cut }).collect())
}

fn mirrored(p: &Prim) -> Prim {
    let m = |[x, y, z]: P3| [-x, y, z];
    match p {
        Prim::Hull(_) => unreachable!("outlines are never mirrored"),
        Prim::Ball { c, r, axes } => Prim::Ball { c: m(*c), r: *r, axes: axes.map(m) },
        Prim::Path { pts, flat, lo, hi } => Prim::Path {
            pts: pts.iter().map(|&[x, y, z, r]| [-x, y, z, r]).collect(),
            flat: flat.map(|(f, n)| (f, m(n))),
            lo: [-hi[0], lo[1], lo[2]],
            hi: [-lo[0], hi[1], hi[2]],
        },
    }
}

const BLOCK: usize = 16;

/// Surface nets on a grid of which only the blocks near a shape are computed.
pub(crate) fn surface(ops: &[Op], cell: f32) -> Result<Mesh> {
    let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for (a, b) in ops.iter().filter(|o| !o.cut).map(|o| o.prim.bounds()) {
        (lo, hi) = (std::array::from_fn(|k| lo[k].min(a[k])), std::array::from_fn(|k| hi[k].max(b[k])));
    }
    ensure!(cell > 0.0 && lo[0].is_finite(), "a part needs a shape that adds something, and `cell` above 0");
    let pad = 3.0 * cell + ops.iter().map(|o| o.blend).fold(0.0, f32::max);
    let lo = lo.map(|x| x - pad);
    let blocks: [usize; 3] = std::array::from_fn(|k| ((hi[k] + pad - lo[k]) / cell / BLOCK as f32).ceil().max(1.0) as usize);
    let dim = blocks.map(|b| b * BLOCK);
    let total = dim[0] as u64 * dim[1] as u64 * dim[2] as u64;
    ensure!(total < 150_000_000, "`cell` is too small for this part: {total} grid cells");
    let at = |i: [usize; 3]| -> P3 { std::array::from_fn(|k| lo[k] + i[k] as f32 * cell) };
    let index = |[x, y, z]: [usize; 3]| x + dim[0] * (y + dim[1] * z);
    // A shape still pulls on a softer one that comes after it.
    let soft = ops.iter().map(|o| o.blend).fold(0.0, f32::max);
    let reach = soft + BLOCK as f32 * cell * 0.5 * 3f32.sqrt() + 2.0 * cell;

    // Shapes that can touch each block.
    type Near<'a> = ([usize; 3], Vec<&'a Op>);
    let near: Vec<Near> = (0..blocks[0] * blocks[1] * blocks[2])
        .into_par_iter()
        .filter_map(|b| {
            let b = [b % blocks[0], b / blocks[0] % blocks[1], b / blocks[0] / blocks[1]];
            let mid = add(at(b.map(|i| i * BLOCK)), [BLOCK as f32 * cell * 0.5; 3]);
            let list: Vec<&Op> = ops.iter().filter(|o| o.prim.at_least(mid) < reach).collect();
            list.iter().any(|o| !o.cut).then_some((b, list))
        })
        .collect();
    let values: Vec<Vec<f32>> = near
        .par_iter()
        .map(|(b, list)| {
            let p = |i: usize| at([b[0] * BLOCK + i % BLOCK, b[1] * BLOCK + i / BLOCK % BLOCK, b[2] * BLOCK + i / BLOCK / BLOCK]);
            (0..BLOCK * BLOCK * BLOCK).map(|i| field(list, p(i))).collect()
        })
        .collect();
    let mut grid = vec![1f32; total as usize];
    for ((b, _), v) in near.iter().zip(&values) {
        for (i, row) in v.as_chunks::<BLOCK>().0.iter().enumerate() {
            let start = index([b[0] * BLOCK, b[1] * BLOCK + i % BLOCK, b[2] * BLOCK + i / BLOCK]);
            grid[start..start + BLOCK].copy_from_slice(row);
        }
    }
    drop(values);

    // One vertex per cell the surface passes through, pulled onto the surface.
    let found: Vec<Vec<(usize, P3)>> = near
        .par_iter()
        .map(|(b, list)| {
            let mut out = Vec::new();
            for i in 0..BLOCK * BLOCK * BLOCK {
                let c = [b[0] * BLOCK + i % BLOCK, b[1] * BLOCK + i / BLOCK % BLOCK, b[2] * BLOCK + i / BLOCK / BLOCK];
                if (0..3).any(|k| c[k] + 1 >= dim[k]) {
                    continue;
                }
                let corner = |j: usize| [c[0] + (j & 1), c[1] + (j >> 1 & 1), c[2] + (j >> 2)];
                let v: [f32; 8] = std::array::from_fn(|j| grid[index(corner(j))]);
                let inside = v.iter().filter(|x| **x < 0.0).count();
                if inside == 0 || inside == 8 {
                    continue;
                }
                let (mut sum, mut n) = ([0.0; 3], 0.0);
                for j in 0..8 {
                    for k in (0..3).filter(|k| j >> k & 1 == 0) {
                        let (a, b) = (v[j], v[j | 1 << k]);
                        if (a < 0.0) != (b < 0.0) {
                            let mut p = at(corner(j));
                            p[k] += cell * a / (a - b);
                            (sum, n) = (add(sum, p), n + 1.0);
                        }
                    }
                }
                let mut p = scale(sum, 1.0 / n);
                let (from, to) = (at(c), at(c.map(|i| i + 1)));
                for _ in 0..2 {
                    let g = gradient(list, p, cell * 0.25);
                    let l = dot(g, g);
                    if l > 1e-6 {
                        p = sub(p, scale(g, field(list, p) / l));
                    }
                    p = std::array::from_fn(|k| p[k].clamp(from[k], to[k]));
                }
                out.push((index(c), p));
            }
            out
        })
        .collect();
    let mut id = vec![u32::MAX; total as usize];
    let mut mesh = Mesh::default();
    for (at, p) in found.iter().flatten() {
        id[*at] = mesh.vertices.len() as u32;
        mesh.vertices.push(*p);
    }
    let step = [1, dim[0], dim[0] * dim[1]];
    for (i, _) in found.iter().flatten() {
        for k in 0..3 {
            let (u, v) = (step[(k + 1) % 3], step[(k + 2) % 3]);
            let (a, b) = (grid[*i], grid[i + step[k]]);
            if (a < 0.0) == (b < 0.0) {
                continue;
            }
            let mut q = [i - u - v, i - v, *i, i - u].map(|c| id[c]);
            if b < 0.0 {
                q.reverse();
            }
            let p = q.map(|i| mesh.vertices[i as usize]);
            if norm(sub(p[0], p[2])) <= norm(sub(p[1], p[3])) {
                mesh.faces.extend([[q[0], q[1], q[2]], [q[0], q[2], q[3]]]);
            } else {
                mesh.faces.extend([[q[0], q[1], q[3]], [q[1], q[2], q[3]]]);
            }
        }
    }
    Ok(mesh)
}

pub fn sculpt(s: &Sculpture) -> Result<Vec<Sculpted>> {
    ensure!(!s.parts.is_empty(), "there are no parts");
    s.parts.iter().map(|p| build(p).with_context(|| format!("part {}", p.name))).collect()
}

fn build(part: &Part) -> Result<Sculpted> {
    let mut all = Vec::new();
    for (i, s) in part.shapes.iter().enumerate() {
        all.extend(ops(s).with_context(|| format!("shape {i}"))?);
    }
    Ok(Sculpted { name: part.name.clone(), mesh: finish(surface(&all, part.cell)?, part.faces) })
}

/// Down to the triangle budget, and closed.
pub(crate) fn finish(mut mesh: Mesh, faces: usize) -> Mesh {
    crate::clean::split_non_manifold(&mut mesh);
    if mesh.faces.len() > faces {
        crate::simplify::simplify_with(&mut mesh, faces.max(16), true);
        if !crate::clean::make_watertight(&mut mesh) {
            crate::clean::remove_bad_faces(&mut mesh);
        }
    }
    crate::clean::drop_unused_vertices(&mut mesh);
    mesh
}

/// One node and one material per part, turned to glTF's Y up.
pub fn save(s: &Sculpture, done: &[Sculpted], path: &Path) -> Result<u64> {
    let mut f = File { doc: json!({ "asset": { "version": "2.0", "generator": "trellis-rs" }, "scene": 0 }), bin: Vec::new() };
    for (part, d) in s.parts.iter().zip(done) {
        let turn = |v: &[P3]| -> Vec<P3> { v.iter().map(|&[x, y, z]| [x, z, -y]).collect() };
        let (pos, nrm) = (turn(&d.mesh.vertices), turn(&crate::transfer::smooth_normals(&d.mesh)));
        let p = f.push(bytemuck::cast_slice(&pos), 5126, "VEC3", pos.len(), Some(34962));
        let (lo, hi) = Mesh::new(pos.clone(), Vec::new()).bounds();
        f.list("accessors")[p]["min"] = json!(lo);
        f.list("accessors")[p]["max"] = json!(hi);
        let n = f.push(bytemuck::cast_slice(&nrm), 5126, "VEC3", nrm.len(), Some(34962));
        let flat = d.mesh.faces.as_flattened();
        let i = f.push(bytemuck::cast_slice(flat), 5125, "SCALAR", flat.len(), Some(34963));
        let at = f.list("meshes").len();
        let [r, g, b] = part.color;
        f.list("materials").push(json!({ "name": d.name,
            "pbrMetallicRoughness": { "baseColorFactor": [r, g, b, 1.0], "metallicFactor": part.metallic, "roughnessFactor": part.roughness } }));
        f.list("meshes").push(json!({ "name": d.name,
            "primitives": [{ "attributes": { "POSITION": p, "NORMAL": n }, "indices": i, "material": at }] }));
        f.list("nodes").push(json!({ "name": d.name, "mesh": at }));
    }
    let all: Vec<usize> = (0..done.len()).collect();
    f.doc["scenes"] = json!([{ "nodes": all }]);
    f.save(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn made(shapes: &str) -> Mesh {
        let s = format!(r#"{{"parts":[{{"name":"a","color":[1,1,1],"cell":0.01,"faces":1000000,"shapes":{shapes}}}]}}"#);
        sculpt(&serde_json::from_str(&s).unwrap()).unwrap().remove(0).mesh
    }

    #[test]
    fn ellipsoid_has_the_right_volume_and_is_closed() {
        let m = made(r#"[{"ball":[0.1,0.2,0.3],"size":[0.2,0.3,0.1],"turn":[20,30,40]}]"#);
        let want = 4.0 / 3.0 * std::f64::consts::PI * 0.2 * 0.3 * 0.1;
        assert!((crate::clean::signed_volume(&m) / want - 1.0).abs() < 0.01);
        assert_eq!(crate::clean::report(&m).open_edges, 0);
    }

    #[test]
    fn soft_seam_joins_and_cut_removes() {
        let two = r#"{"ball":[0.22,0,0],"size":[0.2,0.2,0.2],"mirror":true,"blend":BLEND}"#;
        assert_eq!(crate::clean::parts(&made(&format!("[{}]", two.replace("BLEND", "0")))).1, 2);
        let joined = made(&format!("[{}]", two.replace("BLEND", "0.15")));
        assert_eq!(crate::clean::parts(&joined).1, 1);
        let cut = made(&format!(r#"[{},{{"ball":[0.3,0,0.2],"size":[0.1,0.1,0.1],"cut":true}}]"#, two.replace("BLEND", "0.15")));
        assert!(crate::clean::signed_volume(&cut) < crate::clean::signed_volume(&joined) - 0.001);
    }
}

//! CuMesh GPU chart clustering (`CuMesh/src/atlas.cu`), run on the CPU.
//! Charts are merged by parallel independent edge collapses on the chart graph,
//! with the normal-cone, area and perimeter/area cost of spec §3.5(b).
// min/max chains and negated comparisons keep CUDA's NaN behaviour (fminf/fmaxf, `!(x <= t)`).
#![allow(clippy::manual_clamp, clippy::neg_cmp_op_on_partial_ord)]

use crate::mesh::{cross, dot, norm, sub};
use rayon::prelude::*;

#[derive(Clone, Copy, Debug)]
pub struct ChartParams {
    pub cone_thresh: f32,
    pub global_iterations: u32,
    pub area_penalty_weight: f32,
    pub perimeter_area_ratio_weight: f32,
    /// Not in CuMesh (0 = unlimited): never merge two charts into one with more faces than this.
    pub max_chart_faces: u32,
}

/// `CuMesh.compute_charts` defaults (`cumesh.py:361-369`). `refine_iterations = 0`.
impl Default for ChartParams {
    fn default() -> Self {
        Self {
            cone_thresh: std::f32::consts::FRAC_PI_2,
            global_iterations: 1,
            area_penalty_weight: 0.1,
            perimeter_area_ratio_weight: 1e-4,
            max_chart_faces: 0,
        }
    }
}

/// `construct_chart_mesh` output: per chart `i`, vertices `vmap[vertex_offset[i]..vertex_offset[i+1]]`
/// (global ids, ascending) and faces `faces[face_offset[i]..face_offset[i+1]]` in chart-local ids.
pub struct Charts {
    pub count: usize,
    /// Chart id of each face.
    #[allow(dead_code)]
    pub chart_ids: Vec<u32>,
    pub vmap: Vec<u32>,
    pub vertex_offset: Vec<usize>,
    pub faces: Vec<[u32; 3]>,
    pub face_offset: Vec<usize>,
}

impl Charts {
    pub fn chart(&self, i: usize) -> (&[u32], &[[u32; 3]]) {
        (&self.vmap[self.vertex_offset[i]..self.vertex_offset[i + 1]], &self.faces[self.face_offset[i]..self.face_offset[i + 1]])
    }
}

/// Face pairs across manifold edges (exactly two incident faces), in ascending edge-key order,
/// with the shared edge length.
fn manifold_face_adjacency(v: &[[f32; 3]], f: &[[u32; 3]]) -> Vec<(u32, u32, f32)> {
    let mut he: Vec<(u64, u32)> = f
        .par_iter()
        .enumerate()
        .flat_map_iter(|(fi, t)| {
            (0..3).map(move |k| {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                (((a.min(b) as u64) << 32) | a.max(b) as u64, fi as u32)
            })
        })
        .collect();
    he.par_sort_unstable();
    let mut adj = Vec::with_capacity(he.len() / 2);
    let mut i = 0;
    while i < he.len() {
        let mut j = i + 1;
        while j < he.len() && he[j].0 == he[i].0 {
            j += 1;
        }
        if j - i == 2 {
            let (f0, f1) = (he[i].1, he[i + 1].1);
            adj.push((f0, f1, shared_edge_length(v, f[f0 as usize], f[f1 as usize])));
        }
        i = j;
    }
    adj
}

/// `init_chart_adj_kernel`: length between the first two vertices of `t0` that `t1` also uses.
fn shared_edge_length(v: &[[f32; 3]], t0: [u32; 3], t1: [u32; 3]) -> f32 {
    let mut common = [0u32; 2];
    let mut n = 0;
    for &x in &t0 {
        if t1.contains(&x) {
            if n < 2 {
                common[n] = x;
            }
            n += 1;
        }
    }
    if n < 2 {
        return 0.0;
    }
    norm(sub(v[common[0] as usize], v[common[1] as usize]))
}

/// Dense ids in ascending order of the root id; `map[c]` is either `c` or a root.
fn compress_roots(map: &[u32]) -> (Vec<u32>, usize) {
    let mut rank = vec![0u32; map.len()];
    let mut n = 0u32;
    for (c, &m) in map.iter().enumerate() {
        if m == c as u32 {
            rank[c] = n;
            n += 1;
        }
    }
    (map.iter().map(|&m| rank[m as usize]).collect(), n as usize)
}

fn find(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        let p = parent[x as usize];
        parent[x as usize] = parent[p as usize];
        x = p;
    }
    x
}

pub fn compute_charts(v: &[[f32; 3]], f: &[[u32; 3]], params: &ChartParams) -> Charts {
    let nf = f.len();
    let (normals, areas): (Vec<[f32; 3]>, Vec<f32>) = f
        .par_iter()
        .map(|t| {
            let p0 = v[t[0] as usize];
            let c = cross(sub(v[t[1] as usize], p0), sub(v[t[2] as usize], p0));
            let len = dot(c, c).sqrt();
            let inv = 1.0 / len;
            ([c[0] * inv, c[1] * inv, c[2] * inv], 0.5 * len)
        })
        .unzip();
    let adj = manifold_face_adjacency(v, f);

    let mut chart: Vec<u32> = (0..nf as u32).collect();
    let mut nc = nf;
    for _ in 0..params.global_iterations {
        let mut live = adj.clone();
        let mut passes = 0;
        loop {
            // 1. Chart graph: pairs of different charts, lengths summed per chart pair.
            live = live.into_par_iter().filter(|&(a, b, _)| chart[a as usize] != chart[b as usize]).collect();
            if live.is_empty() {
                break;
            }
            let mut pairs: Vec<(u64, f32)> = live
                .par_iter()
                .map(|&(a, b, l)| {
                    let (c0, c1) = (chart[a as usize], chart[b as usize]);
                    (((c0.min(c1) as u64) << 32) | c0.max(c1) as u64, l)
                })
                .collect();
            pairs.par_sort_by_key(|p| p.0);
            let mut keys: Vec<u64> = Vec::with_capacity(pairs.len());
            let mut lens: Vec<f32> = Vec::with_capacity(pairs.len());
            for &(k, l) in &pairs {
                if keys.last() == Some(&k) {
                    *lens.last_mut().unwrap() += l;
                } else {
                    keys.push(k);
                    lens.push(l);
                }
            }
            drop(pairs);
            let ne = keys.len();
            let mut perim = vec![0f32; nc];
            for (&k, &l) in keys.iter().zip(&lens) {
                perim[(k >> 32) as usize] += l;
                perim[(k & 0xFFFF_FFFF) as usize] += l;
            }

            // 2. Normal cones: axis = normalize(sum of face normals), half = max angle to the axis.
            let mut axis = vec![[0f32; 3]; nc];
            let mut area = vec![0f32; nc];
            let mut size = vec![0u32; nc];
            for fi in 0..nf {
                let c = chart[fi] as usize;
                let n = normals[fi];
                axis[c] = [axis[c][0] + n[0], axis[c][1] + n[1], axis[c][2] + n[2]];
                area[c] += areas[fi];
                size[c] += 1;
            }
            for a in &mut axis {
                let l = norm(*a);
                if l > 0.0 {
                    *a = [a[0] / l, a[1] / l, a[2] / l];
                }
            }
            // acos is non-increasing, so max acos(clamp(d)) = acos(min clamp(d)).
            let mut min_dot = vec![f32::INFINITY; nc];
            for fi in 0..nf {
                let c = chart[fi] as usize;
                let d = dot(axis[c], normals[fi]).min(1.0).max(-1.0);
                if d < min_dot[c] {
                    min_dot[c] = d;
                }
            }
            let half: Vec<f32> = min_dot.iter().map(|&d| d.acos()).collect();

            // 3. Edge cost.
            let cost: Vec<f32> = (0..ne)
                .into_par_iter()
                .map(|e| {
                    let (c0, c1) = ((keys[e] >> 32) as usize, (keys[e] & 0xFFFF_FFFF) as usize);
                    if params.max_chart_faces > 0 && size[c0] + size[c1] > params.max_chart_faces {
                        return f32::INFINITY;
                    }
                    let (h0, h1) = (half[c0], half[c1]);
                    let ang = dot(axis[c0], axis[c1]).min(1.0).max(-1.0).acos();
                    let lo = (-h0).min(ang - h1);
                    let hi = h0.max(ang + h1);
                    let new_area = area[c0] + area[c1];
                    let new_perim = perim[c0] + perim[c1] - 2.0 * lens[e];
                    (hi - lo) * 0.5
                        + params.area_penalty_weight * new_area
                        + params.perimeter_area_ratio_weight * (new_perim * new_perim / new_area)
                })
                .collect();

            // 4. Per-chart minimum key (f32 bits << 32 | edge id).
            let none = ((f32::MAX.to_bits() as u64) << 32) | 0xFFFF_FFFF;
            let mut best = vec![none; nc];
            for e in 0..ne {
                if !(cost[e] < f32::MAX) {
                    continue;
                }
                let key = ((cost[e].to_bits() as u64) << 32) | e as u64;
                let (c0, c1) = ((keys[e] >> 32) as usize, (keys[e] & 0xFFFF_FFFF) as usize);
                best[c0] = best[c0].min(key);
                best[c1] = best[c1].min(key);
            }

            // 5. Collapse mutual minima under the threshold.
            let mut map: Vec<u32> = (0..nc as u32).collect();
            let mut collapsed = false;
            for e in 0..ne {
                if !(cost[e] <= params.cone_thresh) {
                    continue;
                }
                let key = ((cost[e].to_bits() as u64) << 32) | e as u64;
                let (c0, c1) = ((keys[e] >> 32) as usize, (keys[e] & 0xFFFF_FFFF) as usize);
                if best[c0] < key || best[c1] < key {
                    continue;
                }
                map[c1] = c0 as u32;
                collapsed = true;
            }
            passes += 1;
            if !collapsed {
                break;
            }

            // 6. Renumber.
            let (new_id, n) = compress_roots(&map);
            nc = n;
            chart.par_iter_mut().for_each(|c| *c = new_id[*c as usize]);
        }
        tracing::debug!("chart clustering: {passes} passes, {nc} charts");

        // reassign_chart_ids: split charts into manifold-connected components,
        // numbered by their minimum face index.
        let mut parent: Vec<u32> = (0..nf as u32).collect();
        for &(a, b, _) in &adj {
            if chart[a as usize] != chart[b as usize] {
                continue;
            }
            let (r0, r1) = (find(&mut parent, a), find(&mut parent, b));
            if r0 != r1 {
                parent[r0.max(r1) as usize] = r0.min(r1);
            }
        }
        for x in 0..nf as u32 {
            let r = find(&mut parent, x);
            parent[x as usize] = r;
        }
        let (new_id, n) = compress_roots(&parent);
        chart = new_id;
        nc = n;
    }

    construct_chart_mesh(f, chart, nc)
}

fn construct_chart_mesh(f: &[[u32; 3]], chart: Vec<u32>, nc: usize) -> Charts {
    let mut face_offset = vec![0usize; nc + 1];
    for &c in &chart {
        face_offset[c as usize + 1] += 1;
    }
    for i in 0..nc {
        face_offset[i + 1] += face_offset[i];
    }
    let mut cursor = face_offset.clone();
    let mut sorted = vec![0u32; f.len()];
    for (fi, &c) in chart.iter().enumerate() {
        sorted[cursor[c as usize]] = fi as u32;
        cursor[c as usize] += 1;
    }

    let per_chart: Vec<(Vec<u32>, Vec<[u32; 3]>)> = (0..nc)
        .into_par_iter()
        .map(|i| {
            let fs = &sorted[face_offset[i]..face_offset[i + 1]];
            let mut verts: Vec<u32> = fs.iter().flat_map(|&fi| f[fi as usize]).collect();
            verts.sort_unstable();
            verts.dedup();
            let local = |x: u32| verts.binary_search(&x).unwrap() as u32;
            let faces = fs.iter().map(|&fi| f[fi as usize].map(local)).collect();
            (verts, faces)
        })
        .collect();

    let mut vertex_offset = Vec::with_capacity(nc + 1);
    vertex_offset.push(0);
    for (vs, _) in &per_chart {
        vertex_offset.push(vertex_offset.last().unwrap() + vs.len());
    }
    let mut vmap = Vec::with_capacity(*vertex_offset.last().unwrap());
    let mut faces = Vec::with_capacity(f.len());
    for (vs, fs) in per_chart {
        vmap.extend(vs);
        faces.extend(fs);
    }
    Charts { count: nc, chart_ids: chart, vmap, vertex_offset, faces, face_offset }
}

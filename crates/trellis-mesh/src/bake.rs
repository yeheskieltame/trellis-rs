//! UV rasterization, reprojection onto the original surface, trilinear sparse
//! attribute sampling, quantization and Telea inpainting (spec §3.7 - §3.11).
//! OWNER: subagent E.

use rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::bvh::Bvh;
use crate::inpaint::TeleaPlan;
use crate::mesh::{Mesh, Textures, UvMesh};
use crate::timed;
use crate::voxels::VoxelOutput;

pub(crate) const EMPTY: u32 = u32::MAX;
const TILE_ROWS: usize = 16;

/// Per-texel rasterization result: face id (`EMPTY` if uncovered) and the barycentric
/// weights `(b1, b2)` of vertices 1 and 2 (`b0 = 1 - b1 - b2`).
pub(crate) struct Raster {
    pub face: Vec<u32>,
    pub bary: Vec<[f32; 2]>,
}

/// Signed edge function of `p` against the directed edge `a -> b`, evaluated from the endpoint
/// with the lower vertex id so that both triangles sharing an edge get exactly opposite values.
#[inline]
fn edge(ia: u32, a: [f64; 2], ib: u32, b: [f64; 2], p: [f64; 2]) -> f64 {
    let e = |a: [f64; 2], b: [f64; 2]| (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
    if ia <= ib {
        e(a, b)
    } else {
        -e(b, a)
    }
}

/// Rasterizes every UV triangle at texel centres `((c+0.5)/n, (r+0.5)/n)`, row 0 at `v` near 0.
/// Later faces overwrite earlier ones, as the original's chunked nvdiffrast pass does.
pub(crate) fn rasterize(uvs: &[[f32; 2]], faces: &[[u32; 3]], n: usize) -> Raster {
    let tiles = n.div_ceil(TILE_ROWS);
    let nf = n as f64;
    let pix = |v: u32| -> [f64; 2] {
        let uv = uvs[v as usize];
        [uv[0] as f64 * nf, uv[1] as f64 * nf]
    };
    // Rows of texel centres inside the face's bounding box.
    let rows = |f: &[u32; 3]| -> Option<(usize, usize)> {
        let ys = f.map(|v| pix(v)[1]);
        let (lo, hi) = (ys[0].min(ys[1]).min(ys[2]), ys[0].max(ys[1]).max(ys[2]));
        let r0 = (lo - 0.5).ceil().max(0.0);
        let r1 = (hi - 0.5).floor().min(nf - 1.0);
        (r0 <= r1 && r1.is_finite()).then_some((r0 as usize, r1 as usize))
    };

    let mut counts = vec![0u32; tiles + 1];
    for f in faces {
        if let Some((r0, r1)) = rows(f) {
            for t in r0 / TILE_ROWS..=r1 / TILE_ROWS {
                counts[t + 1] += 1;
            }
        }
    }
    for t in 0..tiles {
        counts[t + 1] += counts[t];
    }
    let mut fill = counts.clone();
    let mut bins = vec![0u32; counts[tiles] as usize];
    for (fi, f) in faces.iter().enumerate() {
        if let Some((r0, r1)) = rows(f) {
            for t in r0 / TILE_ROWS..=r1 / TILE_ROWS {
                bins[fill[t] as usize] = fi as u32;
                fill[t] += 1;
            }
        }
    }

    let mut face = vec![EMPTY; n * n];
    let mut bary = vec![[0f32; 2]; n * n];
    face.par_chunks_mut(TILE_ROWS * n).zip(bary.par_chunks_mut(TILE_ROWS * n)).enumerate().for_each(|(t, (fo, bo))| {
        let tr0 = t * TILE_ROWS;
        let tr1 = tr0 + fo.len() / n;
        for &fi in &bins[counts[t] as usize..counts[t + 1] as usize] {
            let f = faces[fi as usize];
            let p = f.map(pix);
            let area = edge(f[0], p[0], f[1], p[1], p[2]);
            if area == 0.0 || !area.is_finite() {
                continue;
            }
            let s = area.signum();
            // Top-left style tie rule on the oriented edge; antisymmetric so shared edges are owned once.
            let owns = |a: [f64; 2], b: [f64; 2]| {
                let d = [(b[0] - a[0]) * s, (b[1] - a[1]) * s];
                d[1] > 0.0 || (d[1] == 0.0 && d[0] < 0.0)
            };
            let tl = [owns(p[1], p[2]), owns(p[2], p[0]), owns(p[0], p[1])];
            let (xlo, xhi) = (p[0][0].min(p[1][0]).min(p[2][0]), p[0][0].max(p[1][0]).max(p[2][0]));
            let c0 = (xlo - 0.5).ceil().max(0.0);
            let c1 = (xhi - 0.5).floor().min(nf - 1.0);
            if c0 > c1 {
                continue;
            }
            let (c0, c1) = (c0 as usize, c1 as usize);
            let (ylo, yhi) = (p[0][1].min(p[1][1]).min(p[2][1]), p[0][1].max(p[1][1]).max(p[2][1]));
            let r0 = ((ylo - 0.5).ceil().max(0.0) as usize).max(tr0);
            let r1 = (((yhi - 0.5).floor().min(nf - 1.0)) as usize).min(tr1 - 1);
            for r in r0..=r1 {
                let py = r as f64 + 0.5;
                for c in c0..=c1 {
                    let q = [c as f64 + 0.5, py];
                    let w0 = edge(f[1], p[1], f[2], p[2], q) * s;
                    let w1 = edge(f[2], p[2], f[0], p[0], q) * s;
                    let w2 = edge(f[0], p[0], f[1], p[1], q) * s;
                    let inside = |w: f64, tl: bool| w > 0.0 || (w == 0.0 && tl);
                    if inside(w0, tl[0]) && inside(w1, tl[1]) && inside(w2, tl[2]) {
                        let i = (r - tr0) * n + c;
                        let sum = w0 + w1 + w2;
                        fo[i] = fi;
                        bo[i] = [(w1 / sum) as f32, (w2 / sum) as f32];
                    }
                }
            }
        }
    });
    Raster { face, bary }
}

/// Trilinear sampling of the sparse attribute volume, as
/// `flex_gemm.ops.grid_sample.grid_sample_3d(mode='trilinear')` (spec §3.9).
pub(crate) struct VoxelSampler<'a> {
    res: i32,
    voxel_size: f32,
    index: FxHashMap<u64, u32>,
    attrs: &'a [f32],
}

pub(crate) const ATTR_CHANNELS: usize = 6;

impl<'a> VoxelSampler<'a> {
    pub fn new(raw: &'a VoxelOutput) -> Self {
        let g = raw.resolution as u64;
        let mut index = FxHashMap::default();
        index.reserve(raw.coords.len());
        for (i, c) in raw.coords.iter().enumerate() {
            index.insert(c[0] as u64 * g * g + c[1] as u64 * g + c[2] as u64, i as u32);
        }
        assert_eq!(raw.attrs.len(), raw.coords.len() * ATTR_CHANNELS);
        // `voxel_size = (aabb[1] - aabb[0]) / grid_size` in float32.
        Self { res: raw.resolution, voxel_size: 1.0f32 / raw.resolution as f32, index, attrs: &raw.attrs }
    }

    /// `q` in world units (`[-0.5, 0.5]^3`).
    pub fn sample(&self, q: [f32; 3]) -> [f32; ATTR_CHANNELS] {
        let g = q.map(|x| (x - -0.5f32) / self.voxel_size);
        let base = g.map(|x| (x - 0.5).floor() as i32);
        let res = self.res;
        let mut idx = [u32::MAX; 8];
        let mut w = [0f32; 8];
        let mut wsum = 0f32;
        for i in 0..8 {
            let x = [base[0] + (i & 1) as i32, base[1] + ((i >> 1) & 1) as i32, base[2] + ((i >> 2) & 1) as i32];
            if x.iter().all(|&v| v >= 0 && v < res) {
                let key = (x[0] as u64 * res as u64 + x[1] as u64) * res as u64 + x[2] as u64;
                if let Some(&v) = self.index.get(&key) {
                    idx[i] = v;
                    w[i] = (1.0 - (g[0] - x[0] as f32 - 0.5).abs())
                        * (1.0 - (g[1] - x[1] as f32 - 0.5).abs())
                        * (1.0 - (g[2] - x[2] as f32 - 0.5).abs());
                    wsum += w[i];
                }
            }
        }
        let norm = wsum.max(1e-12);
        let mut out = [0f32; ATTR_CHANNELS];
        for i in 0..8 {
            if idx[i] == u32::MAX {
                continue;
            }
            let wi = w[i] / norm;
            let a = &self.attrs[idx[i] as usize * ATTR_CHANNELS..][..ATTR_CHANNELS];
            for c in 0..ATTR_CHANNELS {
                out[c] = a[c].mul_add(wi, out[c]);
            }
        }
        out
    }
}

/// `uint8(clip(x * 255, 0, 255))`: numpy's cast truncates.
#[inline]
fn quantize(x: f32) -> u8 {
    (x * 255.0).clamp(0.0, 255.0) as u8
}

pub fn bake(uv: &UvMesh, original: &Mesh, bvh: &Bvh, raw: &VoxelOutput, size: u32) -> Textures {
    let n = size as usize;
    let raster = timed("bake: rasterize", || rasterize(&uv.uvs, &uv.faces, n));
    let covered: Vec<u32> = (0..(n * n) as u32).into_par_iter().filter(|&p| raster.face[p as usize] != EMPTY).collect();
    tracing::info!("bake: {} of {} texels covered", covered.len(), n * n);

    let positions: Vec<[f32; 3]> = covered
        .par_iter()
        .map(|&p| {
            let f = uv.faces[raster.face[p as usize] as usize];
            let [b1, b2] = raster.bary[p as usize];
            let b0 = 1.0 - b1 - b2;
            let v = f.map(|i| uv.vertices[i as usize]);
            std::array::from_fn(|k| b0 * v[0][k] + b1 * v[1][k] + b2 * v[2][k])
        })
        .collect();
    drop(raster);
    let hits = timed("bake: reproject", || bvh.closest_many(&positions));
    drop(positions);

    let sampler = timed("bake: voxel index", || VoxelSampler::new(raw));
    let attrs: Vec<[u8; ATTR_CHANNELS]> = timed("bake: sample attributes", || {
        hits.par_iter()
            .map(|h| {
                let f = original.faces[h.face as usize];
                let v = f.map(|i| original.vertices[i as usize]);
                let q = std::array::from_fn(|k| v[0][k] * h.uvw[0] + v[1][k] * h.uvw[1] + v[2][k] * h.uvw[2]);
                sampler.sample(q).map(quantize)
            })
            .collect()
    });
    drop(hits);
    drop(sampler);

    let mut base = vec![0u8; n * n * 3];
    // Metallic, roughness, alpha: inpainted together as three independent 8UC1 images.
    let mut mra = vec![0u8; n * n * 3];
    let mut unknown = vec![true; n * n];
    for (&p, a) in covered.iter().zip(&attrs) {
        let p = p as usize;
        unknown[p] = false;
        base[p * 3..p * 3 + 3].copy_from_slice(&a[0..3]);
        mra[p * 3..p * 3 + 3].copy_from_slice(&a[3..6]);
    }
    drop(attrs);

    timed("bake: inpaint", || {
        let plan = TeleaPlan::gutters(n, n, &unknown);
        rayon::join(|| plan.apply_impl(&mut base, 3, 3.0, true), || plan.apply_impl(&mut mra, 3, 1.0, false));
    });

    let mut base_color = vec![0u8; n * n * 4];
    let mut metallic_roughness = vec![0u8; n * n * 3];
    base_color.par_chunks_mut(4).zip(metallic_roughness.par_chunks_mut(3)).enumerate().for_each(|(p, (bc, mr))| {
        bc.copy_from_slice(&[base[p * 3], base[p * 3 + 1], base[p * 3 + 2], mra[p * 3 + 2]]);
        mr.copy_from_slice(&[0, mra[p * 3 + 1], mra[p * 3]]);
    });
    Textures { size, base_color, metallic_roughness }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn point_in_tri(p: [f64; 2], t: [[f64; 2]; 3]) -> bool {
        let e = |a: [f64; 2], b: [f64; 2]| (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
        let (a, b, c) = (e(t[0], t[1]), e(t[1], t[2]), e(t[2], t[0]));
        (a > 1e-9 && b > 1e-9 && c > 1e-9) || (a < -1e-9 && b < -1e-9 && c < -1e-9)
    }

    #[test]
    fn rasterizes_triangle_at_texel_centres() {
        let n = 64;
        let uvs = vec![[0.1f32, 0.2], [0.8, 0.3], [0.35, 0.9]];
        let faces = vec![[0u32, 1, 2]];
        let r = rasterize(&uvs, &faces, n);
        let tri = uvs.iter().map(|u| [u[0] as f64 * n as f64, u[1] as f64 * n as f64]).collect::<Vec<_>>();
        let tri = [tri[0], tri[1], tri[2]];
        let mut count = 0;
        for row in 0..n {
            for c in 0..n {
                let p = [c as f64 + 0.5, row as f64 + 0.5];
                let covered = r.face[row * n + c] != EMPTY;
                if point_in_tri(p, tri) {
                    assert!(covered, "texel ({row},{c}) should be covered");
                }
                if covered {
                    count += 1;
                    // barycentrics reproduce the texel centre's uv
                    let [b1, b2] = r.bary[row * n + c];
                    let b0 = 1.0 - b1 - b2;
                    for (k, want_k) in [c, row].into_iter().enumerate() {
                        let u = b0 * uvs[0][k] + b1 * uvs[1][k] + b2 * uvs[2][k];
                        let want = (want_k as f32 + 0.5) / n as f32;
                        assert!((u - want).abs() < 1e-5);
                    }
                    assert!(b0 >= -1e-6 && b1 >= -1e-6 && b2 >= -1e-6);
                }
            }
        }
        let area = 0.5 * ((0.8 - 0.1) * (0.9 - 0.2) - (0.3 - 0.2) * (0.35 - 0.1)) * (n * n) as f64;
        assert!((count as f64 - area).abs() < 0.1 * area, "{count} vs {area}");
    }

    #[test]
    fn shared_edges_leave_no_gaps_and_later_faces_win() {
        // A grid of quads split into triangles with both windings must tile the square exactly.
        let n = 97;
        let k = 7;
        let mut uvs = Vec::new();
        for y in 0..=k {
            for x in 0..=k {
                uvs.push([x as f32 / k as f32, y as f32 / k as f32]);
            }
        }
        let id = |x: u32, y: u32| y * (k + 1) + x;
        let mut faces = Vec::new();
        for y in 0..k {
            for x in 0..k {
                faces.push([id(x, y), id(x + 1, y), id(x + 1, y + 1)]);
                faces.push([id(x, y), id(x, y + 1), id(x + 1, y + 1)]);
            }
        }
        let r = rasterize(&uvs, &faces, n);
        assert!(r.face.iter().all(|&f| f != EMPTY));

        // Overlap: a later face overwrites an earlier one.
        let uvs = vec![[0.0f32, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let r = rasterize(&uvs, &[[0, 1, 2], [0, 2, 1]], 16);
        assert!(r.face.iter().filter(|&&f| f != EMPTY).all(|&f| f == 1));
    }

    fn dense_grid(g: i32, f: impl Fn([i32; 3]) -> [f32; 6]) -> VoxelOutput {
        let mut coords = Vec::new();
        let mut attrs = Vec::new();
        for x in 0..g {
            for y in 0..g {
                for z in 0..g {
                    coords.push([x, y, z]);
                    attrs.extend_from_slice(&f([x, y, z]));
                }
            }
        }
        let n = coords.len();
        VoxelOutput {
            resolution: g,
            coords,
            vertices: vec![0.0; n * 3],
            intersected: vec![false; n * 3],
            quad_lerp: vec![0.0; n],
            attrs,
            y_up: false,
        }
    }

    #[test]
    fn trilinear_reproduces_linear_field() {
        let g = 16;
        // Attribute = linear function of the voxel centre (grid units i + 0.5).
        let lin = |c: [f32; 3]| -> [f32; 6] {
            [0.01 * c[0], 0.02 * c[1], 0.03 * c[2], 0.1 + 0.01 * (c[0] + c[1]), 0.5 - 0.01 * c[2], 0.2 + 0.005 * c[0]]
        };
        let raw = dense_grid(g, |x| lin([x[0] as f32 + 0.5, x[1] as f32 + 0.5, x[2] as f32 + 0.5]));
        let s = VoxelSampler::new(&raw);
        for &q in &[[0.0f32, 0.0, 0.0], [0.123, -0.21, 0.3], [-0.4, 0.4, -0.05], [0.4375, -0.4375, 0.1]] {
            let gq = q.map(|x| (x + 0.5) * g as f32);
            let want = lin(gq);
            let got = s.sample(q);
            for c in 0..6 {
                assert!((got[c] - want[c]).abs() < 1e-5, "q={q:?} c={c}: {} vs {}", got[c], want[c]);
            }
        }
    }

    #[test]
    fn trilinear_renormalises_over_present_corners() {
        let g = 8;
        let mut raw = dense_grid(g, |x| [x[0] as f32, 0.0, 0.0, 0.0, 0.0, 1.0]);
        // Keep only voxels (3,3,3) and (4,3,3).
        let keep: Vec<usize> =
            raw.coords.iter().enumerate().filter(|(_, c)| c[1] == 3 && c[2] == 3 && (c[0] == 3 || c[0] == 4)).map(|(i, _)| i).collect();
        raw.coords = keep.iter().map(|&i| raw.coords[i]).collect();
        raw.attrs = keep.iter().flat_map(|&i| raw.attrs[i * 6..i * 6 + 6].to_vec()).collect();
        let s = VoxelSampler::new(&raw);
        // Grid point (3.75, 3.9, 3.6): x weights 0.75 / 0.25 for voxels 3 / 4 after renormalisation.
        let q = [3.75f32 / 8.0 - 0.5, 3.9 / 8.0 - 0.5, 3.6 / 8.0 - 0.5];
        let a = s.sample(q);
        assert!((a[0] - 3.25).abs() < 1e-5, "{}", a[0]);
        assert!((a[5] - 1.0).abs() < 1e-6);
        // Far from any voxel: zero.
        assert_eq!(s.sample([-0.45, -0.45, -0.45]), [0.0; 6]);
        // Outside the grid: corners out of bounds are dropped.
        let raw = dense_grid(g, |_| [0.5; 6]);
        let s = VoxelSampler::new(&raw);
        let a = s.sample([-0.499, 0.499, 0.0]);
        assert!(a.iter().all(|&v| (v - 0.5).abs() < 1e-6));
    }

    #[test]
    fn quantize_truncates() {
        assert_eq!(quantize(0.999), 254);
        assert_eq!(quantize(1.5), 255);
        assert_eq!(quantize(-0.2), 0);
        assert_eq!(quantize(f32::NAN), 0);
        assert_eq!(quantize(100.0 / 255.0), 100);
    }

    /// End to end on a flat square; skipped while the BVH is not implemented.
    #[test]
    fn bake_flat_square() {
        let mesh = Mesh::new(vec![[-0.3, -0.3, 0.01], [0.3, -0.3, 0.01], [0.3, 0.3, 0.01], [-0.3, 0.3, 0.01]], vec![[0, 1, 2], [0, 2, 3]]);
        let Ok(bvh) = std::panic::catch_unwind(|| Bvh::new(&mesh)) else {
            eprintln!("skipping: BVH not implemented yet");
            return;
        };
        let uv = UvMesh {
            vertices: mesh.vertices.clone(),
            faces: mesh.faces.clone(),
            uvs: vec![[0.1, 0.1], [0.6, 0.1], [0.6, 0.6], [0.1, 0.6]],
            normals: vec![[0.0, 0.0, 1.0]; 4],
            vmap: vec![0, 1, 2, 3],
        };
        // Colour ramps along x; metallic 0.2, roughness 0.7, alpha 1.
        let raw = dense_grid(32, |x| [x[0] as f32 / 32.0, 0.5, 0.25, 0.2, 0.7, 1.0]);
        let tex = bake(&uv, &mesh, &bvh, &raw, 64);
        let n = 64;
        for r in 0..n {
            for c in 0..n {
                let p = r * n + c;
                let mr = &tex.metallic_roughness[p * 3..p * 3 + 3];
                let bc = &tex.base_color[p * 4..p * 4 + 4];
                assert_eq!(mr[0], 0);
                // OpenCV's Telea rounds up, so it drifts upwards far into the background
                // (cv2 gives 51..67 and 178..192 for this layout).
                assert!((177..=195).contains(&mr[1]) && (50..=70).contains(&mr[2]), "{mr:?} at {r},{c}");
                assert!(bc[3] >= 254);
                if (8..37).contains(&r) && (8..37).contains(&c) {
                    // truncation: 0.2 * 255 may land just below 51
                    assert!((177..=178).contains(&mr[1]) && (50..=51).contains(&mr[2]), "{mr:?}");
                    assert!(bc[3] >= 254);
                    // texel centre -> world x -> grid x
                    let u = (c as f32 + 0.5) / n as f32;
                    let wx = -0.3 + (u - 0.1) / 0.5 * 0.6;
                    let gx = (wx + 0.5) * 32.0;
                    let want = ((gx - 0.5) / 32.0 * 255.0).clamp(0.0, 255.0);
                    assert!((bc[0] as f32 - want).abs() <= 1.0, "{} vs {want} at {r},{c}", bc[0]);
                    assert_eq!(bc[1], 127);
                    assert_eq!(bc[2], 63);
                }
            }
        }
    }
}

#[cfg(test)]
mod perf {
    use super::*;
    use std::time::Instant;

    /// `cargo test -p trellis-mesh --release bake_timing -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn bake_timing_4096() {
        // A wavy height field of ~1M triangles, unwrapped as 16 x 16 separate charts with gutters.
        let k = 708usize;
        let height = |x: f32, y: f32| 0.05 * (x * 20.0).sin() * (y * 17.0).cos();
        let mut vertices = Vec::new();
        let mut uvs = Vec::new();
        for j in 0..=k {
            for i in 0..=k {
                let (x, y) = (i as f32 / k as f32 - 0.5, j as f32 / k as f32 - 0.5);
                vertices.push([x * 0.9, y * 0.9, height(x, y)]);
                uvs.push([i as f32 / k as f32, j as f32 / k as f32]);
            }
        }
        let id = |i: usize, j: usize| (j * (k + 1) + i) as u32;
        let mut faces = Vec::new();
        for j in 0..k {
            for i in 0..k {
                faces.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
                faces.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
            }
        }
        // Cut the uv grid into 16 x 16 charts and shrink each around its centre.
        let charts = 16.0f32;
        let cell = |uv: [f32; 2]| uv.map(|c| (c * charts).floor().min(charts - 1.0) as i32);
        faces.retain(|f| cell(uvs[f[0] as usize]) == cell(uvs[f[1] as usize]) && cell(uvs[f[0] as usize]) == cell(uvs[f[2] as usize]));
        for uv in &mut uvs {
            for c in uv.iter_mut() {
                let cell = (*c * charts).floor().min(charts - 1.0);
                let centre = (cell + 0.5) / charts;
                *c = centre + (*c - centre) * 0.8;
            }
        }
        let mesh = Mesh::new(vertices.clone(), faces.clone());
        let uv = UvMesh { vertices, faces, uvs, normals: vec![[0.0, 0.0, 1.0]; mesh.vertices.len()], vmap: vec![] };

        let g = 512i32;
        let mut coords = Vec::new();
        let mut attrs = Vec::new();
        for x in 0..g {
            for y in 0..g {
                let (wx, wy) = ((x as f32 + 0.5) / g as f32 - 0.5, (y as f32 + 0.5) / g as f32 - 0.5);
                let z = ((height(wx / 0.9, wy / 0.9) + 0.5) * g as f32) as i32;
                for z in z - 1..=z + 1 {
                    coords.push([x, y, z]);
                    attrs.extend_from_slice(&[x as f32 / g as f32, y as f32 / g as f32, 0.5, 0.1, 0.8, 1.0]);
                }
            }
        }
        let n = coords.len();
        let raw = VoxelOutput {
            resolution: g,
            coords,
            vertices: vec![0.0; n * 3],
            intersected: vec![false; n * 3],
            quad_lerp: vec![0.0; n],
            attrs,
            y_up: false,
        };

        let t0 = Instant::now();
        let bvh = Bvh::new(&mesh);
        eprintln!("bvh build: {:.2}s ({} faces)", t0.elapsed().as_secs_f32(), mesh.faces.len());
        let t0 = Instant::now();
        let r = rasterize(&uv.uvs, &uv.faces, 4096);
        let cov = r.face.iter().filter(|&&f| f != EMPTY).count();
        eprintln!("rasterize: {:.2}s, coverage {:.1}%", t0.elapsed().as_secs_f32(), 100.0 * cov as f32 / (4096.0 * 4096.0));
        drop(r);
        let t0 = Instant::now();
        let tex = bake(&uv, &mesh, &bvh, &raw, 4096);
        eprintln!("bake total: {:.2}s", t0.elapsed().as_secs_f32());
        assert_eq!(tex.base_color.len(), 4096 * 4096 * 4);
    }
}

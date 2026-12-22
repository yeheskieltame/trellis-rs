//! `flexible_dual_grid_to_mesh` (spec §1). OWNER: subagent A.

use rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::mesh::Mesh;
use crate::voxels::VoxelOutput;

const EDGE_NEIGHBOR_OFFSET: [[[i32; 3]; 4]; 3] = [
    [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]],
    [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]],
    [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]],
];

const CHUNK: usize = 8192;

/// Raw FlexiDualGrid mesh: one vertex per voxel, two triangles per intersected edge.
pub fn dual_grid_to_mesh(raw: &VoxelOutput) -> Mesh {
    let n = raw.len();
    let g = raw.resolution;
    let gu = g as u64;
    let key = |c: [i32; 3]| (c[0] as u64 * gu + c[1] as u64) * gu + c[2] as u64;

    let mut map: FxHashMap<u64, u32> = FxHashMap::with_capacity_and_hasher(n, Default::default());
    for (i, &c) in raw.coords.iter().enumerate() {
        map.insert(key(c), i as u32);
    }
    let lookup = |c: [i32; 3]| -> Option<u32> {
        if c.iter().any(|&v| v < 0 || v >= g) {
            return None;
        }
        map.get(&key(c)).copied()
    };

    let voxel_size = (0.5f32 - -0.5f32) / g as f32;
    let vertices: Vec<[f32; 3]> = raw
        .coords
        .par_iter()
        .enumerate()
        .map(|(i, c)| {
            let d = &raw.vertices[i * 3..i * 3 + 3];
            [0, 1, 2].map(|k| (c[k] as f32 + d[k]) * voxel_size + -0.5f32)
        })
        .collect();

    let w = &raw.quad_lerp;
    let chunks: Vec<Vec<[u32; 3]>> = (0..n.div_ceil(CHUNK))
        .into_par_iter()
        .map(|ci| {
            let mut out = Vec::new();
            for i in ci * CHUNK..((ci + 1) * CHUNK).min(n) {
                let c = raw.coords[i];
                for axis in 0..3 {
                    if !raw.intersected[i * 3 + axis] {
                        continue;
                    }
                    let mut q = [0u32; 4];
                    let mut ok = true;
                    for (j, o) in EDGE_NEIGHBOR_OFFSET[axis].iter().enumerate() {
                        match lookup([c[0] + o[0], c[1] + o[1], c[2] + o[2]]) {
                            Some(v) => q[j] = v,
                            None => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if !ok {
                        continue;
                    }
                    let [w0, w1, w2, w3] = q.map(|v| w[v as usize]);
                    if w0 * w2 > w1 * w3 {
                        out.push([q[0], q[1], q[2]]);
                        out.push([q[0], q[2], q[3]]);
                    } else {
                        out.push([q[0], q[1], q[3]]);
                        out.push([q[3], q[1], q[2]]);
                    }
                }
            }
            out
        })
        .collect();
    let faces = chunks.concat();

    Mesh::new(vertices, faces)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{cross, sub};

    fn grid(res: i32, coords: Vec<[i32; 3]>, inter: Vec<[bool; 3]>, lerp: Vec<f32>) -> VoxelOutput {
        let n = coords.len();
        VoxelOutput {
            resolution: res,
            vertices: vec![0.5; n * 3],
            intersected: inter.into_iter().flatten().collect(),
            quad_lerp: lerp,
            attrs: vec![0.0; n * 6],
            coords,
            y_up: false,
        }
    }

    #[test]
    fn extract_single_grid_vertex() {
        // 2x2x2 voxels around the single grid vertex (1,1,1); voxel (0,0,0) owns its 3 edges.
        let mut coords = Vec::new();
        for x in 0..2 {
            for y in 0..2 {
                for z in 0..2 {
                    coords.push([x, y, z]);
                }
            }
        }
        let mut inter = vec![[false; 3]; 8];
        inter[0] = [true; 3];
        let raw = grid(4, coords, inter, vec![1.0; 8]);
        let m = dual_grid_to_mesh(&raw);
        assert_eq!(m.vertices.len(), 8);
        assert_eq!(m.faces.len(), 6);
        assert_eq!(m.vertices[0], [(0.5f32) * 0.25 - 0.5; 3]);
        // Ties go to the 1-3 diagonal. x-edge: q = (0,0,0),(0,0,1),(0,1,1),(0,1,0) = 0,1,3,2.
        assert_eq!(m.faces[0], [0, 1, 2]);
        assert_eq!(m.faces[1], [2, 1, 3]);
        // Winding points to -axis for every triangle.
        for (t, f) in m.faces.iter().enumerate() {
            let [a, b, c] = f.map(|i| m.vertices[i as usize]);
            let nrm = cross(sub(b, a), sub(c, a));
            let axis = t / 2;
            assert!(nrm[axis] < 0.0, "face {t} normal {nrm:?}");
        }
    }

    #[test]
    fn extract_split_and_bounds() {
        let coords = vec![[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0], [3, 3, 3]];
        let inter = vec![[true, false, false], [false; 3], [false; 3], [false; 3], [true; 3]];
        // w0*w2 = 4 > w1*w3 = 1 → diagonal 0-2.
        let raw = grid(4, coords, inter, vec![2.0, 1.0, 2.0, 1.0, 1.0]);
        let m = dual_grid_to_mesh(&raw);
        assert_eq!(m.faces, vec![[0, 1, 2], [0, 2, 3]]);
    }

    #[test]
    #[ignore]
    fn extract_real_blobs() {
        for name in ["blob.trlvox", "blob_big.trlvox"] {
            let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../parity/data").join(name);
            let raw = VoxelOutput::load(&path).unwrap();
            let t0 = std::time::Instant::now();
            let mut m = dual_grid_to_mesh(&raw);
            let t1 = t0.elapsed();
            let f0 = m.faces.len();
            let t0 = std::time::Instant::now();
            let holes = crate::holes::fill_holes(&mut m, crate::MAX_HOLE_PERIMETER);
            let t2 = t0.elapsed();
            let holes2 = crate::holes::fill_holes(&mut m, crate::MAX_HOLE_PERIMETER);
            println!(
                "{name}: {} voxels, {f0} faces in {:.1} ms; fill_holes: {holes} holes, {} faces, {} verts in {:.1} ms; second pass {holes2}",
                raw.len(),
                t1.as_secs_f64() * 1e3,
                m.faces.len(),
                m.vertices.len(),
                t2.as_secs_f64() * 1e3
            );
        }
    }
}

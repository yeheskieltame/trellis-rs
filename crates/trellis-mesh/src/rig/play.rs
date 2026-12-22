//! Plays the clips of a rigged GLB: one matrix per bone and frame, for a viewer that bends the mesh on
//! the GPU.

use anyhow::{ensure, Context, Result};
use serde_json::Value;

use super::write;
use crate::glb::File;
use crate::mesh::{cross, dot};
use crate::model::{mul, Mat4, Model, IDENTITY};

pub struct Puppet {
    file: File,
    /// Name and length in seconds.
    pub clips: Vec<(String, f32)>,
    /// Per vertex of the model: places in the list [`Puppet::pose`] returns. Place 0 never moves.
    pub joints: Vec<[u16; 4]>,
    pub weights: Vec<[f32; 4]>,
    /// Node of each matrix after place 0, and the way from the model's rest pose into it.
    bind: Vec<(usize, Mat4)>,
    /// Joints that hang on another joint, as (parent node, node).
    links: Vec<(usize, usize)>,
}

pub struct Pose {
    pub matrices: Vec<Mat4>,
    /// Both ends of every bone.
    pub bones: Vec<[[f32; 3]; 2]>,
}

impl Puppet {
    /// `None` if the file has no clips or no skin. `model` must be the same file, just loaded.
    pub fn new(file: File, model: &Model) -> Result<Option<Self>> {
        let clips = write::clip_names(&file);
        if clips.is_empty() || file.doc["skins"].as_array().is_none_or(Vec::is_empty) {
            return Ok(None);
        }
        let count = model.mesh.vertices.len();
        let mut out =
            Self { clips, joints: vec![[0; 4]; count], weights: vec![[1.0, 0.0, 0.0, 0.0]; count], bind: vec![], links: vec![], file };
        for p in &model.placed {
            let node = &out.file.doc["nodes"][p.node];
            let Some(skin) = node["skin"].as_u64() else { continue };
            let attributes = &out.file.doc["meshes"][p.mesh]["primitives"][p.primitive]["attributes"];
            let (Some(j), Some(w)) = (attributes["JOINTS_0"].as_u64(), attributes["WEIGHTS_0"].as_u64()) else { continue };
            let skin = &out.file.doc["skins"][skin as usize];
            let nodes: Vec<usize> = skin["joints"].as_array().into_iter().flatten().filter_map(Value::as_u64).map(|n| n as usize).collect();
            let inverse = out.file.matrices(skin["inverseBindMatrices"].as_u64().context("bind matrices")? as usize)?;
            ensure!(inverse.len() >= nodes.len(), "a skin has fewer bind matrices than bones");
            let (j, w) = (out.file.floats::<4>(j as usize)?, out.file.floats::<4>(w as usize)?);
            ensure!(j.iter().flatten().all(|&j| (j as usize) < nodes.len()), "a weight points past the last bone");
            let first = out.bind.len() + 1;
            ensure!(first + nodes.len() <= u16::MAX as usize, "too many bones");
            ensure!(j.len() == w.len() && p.first_vertex + j.len() <= count, "weight count differs from vertex count");
            // The model already stands in the world; the bind matrices start from the mesh itself.
            let back = inverse_affine(&p.world);
            out.bind.extend(nodes.iter().zip(&inverse).map(|(&n, i)| (n, mul(i, &back))));
            for (k, (j, w)) in j.iter().zip(&w).enumerate() {
                out.joints[p.first_vertex + k] = j.map(|j| (first + j as usize) as u16);
                out.weights[p.first_vertex + k] = *w;
            }
            for &n in &nodes {
                for c in out.file.doc["nodes"][n]["children"].as_array().into_iter().flatten().filter_map(Value::as_u64) {
                    let link = (n, c as usize);
                    if nodes.contains(&link.1) && !out.links.contains(&link) {
                        out.links.push(link);
                    }
                }
            }
        }
        Ok((!out.bind.is_empty()).then_some(out))
    }

    /// Moving matrices of a pose, without place 0.
    pub fn bone_count(&self) -> usize {
        self.bind.len()
    }

    pub fn pose(&self, clip: usize, time: f32) -> Result<Pose> {
        let (_, world) = write::frame(&self.file, clip, time)?;
        let at = |n: usize| world.get(n).copied().unwrap_or(IDENTITY);
        let place = |n: usize| std::array::from_fn(|k| at(n)[3][k]);
        Ok(Pose {
            matrices: std::iter::once(IDENTITY).chain(self.bind.iter().map(|(n, b)| mul(&at(*n), b))).collect(),
            bones: self.links.iter().map(|&(a, b)| [place(a), place(b)]).collect(),
        })
    }
}

fn inverse_affine(m: &Mat4) -> Mat4 {
    let [a, b, c, t] = m.map(|c| [c[0], c[1], c[2]]);
    let rows = [cross(b, c), cross(c, a), cross(a, b)];
    let det = dot(a, rows[0]);
    let mut out = IDENTITY;
    for (r, row) in rows.iter().enumerate() {
        for k in 0..3 {
            out[k][r] = row[k] / det;
        }
        out[3][r] = -dot(*row, t) / det;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The ranger in the repository, bent by matrices, must stand exactly where `posed` puts him.
    #[test]
    fn plays_what_posed_freezes() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/ranger/ranger.glb");
        let (file, model) = (File::read(&path).unwrap(), Model::load(&path).unwrap());
        let time = 0.4;
        let mut frozen = write::posed(&file, 0, time).unwrap();
        let out = std::env::temp_dir().join(format!("trellis-play-{}.glb", std::process::id()));
        frozen.save(&out).unwrap();
        let expected = Model::load(&out).unwrap();
        std::fs::remove_file(&out).unwrap();
        let puppet = Puppet::new(file, &model).unwrap().unwrap();
        let pose = puppet.pose(0, time).unwrap();
        assert_eq!(pose.bones.len() + 1, 19);
        assert_eq!(expected.mesh.vertices.len(), model.mesh.vertices.len());
        for (k, v) in model.mesh.vertices.iter().enumerate() {
            for a in 0..3 {
                let x: f32 = (0..4)
                    .map(|i| {
                        let m = &pose.matrices[puppet.joints[k][i] as usize];
                        puppet.weights[k][i] * (m[0][a] * v[0] + m[1][a] * v[1] + m[2][a] * v[2] + m[3][a])
                    })
                    .sum();
                assert!((x - expected.mesh.vertices[k][a]).abs() < 1e-4, "vertex {k}");
            }
        }
    }
}

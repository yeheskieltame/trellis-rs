//! Adds a skeleton, weights and clips to a GLB, and poses a rigged GLB. Meshes, textures and materials
//! stay byte for byte what they were.

use anyhow::{ensure, Context, Result};
use rayon::prelude::*;
use serde_json::{json, Value};

use super::motion::{Clip, Quat};
use super::skeleton::Skeleton;
use super::skin::Weights;
use crate::glb::File;
use crate::mesh::sub;
use crate::model::{mul, node_matrix, Mat4, IDENTITY};

fn apply(m: &Mat4, p: [f32; 3], w: f32) -> [f32; 3] {
    std::array::from_fn(|r| m[0][r] * p[0] + m[1][r] * p[1] + m[2][r] * p[2] + m[3][r] * w)
}

/// Skins every mesh of the file to the skeleton.
pub fn add_rig(file: &mut File, skeleton: &Skeleton, weights: &Weights, clips: &[Clip]) -> Result<()> {
    ensure!(file.doc["skins"].as_array().is_none_or(Vec::is_empty), "the model already has a skeleton");
    let placed = file.placed_meshes()?;
    ensure!(!placed.is_empty(), "the file has no meshes");
    let first = file.doc["nodes"].as_array().map_or(0, Vec::len);
    let bones = &skeleton.bones;
    let mut skins: Vec<(Mat4, usize)> = Vec::new();
    let mut used = vec![false; file.doc["meshes"].as_array().map_or(0, Vec::len)];
    for (node, world) in placed {
        let mut mesh = file.doc["nodes"][node]["mesh"].as_u64().context("mesh")? as usize;
        // Copies in different places need weights of their own.
        if std::mem::replace(&mut used[mesh], true) {
            let copy = file.doc["meshes"][mesh].clone();
            let list = file.doc["meshes"].as_array_mut().unwrap();
            list.push(copy);
            mesh = list.len() - 1;
            file.doc["nodes"][node]["mesh"] = json!(mesh);
        }
        for p in 0..file.doc["meshes"][mesh]["primitives"].as_array().map_or(0, Vec::len) {
            let at = file.doc["meshes"][mesh]["primitives"][p]["attributes"]["POSITION"].as_u64().context("POSITION")?;
            let pos = file.floats::<3>(at as usize)?;
            let (joints, share): (Vec<[u8; 4]>, Vec<[f32; 4]>) = pos.par_iter().map(|&p| weights.at(apply(&world, p, 1.0))).unzip();
            let joints = file.push(bytemuck::cast_slice(&joints), 5121, "VEC4", joints.len(), Some(34962));
            let share = file.push(bytemuck::cast_slice(&share), 5126, "VEC4", share.len(), Some(34962));
            let attributes = &mut file.doc["meshes"][mesh]["primitives"][p]["attributes"];
            attributes["JOINTS_0"] = json!(joints);
            attributes["WEIGHTS_0"] = json!(share);
        }
        // glTF ignores where a skinned mesh stands, so its place goes into the bind matrices.
        let skin = match skins.iter().find(|s| s.0 == world) {
            Some(s) => s.1,
            None => {
                let inverse: Vec<Mat4> = bones
                    .iter()
                    .map(|b| {
                        let mut m = IDENTITY;
                        (0..3).for_each(|k| m[3][k] = -b.head[k]);
                        mul(&m, &world)
                    })
                    .collect();
                let inverse = file.push(bytemuck::cast_slice(&inverse), 5126, "MAT4", inverse.len(), None);
                let joints: Vec<usize> = (0..bones.len()).map(|k| first + k).collect();
                skins.push((world, skins.len()));
                file.list("skins").push(json!({ "name": "rig", "inverseBindMatrices": inverse, "joints": joints, "skeleton": first }));
                skins.len() - 1
            }
        };
        file.doc["nodes"][node]["skin"] = json!(skin);
    }
    for (k, b) in bones.iter().enumerate() {
        let at = b.parent.map_or(b.head, |p| sub(b.head, bones[p].head));
        let children: Vec<usize> = (0..bones.len()).filter(|&c| bones[c].parent == Some(k)).map(|c| first + c).collect();
        let mut node = json!({ "name": b.name, "translation": at });
        if !children.is_empty() {
            node["children"] = json!(children);
        }
        file.list("nodes").push(node);
    }
    let scene = file.doc["scene"].as_u64().unwrap_or(0) as usize;
    file.doc["scenes"][scene]["nodes"].as_array_mut().context("no scene")?.push(json!(first));

    for clip in clips {
        let (lo, hi) = (clip.times[0], clip.times[clip.times.len() - 1]);
        let times = file.push(bytemuck::cast_slice(&clip.times), 5126, "SCALAR", clip.times.len(), None);
        file.doc["accessors"][times]["min"] = json!([lo]);
        file.doc["accessors"][times]["max"] = json!([hi]);
        let (mut samplers, mut channels) = (Vec::new(), Vec::new());
        let mut add = |output: usize, node: usize, path: &str| {
            samplers.push(json!({ "input": times, "output": output, "interpolation": "LINEAR" }));
            channels.push(json!({ "sampler": samplers.len() - 1, "target": { "node": node, "path": path } }));
        };
        add(file.push(bytemuck::cast_slice(&clip.root), 5126, "VEC3", clip.root.len(), None), first, "translation");
        for (k, r) in clip.rotations.iter().enumerate() {
            add(file.push(bytemuck::cast_slice(r), 5126, "VEC4", r.len(), None), first + k, "rotation");
        }
        file.list("animations").push(json!({ "name": clip.name, "samplers": samplers, "channels": channels }));
    }
    Ok(())
}

pub fn clip_names(file: &File) -> Vec<(String, f32)> {
    let clips = file.doc["animations"].as_array().into_iter().flatten();
    clips
        .enumerate()
        .map(|(k, a)| {
            let ends = a["samplers"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|s| file.doc["accessors"][s["input"].as_u64()? as usize]["max"][0].as_f64());
            (a["name"].as_str().map_or(format!("clip_{k}"), String::from), ends.fold(0.0, f64::max) as f32)
        })
        .collect()
}

/// The nodes at `time` of a clip and where each stands in the world.
pub(super) fn frame(file: &File, clip: usize, time: f32) -> Result<(Vec<Value>, Vec<Mat4>)> {
    let mut nodes = file.doc["nodes"].as_array().cloned().unwrap_or_default();
    let anim = &file.doc["animations"][clip];
    for c in anim["channels"].as_array().context("no such clip")? {
        let (Some(node), Some(path)) = (c["target"]["node"].as_u64(), c["target"]["path"].as_str()) else { continue };
        let sampler = &anim["samplers"][c["sampler"].as_u64().context("sampler")? as usize];
        let at = |k: &str| sampler[k].as_u64().map(|x| x as usize).context("accessor");
        let times: Vec<f32> = file.floats::<1>(at("input")?)?.iter().map(|t| t[0]).collect();
        let next = times.partition_point(|&t| t <= time).clamp(1, times.len().max(2) - 1);
        let (a, b) = (next - 1, next.min(times.len() - 1));
        let t =
            if sampler["interpolation"] == "STEP" { 0.0 } else { ((time - times[a]) / (times[b] - times[a]).max(1e-9)).clamp(0.0, 1.0) };
        ensure!(sampler["interpolation"] != "CUBICSPLINE", "cubic spline clips are not supported");
        let node = nodes.get_mut(node as usize).context("node")?;
        match path {
            "rotation" => {
                let v = file.floats::<4>(at("output")?)?;
                node["rotation"] = json!(nlerp(v[a], v[b], t));
            }
            "translation" | "scale" => {
                let v = file.floats::<3>(at("output")?)?;
                node[path] = json!(std::array::from_fn::<f32, 3, _>(|k| v[a][k] + t * (v[b][k] - v[a][k])));
            }
            _ => {}
        }
    }
    let mut parent = vec![usize::MAX; nodes.len()];
    for (k, n) in nodes.iter().enumerate() {
        for c in n["children"].as_array().into_iter().flatten().filter_map(Value::as_u64) {
            *parent.get_mut(c as usize).context("missing node")? = k;
        }
    }
    let world: Vec<Mat4> = (0..nodes.len())
        .map(|k| {
            let (mut k, mut m) = (k, node_matrix(&nodes[k]));
            for _ in 0..nodes.len() {
                k = parent[k];
                if k == usize::MAX {
                    break;
                }
                m = mul(&node_matrix(&nodes[k]), &m);
            }
            m
        })
        .collect();
    Ok((nodes, world))
}

/// The same file with its meshes frozen at `time` of a clip, without skeleton and clips.
pub fn posed(file: &File, clip: usize, time: f32) -> Result<File> {
    let (mut nodes, world) = frame(file, clip, time)?;
    let mut out = File { doc: file.doc.clone(), bin: file.bin.clone() };
    for (node, _) in file.placed_meshes()? {
        let Some(skin) = nodes[node]["skin"].as_u64() else { continue };
        let skin = &file.doc["skins"][skin as usize];
        let inverse = file.matrices(skin["inverseBindMatrices"].as_u64().context("bind matrices")? as usize)?;
        let joints: Vec<Mat4> = skin["joints"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_u64)
            .zip(&inverse)
            .map(|(j, i)| mul(&world.get(j as usize).copied().unwrap_or(IDENTITY), i))
            .collect();
        let mesh = nodes[node]["mesh"].as_u64().context("mesh")? as usize;
        for p in 0..file.doc["meshes"][mesh]["primitives"].as_array().map_or(0, Vec::len) {
            let attributes = file.doc["meshes"][mesh]["primitives"][p]["attributes"].clone();
            let get = |k: &str| attributes[k].as_u64().map(|x| x as usize);
            let (Some(pos), Some(j), Some(w)) = (get("POSITION"), get("JOINTS_0"), get("WEIGHTS_0")) else { continue };
            let (pos, j, w) = (file.floats::<3>(pos)?, file.floats::<4>(j)?, file.floats::<4>(w)?);
            ensure!(j.iter().flatten().all(|&j| (j as usize) < joints.len()), "a weight points past the last bone");
            let blend: Vec<Mat4> = j
                .par_iter()
                .zip(&w)
                .map(|(j, w)| std::array::from_fn(|c| std::array::from_fn(|r| (0..4).map(|k| w[k] * joints[j[k] as usize][c][r]).sum())))
                .collect();
            let moved: Vec<[f32; 3]> = pos.par_iter().zip(&blend).map(|(&p, m)| apply(m, p, 1.0)).collect();
            let turn = |v: [f32; 3], m: &Mat4| {
                let v = apply(m, v, 0.0);
                crate::mesh::scale(v, 1.0 / crate::mesh::norm(v).max(1e-20))
            };
            let (lo, hi) = crate::mesh::Mesh::new(moved.clone(), Vec::new()).bounds();
            let a = out.push(bytemuck::cast_slice(&moved), 5126, "VEC3", moved.len(), Some(34962));
            out.doc["accessors"][a]["min"] = json!(lo);
            out.doc["accessors"][a]["max"] = json!(hi);
            let mut set = attributes.as_object().context("attributes")?.clone();
            set.remove("JOINTS_0");
            set.remove("WEIGHTS_0");
            set.insert("POSITION".into(), json!(a));
            if let Some(n) = get("NORMAL") {
                let n: Vec<[f32; 3]> = file.floats::<3>(n)?.iter().zip(&blend).map(|(&n, m)| turn(n, m)).collect();
                set.insert("NORMAL".into(), json!(out.push(bytemuck::cast_slice(&n), 5126, "VEC3", n.len(), Some(34962))));
            }
            if let Some(t) = get("TANGENT") {
                let t: Vec<[f32; 4]> = file
                    .floats::<4>(t)?
                    .iter()
                    .zip(&blend)
                    .map(|(t, m)| {
                        let v = turn([t[0], t[1], t[2]], m);
                        [v[0], v[1], v[2], t[3]]
                    })
                    .collect();
                set.insert("TANGENT".into(), json!(out.push(bytemuck::cast_slice(&t), 5126, "VEC4", t.len(), Some(34962))));
            }
            out.doc["meshes"][mesh]["primitives"][p]["attributes"] = Value::Object(set);
        }
        // The vertices are in the world now.
        nodes[node] = json!({ "mesh": mesh });
        let scene = out.doc["scene"].as_u64().unwrap_or(0) as usize;
        for n in nodes.iter_mut() {
            if let Some(c) = n["children"].as_array_mut() {
                c.retain(|c| c.as_u64() != Some(node as u64));
            }
        }
        let roots = out.doc["scenes"][scene]["nodes"].as_array_mut().context("no scene")?;
        if !roots.contains(&json!(node)) {
            roots.push(json!(node));
        }
    }
    nodes.iter_mut().filter(|n| n["children"].as_array().is_some_and(Vec::is_empty)).for_each(|n| {
        n.as_object_mut().unwrap().remove("children");
    });
    out.doc["nodes"] = json!(nodes);
    let doc = out.doc.as_object_mut().unwrap();
    doc.remove("skins");
    doc.remove("animations");
    Ok(out)
}

fn nlerp(a: Quat, b: Quat, t: f32) -> Quat {
    let sign = if (0..4).map(|k| a[k] * b[k]).sum::<f32>() < 0.0 { -1.0 } else { 1.0 };
    let q: Quat = std::array::from_fn(|k| a[k] * (1.0 - t) + sign * b[k] * t);
    let n = q.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
    q.map(|x| x / n)
}

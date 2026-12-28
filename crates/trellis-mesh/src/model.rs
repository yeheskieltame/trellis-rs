//! Textured models from disk: reads GLB, OBJ and STL into one flattened triangle mesh, writes OBJ
//! and STL (GLB is written by [`crate::glb`]). Everything here is Y-up in metres, as
//! glTF is; STL files are Z-up in millimetres, as slicers read them, and are converted on the way.

use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};
use image::RgbaImage;
use serde_json::Value;

use crate::mesh::{cross, norm, scale, Mesh};

#[derive(Clone, Debug)]
pub struct Material {
    pub name: String,
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub base_color_tex: Option<Arc<RgbaImage>>,
    /// glTF metallic-roughness map (G = roughness, B = metallic).
    pub metallic_roughness_tex: Option<Arc<RgbaImage>>,
    pub normal_tex: Option<Arc<RgbaImage>>,
    pub double_sided: bool,
    pub alpha_mode: String,
}

impl Default for Material {
    fn default() -> Self {
        Self {
            name: "material".into(),
            base_color: [1.0; 4],
            metallic: 0.0,
            roughness: 1.0,
            base_color_tex: None,
            metallic_roughness_tex: None,
            normal_tex: None,
            double_sided: false,
            alpha_mode: "OPAQUE".into(),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Model {
    pub mesh: Mesh,
    /// Per vertex, or empty.
    pub normals: Vec<[f32; 3]>,
    /// Per vertex, or empty.
    pub uvs: Vec<[f32; 2]>,
    /// Material index per face.
    pub face_material: Vec<u32>,
    /// At least one.
    pub materials: Vec<Material>,
    /// Features of the file that were not kept, for example animations.
    pub dropped: Vec<String>,
    /// The file has a skeleton.
    pub skinned: bool,
    /// Names of the animations in the file.
    pub clips: Vec<String>,
    /// Where the vertices of a GLB came from, as loaded.
    pub placed: Vec<Placed>,
    /// Every two triangles in a row are a quad (written by `edit --quads`).
    pub quads: bool,
}

/// One primitive of a GLB in a [`Model`].
#[derive(Clone, Debug)]
pub struct Placed {
    pub node: usize,
    pub mesh: usize,
    pub primitive: usize,
    pub world: Mat4,
    pub first_vertex: usize,
}

impl Model {
    pub fn from_mesh(mesh: Mesh) -> Self {
        let face_material = vec![0; mesh.faces.len()];
        Self { mesh, face_material, materials: vec![Material::default()], ..Default::default() }
    }

    pub fn load(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        let model = if bytes.starts_with(b"glTF") {
            load_glb(&bytes)
        } else {
            match ext.as_str() {
                "obj" => load_obj(&String::from_utf8_lossy(&bytes), path.parent().unwrap_or(Path::new("."))),
                "stl" => load_stl(&bytes),
                _ => bail!("{} is not a GLB, OBJ or STL file", path.display()),
            }
        }
        .with_context(|| format!("loading {}", path.display()))?;
        ensure!(!model.mesh.faces.is_empty(), "{} has no triangles", path.display());
        ensure!(model.mesh.vertices.iter().flatten().all(|x| x.is_finite()), "{} has invalid vertex positions", path.display());
        Ok(model)
    }

    pub fn has_textures(&self) -> bool {
        self.materials.iter().any(|m| m.base_color_tex.is_some() || m.metallic_roughness_tex.is_some() || m.normal_tex.is_some())
    }

    /// Edge length of the largest texture, 0 if there is none.
    pub fn texture_size(&self) -> u32 {
        self.materials
            .iter()
            .flat_map(|m| [&m.base_color_tex, &m.metallic_roughness_tex, &m.normal_tex])
            .flatten()
            .map(|t| t.width().max(t.height()))
            .max()
            .unwrap_or(0)
    }

    pub fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        self.mesh.bounds()
    }
}

// ---------------------------------------------------------------------------------------- GLB

pub type Mat4 = [[f32; 4]; 4]; // columns

pub(crate) const IDENTITY: Mat4 = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];

pub(crate) fn mul(a: &Mat4, b: &Mat4) -> Mat4 {
    std::array::from_fn(|c| std::array::from_fn(|r| (0..4).map(|k| a[k][r] * b[c][k]).sum()))
}

pub(crate) fn node_matrix(n: &Value) -> Mat4 {
    let floats = |key: &str, default: &[f32]| -> Vec<f32> {
        match n[key].as_array() {
            Some(a) if a.len() == default.len() => a.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect(),
            _ => default.to_vec(),
        }
    };
    if n["matrix"].is_array() {
        let m = floats("matrix", &IDENTITY.concat());
        return std::array::from_fn(|c| std::array::from_fn(|r| m[c * 4 + r]));
    }
    let t = floats("translation", &[0.0; 3]);
    let s = floats("scale", &[1.0; 3]);
    let q = floats("rotation", &[0.0, 0.0, 0.0, 1.0]);
    let (x, y, z, w) = (q[0], q[1], q[2], q[3]);
    [
        [(1.0 - 2.0 * (y * y + z * z)) * s[0], 2.0 * (x * y + z * w) * s[0], 2.0 * (x * z - y * w) * s[0], 0.0],
        [2.0 * (x * y - z * w) * s[1], (1.0 - 2.0 * (x * x + z * z)) * s[1], 2.0 * (y * z + x * w) * s[1], 0.0],
        [2.0 * (x * z + y * w) * s[2], 2.0 * (y * z - x * w) * s[2], (1.0 - 2.0 * (x * x + y * y)) * s[2], 0.0],
        [t[0], t[1], t[2], 1.0],
    ]
}

fn view_bytes<'a>(doc: &Value, bin: &'a [u8], view: usize) -> Result<&'a [u8]> {
    let v = &doc["bufferViews"][view];
    ensure!(v.is_object(), "missing buffer view {view}");
    ensure!(
        v["buffer"].as_u64() == Some(0) && doc["buffers"][0]["uri"].is_null(),
        "external buffers are not supported, use a self-contained .glb"
    );
    let start = v["byteOffset"].as_u64().unwrap_or(0) as usize;
    let len = v["byteLength"].as_u64().context("byteLength")? as usize;
    bin.get(start..start.saturating_add(len)).context("buffer view outside the file")
}

/// Reads an accessor as `N` floats per element, applying integer normalisation.
pub(crate) fn read_floats<const N: usize>(doc: &Value, bin: &[u8], index: usize) -> Result<Vec<[f32; N]>> {
    let acc = &doc["accessors"][index];
    let count = acc["count"].as_u64().context("accessor count")? as usize;
    let parts = match acc["type"].as_str().unwrap_or("") {
        "SCALAR" => 1,
        "VEC2" => 2,
        "VEC3" => 3,
        "VEC4" => 4,
        "MAT4" => 16,
        t => bail!("unsupported accessor type {t}"),
    };
    ensure!(parts >= N, "accessor has {parts} components, expected {N}");
    ensure!(acc["sparse"].is_null(), "sparse accessors are not supported");
    let ctype = acc["componentType"].as_u64().context("componentType")?;
    let size = match ctype {
        5120 | 5121 => 1,
        5122 | 5123 => 2,
        5125 | 5126 => 4,
        _ => bail!("unknown component type {ctype}"),
    };
    let view = acc["bufferView"].as_u64().context("accessor without a buffer view")? as usize;
    let data = view_bytes(doc, bin, view)?;
    let data = data.get(acc["byteOffset"].as_u64().unwrap_or(0) as usize..).context("accessor outside its buffer view")?;
    let stride = doc["bufferViews"][view]["byteStride"].as_u64().map_or(size * parts, |s| s as usize);
    let fits = count == 0 || (count - 1).checked_mul(stride).and_then(|x| x.checked_add(size * N)).is_some_and(|n| n <= data.len());
    ensure!(fits, "accessor outside its buffer view");
    let normalized = acc["normalized"].as_bool().unwrap_or(false);
    let get = |at: usize| -> f32 {
        let b = &data[at..at + size];
        let (v, max) = match ctype {
            5126 => return f32::from_le_bytes(b.try_into().unwrap()),
            5120 => (b[0] as i8 as f32, 127.0),
            5121 => (b[0] as f32, 255.0),
            5122 => (i16::from_le_bytes([b[0], b[1]]) as f32, 32767.0),
            5123 => (u16::from_le_bytes([b[0], b[1]]) as f32, 65535.0),
            _ => (u32::from_le_bytes(b.try_into().unwrap()) as f32, 1.0),
        };
        if normalized {
            (v / max).max(-1.0)
        } else {
            v
        }
    };
    Ok((0..count).map(|i| std::array::from_fn(|k| get(i * stride + k * size))).collect())
}

pub(crate) fn read_indices(doc: &Value, bin: &[u8], index: usize) -> Result<Vec<u32>> {
    let acc = &doc["accessors"][index];
    let count = acc["count"].as_u64().context("accessor count")? as usize;
    let data = view_bytes(doc, bin, acc["bufferView"].as_u64().context("index buffer view")? as usize)?;
    let data = data.get(acc["byteOffset"].as_u64().unwrap_or(0) as usize..).context("indices outside the buffer")?;
    let ctype = acc["componentType"].as_u64().unwrap_or(0);
    let size = match ctype {
        5125 => 4,
        5123 => 2,
        5121 => 1,
        _ => bail!("unsupported index component type {ctype}"),
    };
    ensure!(count.checked_mul(size).is_some_and(|n| n <= data.len()), "indices outside the buffer");
    Ok(data[..count * size].chunks_exact(size).map(|b| b.iter().rev().fold(0u32, |v, &x| v << 8 | x as u32)).collect())
}

fn load_glb(bytes: &[u8]) -> Result<Model> {
    let u32_at =
        |at: usize| -> Result<usize> { Ok(u32::from_le_bytes(bytes.get(at..at + 4).context("truncated GLB")?.try_into()?) as usize) };
    ensure!(u32_at(4)? == 2, "only glTF 2.0 is supported");
    let json_len = u32_at(12)?;
    ensure!(bytes.get(16..20) == Some(b"JSON"), "first GLB chunk is not JSON");
    let doc: Value = serde_json::from_slice(bytes.get(20..20 + json_len).context("truncated GLB")?)?;
    let at = 20 + json_len;
    let bin: &[u8] =
        if bytes.get(at + 4..at + 8) == Some(b"BIN\0") { bytes.get(at + 8..at + 8 + u32_at(at)?).context("truncated GLB")? } else { &[] };
    for e in doc["extensionsRequired"].as_array().into_iter().flatten().filter_map(Value::as_str) {
        ensure!(
            matches!(e, "KHR_mesh_quantization" | "EXT_texture_webp" | "KHR_materials_unlit" | "KHR_texture_transform"),
            "the file needs the glTF extension {e}, which is not supported (export it uncompressed)"
        );
    }

    let mut images: Vec<Option<Arc<RgbaImage>>> = vec![None; doc["images"].as_array().map_or(0, Vec::len)];
    let mut texture = |info: &Value| -> Result<Option<Arc<RgbaImage>>> {
        let Some(ti) = info["index"].as_u64() else { return Ok(None) };
        let tex = &doc["textures"][ti as usize];
        let Some(src) = tex["extensions"]["EXT_texture_webp"]["source"].as_u64().or(tex["source"].as_u64()) else { return Ok(None) };
        let slot = images.get_mut(src as usize).context("texture without an image")?;
        if slot.is_none() {
            let view = doc["images"][src as usize]["bufferView"]
                .as_u64()
                .context("external images are not supported, use a self-contained .glb")?;
            let img = image::load_from_memory(view_bytes(&doc, bin, view as usize)?).context("decoding a texture")?;
            *slot = Some(Arc::new(img.to_rgba8()));
        }
        Ok(slot.clone())
    };
    let mut materials = Vec::new();
    for m in doc["materials"].as_array().into_iter().flatten() {
        let pbr = &m["pbrMetallicRoughness"];
        let mut base_color = [1.0f32; 4];
        for (k, v) in pbr["baseColorFactor"].as_array().into_iter().flatten().take(4).enumerate() {
            base_color[k] = v.as_f64().unwrap_or(1.0) as f32;
        }
        materials.push(Material {
            name: m["name"].as_str().unwrap_or("material").into(),
            base_color,
            metallic: pbr["metallicFactor"].as_f64().unwrap_or(1.0) as f32,
            roughness: pbr["roughnessFactor"].as_f64().unwrap_or(1.0) as f32,
            base_color_tex: texture(&pbr["baseColorTexture"])?,
            metallic_roughness_tex: texture(&pbr["metallicRoughnessTexture"])?,
            normal_tex: texture(&m["normalTexture"])?,
            double_sided: m["doubleSided"].as_bool().unwrap_or(false),
            alpha_mode: m["alphaMode"].as_str().unwrap_or("OPAQUE").into(),
        });
    }
    let default_material = materials.len() as u32;
    materials.push(Material { metallic: 1.0, ..Default::default() });

    let mut meshes = doc["meshes"].as_array().into_iter().flatten().peekable();
    let quads = meshes.peek().is_some() && meshes.all(|m| m["extras"]["quads"] == true);
    let mut out = Model { materials, quads, ..Default::default() };
    for (key, label) in [("animations", "animations"), ("skins", "skeleton and skin weights")] {
        if doc[key].as_array().is_some_and(|a| !a.is_empty()) {
            out.dropped.push(label.into());
        }
    }

    out.skinned = doc["skins"].as_array().is_some_and(|a| !a.is_empty());
    let clips = doc["animations"].as_array().into_iter().flatten().enumerate();
    out.clips = clips.map(|(i, a)| a["name"].as_str().map_or(format!("animation {i}"), String::from)).collect();

    // Walk the default scene; each node is placed with its world matrix.
    let nodes = doc["nodes"].as_array().cloned().unwrap_or_default();
    let mut stack: Vec<(usize, Mat4, usize)> = doc["scenes"][doc["scene"].as_u64().unwrap_or(0) as usize]["nodes"]
        .as_array()
        .map(|a| a.iter().filter_map(|n| n.as_u64()).map(|n| (n as usize, IDENTITY, 0)).collect())
        .unwrap_or_else(|| (0..nodes.len()).map(|n| (n, IDENTITY, 0)).collect());
    let (mut any_normals, mut any_uvs) = (false, false);
    while let Some((i, parent, depth)) = stack.pop() {
        let node = nodes.get(i).context("scene refers to a missing node")?;
        ensure!(depth < 256, "node tree is too deep or has a cycle");
        let world = mul(&parent, &node_matrix(node));
        for c in node["children"].as_array().into_iter().flatten().filter_map(Value::as_u64) {
            stack.push((c as usize, world, depth + 1));
        }
        let Some(mi) = node["mesh"].as_u64() else { continue };
        for (pi, prim) in doc["meshes"][mi as usize]["primitives"].as_array().into_iter().flatten().enumerate() {
            let mode = prim["mode"].as_u64().unwrap_or(4);
            if mode != 4 {
                out.dropped.push(format!("a primitive that is not a triangle list (mode {mode})"));
                continue;
            }
            let attrs = &prim["attributes"];
            let Some(pos) = attrs["POSITION"].as_u64() else { continue };
            let pos = read_floats::<3>(&doc, bin, pos as usize)?;
            let base = out.mesh.vertices.len() as u32;
            out.placed.push(Placed { node: i, mesh: mi as usize, primitive: pi, world, first_vertex: base as usize });
            let (c0, c1, c2) = (xyz(world[0]), xyz(world[1]), xyz(world[2]));
            let lin =
                |v: [f32; 3], m: &[[f32; 3]; 3]| -> [f32; 3] { std::array::from_fn(|k| m[0][k] * v[0] + m[1][k] * v[1] + m[2][k] * v[2]) };
            let linear = [c0, c1, c2];
            // Cofactor matrix: the inverse transpose up to scale, so normals survive any scaling.
            let cof = [cross(c1, c2), cross(c2, c0), cross(c0, c1)];
            let mirrored = crate::mesh::dot(c0, cof[0]) < 0.0;
            let sign = if mirrored { -1.0 } else { 1.0 };
            out.mesh.vertices.extend(pos.iter().map(|&p| {
                let q = lin(p, &linear);
                [q[0] + world[3][0], q[1] + world[3][1], q[2] + world[3][2]]
            }));
            match attrs["NORMAL"].as_u64() {
                Some(a) => {
                    let n = read_floats::<3>(&doc, bin, a as usize)?;
                    ensure!(n.len() == pos.len(), "normal count differs from vertex count");
                    out.normals.extend(n.iter().map(|&n| {
                        let n = lin(n, &cof);
                        scale(n, sign / norm(n).max(1e-30))
                    }));
                    any_normals = true;
                }
                None => out.normals.resize(out.mesh.vertices.len(), [0.0; 3]),
            }
            match attrs["TEXCOORD_0"].as_u64() {
                Some(a) => {
                    let uv = read_floats::<2>(&doc, bin, a as usize)?;
                    ensure!(uv.len() == pos.len(), "UV count differs from vertex count");
                    out.uvs.extend(uv);
                    any_uvs = true;
                }
                None => out.uvs.resize(out.mesh.vertices.len(), [0.0; 2]),
            }
            let idx = match prim["indices"].as_u64() {
                Some(a) => read_indices(&doc, bin, a as usize)?,
                None => (0..pos.len() as u32).collect(),
            };
            ensure!(idx.iter().all(|&i| (i as usize) < pos.len()), "an index points past the last vertex");
            let mat = prim["material"].as_u64().map_or(default_material, |m| m as u32);
            ensure!(mat <= default_material, "missing material {mat}");
            for t in idx.as_chunks::<3>().0 {
                let t = if mirrored { [t[0], t[2], t[1]] } else { [t[0], t[1], t[2]] };
                out.mesh.faces.push(t.map(|i| i + base));
                out.face_material.push(mat);
            }
        }
    }
    if !any_normals {
        out.normals.clear();
    }
    if !any_uvs {
        out.uvs.clear();
    }
    out.drop_unused_materials();
    Ok(out)
}

fn xyz(c: [f32; 4]) -> [f32; 3] {
    [c[0], c[1], c[2]]
}

impl Model {
    fn drop_unused_materials(&mut self) {
        let mut map = vec![u32::MAX; self.materials.len()];
        let mut kept = Vec::new();
        for m in &mut self.face_material {
            if map[*m as usize] == u32::MAX {
                map[*m as usize] = kept.len() as u32;
                kept.push(self.materials[*m as usize].clone());
            }
            *m = map[*m as usize];
        }
        self.materials = kept;
    }
}

// ---------------------------------------------------------------------------------------- OBJ

fn load_mtl(path: &Path, out: &mut Vec<Material>) {
    let Ok(text) = std::fs::read_to_string(path) else { return };
    let dir = path.parent().unwrap_or(Path::new("."));
    for line in text.lines() {
        let (key, rest) = line.trim().split_once(char::is_whitespace).unwrap_or((line.trim(), ""));
        if key == "newmtl" {
            out.push(Material { name: rest.trim().into(), ..Default::default() });
            continue;
        }
        let Some(m) = out.last_mut() else { continue };
        let nums: Vec<f32> = rest.split_whitespace().filter_map(|x| x.parse().ok()).collect();
        let tex = || {
            // Options such as `-bm 1` come before the file name.
            let name = rest.split_whitespace().last()?;
            image::open(dir.join(rest.trim())).or_else(|_| image::open(dir.join(name))).ok().map(|i| Arc::new(i.to_rgba8()))
        };
        match key {
            "Kd" if nums.len() >= 3 => m.base_color[..3].copy_from_slice(&nums[..3]),
            "Pr" if !nums.is_empty() => m.roughness = nums[0],
            "Pm" if !nums.is_empty() => m.metallic = nums[0],
            "map_Kd" => {
                m.base_color_tex = tex();
                if m.base_color_tex.is_some() {
                    m.base_color = [1.0; 4];
                }
            }
            "norm" => m.normal_tex = tex(),
            _ => {}
        }
    }
}

fn load_obj(text: &str, dir: &Path) -> Result<Model> {
    let mut out = Model { materials: vec![Material::default()], quads: true, ..Default::default() };
    let (mut v, mut vt, mut vn) = (Vec::new(), Vec::new(), Vec::new());
    let mut seen = rustc_hash::FxHashMap::default();
    let mut current = 0u32;
    let (mut all_uv, mut all_n) = (true, true);
    let mut poly: Vec<u32> = Vec::new();
    for (ln, line) in text.lines().enumerate() {
        let mut it = line.split_whitespace();
        let Some(key) = it.next() else { continue };
        let floats = |it: std::str::SplitWhitespace| -> Vec<f32> { it.map_while(|x| x.parse().ok()).collect() };
        match key {
            "v" => {
                let f = floats(it);
                ensure!(f.len() >= 3, "line {}: bad vertex", ln + 1);
                v.push([f[0], f[1], f[2]]);
            }
            "vt" => {
                let f = floats(it);
                ensure!(f.len() >= 2, "line {}: bad texture coordinate", ln + 1);
                vt.push([f[0], 1.0 - f[1]]);
            }
            "vn" => {
                let f = floats(it);
                ensure!(f.len() >= 3, "line {}: bad normal", ln + 1);
                vn.push([f[0], f[1], f[2]]);
            }
            "f" => {
                poly.clear();
                for c in it {
                    let mut ids = [u32::MAX; 3];
                    for (k, (s, n)) in c.split('/').zip([v.len(), vt.len(), vn.len()]).enumerate() {
                        if s.is_empty() {
                            continue;
                        }
                        let i: i64 = s.parse().with_context(|| format!("line {}: bad face", ln + 1))?;
                        let i = if i < 0 { n as i64 + i } else { i - 1 };
                        ensure!(i >= 0 && (i as usize) < n, "line {}: face index out of range", ln + 1);
                        ids[k] = i as u32;
                    }
                    ensure!(ids[0] != u32::MAX, "line {}: bad face", ln + 1);
                    all_uv &= ids[1] != u32::MAX;
                    all_n &= ids[2] != u32::MAX;
                    poly.push(*seen.entry(ids).or_insert_with(|| {
                        out.mesh.vertices.push(v[ids[0] as usize]);
                        out.uvs.push(vt.get(ids[1] as usize).copied().unwrap_or_default());
                        out.normals.push(vn.get(ids[2] as usize).copied().unwrap_or_default());
                        out.mesh.vertices.len() as u32 - 1
                    }));
                }
                out.quads &= poly.len() == 4;
                for k in 1..poly.len().saturating_sub(1) {
                    out.mesh.faces.push([poly[0], poly[k], poly[k + 1]]);
                    out.face_material.push(current);
                }
            }
            "mtllib" => load_mtl(&dir.join(line.trim()["mtllib".len()..].trim()), &mut out.materials),
            "usemtl" => {
                let name = line.trim()["usemtl".len()..].trim();
                current = out.materials.iter().skip(1).position(|m| m.name == name).map_or(0, |i| i as u32 + 1);
            }
            _ => {}
        }
    }
    if !all_uv || vt.is_empty() {
        out.uvs.clear();
    }
    if !all_n || vn.is_empty() {
        out.normals.clear();
    }
    out.drop_unused_materials();
    Ok(out)
}

// ---------------------------------------------------------------------------------------- STL

/// An STL says nothing about its unit; printing software takes millimetres.
const STL_UNITS: f32 = 1000.0;

fn load_stl(bytes: &[u8]) -> Result<Model> {
    let mut v: Vec<[f32; 3]> = Vec::new();
    let count = bytes.get(80..84).map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize);
    // Binary files may also start with "solid", so the size decides.
    if count.is_some_and(|n| n.checked_mul(50).is_some_and(|b| b + 84 == bytes.len())) {
        for t in bytes[84..].as_chunks::<50>().0 {
            for k in 0..3 {
                v.push(std::array::from_fn(|i| f32::from_le_bytes(t[12 + k * 12 + i * 4..][..4].try_into().unwrap())));
            }
        }
    } else {
        for line in String::from_utf8_lossy(bytes).lines() {
            if let Some(rest) = line.trim().strip_prefix("vertex") {
                let f: Vec<f32> = rest.split_whitespace().filter_map(|x| x.parse().ok()).collect();
                ensure!(f.len() == 3, "bad STL vertex");
                v.push([f[0], f[1], f[2]]);
            }
        }
    }
    v.iter_mut().for_each(|p| *p = [p[0] / STL_UNITS, p[2] / STL_UNITS, -p[1] / STL_UNITS]);
    let faces = (0..v.len() as u32 / 3).map(|i| [3 * i, 3 * i + 1, 3 * i + 2]).collect();
    Ok(Model::from_mesh(Mesh::new(v, faces)))
}

pub fn write_stl(mesh: &Mesh, path: &Path) -> Result<()> {
    let mut out = vec![0u8; 80];
    out.extend((mesh.faces.len() as u32).to_le_bytes());
    for f in &mesh.faces {
        let [a, b, c] = f.map(|i| mesh.vertices[i as usize]).map(|p| [p[0] * STL_UNITS, -p[2] * STL_UNITS, p[1] * STL_UNITS]);
        let n = cross(crate::mesh::sub(b, a), crate::mesh::sub(c, a));
        let n = scale(n, 1.0 / norm(n).max(1e-30));
        for x in [n, a, b, c].iter().flatten() {
            out.extend(x.to_le_bytes());
        }
        out.extend([0, 0]);
    }
    std::fs::write(path, out).with_context(|| format!("writing {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn obj_quads_negative_indices_and_uv_flip() {
        let m =
            load_obj("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nf -4/1 2/2 3/3 4/4\n", Path::new(".")).unwrap();
        assert_eq!(m.mesh.faces, vec![[0, 1, 2], [0, 2, 3]]);
        assert_eq!(m.uvs[0], [0.0, 1.0]);
        assert!(m.normals.is_empty());
        assert!(load_obj("v 0 0 0\nf 1 2 3\n", Path::new(".")).is_err());
    }

    #[test]
    fn stl_round_trip() {
        let m = crate::bvh::tests::icosphere(2, 0.3);
        let p = std::env::temp_dir().join(format!("trellis-stl-{}.stl", std::process::id()));
        write_stl(&m, &p).unwrap();
        let back = Model::load(&p).unwrap();
        let raw = std::fs::read(&p).unwrap();
        std::fs::remove_file(&p).unwrap();
        assert_eq!(back.mesh.faces.len(), m.faces.len());
        let want = m.vertices[m.faces[1][1] as usize];
        assert!((0..3).all(|k| (back.mesh.vertices[4][k] - want[k]).abs() < 1e-6));
        // Second triangle, second corner, Z: the height in millimetres.
        let z = f32::from_le_bytes(raw[84 + 50 + 12 + 12 + 8..][..4].try_into().unwrap());
        assert!((z - 1000.0 * want[1]).abs() < 1e-3);
    }

    #[test]
    fn truncated_and_hostile_glb_do_not_panic() {
        let mesh = crate::bvh::tests::icosphere(1, 0.3);
        let idx: Vec<u32> = mesh.faces.iter().flatten().copied().collect();
        let p = std::env::temp_dir().join(format!("trellis-glb-{}.glb", std::process::id()));
        crate::glb::write_glb(&crate::glb::GlbMesh { positions: &mesh.vertices, indices: &idx, ..Default::default() }, &p).unwrap();
        let bytes = std::fs::read(&p).unwrap();
        std::fs::remove_file(&p).unwrap();
        assert_eq!(load_glb(&bytes).unwrap().mesh.faces.len(), mesh.faces.len());
        for cut in (0..bytes.len()).step_by(37) {
            let _ = load_glb(&bytes[..cut]);
        }
        let mut bad = bytes.clone();
        let n = bad.len();
        bad[n - 4..].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(load_glb(&bad).is_err());
    }
}

//! Binary glTF 2.0: a writer for one textured PBR mesh, and [`File`] to change an existing file.

use std::io::Write;
use std::path::Path;

use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};

use crate::model::{mul, node_matrix, read_floats, Mat4, IDENTITY};

/// A GLB file taken apart: its JSON and its binary chunk.
pub struct File {
    pub doc: Value,
    pub bin: Vec<u8>,
}

impl File {
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let at = |i: usize| bytes.get(i..i + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize).context("cut short");
        ensure!(bytes.starts_with(b"glTF") && at(4)? == 2, "not a glTF 2.0 .glb file");
        let len = at(12)?;
        let doc = serde_json::from_slice(bytes.get(20..20 + len).context("cut short")?)?;
        let bin = match at(20 + len) {
            Ok(n) => bytes.get(28 + len..28 + len + n).context("cut short")?.to_vec(),
            Err(_) => Vec::new(),
        };
        Ok(File { doc, bin })
    }

    pub fn read(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        Self::parse(&bytes).with_context(|| format!("loading {}", path.display()))
    }

    pub fn save(&mut self, path: &Path) -> Result<u64> {
        while !self.bin.len().is_multiple_of(4) {
            self.bin.push(0);
        }
        self.doc["buffers"] = json!([{ "byteLength": self.bin.len() }]);
        let n = write_chunks(&self.doc, &self.bin, path).with_context(|| format!("writing {}", path.display()))?;
        Ok(n)
    }

    /// A top level list of the document, created when missing.
    pub fn list(&mut self, key: &str) -> &mut Vec<Value> {
        if !self.doc[key].is_array() {
            self.doc[key] = json!([]);
        }
        self.doc[key].as_array_mut().unwrap()
    }

    /// Appends data and returns its accessor.
    pub fn push(&mut self, bytes: &[u8], component: u32, kind: &str, count: usize, target: Option<u32>) -> usize {
        while !self.bin.len().is_multiple_of(4) {
            self.bin.push(0);
        }
        let mut view = json!({ "buffer": 0, "byteOffset": self.bin.len(), "byteLength": bytes.len() });
        if let Some(t) = target {
            view["target"] = json!(t);
        }
        self.bin.extend_from_slice(bytes);
        self.list("bufferViews").push(view);
        let view = self.list("bufferViews").len() - 1;
        self.list("accessors").push(json!({ "bufferView": view, "componentType": component, "count": count, "type": kind }));
        self.list("accessors").len() - 1
    }

    pub fn floats<const N: usize>(&self, accessor: usize) -> Result<Vec<[f32; N]>> {
        read_floats(&self.doc, &self.bin, accessor)
    }

    pub(crate) fn matrices(&self, accessor: usize) -> Result<Vec<Mat4>> {
        let m = read_floats::<16>(&self.doc, &self.bin, accessor)?;
        Ok(m.into_iter().map(|m| std::array::from_fn(|c| std::array::from_fn(|r| m[c * 4 + r]))).collect())
    }

    /// Nodes of the scene that hold a mesh, and where they stand.
    pub(crate) fn placed_meshes(&self) -> Result<Vec<(usize, Mat4)>> {
        let scene = self.doc["scene"].as_u64().unwrap_or(0) as usize;
        let ids = |v: &Value| v.as_array().into_iter().flatten().filter_map(|n| n.as_u64()).map(|n| n as usize).collect::<Vec<_>>();
        let mut stack: Vec<(usize, Mat4, usize)> = ids(&self.doc["scenes"][scene]["nodes"]).into_iter().map(|n| (n, IDENTITY, 0)).collect();
        let mut out = Vec::new();
        while let Some((i, parent, depth)) = stack.pop() {
            ensure!(depth < 256, "node tree is too deep or has a cycle");
            let node = &self.doc["nodes"][i];
            let world = mul(&parent, &node_matrix(node));
            stack.extend(ids(&node["children"]).into_iter().map(|c| (c, world, depth + 1)));
            if node["mesh"].is_u64() {
                out.push((i, world));
            }
        }
        Ok(out)
    }
}

fn write_chunks(doc: &Value, bin: &[u8], path: &Path) -> Result<u64> {
    let mut js = serde_json::to_vec(doc)?;
    js.resize(js.len().next_multiple_of(4), b' ');
    let total = 12 + 8 + js.len() + 8 + bin.len();
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    f.write_all(b"glTF")?;
    for n in [2, total as u32, js.len() as u32] {
        f.write_all(&n.to_le_bytes())?;
    }
    f.write_all(b"JSON")?;
    f.write_all(&js)?;
    f.write_all(&(bin.len() as u32).to_le_bytes())?;
    f.write_all(b"BIN\0")?;
    f.write_all(bin)?;
    f.flush()?;
    Ok(total as u64)
}

#[derive(Default)]
pub struct GlbMesh<'a> {
    pub positions: &'a [[f32; 3]],
    pub normals: Option<&'a [[f32; 3]]>,
    pub uvs: Option<&'a [[f32; 2]]>,
    /// `xyz` plus the bitangent sign, needed next to a normal map.
    pub tangents: Option<&'a [[f32; 4]]>,
    pub indices: &'a [u32],
    /// PNG bytes of the RGBA base colour map.
    pub base_color_png: Option<Vec<u8>>,
    /// PNG bytes of the glTF metallic-roughness map (G = roughness, B = metallic).
    pub metallic_roughness_png: Option<Vec<u8>>,
    /// The red channel of the metallic-roughness map holds ambient occlusion.
    pub occlusion: bool,
    /// PNG bytes of the tangent space normal map.
    pub normal_png: Option<Vec<u8>>,
    /// Colour, metallic and roughness used where there is no map.
    pub factors: Option<([f32; 4], f32, f32)>,
    pub alpha_blend: bool,
    pub double_sided: bool,
    /// Every two triangles in a row are a quad; noted in the file, because glTF only knows triangles.
    pub quads: bool,
}

struct Bin {
    data: Vec<u8>,
    views: Vec<serde_json::Value>,
}

impl Bin {
    fn push(&mut self, bytes: &[u8], target: Option<u32>) -> usize {
        while !self.data.len().is_multiple_of(4) {
            self.data.push(0);
        }
        let offset = self.data.len();
        self.data.extend_from_slice(bytes);
        let mut v = json!({"buffer": 0, "byteOffset": offset, "byteLength": bytes.len()});
        if let Some(t) = target {
            v["target"] = json!(t);
        }
        self.views.push(v);
        self.views.len() - 1
    }
}

pub fn write_glb(mesh: &GlbMesh, path: &Path) -> anyhow::Result<()> {
    let mut bin = Bin { data: Vec::new(), views: Vec::new() };
    let mut accessors = Vec::new();
    let mut attributes = serde_json::Map::new();

    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for p in mesh.positions {
        for i in 0..3 {
            lo[i] = lo[i].min(p[i]);
            hi[i] = hi[i].max(p[i]);
        }
    }
    let v = bin.push(bytemuck::cast_slice(mesh.positions), Some(34962));
    accessors.push(json!({"bufferView": v, "componentType": 5126, "count": mesh.positions.len(), "type": "VEC3", "min": lo, "max": hi}));
    attributes.insert("POSITION".into(), json!(accessors.len() - 1));
    if let Some(n) = mesh.normals {
        let v = bin.push(bytemuck::cast_slice(n), Some(34962));
        accessors.push(json!({"bufferView": v, "componentType": 5126, "count": n.len(), "type": "VEC3"}));
        attributes.insert("NORMAL".into(), json!(accessors.len() - 1));
    }
    if let Some(uv) = mesh.uvs {
        let v = bin.push(bytemuck::cast_slice(uv), Some(34962));
        accessors.push(json!({"bufferView": v, "componentType": 5126, "count": uv.len(), "type": "VEC2"}));
        attributes.insert("TEXCOORD_0".into(), json!(accessors.len() - 1));
    }
    if let Some(t) = mesh.tangents {
        let v = bin.push(bytemuck::cast_slice(t), Some(34962));
        accessors.push(json!({"bufferView": v, "componentType": 5126, "count": t.len(), "type": "VEC4"}));
        attributes.insert("TANGENT".into(), json!(accessors.len() - 1));
    }
    let v = bin.push(bytemuck::cast_slice(mesh.indices), Some(34963));
    accessors.push(json!({"bufferView": v, "componentType": 5125, "count": mesh.indices.len(), "type": "SCALAR"}));
    let index_accessor = accessors.len() - 1;

    let mut images = Vec::new();
    let mut textures = Vec::new();
    let mut pbr = json!({"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 1.0, "roughnessFactor": 1.0});
    let mut texture = |png: &[u8], bin: &mut Bin| {
        let v = bin.push(png, None);
        images.push(json!({"bufferView": v, "mimeType": "image/png"}));
        textures.push(json!({"source": images.len() - 1, "sampler": 0}));
        json!({"index": textures.len() - 1})
    };
    if mesh.metallic_roughness_png.is_none() {
        pbr["metallicFactor"] = json!(0.0);
    }
    if let Some((color, metallic, roughness)) = mesh.factors {
        pbr = json!({"baseColorFactor": color, "metallicFactor": metallic, "roughnessFactor": roughness});
    }
    if let Some(png) = &mesh.base_color_png {
        pbr["baseColorTexture"] = texture(png, &mut bin);
    }
    let mut material = json!({"name": "material", "doubleSided": mesh.double_sided});
    if let Some(png) = &mesh.metallic_roughness_png {
        let t = texture(png, &mut bin);
        if mesh.occlusion {
            material["occlusionTexture"] = t.clone();
        }
        pbr["metallicRoughnessTexture"] = t;
    }
    if let Some(png) = &mesh.normal_png {
        material["normalTexture"] = texture(png, &mut bin);
    }
    material["pbrMetallicRoughness"] = pbr;
    material["alphaMode"] = json!(if mesh.alpha_blend { "BLEND" } else { "OPAQUE" });

    while !bin.data.len().is_multiple_of(4) {
        bin.data.push(0);
    }
    let mut doc = json!({
        "asset": {"version": "2.0", "generator": "trellis-rs"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": attributes, "indices": index_accessor, "material": 0}]}],
        "materials": [material],
        "accessors": accessors,
        "bufferViews": bin.views,
        "buffers": [{"byteLength": bin.data.len()}],
    });
    if mesh.quads {
        doc["meshes"][0]["extras"] = json!({ "quads": true });
    }
    if !images.is_empty() {
        doc["images"] = json!(images);
        doc["textures"] = json!(textures);
        doc["samplers"] = json!([{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}]);
    }
    write_chunks(&doc, &bin.data, path)?;
    Ok(())
}

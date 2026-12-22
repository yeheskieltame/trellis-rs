//! Minimal binary glTF 2.0 writer for one textured PBR mesh.

use std::io::Write;
use std::path::Path;

use serde_json::json;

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
    if !images.is_empty() {
        doc["images"] = json!(images);
        doc["textures"] = json!(textures);
        doc["samplers"] = json!([{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}]);
    }
    let mut js = serde_json::to_vec(&doc)?;
    while js.len() % 4 != 0 {
        js.push(b' ');
    }
    let total = 12 + 8 + js.len() + 8 + bin.data.len();
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    f.write_all(b"glTF")?;
    f.write_all(&2u32.to_le_bytes())?;
    f.write_all(&(total as u32).to_le_bytes())?;
    f.write_all(&(js.len() as u32).to_le_bytes())?;
    f.write_all(b"JSON")?;
    f.write_all(&js)?;
    f.write_all(&(bin.data.len() as u32).to_le_bytes())?;
    f.write_all(b"BIN\0")?;
    f.write_all(&bin.data)?;
    Ok(())
}

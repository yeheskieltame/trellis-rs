//! Shared mesh types.

/// An indexed triangle mesh in TRELLIS world space (Z-up, inside `[-0.5, 0.5]^3`).
#[derive(Clone, Default, Debug)]
pub struct Mesh {
    pub vertices: Vec<[f32; 3]>,
    pub faces: Vec<[u32; 3]>,
}

impl Mesh {
    pub fn new(vertices: Vec<[f32; 3]>, faces: Vec<[u32; 3]>) -> Self {
        Self { vertices, faces }
    }

    pub fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        self.vertices.iter().fold(([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]), |(lo, hi), p| {
            (std::array::from_fn(|k| lo[k].min(p[k])), std::array::from_fn(|k| hi[k].max(p[k])))
        })
    }
}

/// A mesh split along UV seams, ready for texturing.
#[derive(Clone, Default, Debug)]
pub struct UvMesh {
    pub vertices: Vec<[f32; 3]>,
    pub faces: Vec<[u32; 3]>,
    /// One UV per vertex, in `[0, 1]`. Texture row 0 corresponds to `v` near 0.
    pub uvs: Vec<[f32; 2]>,
    /// Unit vertex normals (computed on the unsplit mesh, so they are continuous across seams).
    pub normals: Vec<[f32; 3]>,
    /// Index of each vertex in the unsplit mesh it came from.
    pub vmap: Vec<u32>,
}

/// Baked PBR textures, `size x size`, row 0 at `v` near 0.
pub struct Textures {
    pub size: u32,
    /// RGBA8: base colour + alpha.
    pub base_color: Vec<u8>,
    /// RGB8 glTF metallic-roughness: R = 0, G = roughness, B = metallic.
    pub metallic_roughness: Vec<u8>,
}

pub fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

pub fn scale(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

pub fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

pub fn norm(a: [f32; 3]) -> f32 {
    dot(a, a).sqrt()
}

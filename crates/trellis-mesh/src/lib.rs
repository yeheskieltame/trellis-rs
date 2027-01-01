//! Mesh side of TRELLIS.2: dual-grid mesh extraction, cleanup, remeshing,
//! simplification, UV unwrap, PBR texture baking and GLB export.
//! Follows `o_voxel.postprocess.to_glb` (see `docs/spec-mesh-postprocess.md`).

pub mod asset;
pub mod bake;
pub mod bvh;
pub mod carve;
pub mod clean;
pub mod edit;
pub mod extract;
pub mod glb;
pub mod hidden;
pub mod holes;
pub mod inpaint;
pub mod mesh;
pub mod model;
pub mod paint;
pub mod preview;
pub mod quads;
pub mod remesh;
pub mod rig;
pub mod sculpt;
pub mod simplify;
pub mod transfer;
pub mod uv;
pub mod voxels;

use std::path::Path;
use std::time::Instant;

pub use mesh::{Mesh, Textures, UvMesh};
pub use voxels::VoxelOutput;

/// Holes with a perimeter below this (world units) are filled.
pub const MAX_HOLE_PERIMETER: f32 = 3e-2;

#[derive(Debug, Clone)]
pub struct ExportOptions {
    pub target_faces: usize,
    pub texture_size: u32,
    /// Narrow-band dual-contouring remesh (the original's `remesh=True`).
    pub remesh: bool,
    pub remesh_band: f32,
    /// Close pits and slits narrower than twice this many cells of the grid (only with `remesh`).
    pub close: Option<f32>,
    /// Keep polygons that can never be seen from outside (the original does).
    pub keep_hidden: bool,
    /// Bake the detail lost in simplification into a normal map.
    pub normal_map: bool,
    /// Bake ambient occlusion.
    pub occlusion: bool,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            target_faces: 1_000_000,
            texture_size: 4096,
            remesh: true,
            remesh_band: 1.0,
            close: None,
            keep_hidden: false,
            normal_map: false,
            occlusion: false,
        }
    }
}

/// What `export_glb` produced.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct ExportStats {
    pub vertices: usize,
    pub faces: usize,
    pub texture_size: u32,
    pub glb_bytes: u64,
    /// Seconds per step, in execution order.
    pub timings_s: Vec<(String, f32)>,
}

thread_local! {
    static TIMINGS: std::cell::RefCell<Vec<(String, f32)>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn timed<T>(label: &str, f: impl FnOnce() -> T) -> T {
    let t0 = Instant::now();
    let out = f();
    let secs = t0.elapsed().as_secs_f32();
    tracing::info!("{label}: {secs:.2}s");
    TIMINGS.with(|t| t.borrow_mut().push((label.to_string(), secs)));
    out
}

/// The raw decoded mesh with small holes filled (`decode_latent`).
pub fn decoded_mesh(raw: &VoxelOutput) -> Mesh {
    let mut m = timed("dual grid to mesh", || extract::dual_grid_to_mesh(raw));
    let n = timed("fill holes", || holes::fill_holes(&mut m, MAX_HOLE_PERIMETER));
    tracing::info!("raw mesh: {} vertices, {} faces, {n} holes filled", m.vertices.len(), m.faces.len());
    m
}

/// glTF is Y-up: `(x, y, z) -> (x, z, -y)`.
fn to_y_up(v: [f32; 3]) -> [f32; 3] {
    [v[0], v[2], -v[1]]
}

pub fn export_glb(raw: &VoxelOutput, opts: &ExportOptions, path: &Path) -> anyhow::Result<ExportStats> {
    TIMINGS.with(|t| t.borrow_mut().clear());
    let mut original = decoded_mesh(raw);
    timed("fill holes (to_glb)", || holes::fill_holes(&mut original, MAX_HOLE_PERIMETER));
    let bvh = timed("build BVH", || bvh::Bvh::new(&original));

    let mut mesh = if opts.remesh {
        let (res, band) = (raw.resolution as u32, opts.remesh_band);
        let m = timed("remesh", || match opts.close {
            Some(gap) => remesh::remesh_closed(&bvh, res, band, gap),
            None => remesh::remesh_dual_contour(&original, &bvh, res, band),
        });
        tracing::info!("remeshed: {} vertices, {} faces", m.vertices.len(), m.faces.len());
        m
    } else {
        original.clone()
    };
    if !opts.keep_hidden {
        // Visibility is judged on a lighter version of the mesh itself: it is faster than on the
        // full one, and the remesh has already closed the slits of the raw surface.
        timed("simplify (rough)", || simplify::simplify_with(&mut mesh, opts.target_faces.saturating_mul(3), true));
        let own = timed("build BVH (rough)", || bvh::Bvh::new(&mesh));
        let n = timed("remove hidden faces", || hidden::remove_hidden(&mut mesh, &own, 1e-5, !opts.remesh));
        tracing::info!("removed {n} hidden faces, {} left", mesh.faces.len());
    }
    timed("simplify", || simplify::simplify_with(&mut mesh, opts.target_faces, !opts.keep_hidden));
    tracing::info!("simplified: {} vertices, {} faces", mesh.vertices.len(), mesh.faces.len());

    let mut uv = timed("uv unwrap", || uv::unwrap_for(&mesh, opts.texture_size));
    let tex = timed("bake textures", || bake::bake(&uv, &original, &bvh, raw, opts.texture_size));

    let mut maps =
        transfer::Maps { size: tex.size, base_color: Some(tex.base_color), orm: Some(tex.metallic_roughness), ..Default::default() };
    let mut tangents = Vec::new();
    if opts.normal_map || opts.occlusion {
        tangents = transfer::tangents(&uv.vertices, &uv.normals, &uv.uvs, &uv.faces);
        let source = model::Model::from_mesh(original);
        let source = transfer::Source::new(&source, &bvh, false);
        let bake = transfer::BakeOptions { size: opts.texture_size, color: false, normal: opts.normal_map, occlusion: opts.occlusion };
        let detail = transfer::bake(&uv, &tangents, &source, &bake);
        maps.normal = detail.normal;
        if let (Some(orm), Some(ao)) = (&mut maps.orm, &detail.orm) {
            orm.as_chunks_mut::<3>().0.iter_mut().zip(ao.as_chunks::<3>().0).for_each(|(o, a)| o[0] = a[0]);
            maps.has_occlusion = true;
        }
    }
    let to_y_up = if raw.y_up { |v| v } else { to_y_up };
    uv.vertices.iter_mut().chain(uv.normals.iter_mut()).for_each(|v| *v = to_y_up(*v));
    for t in &mut tangents {
        let v = to_y_up([t[0], t[1], t[2]]);
        *t = [v[0], v[1], v[2], t[3]];
    }
    let asset = asset::Asset {
        mesh: uv,
        tangents,
        maps,
        factors: ([1.0; 4], 1.0, 1.0),
        double_sided: !opts.remesh,
        alpha_blend: false,
        quads: false,
    };
    timed("write file", || asset.save(path))?;
    let uv = &asset.mesh;
    Ok(ExportStats {
        vertices: uv.vertices.len(),
        faces: uv.faces.len(),
        texture_size: opts.texture_size,
        glb_bytes: std::fs::metadata(path)?.len(),
        timings_s: TIMINGS.with(|t| t.take()),
    })
}

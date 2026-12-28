//! Editing of finished models: repair, polygon budget, smoothing, remeshing, symmetry, placement,
//! and re-baking of the look onto the new mesh.
//!
//! Geometry is edited without UVs. Whenever it changes, the result is unwrapped again and colour,
//! PBR maps and surface detail are baked from the untouched source.

use std::path::Path;

use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};

use crate::asset::Asset;
use crate::bvh::Bvh;
use crate::clean::{self, Report};
use crate::mesh::{cross, dot, norm, scale, sub, Mesh, UvMesh};
use crate::model::Model;
use crate::quads::{Quads, Quality};
use crate::transfer::{self, BakeOptions, Maps, Source};
use crate::{hidden, holes, remesh, simplify, timed, uv};

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EditOptions {
    /// Weld, drop broken and duplicate faces, remove dust, fix winding.
    pub clean: bool,
    /// Parts with less than this share of the surface are dust (only with `clean`).
    pub min_part: f64,
    /// Keep only the N largest parts, counted after a remesh.
    pub keep_parts: Option<usize>,
    /// Remove polygons that cannot be seen from outside.
    pub remove_hidden: bool,
    /// Close holes with a perimeter up to this share of the model's size.
    pub fill_holes: Option<f32>,
    /// Rebuild the surface as one closed skin on a grid of this many cells (32, 64, ... 1024).
    pub remesh: Option<u32>,
    /// Smoothing passes.
    pub smooth: usize,
    /// Mirror one half onto the other: `x`, `y`, `z` keep the positive side, `-x`, ... the negative.
    pub mirror: Option<String>,
    /// Target triangle count.
    pub faces: Option<usize>,
    /// Rebuild the surface from about this many quads instead (`edit_with`).
    pub quads: Option<usize>,
    /// Each level of detail has half the faces of the one before; this many extra files.
    pub lods: usize,
    /// Edges sharper than this many degrees are shaded hard. 180 shades everything smooth.
    pub smooth_angle: f32,
    /// Bake lost surface detail into a normal map.
    pub normal_map: bool,
    /// Bake ambient occlusion.
    pub occlusion: bool,
    /// Texture size; the source's own (or 2048) if not given.
    pub texture_size: Option<u32>,
    /// Scale so the longest side has this length (metres in glTF).
    pub size: Option<f32>,
    /// Put the origin at the centre of the base.
    pub ground: bool,
}

impl Default for EditOptions {
    fn default() -> Self {
        Self {
            clean: true,
            min_part: 1e-4,
            keep_parts: None,
            remove_hidden: false,
            fill_holes: None,
            remesh: None,
            smooth: 0,
            mirror: None,
            faces: None,
            quads: None,
            lods: 0,
            smooth_angle: 180.0,
            normal_map: false,
            occlusion: false,
            texture_size: None,
            size: None,
            ground: false,
        }
    }
}

impl EditOptions {
    pub fn validate(&self) -> Result<()> {
        if let Some(r) = self.remesh {
            ensure!(r.is_power_of_two() && (32..=1024).contains(&r), "remesh must be 32, 64, 128, 256, 512 or 1024");
        }
        if let Some(t) = self.texture_size {
            ensure!((64..=8192).contains(&t), "texture size must be between 64 and 8192");
        }
        if let Some(m) = &self.mirror {
            ensure!(parse_axis(m).is_some(), "mirror must be x, y, z, -x, -y or -z");
        }
        if let Some(s) = self.size {
            ensure!(s.is_finite() && s > 0.0, "size must be above 0");
        }
        if let Some(h) = self.fill_holes {
            ensure!(h.is_finite() && h > 0.0, "fill_holes must be above 0");
        }
        ensure!(self.faces != Some(0) && self.keep_parts != Some(0), "faces and keep_parts must be above 0");
        ensure!(self.quads.is_none_or(|q| (100..=20_000).contains(&q)), "quads must be between 100 and 20000");
        ensure!(self.quads.is_none() || self.faces.is_none(), "give faces or quads, not both");
        ensure!(self.lods <= 8, "at most 8 levels of detail");
        ensure!((0.0..=180.0).contains(&self.smooth_angle), "smooth angle must be between 0 and 180");
        ensure!((0.0..1.0).contains(&self.min_part), "min_part must be between 0 and 1");
        Ok(())
    }
}

fn parse_axis(s: &str) -> Option<(usize, bool)> {
    let (positive, s) = s.strip_prefix('-').map_or((true, s.strip_prefix('+').unwrap_or(s)), |r| (false, r));
    ["x", "y", "z"].iter().position(|a| a.eq_ignore_ascii_case(s)).map(|i| (i, positive))
}

/// One thing the edit did, for the report.
#[derive(Debug, Clone, Serialize)]
pub struct Step {
    pub step: &'static str,
    /// Elements removed, added or changed.
    pub count: usize,
    /// Triangles afterwards.
    pub faces: usize,
}

pub struct Edited {
    /// The result first, then its levels of detail.
    pub assets: Vec<Asset>,
    pub steps: Vec<Step>,
    pub after: Report,
    /// Of each asset, when quads were asked for.
    pub quads: Vec<Quality>,
}

/// Lays out about so many quads over a closed mesh. Needs a tool this crate does not have.
pub type Retopo<'a> = &'a dyn Fn(&Mesh, usize) -> Result<Quads>;

/// Maps the model into the unit cube around the origin, where all thresholds are defined.
struct Fit {
    center: [f32; 3],
    extent: f32,
}

impl Fit {
    fn of(mesh: &Mesh) -> Self {
        let (lo, hi) = mesh.bounds();
        Fit {
            center: std::array::from_fn(|k| 0.5 * (lo[k] + hi[k])),
            extent: (0..3).map(|k| hi[k] - lo[k]).fold(0.0, f32::max).max(f32::MIN_POSITIVE),
        }
    }

    fn apply(&self, mesh: &mut Mesh) {
        mesh.vertices.iter_mut().for_each(|p| *p = scale(sub(*p, self.center), 1.0 / self.extent));
    }
}

/// [`edit_with`] everything but quads.
pub fn edit(source: Model, opts: &EditOptions) -> Result<Edited> {
    edit_with(source, opts, &|_, _| anyhow::bail!("quads need a tool to lay them out"))
}

/// Runs the steps in a fixed order that suits them, whatever order they were asked for.
pub fn edit_with(mut source: Model, opts: &EditOptions, retopo: Retopo) -> Result<Edited> {
    opts.validate()?;
    let fit = Fit::of(&source.mesh);
    fit.apply(&mut source.mesh);
    let has_uv_detail = source.has_textures() || source.materials.len() > 1;
    // Without a texture there is nothing to lose, and normals in the file may be wrong.
    let source_bvh = timed("build BVH", || Bvh::new(&source.mesh));

    const LIFT: f32 = 1e-5;
    let mut steps = Vec::new();
    let mut mesh = source.mesh.clone();
    let mut log = |step, count, mesh: &Mesh| steps.push(Step { step, count, faces: mesh.faces.len() });

    let n = timed("weld", || clean::weld(&mut mesh, if opts.clean { 1e-6 } else { 0.0 }));
    if opts.clean {
        log("weld", n, &mesh);
        let n = timed("remove bad faces", || clean::remove_bad_faces(&mut mesh));
        log("bad_faces", n, &mesh);
    }
    if opts.clean || opts.keep_parts.is_some() {
        let min = if opts.clean { opts.min_part } else { 0.0 };
        // A remesh joins parts that touch, so it decides what the largest ones are.
        let most = opts.keep_parts.filter(|_| opts.remesh.is_none()).unwrap_or(usize::MAX);
        let n = timed("remove small parts", || clean::remove_small_parts(&mut mesh, min, most));
        log("small_parts", n, &mesh);
    }
    if opts.remove_hidden {
        let n = timed("remove hidden faces", || hidden::remove_hidden(&mut mesh, &source_bvh, LIFT, true));
        log("hidden_faces", n, &mesh);
    }
    let mut oriented = true;
    if opts.clean {
        let n = clean::split_non_manifold(&mut mesh);
        log("non_manifold_vertices", n, &mesh);
        let n = timed("fix winding", || clean::fix_winding(&mut mesh, &source_bvh, LIFT));
        oriented = n == 0;
        log("winding", n, &mesh);
    }
    if let Some(share) = opts.fill_holes {
        let n = timed("fill holes", || holes::fill_holes(&mut mesh, share));
        // The fan's direction follows the edge order, not the surface.
        clean::fix_winding(&mut mesh, &source_bvh, LIFT);
        log("holes_filled", n, &mesh);
    }
    // Quads need a closed surface to flow over.
    let open = opts.quads.is_some() && opts.remesh.is_none() && !clean::report(&mesh).watertight;
    if let Some(res) = opts.remesh.or(open.then_some(256)) {
        mesh = timed("remesh", || closed_remesh(&mesh, res));
        if opts.clean || opts.keep_parts.is_some() {
            // The grid leaves specks where it just misses a thin spot.
            let min = if opts.clean { opts.min_part } else { 0.0 };
            clean::remove_small_parts(&mut mesh, min, opts.keep_parts.unwrap_or(usize::MAX));
        }
        log("remesh", 1, &mesh);
    }
    if opts.smooth > 0 {
        timed("smooth", || clean::smooth(&mut mesh, opts.smooth));
        log("smooth", opts.smooth, &mesh);
    }
    if let Some((axis, positive)) = opts.mirror.as_deref().and_then(parse_axis) {
        timed("mirror", || clean::mirror(&mut mesh, axis, 0.0, positive));
        log("mirror", 1, &mesh);
    }
    ensure!(!mesh.faces.is_empty(), "nothing is left of the model after these steps");

    let size = opts.texture_size.unwrap_or_else(|| match source.texture_size() {
        0 => 2048,
        s => s.next_power_of_two().clamp(256, 4096),
    });
    // A mirrored half has no counterpart on the other side of an asymmetric source.
    if let Some((axis, positive)) = opts.mirror.as_deref().and_then(parse_axis) {
        source = mirrored_source(source, axis, positive);
    }
    let source_bvh = if opts.mirror.is_some() { Bvh::new(&source.mesh) } else { source_bvh };
    let src = Source::new(&source, &source_bvh, oriented);
    let bake = BakeOptions { size, color: has_uv_detail, normal: opts.normal_map, occlusion: opts.occlusion };

    let mut assets = Vec::new();
    if let Some(n) = opts.quads {
        let bvh = Bvh::new(&mesh);
        let mut quality = Vec::new();
        for level in 0..=opts.lods {
            let mut quads = timed("lay out quads", || retopo(&mesh, (n >> level).max(100)))?;
            timed("straighten quads", || {
                quads.close();
                quads.straighten(&mesh, &bvh, 12);
            });
            let flat = quads.triangles();
            if level == 0 {
                log("quads", quads.faces.len(), &flat);
            }
            let bake = BakeOptions { size: (size >> level).max(size.min(256)), ..bake };
            assets.push(finish(&flat, &source, &src, &bake, opts, &fit));
            quality.push(quads.quality());
        }
        return Ok(edited(assets, steps, quality));
    }
    let mut target = opts.faces;
    for level in 0..=opts.lods {
        if let Some(t) = target {
            let before = mesh.faces.len();
            timed("simplify", || simplify::simplify_with(&mut mesh, t, true));
            if level == 0 {
                log("simplify", before - mesh.faces.len(), &mesh);
            }
        }
        if opts.clean || target.is_some() {
            // Closing adds a few faces; the budget is a limit, so make room for them.
            for _ in 0..4 {
                if !timed("make watertight", || clean::make_watertight(&mut mesh)) {
                    clean::remove_bad_faces(&mut mesh);
                }
                let over = mesh.faces.len().saturating_sub(target.unwrap_or(usize::MAX));
                if over == 0 {
                    break;
                }
                let room = (mesh.faces.len() - over).saturating_sub(2 * over).max(4);
                simplify::simplify_with(&mut mesh, room, true);
            }
        }
        target = Some((mesh.faces.len() / 2).max(4));
        // Half the triangles are seen from twice as far, where half the texture does.
        let bake = BakeOptions { size: (size >> level).max(size.min(256)), ..bake };
        assets.push(finish(&mesh, &source, &src, &bake, opts, &fit));
    }
    Ok(edited(assets, steps, Vec::new()))
}

fn edited(assets: Vec<Asset>, steps: Vec<Step>, quads: Vec<Quality>) -> Edited {
    let m = &assets[0].mesh;
    let after = clean::report(&Mesh::new(m.vertices.clone(), m.faces.clone()));
    Edited { assets, steps, after, quads }
}

/// UVs, normals, textures and final placement for one mesh.
fn finish(mesh: &Mesh, source: &Model, src: &Source, bake: &BakeOptions, opts: &EditOptions, fit: &Fit) -> Asset {
    let needs_uv = bake.color || bake.normal || bake.occlusion;
    let mut m = if needs_uv {
        let mut m = timed("uv unwrap", || uv::unwrap_with(mesh, bake.size, opts.quads.is_some()));
        hard_edges(&mut m, opts.smooth_angle);
        m
    } else {
        let mut m = UvMesh {
            vertices: mesh.vertices.clone(),
            faces: mesh.faces.clone(),
            normals: transfer::smooth_normals(mesh),
            ..Default::default()
        };
        hard_edges(&mut m, opts.smooth_angle);
        m
    };
    let tangents = if bake.normal { transfer::tangents(&m.vertices, &m.normals, &m.uvs, &m.faces) } else { Vec::new() };
    let maps = if needs_uv { transfer::bake(&m, &tangents, src, bake) } else { Maps::default() };

    let (lo, hi) = mesh.bounds();
    let extent = (0..3).map(|k| hi[k] - lo[k]).fold(0.0, f32::max).max(f32::MIN_POSITIVE);
    let s = opts.size.map_or(fit.extent, |s| s / extent);
    let shift = if opts.ground {
        [-0.5 * (lo[0] + hi[0]) * s, -lo[1] * s, -0.5 * (lo[2] + hi[2]) * s]
    } else if opts.size.is_some() {
        scale(fit.center, s / fit.extent)
    } else {
        fit.center
    };
    m.vertices.iter_mut().for_each(|p| *p = std::array::from_fn(|k| p[k] * s + shift[k]));
    let mat = &source.materials[0];
    Asset {
        mesh: m,
        tangents,
        maps,
        factors: (mat.base_color, mat.metallic, mat.roughness),
        double_sided: source.materials.iter().any(|m| m.double_sided),
        alpha_blend: source.materials.iter().any(|m| m.alpha_mode == "BLEND"),
        quads: opts.quads.is_some(),
    }
}

/// Closed, outward facing remesh without the inner skin the distance field also produces.
fn closed_remesh(mesh: &Mesh, res: u32) -> Mesh {
    let bvh = Bvh::new(mesh);
    let mut out = remesh::remesh_dual_contour(mesh, &bvh, res, 1.0);
    clean::split_non_manifold(&mut out);
    // A skin around an inner cavity points into it, so it encloses negative volume.
    let (of_face, n) = clean::parts(&out);
    let mut volume = vec![0f64; n];
    for (f, &p) in out.faces.iter().zip(&of_face) {
        let [a, b, c] = f.map(|i| out.vertices[i as usize]);
        volume[p as usize] += dot(a, cross(b, c)) as f64;
    }
    let mut parts = of_face.iter();
    out.faces.retain(|_| volume[*parts.next().unwrap() as usize] > 0.0);
    clean::drop_unused_vertices(&mut out);
    // Take back the one-cell offset of the distance field; 0.9 as in the original, which keeps
    // creases from folding over.
    let hits = bvh.closest_many(&out.vertices);
    for (p, h) in out.vertices.iter_mut().zip(&hits) {
        let v = mesh.faces[h.face as usize].map(|i| mesh.vertices[i as usize]);
        *p = std::array::from_fn(|k| {
            let q = v[0][k] * h.uvw[0] + v[1][k] * h.uvw[1] + v[2][k] * h.uvw[2];
            p[k] + 0.9 * (q - p[k])
        });
    }
    out
}

/// The kept half of the source plus its mirror image, so baking finds the right texture on both.
fn mirrored_source(mut m: Model, axis: usize, positive: bool) -> Model {
    let keep: Vec<bool> = m
        .mesh
        .faces
        .iter()
        .map(|f| {
            f.iter().any(|&v| {
                let x = m.mesh.vertices[v as usize][axis];
                if positive {
                    x >= 0.0
                } else {
                    x <= 0.0
                }
            })
        })
        .collect();
    let mut it = keep.iter();
    m.mesh.faces.retain(|_| *it.next().unwrap());
    let mut it = keep.iter();
    m.face_material.retain(|_| *it.next().unwrap());
    let n = m.mesh.vertices.len() as u32;
    let flip = |v: &[f32; 3]| {
        let mut v = *v;
        v[axis] = -v[axis];
        v
    };
    let v: Vec<_> = m.mesh.vertices.iter().map(flip).collect();
    m.mesh.vertices.extend(v);
    let v: Vec<_> = m.normals.iter().map(flip).collect();
    m.normals.extend(v);
    m.uvs.extend_from_within(..);
    let f: Vec<_> = m.mesh.faces.iter().map(|f| [f[0] + n, f[2] + n, f[1] + n]).collect();
    m.mesh.faces.extend(f);
    m.face_material.extend_from_within(..);
    m
}

/// Splits vertices so that edges sharper than `angle` degrees get a hard shading break.
pub(crate) fn hard_edges(m: &mut UvMesh, angle: f32) {
    if angle >= 180.0 {
        return;
    }
    let limit = angle.to_radians().cos();
    let area: Vec<[f32; 3]> = m
        .faces
        .iter()
        .map(|f| {
            let [a, b, c] = f.map(|i| m.vertices[i as usize]);
            cross(sub(b, a), sub(c, a))
        })
        .collect();
    let unit = |n: [f32; 3]| scale(n, 1.0 / norm(n).max(1e-30));
    let key = |v: u32| m.vertices[v as usize].map(|x| (x + 0.0).to_bits());
    let mut around: rustc_hash::FxHashMap<[u32; 3], Vec<u32>> = Default::default();
    for (i, f) in m.faces.iter().enumerate() {
        for &v in f {
            around.entry(key(v)).or_default().push(i as u32);
        }
    }
    let mut out = UvMesh::default();
    let mut seen: rustc_hash::FxHashMap<(u32, [i32; 3]), u32> = Default::default();
    for (i, f) in m.faces.iter().enumerate() {
        let own = unit(area[i]);
        let t = f.map(|v| {
            let sum = around[&key(v)]
                .iter()
                .filter(|&&g| dot(own, unit(area[g as usize])) >= limit)
                .fold([0.0; 3], |s, &g| crate::mesh::add(s, area[g as usize]));
            let n = unit(sum);
            *seen.entry((v, n.map(|x| (x * 1024.0).round() as i32))).or_insert_with(|| {
                out.vertices.push(m.vertices[v as usize]);
                out.normals.push(n);
                if let Some(uv) = m.uvs.get(v as usize) {
                    out.uvs.push(*uv);
                }
                out.vmap.push(m.vmap.get(v as usize).copied().unwrap_or(v));
                out.vertices.len() as u32 - 1
            })
        });
        out.faces.push(t);
    }
    *m = out;
}

/// `dir/name.glb` -> `dir/name_lod1.glb`.
pub fn lod_path(path: &Path, level: usize) -> std::path::PathBuf {
    if level == 0 {
        return path.to_path_buf();
    }
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
    let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("glb");
    path.with_file_name(format!("{stem}_lod{level}.{ext}"))
}

/// Everything `trellis inspect` says about a file.
#[derive(Debug, Clone, Serialize)]
pub struct Inspection {
    pub mesh: Report,
    /// Triangles that can never be seen from outside.
    pub hidden_faces: usize,
    /// Size of the bounding box in file units (metres in glTF).
    pub size: [f32; 3],
    pub materials: usize,
    pub textures: bool,
    pub texture_size: u32,
    /// The file holds quads (written by `edit --quads`); `mesh.faces` counts their triangles.
    pub quads: bool,
    pub has_uvs: bool,
    /// Share of the texture covered by the UVs, and the part of it used more than once.
    pub uv_coverage: Option<f32>,
    pub uv_overlap: Option<f32>,
    /// The model has bones. `edit` and `pack` work on the resting shape without them.
    pub skeleton: bool,
    /// Names of the animations.
    pub clips: Vec<String>,
    pub not_supported: Vec<String>,
    /// What is worth fixing, with the option that fixes it.
    pub advice: Vec<String>,
}

pub fn inspect(mut m: Model) -> Inspection {
    let (lo, hi) = m.bounds();
    let mut r = clean::report(&m.mesh);
    Fit::of(&m.mesh).apply(&mut m.mesh);
    let bvh = Bvh::new(&m.mesh);
    let mut welded = m.mesh.clone();
    clean::weld(&mut welded, 0.0);
    let hidden_faces = hidden::remove_hidden(&mut welded, &bvh, 1e-5, true);
    let (mut uv_coverage, mut uv_overlap) = (None, None);
    if !m.uvs.is_empty() {
        let (cover, overlap) = uv_usage(&m);
        uv_coverage = Some(cover);
        uv_overlap = Some(overlap);
    }
    let mut advice = Vec::new();
    let mut tip = |when: bool, text: String| {
        if when {
            advice.push(text);
        }
    };
    let share = |n: usize| 100.0 * n as f32 / r.faces.max(1) as f32;
    // Moving limbs bring hidden faces to light.
    tip(
        hidden_faces * 100 > r.faces && !m.skinned,
        format!(
            "{hidden_faces} triangles ({:.0}%) are never visible: --remove-hidden (not for a figure that will move, nor for printing)",
            share(hidden_faces)
        ),
    );
    tip(
        r.degenerate_faces + r.duplicate_faces > 0,
        format!("{} broken and {} duplicate triangles: fixed by the default cleanup", r.degenerate_faces, r.duplicate_faces),
    );
    tip(
        r.flipped_edges > 0,
        format!("{} edges where neighbouring faces point opposite ways: fixed by the default cleanup", r.flipped_edges),
    );
    tip(
        r.non_manifold_edges > 0,
        format!(
            "{} edges shared by more than two faces: fixed by the default cleanup, or --remesh 256 for a closed skin",
            r.non_manifold_edges
        ),
    );
    tip(
        r.holes > 0,
        format!("{} holes ({} open edges): --fill-holes 0.1 for small ones, --remesh 256 for a closed skin", r.holes, r.open_edges),
    );
    tip(r.parts > 50, format!("{} separate parts, probably dust: --min-part 0.001 or --keep-parts N", r.parts));
    tip(r.faces > 200_000, format!("{} triangles is heavy for real-time use: --faces 20000 --normal-map keeps the look", r.faces));
    tip(
        uv_overlap.is_some_and(|o| o > 0.01),
        "UVs overlap: anything baked (normals, occlusion, light) will smear; any edit makes new UVs".into(),
    );
    tip(m.uvs.is_empty() && m.has_textures(), "textures without UVs".into());
    if let Some(v) = r.volume {
        tip(v < 0.0, "the surface is inside out: fixed by the default cleanup".into());
        r.volume = Some(v.abs());
    }
    Inspection {
        mesh: r,
        hidden_faces,
        size: sub(hi, lo),
        materials: m.materials.len(),
        textures: m.has_textures(),
        texture_size: m.texture_size(),
        quads: m.quads,
        has_uvs: !m.uvs.is_empty(),
        uv_coverage,
        uv_overlap,
        skeleton: m.skinned,
        clips: m.clips,
        not_supported: m.dropped,
        advice,
    }
}

/// Coverage and overlap of the UV layout, from the summed triangle area against the covered texels.
fn uv_usage(m: &Model) -> (f32, f32) {
    const N: usize = 2048;
    let wrapped = m.uvs.iter().flatten().any(|x| !(-1e-4..=1.0001).contains(x));
    let raster = crate::bake::rasterize(&m.uvs, &m.mesh.faces, N);
    let covered = raster.face.iter().filter(|&&f| f != crate::bake::EMPTY).count() as f32 / (N * N) as f32;
    let area: f64 = m
        .mesh
        .faces
        .iter()
        .map(|f| {
            let [a, b, c] = f.map(|i| m.uvs[i as usize]);
            0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).abs() as f64
        })
        .sum();
    if wrapped {
        // Tiled textures repeat on purpose; overlap says nothing there.
        return (covered, 0.0);
    }
    (covered, (1.0 - covered as f64 / area.max(1e-12)).max(0.0) as f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bvh::tests::icosphere;
    use crate::model::Material;
    use std::sync::Arc;

    /// Sphere with spherical UVs-free colours: two materials split at x = 0, plus a hidden inner ball.
    fn two_tone() -> Model {
        let mut mesh = icosphere(4, 0.8);
        let inner = icosphere(3, 0.3);
        let b = mesh.vertices.len() as u32;
        mesh.vertices.extend(inner.vertices);
        mesh.faces.extend(inner.faces.iter().map(|f| f.map(|v| v + b)));
        for p in &mut mesh.vertices {
            p[0] += 5.0;
        }
        let face_material = mesh.faces.iter().map(|f| (mesh.vertices[f[0] as usize][0] > 5.0) as u32).collect();
        let m = |c| Material { base_color: c, roughness: 0.25, ..Default::default() };
        Model { mesh, face_material, materials: vec![m([1.0, 0.0, 0.0, 1.0]), m([0.0, 0.0, 1.0, 1.0])], ..Default::default() }
    }

    #[test]
    fn full_edit_keeps_place_colour_and_budget() {
        let opts = EditOptions {
            remove_hidden: true,
            faces: Some(600),
            normal_map: true,
            occlusion: true,
            lods: 2,
            texture_size: Some(256),
            ..Default::default()
        };
        let out = edit(two_tone(), &opts).unwrap();
        assert_eq!(out.assets.len(), 3);
        let faces: Vec<usize> = out.assets.iter().map(|a| a.mesh.faces.len()).collect();
        assert!(faces[0] <= 600 && faces[0] > 590 && faces[1] <= 300 && faces[2] <= 150, "{faces:?}");
        assert!(out.after.watertight && out.after.parts == 1, "{:?}", out.after);
        let a = &out.assets[0];
        let (lo, hi) = Mesh::new(a.mesh.vertices.clone(), vec![]).bounds();
        assert!((lo[0] - 4.2).abs() < 0.02 && (hi[0] - 5.8).abs() < 0.02, "{lo:?} {hi:?}");
        let color = a.maps.base_color.as_ref().unwrap();
        for (p, uv) in a.mesh.vertices.iter().zip(&a.mesh.uvs) {
            if (p[0] - 5.0).abs() > 0.3 {
                let at = ((uv[1] * 256.0) as usize).min(255) * 256 + ((uv[0] * 256.0) as usize).min(255);
                let want = if p[0] > 5.0 { [0, 0, 255, 255] } else { [255, 0, 0, 255] };
                // Gutter filling rounds by a level or two.
                assert!(color[at * 4..at * 4 + 4].iter().zip(want).all(|(&a, b): (&u8, i32)| (a as i32 - b).abs() <= 2));
            }
        }
        assert_eq!(a.maps.orm.as_ref().unwrap()[1], 64);
    }

    #[test]
    fn remesh_closes_and_drops_the_inner_skin() {
        let mut m = icosphere(4, 0.5);
        m.faces.drain(0..3);
        let out =
            edit(Model::from_mesh(m), &EditOptions { remesh: Some(64), size: Some(2.0), ground: true, ..Default::default() }).unwrap();
        assert!(out.after.watertight, "{:?}", out.after);
        let (lo, hi) = Mesh::new(out.assets[0].mesh.vertices.clone(), vec![]).bounds();
        assert!(lo[1].abs() < 1e-5 && (hi[1] - 2.0).abs() < 1e-2, "{lo:?} {hi:?}");
    }

    #[test]
    fn inspection_names_the_problems() {
        let i = inspect(two_tone());
        assert_eq!(i.mesh.parts, 2);
        assert_eq!(i.hidden_faces, 20 * 4usize.pow(3));
        assert!(i.advice.iter().any(|a| a.contains("--remove-hidden")));
    }

    #[test]
    fn hard_edges_split_a_cube_only() {
        let v: Vec<[f32; 3]> = (0..8).map(|i| [(i & 1) as f32, (i >> 1 & 1) as f32, (i >> 2) as f32]).collect();
        let f = vec![
            [0, 2, 1],
            [1, 2, 3],
            [4, 5, 6],
            [5, 7, 6],
            [0, 1, 4],
            [1, 5, 4],
            [2, 6, 3],
            [3, 6, 7],
            [0, 4, 2],
            [2, 4, 6],
            [1, 3, 5],
            [3, 7, 5],
        ];
        let cube = Model {
            materials: vec![Material { base_color_tex: None::<Arc<image::RgbaImage>>, ..Default::default() }],
            ..Model::from_mesh(Mesh::new(v, f))
        };
        let smooth = edit(cube.clone(), &EditOptions::default()).unwrap();
        let hard = edit(cube, &EditOptions { smooth_angle: 30.0, ..Default::default() }).unwrap();
        assert_eq!((smooth.assets[0].mesh.vertices.len(), hard.assets[0].mesh.vertices.len()), (8, 24));
    }
}

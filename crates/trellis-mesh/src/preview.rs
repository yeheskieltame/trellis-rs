//! Software renderer for quick visual checks of a GLB: a contact sheet of
//! several orthographic views with the base colour texture and simple lighting.

use std::path::Path;

use anyhow::{ensure, Context, Result};
use rayon::prelude::*;

use crate::mesh::{cross, dot, norm, scale, sub};
use crate::model::Model;

#[derive(Clone, Debug)]
pub struct PreviewOptions {
    /// Pixel size of each square view.
    pub size: u32,
    /// `(azimuth, elevation)` in degrees. Azimuth 0 looks at the model's front (from +Z).
    pub views: Vec<(f32, f32)>,
    /// Draw the polygon edges on a plain grey surface instead of the textures.
    pub wireframe: bool,
}

impl Default for PreviewOptions {
    fn default() -> Self {
        Self { size: 512, views: vec![(0.0, 10.0), (90.0, 10.0), (180.0, 10.0), (45.0, 35.0)], wireframe: false }
    }
}

fn sample_bilinear(img: &image::RgbaImage, u: f32, v: f32) -> [f32; 4] {
    let (w, h) = (img.width() as i32, img.height() as i32);
    let x = u * w as f32 - 0.5;
    let y = v * h as f32 - 0.5;
    let (x0, y0) = (x.floor(), y.floor());
    let (fx, fy) = (x - x0, y - y0);
    let px = |xi: i32, yi: i32| img.get_pixel(xi.clamp(0, w - 1) as u32, yi.clamp(0, h - 1) as u32).0;
    let (x0, y0) = (x0 as i32, y0 as i32);
    let (a, b, c, d) = (px(x0, y0), px(x0 + 1, y0), px(x0, y0 + 1), px(x0 + 1, y0 + 1));
    std::array::from_fn(|k| {
        let top = a[k] as f32 * (1.0 - fx) + b[k] as f32 * fx;
        let bot = c[k] as f32 * (1.0 - fx) + d[k] as f32 * fx;
        (top * (1.0 - fy) + bot * fy) / 255.0
    })
}

/// Renders one view to RGB8 (`size x size`).
fn render_view(
    scene: &Model,
    center: [f32; 3],
    radius: f32,
    az: f32,
    el: f32,
    size: u32,
    wireframe: bool,
    tangents: &[[f32; 4]],
) -> Vec<u8> {
    let (az, el) = (az.to_radians(), el.to_radians());
    // Camera looks along -dir; dir points from the model to the camera.
    let dir = [az.sin() * el.cos(), el.sin(), az.cos() * el.cos()];
    let right = {
        let r = cross([0.0, 1.0, 0.0], dir);
        scale(r, 1.0 / norm(r).max(1e-6))
    };
    let up = cross(dir, right);
    let s = size as f32;
    let half = radius * 1.05;
    let project = |p: [f32; 3]| {
        let d = sub(p, center);
        let x = (dot(d, right) / half * 0.5 + 0.5) * s;
        let y = (0.5 - dot(d, up) / half * 0.5) * s;
        [x, y, dot(d, dir)]
    };
    let screen: Vec<[f32; 3]> = scene.mesh.vertices.iter().map(|&p| project(p)).collect();
    let n = (size * size) as usize;
    let mut depth = vec![f32::NEG_INFINITY; n];
    let mut color = vec![[0.86f32, 0.86, 0.86]; n];
    let light = {
        let l = [0.4 * dir[0] + 0.3 * right[0] + 0.5, 0.4 * dir[1] + 0.3 * right[1] + 0.8, 0.4 * dir[2] + 0.3 * right[2] + 0.3];
        scale(l, 1.0 / norm(l))
    };
    let positions = &scene.mesh.vertices;
    for (at, (tri, &mat)) in scene.mesh.faces.iter().zip(&scene.face_material).enumerate() {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let mat = &scene.materials[mat as usize];
        let (a, b, c) = (screen[i0], screen[i1], screen[i2]);
        let area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        if area.abs() < 1e-12 {
            continue;
        }
        let face_n = {
            let fn_ = cross(sub(positions[i1], positions[i0]), sub(positions[i2], positions[i0]));
            scale(fn_, 1.0 / norm(fn_).max(1e-20))
        };
        let x0 = a[0].min(b[0]).min(c[0]).floor().max(0.0) as i32;
        let x1 = a[0].max(b[0]).max(c[0]).ceil().min(s - 1.0) as i32;
        let y0 = a[1].min(b[1]).min(c[1]).floor().max(0.0) as i32;
        let y1 = a[1].max(b[1]).max(c[1]).ceil().min(s - 1.0) as i32;
        for y in y0..=y1 {
            for x in x0..=x1 {
                let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                let w0 = ((b[0] - px) * (c[1] - py) - (b[1] - py) * (c[0] - px)) / area;
                let w1 = ((c[0] - px) * (a[1] - py) - (c[1] - py) * (a[0] - px)) / area;
                let w2 = 1.0 - w0 - w1;
                if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                    continue;
                }
                let z = w0 * a[2] + w1 * b[2] + w2 * c[2];
                let k = (y as u32 * size + x as u32) as usize;
                if z <= depth[k] {
                    continue;
                }
                depth[k] = z;
                let mut nrm = match &scene.normals[..] {
                    nv if !nv.is_empty() && !wireframe => {
                        let (na, nb, nc) = (nv[i0], nv[i1], nv[i2]);
                        let m: [f32; 3] = std::array::from_fn(|j| w0 * na[j] + w1 * nb[j] + w2 * nc[j]);
                        scale(m, 1.0 / norm(m).max(1e-20))
                    }
                    _ => face_n,
                };
                if dot(nrm, dir) < 0.0 {
                    nrm = scale(nrm, -1.0);
                }
                if let (Some(img), false) = (&mat.normal_tex, wireframe || tangents.is_empty()) {
                    let w = [w0, w1, w2];
                    let idx = [i0, i1, i2];
                    let uv = [0, 1].map(|c| (0..3).map(|j| scene.uvs[idx[j]][c] * w[j]).sum::<f32>());
                    let s = sample_bilinear(img, uv[0], uv[1]).map(|x| x * 2.0 - 1.0);
                    let t: [f32; 3] = std::array::from_fn(|c| (0..3).map(|j| tangents[idx[j]][c] * w[j]).sum());
                    let b = scale(cross(nrm, t), tangents[i0][3]);
                    let m: [f32; 3] = std::array::from_fn(|c| t[c] * s[0] + b[c] * s[1] + nrm[c] * s[2]);
                    nrm = scale(m, 1.0 / norm(m).max(1e-20));
                }
                let albedo = match (&mat.base_color_tex, &scene.uvs[..]) {
                    _ if wireframe => {
                        // Distance to the nearest edge in pixels.
                        let side = |p: [f32; 3], q: [f32; 3]| (q[0] - p[0]).hypot(q[1] - p[1]).max(1e-6);
                        let mut to = [w0 / side(b, c), w1 / side(c, a), w2 / side(a, b)];
                        if scene.quads {
                            // The line between the two halves of a quad is none of its edges.
                            to[if at % 2 == 0 { 1 } else { 2 }] = f32::MAX;
                        }
                        let edge = to[0].min(to[1]).min(to[2]) * area.abs();
                        let line = (1.2 - edge).clamp(0.0, 1.0);
                        [0.82 - 0.62 * line; 3]
                    }
                    (Some(img), uv) if !uv.is_empty() => {
                        let (ua, ub, uc) = (uv[i0], uv[i1], uv[i2]);
                        let t = sample_bilinear(img, w0 * ua[0] + w1 * ub[0] + w2 * uc[0], w0 * ua[1] + w1 * ub[1] + w2 * uc[1]);
                        [t[0], t[1], t[2]]
                    }
                    _ => [1.0; 3],
                };
                let diffuse = dot(nrm, light).max(0.0);
                let fill = dot(nrm, dir).max(0.0);
                let shade = 0.25 + 0.55 * diffuse + 0.3 * fill;
                color[k] = std::array::from_fn(|j| albedo[j] * if wireframe { 1.0 } else { mat.base_color[j] } * shade);
            }
        }
    }
    color.iter().flat_map(|c| c.map(|v| (v.clamp(0.0, 1.0).powf(1.0 / 1.15) * 255.0 + 0.5) as u8)).collect()
}

/// Renders the views side by side into one RGB image (`views * size` x `size`),
/// optionally with `reference` (for example the input photo) as the first panel.
pub fn render_sheet(scene: &Model, opts: &PreviewOptions, reference: Option<&image::DynamicImage>) -> Result<image::RgbImage> {
    ensure!(!scene.mesh.vertices.is_empty(), "the mesh has no vertices");
    let (lo, hi) = scene.bounds();
    let center: [f32; 3] = std::array::from_fn(|k| 0.5 * (lo[k] + hi[k]));
    let radius = scene.mesh.vertices.iter().map(|&p| norm(sub(p, center))).fold(0.0f32, f32::max).max(1e-6);
    let s = opts.size;
    let has_normal_map = scene.materials.iter().any(|m| m.normal_tex.is_some()) && !scene.uvs.is_empty() && !scene.normals.is_empty();
    let tangents = if has_normal_map {
        crate::transfer::tangents(&scene.mesh.vertices, &scene.normals, &scene.uvs, &scene.mesh.faces)
    } else {
        Vec::new()
    };
    let panels: Vec<Vec<u8>> =
        opts.views.par_iter().map(|&(az, el)| render_view(scene, center, radius, az, el, s, opts.wireframe, &tangents)).collect();
    let offset = reference.is_some() as u32;
    let mut sheet = image::RgbImage::from_pixel(s * (panels.len() as u32 + offset), s, image::Rgb([219, 219, 219]));
    if let Some(r) = reference {
        let r = r.resize(s, s, image::imageops::FilterType::Triangle).to_rgba8();
        let (dx, dy) = ((s - r.width()) / 2, (s - r.height()) / 2);
        for (x, y, p) in r.enumerate_pixels() {
            let a = p[3] as f32 / 255.0;
            let bg = 219.0 * (1.0 - a);
            sheet.put_pixel(x + dx, y + dy, image::Rgb(std::array::from_fn(|k| (p[k] as f32 * a + bg + 0.5) as u8)));
        }
    }
    for (i, px) in panels.iter().enumerate() {
        let x0 = (i as u32 + offset) * s;
        for y in 0..s {
            for x in 0..s {
                let k = ((y * s + x) * 3) as usize;
                sheet.put_pixel(x0 + x, y, image::Rgb([px[k], px[k + 1], px[k + 2]]));
            }
        }
    }
    Ok(sheet)
}

/// Loads a model (GLB, OBJ or STL) and writes a contact sheet PNG to `out`.
pub fn preview_glb(glb: &Path, out: &Path, opts: &PreviewOptions, reference: Option<&Path>) -> Result<()> {
    let scene = Model::load(glb)?;
    let reference = reference.map(|p| image::open(p).with_context(|| format!("opening {}", p.display()))).transpose()?;
    render_sheet(&scene, opts, reference.as_ref())?.save(out).with_context(|| format!("writing {}", out.display()))?;
    Ok(())
}

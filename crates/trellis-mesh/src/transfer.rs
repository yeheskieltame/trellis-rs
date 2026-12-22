//! Bakes the look of a detailed source model onto a new mesh with new UVs: colour, metallic,
//! roughness, a tangent space normal map and ambient occlusion.

use rayon::prelude::*;

use crate::bake::{rasterize, EMPTY};
use crate::bvh::Bvh;
use crate::inpaint::TeleaPlan;
use crate::mesh::{add, cross, dot, norm, scale, sub, Mesh, UvMesh};
use crate::model::Model;
use crate::timed;

/// PBR maps, `size x size`, row 0 at `v` near 0.
#[derive(Clone, Debug, Default)]
pub struct Maps {
    pub size: u32,
    /// RGBA8.
    pub base_color: Option<Vec<u8>>,
    /// RGB8: occlusion (255 without one), roughness, metallic.
    pub orm: Option<Vec<u8>>,
    pub has_occlusion: bool,
    /// RGB8 tangent space normals, +Y up in the image (OpenGL style), as glTF wants.
    pub normal: Option<Vec<u8>>,
}

#[derive(Clone, Copy, Debug)]
pub struct BakeOptions {
    pub size: u32,
    pub color: bool,
    pub normal: bool,
    pub occlusion: bool,
}

pub struct Source<'a> {
    pub model: &'a Model,
    /// Built from `model.mesh`.
    pub bvh: &'a Bvh,
    normals: Vec<[f32; 3]>,
    tangents: Vec<[f32; 4]>,
    /// The winding tells the outside. Otherwise the surface being baked decides.
    oriented: bool,
}

impl<'a> Source<'a> {
    /// Pass `oriented = false` for meshes whose faces are wound at random, like the raw output of
    /// the shape decoder.
    pub fn new(model: &'a Model, bvh: &'a Bvh, oriented: bool) -> Self {
        let m = &model.mesh;
        let normals = if model.normals.len() == m.vertices.len() { model.normals.clone() } else { vertex_normals(m, oriented) };
        let needs_tangents = !model.uvs.is_empty() && model.materials.iter().any(|m| m.normal_tex.is_some());
        let tangents = if needs_tangents { tangents(&m.vertices, &normals, &model.uvs, &m.faces) } else { Vec::new() };
        Self { model, bvh, normals, tangents, oriented }
    }

    fn face_normal(&self, f: u32) -> [f32; 3] {
        let [a, b, c] = self.model.mesh.faces[f as usize].map(|i| self.model.mesh.vertices[i as usize]);
        cross(sub(b, a), sub(c, a))
    }

    /// The source point that belongs to point `p` with normal `n` on the new surface. The closest
    /// point wins unless it lies on a surface facing the other way (the far side of a thin wall);
    /// then the nearest fitting hit along the normal is used.
    fn project(&self, p: [f32; 3], n: [f32; 3]) -> (u32, [f32; 3]) {
        let hit = self.bvh.closest(p);
        if !self.oriented || dot(self.face_normal(hit.face), n) >= 0.0 {
            return (hit.face, hit.uvw);
        }
        let reach = 4.0 * hit.dist + 1e-3;
        [n, scale(n, -1.0)]
            .iter()
            .filter_map(|&d| self.bvh.ray(p, d, 0.0, reach))
            .filter(|(_, h)| dot(self.face_normal(h.face), n) > 0.0)
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map_or((hit.face, hit.uvw), |(_, h)| (h.face, h.uvw))
    }

    /// Colour with alpha, roughness, metallic, and the shading normal at a surface point that was
    /// found for a surface with normal `towards`.
    fn shade(&self, face: u32, w: [f32; 3], towards: [f32; 3]) -> ([f32; 4], f32, f32, [f32; 3]) {
        let f = self.model.mesh.faces[face as usize].map(|i| i as usize);
        let mat = &self.model.materials[self.model.face_material[face as usize] as usize];
        let uv = (!self.model.uvs.is_empty()).then(|| [0, 1].map(|k| (0..3).map(|j| self.model.uvs[f[j]][k] * w[j]).sum::<f32>()));
        let (mut color, mut rough, mut metal) = (mat.base_color, mat.roughness, mat.metallic);
        let g = self.face_normal(face);
        let mut n = [0.0; 3];
        for j in 0..3 {
            let c = self.normals[f[j]];
            let side = if !self.oriented && dot(c, g) < 0.0 { -w[j] } else { w[j] };
            n = add(n, scale(c, side));
        }
        let len = norm(n);
        n = if len > 1e-6 { scale(n, 1.0 / len) } else { scale(g, 1.0 / norm(g).max(1e-30)) };
        if let Some(uv) = uv {
            if let Some(t) = &mat.base_color_tex {
                let s = sample(t, uv);
                color = std::array::from_fn(|k| color[k] * s[k]);
            }
            if let Some(t) = &mat.metallic_roughness_tex {
                let s = sample(t, uv);
                rough *= s[1];
                metal *= s[2];
            }
            if let (Some(t), false) = (&mat.normal_tex, self.tangents.is_empty()) {
                let s = sample(t, uv).map(|x| x * 2.0 - 1.0);
                let tan: [f32; 4] =
                    std::array::from_fn(
                        |k| if k < 3 { (0..3).map(|j| self.tangents[f[j]][k] * w[j]).sum() } else { self.tangents[f[0]][3] },
                    );
                let t = [tan[0], tan[1], tan[2]];
                let b = scale(cross(n, t), tan[3]);
                let m = add(add(scale(t, s[0]), scale(b, s[1])), scale(n, s[2]));
                let len = norm(m);
                if len > 1e-6 {
                    n = scale(m, 1.0 / len);
                }
            }
        }
        if !self.oriented && dot(g, towards) < 0.0 {
            n = scale(n, -1.0);
        }
        (color, rough, metal, n)
    }
}

/// Bilinear lookup with repeat wrapping, 0..1.
fn sample(img: &image::RgbaImage, uv: [f32; 2]) -> [f32; 4] {
    let (w, h) = (img.width() as i64, img.height() as i64);
    let (x, y) = ((uv[0] - uv[0].floor()) * w as f32 - 0.5, (uv[1] - uv[1].floor()) * h as f32 - 0.5);
    let (x0, y0) = (x.floor(), y.floor());
    let (fx, fy) = (x - x0, y - y0);
    let raw = img.as_raw();
    let px = |dx: i64, dy: i64| -> &[u8] {
        let at = ((y0 as i64 + dy).rem_euclid(h) * w + (x0 as i64 + dx).rem_euclid(w)) as usize * 4;
        &raw[at..at + 4]
    };
    let (a, b, c, d) = (px(0, 0), px(1, 0), px(0, 1), px(1, 1));
    std::array::from_fn(|k| {
        let top = a[k] as f32 * (1.0 - fx) + b[k] as f32 * fx;
        let bottom = c[k] as f32 * (1.0 - fx) + d[k] as f32 * fx;
        (top * (1.0 - fy) + bottom * fy) / 255.0
    })
}

/// Area weighted vertex normals, continuous across vertices that only differ in UV or normal.
pub fn smooth_normals(mesh: &Mesh) -> Vec<[f32; 3]> {
    vertex_normals(mesh, true)
}

/// Without `oriented`, every face is turned to agree with the ones before it at the same vertex,
/// so the result is right up to its sign.
fn vertex_normals(mesh: &Mesh, oriented: bool) -> Vec<[f32; 3]> {
    let mut sum: rustc_hash::FxHashMap<[u32; 3], [f32; 3]> = Default::default();
    let key = |v: u32| mesh.vertices[v as usize].map(|x| (x + 0.0).to_bits());
    for f in &mesh.faces {
        let [a, b, c] = f.map(|i| mesh.vertices[i as usize]);
        let n = cross(sub(b, a), sub(c, a));
        for &v in f {
            let s = sum.entry(key(v)).or_default();
            *s = if !oriented && dot(*s, n) < 0.0 { sub(*s, n) } else { add(*s, n) };
        }
    }
    (0..mesh.vertices.len() as u32)
        .map(|v| {
            let n = sum.get(&key(v)).copied().unwrap_or([0.0, 0.0, 1.0]);
            let len = norm(n);
            if len > 0.0 {
                scale(n, 1.0 / len)
            } else {
                [0.0, 0.0, 1.0]
            }
        })
        .collect()
}

/// Per vertex tangent (+U direction) and bitangent sign, built like MikkTSpace: each corner's
/// tangent is projected onto the vertex normal plane and weighted by the corner angle. The
/// bitangent points up in the image (towards smaller `v`), the glTF convention.
pub fn tangents(pos: &[[f32; 3]], nrm: &[[f32; 3]], uv: &[[f32; 2]], faces: &[[u32; 3]]) -> Vec<[f32; 4]> {
    let mut sum = vec![[0f32; 4]; pos.len()];
    for f in faces {
        let [a, b, c] = f.map(|i| i as usize);
        let (e1, e2) = (sub(pos[b], pos[a]), sub(pos[c], pos[a]));
        let (du1, dv1) = (uv[b][0] - uv[a][0], uv[b][1] - uv[a][1]);
        let (du2, dv2) = (uv[c][0] - uv[a][0], uv[c][1] - uv[a][1]);
        let det = du1 * dv2 - du2 * dv1;
        if det == 0.0 || !det.is_finite() {
            continue;
        }
        let dir = sub(scale(e1, dv2), scale(e2, dv1));
        let dir = if det < 0.0 { scale(dir, -1.0) } else { dir };
        for (i, j, k) in [(a, b, c), (b, c, a), (c, a, b)] {
            let n = nrm[i];
            let flat = |v: [f32; 3]| {
                let v = sub(v, scale(n, dot(n, v)));
                let l = norm(v);
                if l > 0.0 {
                    scale(v, 1.0 / l)
                } else {
                    [0.0; 3]
                }
            };
            let angle = dot(flat(sub(pos[j], pos[i])), flat(sub(pos[k], pos[i]))).clamp(-1.0, 1.0).acos();
            let t = flat(dir);
            // In UV space with v pointing down, a positive determinant means +v is cross(N, T).
            let s = &mut sum[i];
            *s = [s[0] + t[0] * angle, s[1] + t[1] * angle, s[2] + t[2] * angle, s[3] - det.signum() * angle];
        }
    }
    sum.iter()
        .zip(nrm)
        .map(|(s, &n)| {
            let t = [s[0], s[1], s[2]];
            let l = norm(t);
            let t = if l > 1e-12 {
                scale(t, 1.0 / l)
            } else {
                let c = cross(n, if n[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] });
                scale(c, 1.0 / norm(c).max(1e-30))
            };
            [t[0], t[1], t[2], if s[3] < 0.0 { -1.0 } else { 1.0 }]
        })
        .collect()
}

fn to_u8(x: f32) -> u8 {
    (x.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// A covered texel: index, position, normal and tangent frame of the new surface.
pub(crate) struct Texel {
    pub at: u32,
    /// A corner of the triangle it lies on.
    pub vertex: u32,
    pub p: [f32; 3],
    pub n: [f32; 3],
    pub t: [f32; 4],
}

pub(crate) fn texels(uv: &UvMesh, tan: &[[f32; 4]], n: usize) -> Vec<Texel> {
    let raster = rasterize(&uv.uvs, &uv.faces, n);
    (0..(n * n) as u32)
        .into_par_iter()
        .filter(|&i| raster.face[i as usize] != EMPTY)
        .map(|i| {
            let f = uv.faces[raster.face[i as usize] as usize].map(|v| v as usize);
            let [b1, b2] = raster.bary[i as usize];
            let w = [1.0 - b1 - b2, b1, b2];
            let mix = |a: &[[f32; 3]]| -> [f32; 3] { std::array::from_fn(|k| a[f[0]][k] * w[0] + a[f[1]][k] * w[1] + a[f[2]][k] * w[2]) };
            let t = if tan.is_empty() {
                [0.0; 4]
            } else {
                std::array::from_fn(|k| if k < 3 { tan[f[0]][k] * w[0] + tan[f[1]][k] * w[1] + tan[f[2]][k] * w[2] } else { tan[f[0]][3] })
            };
            Texel { at: i, vertex: f[0] as u32, p: mix(&uv.vertices), n: mix(&uv.normals), t }
        })
        .collect()
}

/// Bakes `src` onto `uv`. `tan` (from [`tangents`] on `uv`) is needed for a normal map only.
pub fn bake(uv: &UvMesh, tan: &[[f32; 4]], src: &Source, opts: &BakeOptions) -> Maps {
    let size = opts.size as usize;
    // Four samples per texel up to 2K; at 4K the cost no longer pays off.
    let ss = if size <= 2048 { 2 } else { 1 };
    let n = size * ss;
    let mut maps = Maps { size: opts.size, ..Default::default() };
    if opts.color || opts.normal {
        let list = timed("bake: rasterize", || texels(uv, tan, n));
        let shaded: Vec<(u32, [f32; 9])> = timed("bake: sample source", || {
            list.par_iter()
                .with_min_len(256)
                .map(|x| {
                    let len = norm(x.n).max(1e-30);
                    let unit = scale(x.n, 1.0 / len);
                    let (face, w) = src.project(x.p, unit);
                    let (c, r, m, s) = src.shade(face, w, unit);
                    // Same interpolation as a renderer: the frame is used unnormalised.
                    let t = [x.t[0], x.t[1], x.t[2]];
                    let b = scale(cross(x.n, t), x.t[3]);
                    let v = if opts.normal { inverse_frame(t, b, x.n, s) } else { [0.0, 0.0, 1.0] };
                    (x.at, [c[0], c[1], c[2], c[3], r, m, v[0], v[1], v[2]])
                })
                .collect()
        });
        drop(list);
        let mut acc = vec![[0f32; 10]; size * size];
        for (at, v) in &shaded {
            let (r, c) = (*at as usize / n / ss, *at as usize % n / ss);
            let a = &mut acc[r * size + c];
            for k in 0..9 {
                a[k] += v[k];
            }
            a[9] += 1.0;
        }
        drop(shaded);
        let unknown: Vec<bool> = acc.par_iter().map(|a| a[9] == 0.0).collect();
        let get = |i: usize, k: usize| acc[i][k] / acc[i][9].max(1.0);
        timed("bake: fill gutters", || {
            let plan = TeleaPlan::gutters(size, size, &unknown);
            let image = |f: &(dyn Fn(usize) -> [u8; 3] + Sync), radius: f32| {
                let mut out = vec![0u8; size * size * 3];
                out.par_chunks_mut(3).enumerate().for_each(|(i, o)| {
                    if !unknown[i] {
                        o.copy_from_slice(&f(i));
                    }
                });
                plan.apply(&mut out, 3, radius);
                out
            };
            if opts.color {
                let rgb = |i: usize| [0, 1, 2].map(|k| to_u8(get(i, k)));
                let rma = |i: usize| [to_u8(get(i, 4)), to_u8(get(i, 5)), to_u8(get(i, 3))];
                let (rgb, rma) = rayon::join(|| image(&rgb, 3.0), || image(&rma, 1.0));
                maps.base_color = Some(
                    rgb.as_chunks::<3>().0.iter().zip(rma.as_chunks::<3>().0.iter()).flat_map(|(c, a)| [c[0], c[1], c[2], a[2]]).collect(),
                );
                maps.orm = Some(rma.as_chunks::<3>().0.iter().flat_map(|x| [255, x[0], x[1]]).collect());
            }
            if opts.normal {
                let nrm = |i: usize| {
                    let v = [get(i, 6), get(i, 7), get(i, 8)];
                    let l = norm(v).max(1e-30);
                    v.map(|x| to_u8(x / l * 0.5 + 0.5))
                };
                let mut out = image(&nrm, 1.0);
                // Texels no chart reaches start black, which is not a direction.
                out.par_chunks_mut(3).filter(|c| c[2] < 8 && c[0] < 8 && c[1] < 8).for_each(|c| c.copy_from_slice(&[128, 128, 255]));
                maps.normal = Some(out);
            }
        });
    }
    if opts.occlusion {
        let ao = timed("bake: occlusion", || occlusion(uv, src, size));
        let orm = maps.orm.get_or_insert_with(|| [255, 255, 0].repeat(size * size));
        orm.par_chunks_mut(3).zip(ao.par_iter()).for_each(|(o, &a)| o[0] = a);
        maps.has_occlusion = true;
    }
    maps
}

/// Coordinates of `s` in the frame `(t, b, n)`, so that `t*x + b*y + n*z` points along `s`.
pub(crate) fn inverse_frame(t: [f32; 3], b: [f32; 3], n: [f32; 3], s: [f32; 3]) -> [f32; 3] {
    let (r0, r1, r2) = (cross(b, n), cross(n, t), cross(t, b));
    let det = dot(t, r0);
    let v = [dot(r0, s), dot(r1, s), dot(r2, s)];
    let l = norm(v);
    if !(l > 0.0) || det == 0.0 {
        return [0.0, 0.0, 1.0];
    }
    let v = scale(v, det.signum() / l);
    // A normal map cannot point into the surface.
    if v[2] < 0.02 {
        let v = [v[0], v[1], 0.02];
        return scale(v, 1.0 / norm(v));
    }
    v
}

/// Ambient occlusion per texel. Computed at 1K at most: it varies slowly, and is the costly map.
fn occlusion(uv: &UvMesh, src: &Source, size: usize) -> Vec<u8> {
    const RAYS: usize = 64;
    /// World units (the object fits the unit cube).
    const REACH: f32 = 0.25;
    let n = size.min(1024);
    let golden = std::f32::consts::PI * (3.0 - 5f32.sqrt());
    // Cosine weighted hemisphere around +Z.
    let dirs: Vec<[f32; 3]> = (0..RAYS)
        .map(|i| {
            let u = (i as f32 + 0.5) / RAYS as f32;
            let (r, a) = (u.sqrt(), golden * i as f32);
            [r * a.cos(), r * a.sin(), (1.0 - u).sqrt()]
        })
        .collect();
    let list = texels(uv, &[], n);
    let values: Vec<(u32, u8)> = list
        .par_iter()
        .with_min_len(64)
        .map(|x| {
            let nn = scale(x.n, 1.0 / norm(x.n).max(1e-30));
            let (f, w) = src.project(x.p, nn);
            let v = src.model.mesh.faces[f as usize].map(|i| src.model.mesh.vertices[i as usize]);
            let p: [f32; 3] = std::array::from_fn(|k| v[0][k] * w[0] + v[1][k] * w[1] + v[2][k] * w[2]);
            let p = add(p, scale(nn, 1e-3));
            let t = cross(nn, if nn[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] });
            let t = scale(t, 1.0 / norm(t));
            let b = cross(nn, t);
            let open =
                dirs.iter().filter(|d| !src.bvh.occluded(p, add(add(scale(t, d[0]), scale(b, d[1])), scale(nn, d[2])), 0.0, REACH)).count();
            (x.at, to_u8(open as f32 / RAYS as f32))
        })
        .collect();
    let mut img = vec![0u8; n * n];
    let mut unknown = vec![true; n * n];
    for (at, v) in values {
        img[at as usize] = v;
        unknown[at as usize] = false;
    }
    TeleaPlan::gutters(n, n, &unknown).apply(&mut img, 1, 2.0);
    if n == size {
        return img;
    }
    let small = image::GrayImage::from_raw(n as u32, n as u32, img).unwrap();
    image::imageops::resize(&small, size as u32, size as u32, image::imageops::FilterType::Triangle).into_raw()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bvh::tests::icosphere;

    /// A bumpy sphere baked onto a smooth coarse one: decoding the normal map with the renderer's
    /// maths must give back the bumpy normals.
    #[test]
    fn normal_map_restores_source_normals() {
        let mut fine = icosphere(6, 0.4);
        for p in &mut fine.vertices {
            *p = scale(*p, 1.0 + 0.01 * (40.0 * p[0]).sin() * (40.0 * p[1]).sin());
        }
        let model = Model::from_mesh(fine);
        let bvh = Bvh::new(&model.mesh);
        let src = Source::new(&model, &bvh, true);
        let uv = crate::uv::unwrap(&icosphere(3, 0.4));
        let tan = tangents(&uv.vertices, &uv.normals, &uv.uvs, &uv.faces);
        let maps = bake(&uv, &tan, &src, &BakeOptions { size: 1024, color: false, normal: true, occlusion: false });
        let map = maps.normal.unwrap();
        let (mut err, mut flat, mut count) = (0.0f64, 0.0f64, 0);
        for x in texels(&uv, &tan, 1024).iter().step_by(97) {
            let c = &map[x.at as usize * 3..][..3];
            let v = [0, 1, 2].map(|k| c[k] as f32 / 255.0 * 2.0 - 1.0);
            let t = [x.t[0], x.t[1], x.t[2]];
            let b = scale(cross(x.n, t), x.t[3]);
            let got = add(add(scale(t, v[0]), scale(b, v[1])), scale(x.n, v[2]));
            let unit = scale(x.n, 1.0 / norm(x.n));
            let (f, w) = src.project(x.p, unit);
            let want = src.shade(f, w, unit).3;
            err += dot(scale(got, 1.0 / norm(got)), want).clamp(-1.0, 1.0).acos() as f64;
            flat += dot(unit, want).clamp(-1.0, 1.0).acos() as f64;
            count += 1;
        }
        let (err, flat) = ((err / count as f64).to_degrees(), (flat / count as f64).to_degrees());
        assert!(flat > 4.0 && err < 0.5, "mean error {err:.2} deg, without the map {flat:.2} deg");
    }

    /// The decoder's raw mesh winds its faces at random: the baked map must not change.
    #[test]
    fn random_winding_bakes_the_same_normals() {
        let good = Model::from_mesh(icosphere(5, 0.4));
        let mut bad = good.clone();
        bad.mesh.faces.iter_mut().step_by(3).for_each(|f| f.swap(1, 2));
        let uv = crate::uv::unwrap(&icosphere(2, 0.4));
        let tan = tangents(&uv.vertices, &uv.normals, &uv.uvs, &uv.faces);
        let map = |m: &Model, oriented| {
            let bvh = Bvh::new(&m.mesh);
            let opts = BakeOptions { size: 256, color: false, normal: true, occlusion: false };
            bake(&uv, &tan, &Source::new(m, &bvh, oriented), &opts).normal.unwrap()
        };
        let worst = |a: &[u8], b: &[u8]| a.iter().zip(b).map(|(x, y)| x.abs_diff(*y)).max().unwrap();
        let want = map(&good, true);
        assert!(worst(&want, &map(&bad, false)) <= 2);
        assert!(worst(&want, &map(&bad, true)) > 50, "the test mesh must be a hard case");
    }

    /// +U to the right, +V down in the image: the bitangent must point up.
    #[test]
    fn tangent_frame_follows_gltf() {
        let pos = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let uv = [[0.0, 1.0], [1.0, 1.0], [0.0, 0.0]];
        let t = tangents(&pos, &[[0.0, 0.0, 1.0]; 3], &uv, &[[0, 1, 2]]);
        assert_eq!(t[0], [1.0, 0.0, 0.0, 1.0]);
    }
}

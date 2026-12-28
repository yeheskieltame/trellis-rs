//! `trellis paint`: colours a model from pictures taken (or drawn) from its front, sides and back.
//!
//! Every texel looks up the pictures that can see it, straight on views count most. A colour that does not
//! fit the material (a pouch in the picture lands on the jacket behind it) is turned down, and the
//! fine light and dark of the picture becomes the normal map.

use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use image::RgbaImage;
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::json;

use crate::bvh::Bvh;
use crate::glb::File;
use crate::inpaint::TeleaPlan;
use crate::mesh::{add, cross, dot, norm, scale, sub, Mesh, UvMesh};
use crate::model::{Material, Model};
use crate::transfer::{inverse_frame, tangents, texels};
use crate::{clean, edit, timed, uv};

type P3 = [f32; 3];

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    /// GLB files (Y up), painted together so that they hide each other.
    pub models: Vec<PathBuf>,
    pub views: Vec<View>,
    /// One texture each. Materials no set names go to the first one.
    pub sets: Vec<Set>,
    /// Edges sharper than this many degrees stay hard.
    #[serde(default = "sharp")]
    pub smooth_angle: f32,
    /// Strength of the normal map made from the pictures, 0 for none.
    #[serde(default = "one")]
    pub relief: f32,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Set {
    pub name: String,
    pub texture: u32,
    #[serde(default)]
    pub materials: Vec<String>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct View {
    pub image: PathBuf,
    /// Degrees around the vertical axis: 0 sees the front, 90 the figure's left, 180 the back.
    pub turn: f32,
    /// Metres per pixel (parallel projection).
    pub scale: f32,
    /// Pixel on which the model's origin lands. It may lie outside the picture.
    pub origin: [f32; 2],
    /// Also paint the other side with the flipped picture.
    #[serde(default)]
    pub mirror: bool,
    /// The picture was taken from the other side and shows through, flipped (`carve` without a back view).
    #[serde(skip)]
    pub through: bool,
    #[serde(default = "one")]
    pub weight: f32,
    /// Materials this picture paints; all when empty.
    #[serde(default)]
    pub only: Vec<String>,
    /// Materials whose colours are taken as they are, however far from the rest.
    #[serde(default)]
    pub trust: Vec<String>,
}

fn sharp() -> f32 {
    40.0
}
fn one() -> f32 {
    1.0
}

/// A picture ready to be looked up: the background is replaced by the nearest colour of the figure.
pub(crate) struct Picture {
    pub w: usize,
    pub h: usize,
    rgb: Vec<P3>,
    /// The same without fine detail, to judge which material it shows.
    blurred: Vec<P3>,
    /// Pixels to the figure, 0 on it.
    pub off: Vec<u8>,
}

/// How far colours of the figure are spread into the background, in pixels.
const SPREAD: u8 = 40;

fn blur(src: &[P3], w: usize, h: usize, r: usize) -> Vec<P3> {
    let pass = |src: &[P3], w: usize, h: usize| -> Vec<P3> {
        // Blurs rows and turns the picture over its diagonal, so two passes do both directions.
        let rows: Vec<Vec<P3>> = src
            .par_chunks(w)
            .map(|row| {
                let at = |i: isize| row[i.clamp(0, w as isize - 1) as usize];
                let r = r as isize;
                let mut sum = (-r..=r).fold([0.0; 3], |s, i| add(s, at(i)));
                (0..w as isize)
                    .map(|i| {
                        let out = scale(sum, 1.0 / (2 * r + 1) as f32);
                        sum = sub(add(sum, at(i + r + 1)), at(i - r));
                        out
                    })
                    .collect()
            })
            .collect();
        (0..w).into_par_iter().flat_map_iter(|x| (0..h).map(|y| rows[y][x]).collect::<Vec<_>>()).collect()
    };
    let mut out = src.to_vec();
    for _ in 0..2 {
        out = pass(&pass(&out, w, h), h, w);
    }
    out
}

impl Picture {
    pub fn open(path: &Path) -> Result<Self> {
        Ok(Self::new(&image::open(path).with_context(|| format!("reading {}", path.display()))?.to_rgba8()))
    }

    /// The background is what is transparent, or in a picture without transparency what can be reached from
    /// the border through light, colourless pixels.
    fn new(img: &RgbaImage) -> Self {
        let (w, h) = (img.width() as usize, img.height() as usize);
        let clear: Vec<bool> = img.pixels().map(|p| p.0[3] < 128).collect();
        let px: Vec<[u8; 3]> = img.pixels().map(|p| [p.0[0], p.0[1], p.0[2]]).collect();
        let plain = |i: usize| {
            let (lo, hi) = (*px[i].iter().min().unwrap(), *px[i].iter().max().unwrap());
            lo > 175 && hi - lo < 22
        };
        let around = |i: usize| {
            let (x, y) = (i % w, i / w);
            [(x > 0).then(|| i - 1), (x + 1 < w).then(|| i + 1), (y > 0).then(|| i - w), (y + 1 < h).then(|| i + w)].into_iter().flatten()
        };
        let cut_out = clear.contains(&true);
        let mut back = clear;
        let mut stack: Vec<usize> = (0..if cut_out { 0 } else { w })
            .flat_map(|x| [x, (h - 1) * w + x])
            .chain((0..if cut_out { 0 } else { h }).flat_map(|y| [y * w, y * w + w - 1]))
            .collect();
        while let Some(i) = stack.pop() {
            if !back[i] && plain(i) {
                back[i] = true;
                stack.extend(around(i));
            }
        }
        // The outline is mixed with the background: step over it.
        for _ in 0..3 {
            let edge: Vec<usize> = (0..w * h).filter(|&i| !back[i] && around(i).any(|j| back[j])).collect();
            edge.into_iter().for_each(|i| back[i] = true);
        }
        let mut rgb: Vec<P3> = px.iter().map(|p| p.map(|x| x as f32 / 255.0)).collect();
        let mut off: Vec<u8> = back.iter().map(|b| if *b { u8::MAX } else { 0 }).collect();
        let mut front: Vec<usize> = (0..w * h).filter(|&i| off[i] == 0).collect();
        for d in 1..=SPREAD {
            let mut next = Vec::new();
            for i in front {
                for j in around(i) {
                    if off[j] == u8::MAX {
                        (off[j], rgb[j]) = (d, rgb[i]);
                        next.push(j);
                    }
                }
            }
            front = next;
        }
        let blurred = blur(&rgb, w, h, 4);
        Self { w, h, rgb, blurred, off }
    }

    fn sample(&self, map: &[P3], x: f32, y: f32) -> P3 {
        let (x, y) = ((x - 0.5).clamp(0.0, self.w as f32 - 1.001), (y - 0.5).clamp(0.0, self.h as f32 - 1.001));
        let (i, j, fx, fy) = (x as usize, y as usize, x.fract(), y.fract());
        let at = |dx: usize, dy: usize| map[(j + dy) * self.w + i + dx];
        let mix = |a: P3, b: P3, t: f32| add(scale(a, 1.0 - t), scale(b, t));
        mix(mix(at(0, 0), at(1, 0), fx), mix(at(0, 1), at(1, 1), fx), fy)
    }

    /// Share of the figure at a pixel: 1 on it, falling to 0 further out.
    fn covers(&self, x: f32, y: f32) -> f32 {
        if x < 0.0 || y < 0.0 || x >= self.w as f32 || y >= self.h as f32 {
            return 0.0;
        }
        let d = self.off[y as usize * self.w + x as usize];
        (1.0 - d as f32 / SPREAD as f32).max(0.0).powi(2)
    }

    fn light(&self, x: f32, y: f32) -> f32 {
        let c = sub(self.sample(&self.rgb, x, y), self.sample(&self.blurred, x, y));
        0.3 * c[0] + 0.6 * c[1] + 0.1 * c[2]
    }
}

struct Camera<'a> {
    pic: &'a Picture,
    view: &'a View,
    flip: bool,
    /// From the figure to the camera, and the picture's right in the world.
    toward: P3,
    right: P3,
    /// Per material: painted at all, and colours taken as they are.
    paints: Vec<(bool, bool)>,
}

impl Camera<'_> {
    fn pixel(&self, p: P3) -> (f32, f32) {
        let x = dot(p, self.right) / self.view.scale;
        (self.view.origin[0] + if self.flip { -x } else { x }, self.view.origin[1] - p[1] / self.view.scale)
    }
}

fn oklab(c: P3) -> P3 {
    let l = c.map(|x| if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) });
    let m = |a: f32, b: f32, c: f32| (a * l[0] + b * l[1] + c * l[2]).max(0.0).cbrt();
    let (a, b, c) = (
        m(0.412_221_47, 0.536_332_5, 0.051_445_995),
        m(0.211_903_5, 0.680_699_5, 0.107_396_96),
        m(0.088_302_46, 0.281_718_85, 0.629_978_7),
    );
    [
        0.210_454_26 * a + 0.793_617_8 * b - 0.004_072_047 * c,
        1.977_998_5 * a - 2.428_592_2 * b + 0.450_593_7 * c,
        0.025_904_037 * a + 0.782_771_77 * b - 0.808_675_77 * c,
    ]
}

/// 1 when a colour fits the material, 0 when it is another one. Light may vary more than hue.
fn fits(c: P3, usual: P3) -> f32 {
    let (a, b) = (oklab(c), oklab(usual));
    let d = ((0.55 * (a[0] - b[0])).powi(2) + (2.2 * (a[1] - b[1])).powi(2) + (2.2 * (a[2] - b[2])).powi(2)).sqrt();
    1.0 - ((d - 0.07) / 0.07).clamp(0.0, 1.0)
}

fn srgb(x: f32) -> f32 {
    if x <= 0.003_130_8 {
        12.92 * x
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

struct Painted {
    uv: UvMesh,
    tan: Vec<[f32; 4]>,
    maps: crate::transfer::Maps,
}

/// Paints and writes the finished GLB. Returns bytes, triangles and the share of the surface seen in a
/// picture.
pub fn paint(plan: &Plan, base: &Path, out: &Path) -> Result<(u64, usize, f32)> {
    ensure!(!plan.models.is_empty() && !plan.views.is_empty() && !plan.sets.is_empty(), "`models`, `views` and `sets` must not be empty");
    // One closed piece after the other, so that a vertex tells its material.
    let (mut whole, mut material_of, mut materials) = (Mesh::default(), Vec::<u32>::new(), Vec::<Material>::new());
    for path in &plan.models {
        let m = Model::load(&base.join(path))?;
        for (i, mat) in m.materials.iter().enumerate() {
            let faces: Vec<[u32; 3]> =
                m.mesh.faces.iter().zip(&m.face_material).filter(|(_, k)| **k as usize == i).map(|(f, _)| *f).collect();
            if faces.is_empty() {
                continue;
            }
            let mut piece = Mesh::new(m.mesh.vertices.clone(), faces);
            clean::weld(&mut piece, 0.0);
            clean::drop_unused_vertices(&mut piece);
            let id = materials.iter().position(|x| x.name == mat.name).unwrap_or_else(|| {
                materials.push(mat.clone());
                materials.len() - 1
            });
            let at = whole.vertices.len() as u32;
            whole.vertices.extend(&piece.vertices);
            whole.faces.extend(piece.faces.iter().map(|f| f.map(|v| v + at)));
            material_of.resize(whole.vertices.len(), id as u32);
        }
    }
    let known = |n: &String| materials.iter().any(|m| m.name == *n);
    let names = plan.sets.iter().flat_map(|s| &s.materials).chain(plan.views.iter().flat_map(|v| v.only.iter().chain(&v.trust)));
    if let Some(n) = names.into_iter().find(|n| !known(n)) {
        anyhow::bail!("no model has a material named {n}; there are {:?}", materials.iter().map(|m| &m.name).collect::<Vec<_>>());
    }
    ensure!(plan.sets.iter().all(|s| (64..=8192).contains(&s.texture)), "`texture` must lie between 64 and 8192");
    ensure!(plan.views.iter().all(|v| v.scale > 0.0), "`scale` must be above 0");

    let pictures =
        timed("read pictures", || plan.views.par_iter().map(|v| Picture::open(&base.join(&v.image))).collect::<Result<Vec<_>>>())?;
    let mut cameras = Vec::new();
    for (view, pic) in plan.views.iter().zip(&pictures) {
        for flip in [false, true].into_iter().filter(|flip| if *flip { view.mirror || view.through } else { !view.through }) {
            let (s, c) = if flip { -view.turn } else { view.turn }.to_radians().sin_cos();
            let has = |list: &[String], m: &Material| list.contains(&m.name);
            let paints = materials.iter().map(|m| (view.only.is_empty() || has(&view.only, m), has(&view.trust, m))).collect();
            cameras.push(Camera { pic, view, flip, toward: [s, 0.0, c], right: [c, 0.0, -s], paints });
        }
    }
    let bvh = Bvh::new(&whole);
    let usual = timed("material colours", || usual_colours(&whole, &material_of, &materials, &cameras, &bvh));

    let set_of: Vec<usize> = materials.iter().map(|m| plan.sets.iter().position(|s| s.materials.contains(&m.name)).unwrap_or(0)).collect();
    let mut done = Vec::new();
    let (mut seen, mut all) = (0, 0);
    for (i, set) in plan.sets.iter().enumerate() {
        let mut mesh = Mesh::new(
            whole.vertices.clone(),
            whole.faces.iter().filter(|f| set_of[material_of[f[0] as usize] as usize] == i).copied().collect(),
        );
        ensure!(!mesh.faces.is_empty(), "set {} has no triangles", set.name);
        // Keep the way back to the whole mesh while the unused vertices go.
        let mut used = vec![false; whole.vertices.len()];
        mesh.faces.iter().flatten().for_each(|&v| used[v as usize] = true);
        let of: Vec<u32> = material_of.iter().zip(&used).filter(|(_, u)| **u).map(|(m, _)| *m).collect();
        clean::drop_unused_vertices(&mut mesh);
        ensure!(of.len() == mesh.vertices.len(), "vertex count changed");
        let mut uv = timed("uv unwrap", || uv::unwrap_for(&mesh, set.texture));
        edit::hard_edges(&mut uv, plan.smooth_angle);
        let tan = tangents(&uv.vertices, &uv.normals, &uv.uvs, &uv.faces);
        let of: Vec<u32> = uv.vmap.iter().map(|&v| of[v as usize]).collect();
        let (maps, s, a) = timed("paint", || bake(&uv, &tan, &of, set.texture as usize, plan.relief, &materials, &usual, &cameras, &bvh));
        (seen, all) = (seen + s, all + a);
        done.push(Painted { uv, tan, maps });
    }
    let faces = done.iter().map(|d| d.uv.faces.len()).sum();
    Ok((save(&plan.sets, done, out)?, faces, seen as f32 / all.max(1) as f32))
}

/// Unnormalised weight of a camera for a surface point; 0 if it cannot see it.
fn sees(c: &Camera, material: u32, p: P3, n: P3, bvh: &Bvh) -> f32 {
    let facing = dot(n, c.toward);
    if !c.paints[material as usize].0 || facing < 0.05 {
        return 0.0;
    }
    let (x, y) = c.pixel(p);
    let covers = c.pic.covers(x, y);
    let from = add(p, scale(n, 1.5e-3));
    if covers <= 0.0 || bvh.occluded(from, c.toward, 0.0, 10.0) {
        return 0.0;
    }
    // Picture and model never agree to the pixel: right next to something in front, the picture may
    // still show that thing. Other pictures are better there.
    let near = 20.0 * c.view.scale;
    let start = add(from, scale(c.toward, (2.0 * near).max(0.03)));
    let edge = [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]
        .iter()
        .any(|[a, b]| bvh.occluded(add(start, add(scale(c.right, a * near), [0.0, b * near, 0.0])), c.toward, 0.0, 10.0));
    covers * c.view.weight * facing.powi(4) * if edge { 1e-3 } else { 1.0 }
}

/// The middle colour each material has in the pictures.
fn usual_colours(mesh: &Mesh, of: &[u32], materials: &[Material], cameras: &[Camera], bvh: &Bvh) -> Vec<P3> {
    let normals = crate::transfer::smooth_normals(mesh);
    let found: Vec<(u32, P3)> = (0..mesh.vertices.len())
        .into_par_iter()
        .flat_map_iter(|i| {
            let (p, n) = (mesh.vertices[i], normals[i]);
            cameras.iter().filter_map(move |c| {
                let (x, y) = c.pixel(p);
                (dot(n, c.toward) > 0.6 && sees(c, of[i], p, n, bvh) > 0.0).then(|| (of[i], c.pic.sample(&c.pic.blurred, x, y)))
            })
        })
        .collect();
    materials
        .iter()
        .enumerate()
        .map(|(m, mat)| {
            let list: Vec<P3> = found.iter().filter(|(k, _)| *k as usize == m).map(|(_, c)| *c).collect();
            if list.len() < 8 {
                return [0, 1, 2].map(|k| srgb(mat.base_color[k]));
            }
            std::array::from_fn(|k| {
                let mut v: Vec<f32> = list.iter().map(|c| c[k]).collect();
                *v.select_nth_unstable_by(list.len() / 2, f32::total_cmp).1
            })
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn bake(
    uv: &UvMesh,
    tan: &[[f32; 4]],
    of: &[u32],
    n: usize,
    relief: f32,
    materials: &[Material],
    usual: &[P3],
    cameras: &[Camera],
    bvh: &Bvh,
) -> (crate::transfer::Maps, usize, usize) {
    let to_u8 = |x: f32| (x.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    let list = texels(uv, tan, n);
    let shaded: Vec<(u32, [u8; 9], bool)> = list
        .par_iter()
        .with_min_len(256)
        .map(|t| {
            let unit = scale(t.n, 1.0 / norm(t.n).max(1e-30));
            let m = of[t.vertex as usize] as usize;
            // The usual colour counts a little everywhere and alone where no picture reaches.
            const FLOOR: f32 = 1e-6;
            let (mut color, mut sum, mut bend) = (scale(usual[m], FLOOR), FLOOR, [0.0; 3]);
            for c in cameras {
                let mut w = sees(c, m as u32, t.p, unit, bvh);
                if w <= 0.0 {
                    continue;
                }
                let (x, y) = c.pixel(t.p);
                if !c.paints[m].1 {
                    w *= fits(c.pic.sample(&c.pic.blurred, x, y), usual[m]);
                }
                color = add(color, scale(c.pic.sample(&c.pic.rgb, x, y), w));
                sum += w;
                // Brighter is higher: tilt the normal away from the way up.
                let sign = if c.flip { -1.0 } else { 1.0 };
                let dx = (c.pic.light(x + 1.0, y) - c.pic.light(x - 1.0, y)) * sign;
                let dy = c.pic.light(x, y - 1.0) - c.pic.light(x, y + 1.0);
                bend = add(bend, scale(add(scale(c.right, dx), [0.0, dy, 0.0]), w));
            }
            let color = scale(color, 1.0 / sum);
            let bend = scale(bend, -2.0 * relief / sum);
            let s = add(unit, sub(bend, scale(unit, dot(bend, unit))));
            let tangent = [t.t[0], t.t[1], t.t[2]];
            let v = inverse_frame(tangent, scale(cross(t.n, tangent), t.t[3]), t.n, scale(s, 1.0 / norm(s)));
            let mat = &materials[m];
            let out =
                [color[0], color[1], color[2], 1.0, mat.roughness, mat.metallic, v[0] * 0.5 + 0.5, v[1] * 0.5 + 0.5, v[2] * 0.5 + 0.5];
            (t.at, out.map(to_u8), sum > 1e-4)
        })
        .collect();
    let mut unknown = vec![true; n * n];
    shaded.iter().for_each(|s| unknown[s.0 as usize] = false);
    let plan = TeleaPlan::gutters(n, n, &unknown);
    let image = |from: usize, empty: [u8; 3]| {
        let mut out = empty.repeat(n * n);
        for (at, v, _) in &shaded {
            out[*at as usize * 3..][..3].copy_from_slice(&v[from..from + 3]);
        }
        plan.apply(&mut out, 3, 2.0);
        out
    };
    let (rgb, (orm, normal)) = rayon::join(|| image(0, [0; 3]), || rayon::join(|| image(3, [255, 255, 0]), || image(6, [128, 128, 255])));
    let maps = crate::transfer::Maps {
        size: n as u32,
        base_color: Some(rgb.as_chunks::<3>().0.iter().flat_map(|c| [c[0], c[1], c[2], 255]).collect()),
        orm: Some(orm),
        has_occlusion: false,
        normal: (relief > 0.0).then_some(normal),
    };
    (maps, shaded.iter().filter(|s| s.2).count(), shaded.len())
}

fn save(sets: &[Set], done: Vec<Painted>, out: &Path) -> Result<u64> {
    let mut f = File { doc: json!({ "asset": { "version": "2.0", "generator": "trellis-rs" }, "scene": 0 }), bin: Vec::new() };
    f.doc["samplers"] = json!([{ "magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497 }]);
    for (i, (set, d)) in sets.iter().zip(&done).enumerate() {
        let m = &d.uv;
        let count = m.vertices.len();
        let p = f.push(bytemuck::cast_slice(&m.vertices), 5126, "VEC3", count, Some(34962));
        let (lo, hi) = Mesh::new(m.vertices.clone(), Vec::new()).bounds();
        f.list("accessors")[p]["min"] = json!(lo);
        f.list("accessors")[p]["max"] = json!(hi);
        let nrm = f.push(bytemuck::cast_slice(&m.normals), 5126, "VEC3", count, Some(34962));
        let tex = f.push(bytemuck::cast_slice(&m.uvs), 5126, "VEC2", count, Some(34962));
        let tan = f.push(bytemuck::cast_slice(&d.tan), 5126, "VEC4", count, Some(34962));
        let flat = m.faces.as_flattened();
        let idx = f.push(bytemuck::cast_slice(flat), 5125, "SCALAR", flat.len(), Some(34963));
        let maps: Vec<(&str, u32, &Vec<u8>)> = [("color", 4, &d.maps.base_color), ("orm", 3, &d.maps.orm), ("normal", 3, &d.maps.normal)]
            .into_iter()
            .filter_map(|(n, c, m)| m.as_ref().map(|m| (n, c, m)))
            .collect();
        let pngs = maps.par_iter().map(|(_, c, m)| crate::asset::encode_png(m, d.maps.size, *c)).collect::<Result<Vec<_>>>()?;
        let mut material = json!({ "name": set.name, "pbrMetallicRoughness": {} });
        for ((name, ..), png) in maps.iter().zip(pngs) {
            while !f.bin.len().is_multiple_of(4) {
                f.bin.push(0);
            }
            let view = json!({ "buffer": 0, "byteOffset": f.bin.len(), "byteLength": png.len() });
            f.bin.extend(png);
            f.list("bufferViews").push(view);
            let view = f.list("bufferViews").len() - 1;
            f.list("images").push(json!({ "name": format!("{}_{name}", set.name), "mimeType": "image/png", "bufferView": view }));
            let source = f.list("images").len() - 1;
            f.list("textures").push(json!({ "sampler": 0, "source": source }));
            let at = json!({ "index": source });
            match *name {
                "color" => material["pbrMetallicRoughness"]["baseColorTexture"] = at,
                "orm" => material["pbrMetallicRoughness"]["metallicRoughnessTexture"] = at,
                _ => material["normalTexture"] = at,
            }
        }
        f.list("materials").push(material);
        f.list("meshes").push(json!({ "name": set.name, "primitives": [{ "indices": idx, "material": i,
            "attributes": { "POSITION": p, "NORMAL": nrm, "TEXCOORD_0": tex, "TANGENT": tan } }] }));
        f.list("nodes").push(json!({ "name": set.name, "mesh": i }));
    }
    f.doc["scenes"] = json!([{ "nodes": (0..done.len()).collect::<Vec<_>>() }]);
    f.save(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A ball in front of a picture that is red on the left, blue on the right and grey around.
    #[test]
    fn picture_lands_on_the_right_side() {
        let dir = std::env::temp_dir().join(format!("trellis-paint-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        image::RgbImage::from_fn(100, 100, |x, y| {
            let on = (x as f32 - 50.0).hypot(y as f32 - 50.0) < 42.0;
            image::Rgb(if !on {
                [225; 3]
            } else if x < 50 {
                [200, 30, 30]
            } else {
                [30, 30, 200]
            })
        })
        .save(dir.join("p.png"))
        .unwrap();
        let ball =
            r#"{"parts":[{"name":"ball","color":[1,1,1],"cell":0.02,"faces":4000,"shapes":[{"ball":[0,0,0],"size":[0.4,0.4,0.4]}]}]}"#;
        let ball: crate::sculpt::Sculpture = serde_json::from_str(ball).unwrap();
        crate::sculpt::save(&ball, &crate::sculpt::sculpt(&ball).unwrap(), &dir.join("b.glb")).unwrap();
        let plan = r#"{"models":["b.glb"],"sets":[{"name":"s","texture":256}],
            "views":[{"image":"p.png","turn":0,"scale":0.01,"origin":[50,50],"trust":["ball"]}]}"#;
        let (_, _, seen) = paint(&serde_json::from_str(plan).unwrap(), &dir, &dir.join("o.glb")).unwrap();
        let m = Model::load(&dir.join("o.glb")).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert!((0.35..0.6).contains(&seen), "the front half is seen, got {seen}");
        let tex = m.materials[0].base_color_tex.as_ref().unwrap();
        let mut checked = 0;
        for (p, uv) in m.mesh.vertices.iter().zip(&m.uvs).filter(|(p, _)| p[2] > 0.2 && p[0].abs() > 0.08) {
            let c = tex.get_pixel((uv[0] * 256.0) as u32 % 256, (uv[1] * 256.0) as u32 % 256).0;
            assert_eq!(p[0] < 0.0, c[0] > c[2], "at {p:?}: {c:?}");
            checked += 1;
        }
        assert!(checked > 100);
    }
}

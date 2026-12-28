//! `trellis carve`: a coloured model straight from pictures, without a neural network. The outline seen from
//! the front and the outline seen from the side cut the shape out of a block, the pictures paint it.
//!
//! Between the outlines the surface is rounded: the front outline is inflated like a balloon (a Poisson
//! equation), and the side view says how deep it may get at each height. One picture alone gives a balloon.
//! What no outline shows, such as an eye socket or the hollow of a cup, stays filled.

use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use serde::Deserialize;

use crate::paint::{Picture, Plan, Set, View};
use crate::sculpt::{finish, save, surface, Op, Part, Prim, Sculpted, Sculpture};

/// Rows of the grid the outlines are read on; the smallest detail is this share of the height.
const ROWS: usize = 256;
const NAME: &str = "carved";

fn one() -> f32 {
    1.0
}
fn faces() -> usize {
    20_000
}
fn texture() -> u32 {
    2048
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Carve {
    /// Pictures with a transparent or a plain light background, taken straight on. All show the whole object
    /// standing on the same ground, so its height is the same in each.
    pub front: PathBuf,
    /// Its left side: a figure looks to the left in this picture.
    #[serde(default)]
    pub left: Option<PathBuf>,
    /// Its right side: a figure looks to the right in this picture.
    #[serde(default)]
    pub right: Option<PathBuf>,
    #[serde(default)]
    pub back: Option<PathBuf>,
    /// Height in metres.
    #[serde(default = "one")]
    pub height: f32,
    /// Without a side picture: depth as a share of the width. Default: as deep as the outline is round.
    #[serde(default)]
    pub depth: Option<f32>,
    /// 0 rounds the shape between the outlines, 1 keeps it as square as a box.
    #[serde(default)]
    pub square: f32,
    #[serde(default = "faces")]
    pub faces: usize,
    #[serde(default = "texture")]
    pub texture_size: u32,
}

/// Where the object is in a picture.
struct Outline {
    pic: Picture,
    lo: [usize; 2],
    hi: [usize; 2],
}

impl Outline {
    fn read(path: &Path) -> Result<Self> {
        let pic = Picture::open(path)?;
        let on: Vec<usize> = (0..pic.w * pic.h).filter(|&i| pic.off[i] == 0).collect();
        ensure!(
            !on.is_empty() && on.len() * 100 < pic.w * pic.h * 97,
            "{}: the object cannot be told from the background. Use a transparent PNG, or a plain light background with room around the object",
            path.display()
        );
        let (mut lo, mut hi) = ([usize::MAX; 2], [0; 2]);
        for i in on {
            let p = [i % pic.w, i / pic.w];
            (lo, hi) = (std::array::from_fn(|k| lo[k].min(p[k])), std::array::from_fn(|k| hi[k].max(p[k] + 1)));
        }
        Ok(Self { pic, lo, hi })
    }

    /// Metres per pixel.
    fn scale(&self, height: f32) -> f32 {
        height / (self.hi[1] - self.lo[1]) as f32
    }

    /// Cells that show the object, `ROWS` rows with one empty column on each side.
    fn grid(&self) -> (Vec<bool>, usize) {
        let px = (self.hi[1] - self.lo[1]) as f32 / ROWS as f32;
        let w = ((self.hi[0] - self.lo[0]) as f32 / px).ceil() as usize + 2;
        let middle = (self.lo[0] + self.hi[0]) as f32 / 2.0;
        let cells = (0..ROWS * w).map(|i| {
            let x = middle + ((i % w) as f32 + 0.5 - w as f32 / 2.0) * px;
            let y = self.lo[1] as f32 + ((i / w) as f32 + 0.5) * px;
            x >= 0.0 && x < self.pic.w as f32 && self.pic.off[(y as usize).min(self.pic.h - 1) * self.pic.w + x as usize] == 0
        });
        (cells.collect(), w)
    }

    fn view(&self, image: &Path, turn: f32, height: f32) -> View {
        View {
            image: image.to_path_buf(),
            turn,
            scale: self.scale(height),
            origin: [(self.lo[0] + self.hi[0]) as f32 / 2.0, self.hi[1] as f32],
            mirror: false,
            through: false,
            weight: 1.0,
            only: Vec::new(),
            // One material has every colour of the picture.
            trust: vec![NAME.into()],
        }
    }
}

/// Unbroken stretches of a row, `from..to`.
fn runs(row: &[bool]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut from = None;
    for (i, on) in row.iter().chain([&false]).enumerate() {
        match (on, from) {
            (true, None) => from = Some(i),
            (false, Some(f)) => {
                out.push((f, i));
                from = None;
            }
            _ => {}
        }
    }
    out
}

/// Height squared of a balloon over the outline, in cells squared: -laplace(b) = 2, 0 outside. Over a long strip
/// that is a half circle.
fn balloon(on: &[bool], w: usize) -> Vec<f32> {
    let mut b = vec![0f32; on.len()];
    let h = on.len() / w;
    // Successive over-relaxation with the best factor for a square of this size.
    let over = 2.0 / (1.0 + (std::f32::consts::PI / w.max(h) as f32).sin());
    for _ in 0..3 * w.max(h) {
        let mut most = 0f32;
        for i in 0..on.len() {
            if on[i] {
                // The columns at the edge are empty, rows may not be.
                let up = if i >= w { b[i - w] } else { 0.0 };
                let down = if i + w < b.len() { b[i + w] } else { 0.0 };
                let step = over * ((b[i - 1] + b[i + 1] + up + down + 2.0) / 4.0 - b[i]);
                b[i] += step;
                most = most.max(step.abs());
            }
        }
        if most < 1e-2 {
            break;
        }
    }
    b
}

/// Cells to the outline for every cell outside it, city block distance.
fn outside(on: &[bool], w: usize) -> Vec<f32> {
    let mut d: Vec<f32> = on.iter().map(|o| if *o { 0.0 } else { 1e6 }).collect();
    let n = d.len();
    for i in 0..n {
        let left = if i % w > 0 { d[i - 1] } else { 1e6 };
        let up = if i >= w { d[i - w] } else { 1e6 };
        d[i] = d[i].min(left + 1.0).min(up + 1.0);
    }
    for i in (0..n).rev() {
        let right = if i % w + 1 < w { d[i + 1] } else { 1e6 };
        let down = if i + w < n { d[i + w] } else { 1e6 };
        d[i] = d[i].min(right + 1.0).min(down + 1.0);
    }
    d
}

/// The block the outlines cut, Z up and facing -Y as in `sculpt`.
pub struct Hull {
    cell: f32,
    w: usize,
    height: f32,
    /// Share of the depth the surface reaches, squared. Below 0 outside the outline.
    share: Vec<f32>,
    /// Half the depth at most, in metres: an arm is not as deep as the chest beside it.
    limit: Vec<f32>,
    /// Per row, middle and half depth of what the side view shows.
    depth: Vec<Vec<(f32, f32)>>,
    /// 1 round, more is squarer.
    gain: f32,
}

impl Hull {
    fn new(front: &Outline, side: Option<(&Outline, bool)>, job: &Carve) -> Self {
        let cell = job.height / ROWS as f32;
        let (on, w) = front.grid();
        let (mut share, out) = (balloon(&on, w), outside(&on, w));
        let mut limit = vec![f32::INFINITY; share.len()];
        let depth = match side {
            Some((side, looks_left)) => {
                let (seen, sw) = side.grid();
                for (y, row) in on.chunks(w).enumerate() {
                    let runs = runs(row);
                    let widest = runs.iter().map(|r| r.1 - r.0).max().unwrap_or(0);
                    for (a, b) in runs {
                        let cells = y * w + a..y * w + b;
                        let top = share[cells.clone()].iter().copied().fold(1e-6, f32::max);
                        share[cells.clone()].iter_mut().for_each(|s| *s /= top);
                        // Two legs are both as deep as the side shows; a hand beside them is about round.
                        let alone = ((0.95 - (b - a) as f32 / widest as f32) / 0.25).clamp(0.0, 1.0);
                        limit[cells].fill(0.6 * (b - a) as f32 * cell / alone);
                    }
                }
                // Rows of one limb agree with each other: the strictest within a few rows counts for all.
                const NEAR: usize = 8;
                let rows = limit.clone();
                for (i, l) in limit.iter_mut().enumerate() {
                    let (x, y) = (i % w, i / w);
                    *l = (y.saturating_sub(NEAR)..(y + NEAR + 1).min(ROWS)).map(|y| rows[y * w + x]).fold(f32::INFINITY, f32::min);
                }
                let sign = if looks_left { 1.0 } else { -1.0 };
                let middle = |a: usize, b: usize| ((a + b) as f32 / 2.0 - sw as f32 / 2.0) * cell * sign;
                let mut rows: Vec<Vec<(f32, f32)>> =
                    seen.chunks(sw).map(|r| runs(r).iter().map(|&(a, b)| (middle(a, b), (b - a) as f32 / 2.0 * cell)).collect()).collect();
                // A row the side view misses takes the one above it.
                for y in 1..rows.len() {
                    if rows[y].is_empty() {
                        rows[y] = rows[y - 1].clone();
                    }
                }
                rows
            }
            None => {
                let top = share.iter().copied().fold(1e-6, f32::max);
                share.iter_mut().for_each(|s| *s /= top);
                let half = job.depth.map_or(top.sqrt() * cell, |d| d * (w - 2) as f32 * cell / 2.0);
                vec![vec![(0.0, half)]; ROWS]
            }
        };
        for (s, d) in share.iter_mut().zip(&out) {
            if *d > 0.0 {
                *s = -0.08 * d;
            }
        }
        Self { cell, w, height: job.height, share, limit, depth, gain: 1.0 / (1.0 - 0.98 * job.square.clamp(0.0, 1.0)) }
    }

    /// About the distance to the surface, negative inside.
    pub(crate) fn distance(&self, [x, y, z]: [f32; 3]) -> f32 {
        let u = (x / self.cell + self.w as f32 / 2.0 - 0.5).clamp(0.0, self.w as f32 - 1.001);
        let v = ((self.height - z) / self.cell - 0.5).clamp(0.0, ROWS as f32 - 1.001);
        let (i, j, fu, fv) = (u as usize, v as usize, u.fract(), v.fract());
        let at = |a: usize, b: usize| self.share[(j + b) * self.w + i + a];
        let s = (at(0, 0) * (1.0 - fu) + at(1, 0) * fu) * (1.0 - fv) + (at(0, 1) * (1.0 - fu) + at(1, 1) * fu) * fv;
        let s = if s > 0.0 { (s * self.gain).min(1.0) } else { s };
        let near = v.round() as usize * self.w + u.round() as usize;
        let row = |j: usize| {
            let far = |&(middle, half): &(f32, f32)| {
                let half = half.min(self.limit[near]).max(self.cell);
                let a = (y - middle).abs() / half;
                half * (a * a - s) / (a + s.max(0.0).sqrt() + 0.2)
            };
            self.depth[j].iter().map(far).fold(f32::INFINITY, f32::min).min(self.height)
        };
        let inside = row(j) * (1.0 - fv) + row(j + 1) * fv;
        // Above the top, below the ground and beside the outline.
        let beside = x.abs() - self.w as f32 / 2.0 * self.cell;
        inside.max(-z).max(z - self.height).max(beside)
    }

    pub(crate) fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        let half = self.w as f32 / 2.0 * self.cell;
        let ends = self.depth.iter().flatten().flat_map(|&(m, h)| [m - h, m + h]);
        let (lo, hi) = ends.fold((0f32, 0f32), |(lo, hi), e| (lo.min(e), hi.max(e)));
        ([-half, lo, 0.0], [half, hi, self.height])
    }
}

/// Carves, paints and writes a GLB. Returns bytes, triangles and the share of the surface a picture shows.
pub fn carve(job: &Carve, out: &Path) -> Result<(u64, usize, f32)> {
    ensure!(job.height > 0.0 && job.height.is_finite(), "`height` must be above 0");
    ensure!(job.depth.is_none_or(|d| d > 0.0 && d <= 10.0), "`depth` must lie between 0 and 10");
    ensure!(job.faces >= 100, "`faces` must be 100 or more");
    let front = Outline::read(&job.front)?;
    let left = job.left.as_deref().map(Outline::read).transpose()?;
    let right = job.right.as_deref().map(Outline::read).transpose()?;
    let back = job.back.as_deref().map(Outline::read).transpose()?;
    let side = left.as_ref().map(|o| (o, true)).or(right.as_ref().map(|o| (o, false)));

    let hull = Hull::new(&front, side, job);
    let op = Op { prim: Prim::Hull(hull), blend: 0.0, cut: false };
    let mut mesh = crate::timed("carve", || surface(&[op], job.height / ROWS as f32))?;
    crate::clean::smooth(&mut mesh, 6);
    let mesh = crate::timed("simplify", || finish(mesh, job.faces));
    ensure!(!mesh.faces.is_empty(), "the outlines leave nothing over");

    let mut views = vec![front.view(&job.front, 0.0, job.height)];
    for (outline, path, turn) in [(&left, &job.left, 90.0), (&right, &job.right, -90.0)] {
        if let Some((o, path)) = outline.as_ref().zip(path.as_ref()) {
            // One side stands in for the other.
            views.push(View { mirror: left.is_none() || right.is_none(), ..o.view(path, turn, job.height) });
        }
    }
    views.push(match back.as_ref().zip(job.back.as_ref()) {
        Some((o, path)) => o.view(path, 180.0, job.height),
        None => View { through: true, ..front.view(&job.front, 180.0, job.height) },
    });
    let plain = Sculpture {
        parts: vec![Part {
            name: NAME.into(),
            color: [0.5; 3],
            roughness: 0.7,
            metallic: 0.0,
            cell: 1.0,
            faces: job.faces,
            shapes: vec![],
        }],
    };
    let bare = out.with_extension("bare.glb");
    save(&plain, &[Sculpted { name: NAME.into(), mesh }], &bare)?;
    let plan = Plan {
        models: vec![bare.clone()],
        views,
        sets: vec![Set { name: NAME.into(), texture: job.texture_size, materials: vec![] }],
        smooth_angle: 60.0,
        relief: 0.5,
    };
    let done = crate::paint::paint(&plan, Path::new(""), out);
    std::fs::remove_file(&bare).with_context(|| format!("removing {}", bare.display()))?;
    done
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Model;

    /// A picture of a disc, red on its left half, and one of a box half as wide as it is high.
    #[test]
    fn outlines_give_the_right_volume_and_colours() {
        let dir = std::env::temp_dir().join(format!("trellis-carve-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let picture = |name: &str, on: &dyn Fn(f32, f32) -> bool| {
            let p = dir.join(name);
            image::RgbaImage::from_fn(400, 400, |x, y| {
                let (u, v) = ((x as f32 - 199.5) / 150.0, (y as f32 - 199.5) / 150.0);
                let c = if u < 0.0 { [200, 30, 30] } else { [30, 30, 200] };
                image::Rgba([c[0], c[1], c[2], if on(u, v) { 255 } else { 0 }])
            })
            .save(&p)
            .unwrap();
            p
        };
        let disc = picture("disc.png", &|u, v| u.hypot(v) < 1.0);
        let slab = picture("slab.png", &|u, v| u.abs() < 0.5 && v.abs() < 1.0);
        let job = |v: serde_json::Value| -> Model {
            let out = dir.join("o.glb");
            carve(&serde_json::from_value(v).unwrap(), &out).unwrap();
            Model::load(&out).unwrap()
        };
        let volume = |m: &Model| {
            let mut m = m.mesh.clone();
            crate::clean::weld(&mut m, 1e-6);
            crate::clean::signed_volume(&m)
        };
        let ball = job(serde_json::json!({ "front": disc, "left": disc, "height": 2.0, "texture_size": 256 }));
        let want = 4.0 / 3.0 * std::f64::consts::PI;
        assert!((volume(&ball) / want - 1.0).abs() < 0.04, "ball {} instead of {want}", volume(&ball));
        let tex = ball.materials[0].base_color_tex.as_ref().unwrap();
        for (p, uv) in ball.mesh.vertices.iter().zip(&ball.uvs).filter(|(p, _)| p[2] > 0.85 && p[0].abs() > 0.1) {
            let c = tex.get_pixel((uv[0] * 256.0) as u32 % 256, (uv[1] * 256.0) as u32 % 256).0;
            assert_eq!(p[0] < 0.0, c[0] > c[2], "at {p:?}: {c:?}");
        }
        let square = job(serde_json::json!({ "front": slab, "right": slab, "height": 2.0, "square": 1.0, "texture_size": 256 }));
        assert!((volume(&square) / 2.0 - 1.0).abs() < 0.06, "box {} instead of 2", volume(&square));
        let one = job(serde_json::json!({ "front": disc, "depth": 0.5, "height": 2.0, "texture_size": 256 }));
        let (lo, hi) = one.mesh.bounds();
        assert!(((hi[2] - lo[2]) - 1.0).abs() < 0.05, "half as deep as wide, got {}", hi[2] - lo[2]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_picture_without_background_is_refused() {
        let p = std::env::temp_dir().join(format!("trellis-carve-full-{}.png", std::process::id()));
        image::RgbImage::from_pixel(50, 50, image::Rgb([40, 90, 20])).save(&p).unwrap();
        let e = Outline::read(&p).err().unwrap().to_string();
        std::fs::remove_file(&p).unwrap();
        assert!(e.contains("background"), "{e}");
    }
}

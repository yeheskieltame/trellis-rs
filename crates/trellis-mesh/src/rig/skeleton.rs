//! Places a skeleton in a standing figure from its shape alone: legs are what stands on the ground,
//! arms, head and tail are what sticks out when walking away from the hips through the body.

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

use super::solid::{Solid, FAR, STEP};
use crate::mesh::{add, cross, dot, norm, scale, sub};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Biped,
    Quadruped,
}

#[derive(Clone, Debug, Serialize)]
pub struct Bone {
    pub name: String,
    /// Index of an earlier bone.
    pub parent: Option<usize>,
    pub head: [f32; 3],
    pub tail: [f32; 3],
}

#[derive(Clone, Debug)]
pub struct Skeleton {
    pub kind: Kind,
    pub bones: Vec<Bone>,
    /// Horizontal unit vector the figure faces. Its left is `up x forward`.
    pub forward: [f32; 3],
    pub height: f32,
    /// What could not be found, in words.
    pub notes: Vec<String>,
}

const UP: [f32; 3] = [0.0, 1.0, 0.0];

/// Cells of a limb ordered by a distance along it, as a line through the middle of each slice.
struct Line(Vec<[f32; 3]>);

impl Line {
    /// `key` grows along the limb. Slices are `width` wide.
    fn new(solid: &Solid, cells: &[usize], key: impl Fn(usize) -> f32, width: f32) -> Self {
        let lo = cells.iter().map(|&i| key(i)).fold(f32::INFINITY, f32::min);
        let mut slices: Vec<Vec<usize>> = Vec::new();
        for &i in cells {
            let s = ((key(i) - lo) / width) as usize;
            if slices.len() <= s {
                slices.resize(s + 1, Vec::new());
            }
            slices[s].push(i);
        }
        Line(slices.iter().filter(|s| !s.is_empty()).map(|s| solid.centroid(s)).collect())
    }

    fn length(&self) -> f32 {
        self.0.windows(2).map(|w| norm(sub(w[1], w[0]))).sum()
    }

    /// The point at this share of the length.
    fn at(&self, share: f32) -> [f32; 3] {
        let mut left = share * self.length();
        for w in self.0.windows(2) {
            let d = norm(sub(w[1], w[0]));
            if left <= d {
                return add(w[0], scale(sub(w[1], w[0]), left / d.max(1e-9)));
            }
            left -= d;
        }
        *self.0.last().unwrap_or(&[0.0; 3])
    }
}

/// A part that stands on the ground, up to where it joins the body.
struct Leg {
    cells: Vec<usize>,
    top: usize,
}

struct Finder<'a> {
    solid: &'a Solid,
    cells: Vec<usize>,
    /// First and last layer of the figure.
    base: usize,
    layers: usize,
}

impl Finder<'_> {
    fn layer(&self, i: usize) -> usize {
        self.solid.coords(i)[1] - self.base
    }

    fn y(&self, share: f32) -> f32 {
        self.solid.origin[1] + (self.base as f32 + share * self.layers as f32) * self.solid.cell
    }

    /// Cuts the figure at rising heights and counts the separate pieces below the cut that stand on the
    /// ground and reach the cut. Returns the legs at the highest cut that still has `n` of them.
    fn legs(&self, n: usize) -> Option<Vec<Leg>> {
        let min = self.cells.len() / 400;
        let low = self.layers * 15 / 100;
        for top in (self.layers * 8 / 100..self.layers * 65 / 100).rev() {
            let below: Vec<usize> = self.cells.iter().copied().filter(|&i| self.layer(i) < top).collect();
            let legs: Vec<Leg> = self
                .solid
                .groups(&below)
                .into_iter()
                .filter(|g| {
                    let (lo, hi) = g.iter().fold((usize::MAX, 0), |(l, h), &i| (l.min(self.layer(i)), h.max(self.layer(i))));
                    g.len() > min && lo < low.min(top / 2) && hi + 1 == top
                })
                .map(|cells| Leg { cells, top })
                .collect();
            if legs.len() == n && legs[n - 1].cells.len() * 4 > legs[0].cells.len() {
                return Some(legs);
            }
        }
        None
    }

    fn slice(&self, cells: &[usize], share: f32) -> Vec<usize> {
        let at = (share * self.layers as f32) as usize;
        cells.iter().copied().filter(|&i| self.layer(i).abs_diff(at) <= 1).collect()
    }

    /// Hip, knee, ankle and toe. `hip` is the height of the joint above the ground.
    fn leg_joints(&self, leg: &Leg, hip: f32, forward: [f32; 3]) -> [[f32; 3]; 4] {
        let top = leg.top as f32 / self.layers as f32;
        let mid = |share: f32| {
            let s = self.slice(&leg.cells, share.min(top - 0.02));
            let mut p = self.solid.centroid(&s);
            p[1] = self.y(share);
            p
        };
        let ankle = mid(0.085 * hip);
        let reach = leg.cells.iter().filter(|&&i| (self.layer(i) as f32) < 0.12 * hip * self.layers as f32);
        let toe = reach.map(|&i| dot(sub(self.solid.center(i), ankle), forward)).fold(0.0, f32::max);
        let mut tip = add(ankle, scale(forward, toe));
        tip[1] = self.y(0.25 * 0.085 * hip);
        [mid(hip), mid(0.55 * hip), ankle, tip]
    }
}

/// Something that sticks out: its cells and how far it reaches past the place where it splits off.
struct Tip {
    cells: Vec<usize>,
    end: [f32; 3],
    length: f32,
}

/// Finds what sticks out of the body, going from far to near: a piece starts at its farthest cell and
/// ends where it meets another piece that is long enough to count itself.
fn tips(solid: &Solid, dist: &[u32], min_length: u32) -> Vec<Tip> {
    let mut order: Vec<usize> = (0..dist.len()).filter(|&i| dist[i] != FAR).collect();
    order.sort_unstable_by_key(|&i| (std::cmp::Reverse(dist[i]), i));
    let mut root: Vec<u32> = vec![u32::MAX; dist.len()];
    fn find(root: &mut [u32], mut i: usize) -> usize {
        while root[i] as usize != i {
            root[i] = root[root[i] as usize];
            i = root[i] as usize;
        }
        i
    }
    // The root of a piece is its farthest cell. `split` is where it first met another long piece.
    let mut split: rustc_hash::FxHashMap<usize, u32> = Default::default();
    for &i in &order {
        root[i] = i as u32;
        let mut met = Vec::new();
        solid.near(i, 3, |j, _| {
            if root[j] != u32::MAX && j != i {
                met.push(j);
            }
        });
        for j in met {
            let (a, b) = (find(&mut root, i), find(&mut root, j));
            if a == b {
                continue;
            }
            let (old, young) = if (dist[a], b) > (dist[b], a) { (a, b) } else { (b, a) };
            if dist[young] - dist[i] >= min_length {
                split.entry(young).or_insert(dist[i]);
                split.entry(old).or_insert(dist[i]);
            }
            root[young] = old as u32;
        }
    }
    let mut out: Vec<Tip> = split
        .into_iter()
        .map(|(tip, level)| {
            let mut cells = vec![tip];
            let mut seen: rustc_hash::FxHashSet<usize> = [tip].into_iter().collect();
            let mut at = 0;
            while at < cells.len() {
                let i = cells[at];
                at += 1;
                solid.near(i, 3, |j, _| {
                    if dist[j] != FAR && dist[j] > level && seen.insert(j) {
                        cells.push(j);
                    }
                });
            }
            Tip { cells, end: solid.center(tip), length: (dist[tip] - level) as f32 / STEP * solid.cell }
        })
        .collect();
    out.sort_by(|a, b| b.length.total_cmp(&a.length).then(a.end[0].total_cmp(&b.end[0])));
    out
}

pub fn find_skeleton(solid: &Solid, kind: Option<Kind>) -> Result<Skeleton> {
    let cells: Vec<usize> = (0..solid.len()).filter(|&i| solid.inside[i]).collect();
    // Loose bits must not decide where the ground is.
    let cells = solid.groups(&cells).into_iter().next().unwrap_or_default();
    let (lo, hi) = cells.iter().fold((usize::MAX, 0), |(l, h), &i| (l.min(solid.coords(i)[1]), h.max(solid.coords(i)[1])));
    if cells.len() < 500 || hi < lo + 16 {
        bail!("the model is too flat or too thin to hold a skeleton");
    }
    let f = Finder { solid, cells, base: lo, layers: hi - lo + 1 };
    let four = if kind == Some(Kind::Biped) { None } else { f.legs(4) };
    if let Some(legs) = four {
        return Ok(quadruped(&f, legs));
    }
    let two = if kind == Some(Kind::Quadruped) { None } else { f.legs(2) };
    if let Some(legs) = two {
        return Ok(biped(&f, legs));
    }
    bail!(
        "found no {} separate legs on the ground: the figure must stand upright (Y up) with gaps between its legs",
        match kind {
            Some(Kind::Biped) => "two",
            Some(Kind::Quadruped) => "four",
            None => "two or four",
        }
    )
}

struct Builder(Vec<Bone>);

impl Builder {
    fn add(&mut self, name: impl Into<String>, parent: Option<usize>, head: [f32; 3], tail: [f32; 3]) -> usize {
        // A bone without a length has no direction.
        let tail = if norm(sub(tail, head)) < 1e-5 { add(head, [0.0, 1e-3, 0.0]) } else { tail };
        self.0.push(Bone { name: name.into(), parent, head, tail });
        self.0.len() - 1
    }

    /// Bones along the points, each the child of the one before.
    fn chain(&mut self, names: &[String], parent: usize, points: &[[f32; 3]]) {
        let mut parent = parent;
        for (name, p) in names.iter().zip(points.windows(2)) {
            parent = self.add(name, Some(parent), p[0], p[1]);
        }
    }
}

fn flat(v: [f32; 3]) -> [f32; 3] {
    let v = [v[0], 0.0, v[2]];
    scale(v, 1.0 / norm(v).max(1e-9))
}

fn biped(f: &Finder, mut legs: Vec<Leg>) -> Skeleton {
    let s = f.solid;
    let n = f.layers as f32;
    let height = n * s.cell;
    let crotch = legs[0].top as f32 / n;
    // Toes stick out in front of the ankles.
    let low = |leg: &Leg, a: f32, b: f32| {
        let part: Vec<usize> = leg.cells.iter().copied().filter(|&i| (a..b).contains(&(f.layer(i) as f32 / n))).collect();
        s.centroid(&part)
    };
    let c: Vec<[f32; 3]> = legs.iter().map(|l| s.centroid(&l.cells)).collect();
    let across = flat(sub(c[1], c[0]));
    let mut forward = cross(across, UP);
    let toes: f32 = legs.iter().map(|l| dot(sub(low(l, 0.0, 0.04), low(l, 0.09, 0.16)), forward)).sum();
    if toes < 0.0 {
        forward = scale(forward, -1.0);
    }
    let left = cross(UP, forward);
    if dot(sub(c[0], c[1]), left) < 0.0 {
        legs.swap(0, 1);
    }
    // The joint sits above the crotch by about the radius of the thigh.
    let thigh = f.slice(&legs[0].cells, crotch - 0.03).len() as f32 / 3.0;
    let hip = (crotch + (thigh / std::f32::consts::PI).sqrt() / n * 0.75).min(0.6);
    let joints = [f.leg_joints(&legs[0], hip, forward), f.leg_joints(&legs[1], hip, forward)];

    let in_leg: rustc_hash::FxHashSet<usize> = legs.iter().flat_map(|l| l.cells.iter().copied()).collect();
    let inside: rustc_hash::FxHashSet<usize> = f.cells.iter().copied().collect();
    let body = |i: usize| inside.contains(&i) && !in_leg.contains(&i);
    let middle = scale(add(joints[0][0], joints[1][0]), 0.5);
    let start: Vec<(usize, u32)> = f.slice(&f.cells, crotch + 0.02).into_iter().filter(|&i| body(i)).map(|i| (i, 0)).collect();
    // Hanging hands may be as low as the crotch; only the hips may be a start.
    let start: Vec<(usize, u32)> = start
        .into_iter()
        .filter(|&(i, _)| dot(sub(s.center(i), middle), left).abs() < 1.6 * norm(sub(joints[0][0], joints[1][0])).max(0.05 * height))
        .collect();
    let dist = s.distance(&start, body);
    let found = tips(s, &dist, (0.1 * n * STEP) as u32);

    let mut notes = Vec::new();
    let side = |p: [f32; 3]| dot(sub(p, middle), left);
    let arm = |sign: f32| found.iter().find(|t| sign * side(t.end) > 0.1 * height && t.end[1] < f.y(0.97));
    let arms = [arm(1.0), arm(-1.0)];
    let is_arm: rustc_hash::FxHashSet<usize> = arms.iter().flatten().flat_map(|t| t.cells.iter().copied()).collect();
    let trunk: Vec<usize> = f.cells.iter().copied().filter(|&i| body(i) && !is_arm.contains(&i)).collect();
    let arm_points = arms.map(|a| {
        a.map(|t| {
            let line = Line::new(s, &t.cells, |i| dist[i] as f32 / STEP, 2.0);
            // The arm only comes free of the body outside the shoulder. Follow it back in to where the
            // chest is wide enough to carry it.
            let (free, on) = (line.at(0.06), line.at(0.3));
            let back = scale(sub(free, on), 1.0 / norm(sub(free, on)).max(1e-9));
            let low = ((free[1] - f.y(0.0)) / height - 0.1).max(crotch + 0.05);
            let chest = f.slice(&trunk, low).iter().map(|&i| side(s.center(i)).abs()).fold(0.0, f32::max);
            let inward = -dot(back, left) * side(free).signum();
            let step = if inward > 0.2 { (side(free).abs() - 0.95 * chest) / inward } else { 0.0 };
            let mut root = add(free, scale(back, step.clamp(0.0, 0.16 * height)));
            // An arm held forward does not start behind the back.
            let depth = s.centroid(&f.slice(&trunk, low));
            root = add(root, scale(forward, dot(sub(depth, root), forward)));
            let mut points = vec![root];
            points.extend((3..=50).map(|k| line.at(k as f32 / 50.0)));
            let line = Line(points);
            [0.0, 0.41, 0.75, 1.0].map(|x| line.at(x))
        })
    });
    let shoulder = match &arm_points {
        [Some(a), Some(b)] => 0.5 * (a[0][1] + b[0][1]),
        [Some(a), None] | [None, Some(a)] => a[0][1],
        [None, None] => f.y(crotch + 0.62 * (1.0 - crotch)),
    };
    let shoulder = ((shoulder - f.y(0.0)) / height).clamp(crotch + 0.15, 0.92);
    // The neck is the thinnest slice between shoulders and head.
    let widths: Vec<(usize, f32)> = (0..=((0.97 - shoulder) * n) as usize)
        .map(|k| shoulder + k as f32 / n)
        .map(|y| (f.slice(&trunk, y).len(), y))
        .filter(|w| w.0 > 0)
        .collect();
    let until = shoulder + 0.6 * (1.0 - shoulder);
    let neck = widths.iter().filter(|w| w.1 <= until).min_by_key(|w| w.0).map_or(shoulder + 0.05, |w| w.1);
    let mid = |share: f32| {
        let mut p = s.centroid(&f.slice(&trunk, share));
        // The trunk is symmetric: keep the bones on the middle line.
        let off = dot(sub(p, middle), left);
        p = sub(p, scale(left, off));
        p[1] = f.y(share);
        p
    };
    let root = hip + 0.02;
    let neck_base = (0.5 * (shoulder + neck)).max(shoulder);
    let up = |t: f32| root + t * (neck_base - root);
    let line = [root, up(0.25), up(0.55), neck_base, neck.max(neck_base + 0.01), 1.0].map(mid);

    let mut b = Builder(Vec::new());
    let pelvis = b.add("pelvis", None, line[0], line[1]);
    let spine = b.add("spine", Some(pelvis), line[1], line[2]);
    let chest = b.add("chest", Some(spine), line[2], line[3]);
    let neck = b.add("neck", Some(chest), line[3], line[4]);
    b.add("head", Some(neck), line[4], line[5]);
    for (tag, j) in ["L", "R"].iter().zip(&joints) {
        b.chain(&["thigh", "shin", "foot"].map(|x| format!("{x}_{tag}")), pelvis, j);
    }
    for ((tag, sign), points) in [("L", 1.0), ("R", -1.0)].iter().zip(&arm_points) {
        let Some(p) = points else {
            notes.push(format!("no separate {} arm: it moves with the chest", if *tag == "L" { "left" } else { "right" }));
            continue;
        };
        let inner = add(mid(shoulder), scale(left, sign * 0.02 * height));
        b.chain(&["clavicle", "upper_arm", "forearm", "hand"].map(|x| format!("{x}_{tag}")), chest, &[inner, p[0], p[1], p[2], p[3]]);
    }
    Skeleton { kind: Kind::Biped, bones: b.0, forward, height, notes }
}

fn quadruped(f: &Finder, legs: Vec<Leg>) -> Skeleton {
    let s = f.solid;
    let n = f.layers as f32;
    let height = n * s.cell;
    let top = legs[0].top as f32 / n;
    let upper: Vec<usize> = f.cells.iter().copied().filter(|&i| f.layer(i) >= legs[0].top).collect();
    // The body is longest along the way it walks.
    let c = s.centroid(&upper);
    let (mut xx, mut xz, mut zz) = (0f64, 0f64, 0f64);
    for &i in &upper {
        let d = sub(s.center(i), c);
        xx += (d[0] * d[0]) as f64;
        xz += (d[0] * d[2]) as f64;
        zz += (d[2] * d[2]) as f64;
    }
    let angle = 0.5 * (2.0 * xz).atan2(xx - zz);
    let mut forward = [angle.cos() as f32, 0.0, angle.sin() as f32];
    let mut feet: Vec<(Leg, [f32; 3])> = legs
        .into_iter()
        .map(|l| {
            let at = s.centroid(&f.slice(&l.cells, top * 0.8));
            (l, at)
        })
        .collect();
    let along = |p: [f32; 3], fwd: [f32; 3]| dot(sub(p, c), fwd);
    feet.sort_by(|a, b| along(b.1, forward).total_cmp(&along(a.1, forward)));
    // More of the body sticks out beyond the front legs: the head. A tail is thin.
    let ends = [along(scale(add(feet[0].1, feet[1].1), 0.5), forward), along(scale(add(feet[2].1, feet[3].1), 0.5), forward)];
    let beyond = |lo: f32| upper.iter().filter(|&&i| along(s.center(i), forward) > lo).count();
    if beyond(ends[0]) < upper.len() - beyond(ends[1]) {
        forward = scale(forward, -1.0);
        feet.reverse();
    }
    let left = cross(UP, forward);
    for pair in feet.chunks_mut(2) {
        if dot(sub(pair[0].1, pair[1].1), left) < 0.0 {
            pair.swap(0, 1);
        }
    }
    let front = along(scale(add(feet[0].1, feet[1].1), 0.5), forward);
    let back = along(scale(add(feet[2].1, feet[3].1), 0.5), forward);
    // Middle of the body across, at this place along it; the spine runs above the middle.
    let mid = |x: f32| {
        let part: Vec<usize> = upper.iter().copied().filter(|&i| (along(s.center(i), forward) - x).abs() < 1.5 * s.cell).collect();
        if part.is_empty() {
            return add(c, scale(forward, x));
        }
        let mut p = s.centroid(&part);
        let high = part.iter().map(|&i| s.center(i)[1]).fold(f32::MIN, f32::max);
        p[1] += 0.3 * (high - p[1]);
        p
    };
    let (hips, chest_at) = (mid(back), mid(front));
    // Whatever the legs cannot explain, seen from the hips: the tail behind, the head in front.
    let in_leg: rustc_hash::FxHashSet<usize> = feet.iter().flat_map(|l| l.0.cells.iter().copied()).collect();
    let inside: rustc_hash::FxHashSet<usize> = f.cells.iter().copied().collect();
    let start: Vec<(usize, u32)> = upper.iter().copied().filter(|&i| norm(sub(s.center(i), hips)) < 2.0 * s.cell).map(|i| (i, 0)).collect();
    let dist = s.distance(&start, |i| inside.contains(&i) && !in_leg.contains(&i));
    let found = tips(s, &dist, (0.12 * n * STEP) as u32);
    let tail = found.iter().find(|t| along(t.end, forward) < back - 0.05 * height && t.cells.len() * 12 < upper.len());
    let nose = upper.iter().copied().filter(|&i| dist[i] != FAR && along(s.center(i), forward) > front).max_by_key(|&i| (dist[i], i));
    let nose = nose.map_or(add(chest_at, scale(forward, 0.2 * height)), |i| s.center(i));
    let head_line = |t: f32| add(chest_at, scale(sub(nose, chest_at), t));

    let mut b = Builder(Vec::new());
    let along_spine = |t: f32| mid(back + t * (front - back));
    let points = [hips, along_spine(0.35), along_spine(0.7), chest_at, head_line(0.4), nose];
    let pelvis = b.add("pelvis", None, points[0], points[1]);
    let spine = b.add("spine", Some(pelvis), points[1], points[2]);
    let chest = b.add("chest", Some(spine), points[2], points[3]);
    let neck = b.add("neck", Some(chest), points[3], points[4]);
    b.add("head", Some(neck), points[4], points[5]);
    for (k, tag) in ["FL", "FR", "BL", "BR"].iter().enumerate() {
        let hip = top + 0.25 * (((if k < 2 { chest_at } else { hips })[1] - f.y(0.0)) / height - top).max(0.0);
        let j = f.leg_joints(&feet[k].0, hip, forward);
        let parent = if k < 2 { chest } else { pelvis };
        b.chain(&["thigh", "shin", "foot"].map(|x| format!("{x}_{tag}")), parent, &j);
    }
    let mut notes = Vec::new();
    match tail {
        Some(t) => {
            let line = Line::new(s, &t.cells, |i| dist[i] as f32 / STEP, 2.0);
            let p = [0.0, 0.33, 0.66, 1.0].map(|x| line.at(x));
            b.chain(&["tail_1", "tail_2", "tail_3"].map(String::from), pelvis, &p);
        }
        None => notes.push("no separate tail".into()),
    }
    Skeleton { kind: Kind::Quadruped, bones: b.0, forward, height, notes }
}

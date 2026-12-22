//! Motion for a skeleton. Two legged figures get our own [`walk`]. BoneDry computes the rest; it writes every
//! bone on its own in world space, so [`from_bonedry`] turns that into rotations relative to the parent,
//! which every game engine expects.

use anyhow::{ensure, Context, Result};

use super::skeleton::{Kind, Skeleton};
use crate::glb::File;
use crate::mesh::{add, cross, dot, norm, scale, sub};

/// `x, y, z, w`
pub type Quat = [f32; 4];

pub fn qmul(a: Quat, b: Quat) -> Quat {
    let [ax, ay, az, aw] = a;
    let [bx, by, bz, bw] = b;
    [
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ]
}

pub fn conj(q: Quat) -> Quat {
    [-q[0], -q[1], -q[2], q[3]]
}

pub fn rotate(q: Quat, v: [f32; 3]) -> [f32; 3] {
    let u = [q[0], q[1], q[2]];
    let t = scale(cross(u, v), 2.0);
    add(add(v, scale(t, q[3])), cross(u, t))
}

/// The shortest turn from one direction to another.
pub fn between(a: [f32; 3], b: [f32; 3]) -> Quat {
    let (a, b) = (scale(a, 1.0 / norm(a).max(1e-9)), scale(b, 1.0 / norm(b).max(1e-9)));
    let c = cross(a, b);
    let q = [c[0], c[1], c[2], 1.0 + dot(a, b)];
    let n = q.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n < 1e-6 {
        [0.0, 0.0, 1.0, 0.0]
    } else {
        q.map(|x| x / n)
    }
}

pub struct Clip {
    pub name: String,
    pub times: Vec<f32>,
    /// Per bone, per frame, relative to the parent bone.
    pub rotations: Vec<Vec<Quat>>,
    /// Position of the first bone per frame.
    pub root: Vec<[f32; 3]>,
    /// How far the figure should be moved per loop so that its feet do not slide. 0 if unknown.
    pub travel: f32,
}

fn about(axis: [f32; 3], degrees: f32) -> Quat {
    let (s, c) = (degrees.to_radians() * 0.5).sin_cos();
    [axis[0] * s, axis[1] * s, axis[2] * s, c]
}

/// A smooth loop through ten values, `t` in loops.
fn periodic(v: &[f32; 10], t: f32) -> f32 {
    let x = t.rem_euclid(1.0) * 10.0;
    let (i, t) = (x as usize, x.fract());
    let [a, b, c, d] = [9, 0, 1, 2].map(|k| v[(i + k) % 10]);
    0.5 * (2.0 * b + (c - a) * t + (2.0 * a - 5.0 * b + 4.0 * c - d) * t * t + (3.0 * b - a - 3.0 * c + d) * t * t * t)
}

/// Joint angles of a walking adult every tenth of a step cycle, starting when the heel lands: the usual
/// curves of gait analysis, in degrees of flexion.
const HIP: [f32; 10] = [25.0, 22.0, 13.0, 4.0, -5.0, -11.0, -4.0, 14.0, 25.0, 28.0];
const KNEE: [f32; 10] = [4.0, 14.0, 15.0, 9.0, 5.0, 12.0, 36.0, 60.0, 50.0, 18.0];
const ANKLE: [f32; 10] = [0.0, -5.0, 2.0, 6.0, 10.0, 9.0, -12.0, -5.0, 1.0, 2.0];
/// Frames of one loop; the last one repeats the first.
const FRAMES: usize = 33;

struct Walker<'a> {
    s: &'a Skeleton,
    left: [f32; 3],
    feet: [usize; 2],
    /// Degrees each leg turns inwards: walking feet land closer together than standing ones.
    splay: [f32; 2],
}

impl Walker<'_> {
    /// Rotations relative to the parents at `t` loops, and heel and toe of both soles seen from the hips.
    /// `bend` lifts a foot by bending its knee so many degrees more.
    fn pose(&self, t: f32, bend: [f32; 2]) -> (Vec<Quat>, [[[f32; 3]; 2]; 2]) {
        let (s, up, left) = (self.s, [0.0, 1.0, 0.0], self.left);
        let turn = |yaw: f32, list: f32, pitch: f32| qmul(about(up, yaw), qmul(about(s.forward, list), about(left, pitch)));
        let wave = |shift: f32| (std::f32::consts::TAU * (t - shift)).cos();
        // Positive yaw brings the right hip forward, positive list lifts the left one.
        let (yaw, list) = (-5.0 * wave(0.0), 3.0 * wave(0.15));
        let (mut own, mut world, mut place) = (Vec::new(), Vec::<Quat>::new(), Vec::<[f32; 3]>::new());
        for (k, b) in s.bones.iter().enumerate() {
            let (name, side) = (b.name.trim_end_matches("_L").trim_end_matches("_R"), b.name.ends_with("_R") as usize);
            let (t, bend) = (t + 0.5 * side as f32, bend[side]);
            let half = 0.5 * side as f32;
            let q = match name {
                "pelvis" => turn(yaw, list, 2.0),
                "spine" => turn(-yaw, -0.7 * list, 1.0),
                "chest" => turn(-0.9 * yaw, -0.5 * list, 1.0),
                "neck" => turn(0.5 * yaw, 0.1 * list, -2.0),
                "head" => turn(0.4 * yaw, 0.1 * list, -2.0),
                "thigh" => qmul(about(left, -periodic(&HIP, t) - 0.5 * bend), about(s.forward, -self.splay[side] - 0.6 * list)),
                "shin" => about(left, periodic(&KNEE, t) + bend),
                "foot" => qmul(about(left, -periodic(&ANKLE, t) - 0.5 * bend), about(s.forward, self.splay[side] - 0.4 * list)),
                "upper_arm" => qmul(about(left, 4.0 + 21.0 * wave(half)), arm_down(s, k)),
                "forearm" => {
                    let rest = arm_down(s, b.parent.unwrap_or(0));
                    qmul(conj(rest), qmul(about(left, 11.0 * wave(half + 0.05) - 20.0), rest))
                }
                _ => [0.0, 0.0, 0.0, 1.0],
            };
            own.push(q);
            match b.parent {
                Some(p) => {
                    world.push(qmul(world[p], q));
                    place.push(add(place[p], rotate(world[p], sub(b.head, s.bones[p].head))));
                }
                None => {
                    world.push(q);
                    place.push([0.0; 3]);
                }
            }
        }
        let soles = self.feet.map(|k| {
            let b = &s.bones[k];
            let mut long = sub(b.tail, b.head);
            long[1] = 0.0;
            [scale(long, -0.45), long].map(|d| add(place[k], rotate(world[k], [d[0], -b.head[1], d[2]])))
        });
        (own, soles)
    }
}

/// A walk on the spot for a two legged figure. The leg that carries sets the height of the hips, the other
/// one bends as much as it needs to clear the ground.
pub fn walk(s: &Skeleton) -> Result<Clip> {
    let find = |n: &str| s.bones.iter().position(|b| b.name == n).with_context(|| format!("the skeleton has no {n}"));
    let left = cross([0.0, 1.0, 0.0], s.forward);
    let splay = |side: &str| -> Result<f32> {
        let d = sub(s.bones[find(&format!("foot_{side}"))?].head, s.bones[find(&format!("thigh_{side}"))?].head);
        Ok(0.3 * dot(d, left).atan2(-d[1]).to_degrees())
    };
    let w = Walker { s, left, feet: [find("foot_L")?, find("foot_R")?], splay: [splay("L")?, splay("R")?] };
    let time = |f: usize| f as f32 / (FRAMES - 1) as f32;
    let depth = |sole: &[[f32; 3]; 2]| -sole[0][1].min(sole[1][1]);

    let loops = FRAMES - 1;
    let mut height: Vec<f32> = (0..loops).map(|f| depth(&w.pose(time(f), [0.0; 2]).1[(f >= loops / 2) as usize])).collect();
    for _ in 0..3 {
        // Rounds the kink at landing, never higher than the leg reaches.
        height = (0..loops)
            .map(|f| (0.25 * height[(f + loops - 1) % loops] + 0.5 * height[f] + 0.25 * height[(f + 1) % loops]).min(height[f]))
            .collect();
    }
    let (mut rotations, mut root, mut soles) = (vec![Vec::new(); s.bones.len()], Vec::new(), Vec::new());
    for f in 0..FRAMES {
        let (t, h) = (time(f), height[f % loops]);
        let bend = [0, 1].map(|side| {
            let own = (t + 0.5 * side as f32).fract();
            let clear = 0.012 * s.height * (1.0 - ((own - 0.8) / 0.14).powi(2)).max(0.0);
            let (mut lo, mut hi) = (0.0, 60.0);
            for _ in 0..12 {
                let mid = 0.5 * (lo + hi);
                if depth(&w.pose(t, [mid; 2]).1[side]) > h - clear {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            if hi < 0.05 {
                0.0
            } else {
                hi
            }
        });
        let (own, sole) = w.pose(t, bend);
        own.into_iter().zip(&mut rotations).for_each(|(q, r)| r.push(q));
        let sway = scale(left, 0.012 * s.height * (std::f32::consts::TAU * (t - 0.3)).cos());
        root.push(add([s.bones[0].head[0], h, s.bones[0].head[2]], sway));
        soles.push(sole);
    }
    // The carrying sole moves back as fast as the body should move on.
    let travel = (1..FRAMES)
        .map(|f| {
            let side = (f > loops / 2) as usize;
            let middle = |f: usize| scale(add(soles[f][side][0], soles[f][side][1]), 0.5);
            dot(sub(middle(f - 1), middle(f)), s.forward)
        })
        .sum();
    let seconds = 1.12 * (s.height / 1.8).sqrt();
    Ok(Clip { name: "walk".into(), times: (0..FRAMES).map(|f| seconds * time(f)).collect(), rotations, root, travel })
}

/// BoneDry's world: metres, Z up, facing +X. Its GLB files are the same turned to Y up.
fn to_bonedry(s: &Skeleton, p: [f32; 3]) -> [f32; 3] {
    let left = cross([0.0, 1.0, 0.0], s.forward);
    [dot(p, s.forward), dot(p, left), p[1]].map(|x| x / s.height)
}

/// The script that makes BoneDry move this skeleton. It sees a figure one metre tall, whatever the size.
pub fn script(s: &Skeleton) -> String {
    use std::fmt::Write;
    let mut out = String::from("rig = skeleton(\"rig\")\n");
    for b in &s.bones {
        let p = |p| {
            let [x, y, z] = to_bonedry(s, p);
            format!("({x:.5},{y:.5},{z:.5})")
        };
        let parent = b.parent.map(|p| format!(", parent=\"{}\"", s.bones[p].name)).unwrap_or_default();
        let tag = match b.name.split_once('_') {
            Some(("thigh" | "shin" | "foot", side)) => format!(", tag=\"leg_{side}\""),
            Some((_, side @ ("L" | "R"))) => format!(", tag=\"arm_{side}\""),
            _ if b.name.ends_with("_L") => ", tag=\"arm_L\"".into(),
            _ if b.name.ends_with("_R") => ", tag=\"arm_R\"".into(),
            _ => String::new(),
        };
        let _ = writeln!(out, "  | bone(\"{}\"{parent}, head={}, tail={}{tag})", b.name, p(b.head), p(b.tail));
    }
    let motion = match s.kind {
        Kind::Biped => "animate(name=\"idle\", duration=2.4, fps=30, loop=true) | idle_breathe(amp=1.0)",
        Kind::Quadruped => "animate(name=\"walk\", duration=1.0, fps=30, loop=true) | quadruped_gait(\"trot\", speed=0.8)",
    };
    let _ = writeln!(out, "clip = rig | {motion}");
    out
}

/// Reads the clip out of the GLB BoneDry wrote for [`script`].
pub fn from_bonedry(file: &File, s: &Skeleton, name: &str) -> Result<Clip> {
    let anim = &file.doc["animations"][0];
    let nodes = file.doc["nodes"].as_array().context("no nodes")?;
    let track = |bone: &str, path: &str| -> Result<(Vec<[f32; 1]>, usize)> {
        let channel = anim["channels"].as_array().into_iter().flatten().find(|c| {
            c["target"]["path"] == path
                && c["target"]["node"].as_u64().is_some_and(|n| nodes.get(n as usize).is_some_and(|n| n["name"] == bone))
        });
        let sampler = channel.with_context(|| format!("no {path} for {bone}"))?["sampler"].as_u64().context("sampler")? as usize;
        let sampler = &anim["samplers"][sampler];
        let at = |k: &str| sampler[k].as_u64().map(|x| x as usize).context("accessor");
        Ok((file.floats::<1>(at("input")?)?, at("output")?))
    };
    // From BoneDry's Y up world, facing +X, to ours.
    let turn = between([1.0, 0.0, 0.0], s.forward);
    let mut world: Vec<Vec<Quat>> = Vec::new();
    let (mut times, mut root) = (Vec::new(), Vec::new());
    for (k, b) in s.bones.iter().enumerate() {
        let (t, out) = track(&b.name, "rotation")?;
        // BoneDry's bones have a direction of their own at rest; only the turn away from it counts.
        let rest = nodes.iter().find(|n| n["name"] == *b.name).and_then(|n| n["rotation"].as_array());
        let rest: Quat =
            rest.map_or([0.0, 0.0, 0.0, 1.0], |r| std::array::from_fn(|k| r.get(k).and_then(|x| x.as_f64()).unwrap_or(0.0) as f32));
        world.push(file.floats::<4>(out)?.into_iter().map(|q| qmul(qmul(turn, qmul(q, conj(rest))), conj(turn))).collect());
        if k == 0 {
            times = t.iter().map(|t| t[0]).collect();
            root = file.floats::<3>(track(&b.name, "translation")?.1)?.into_iter().map(|p| scale(rotate(turn, p), s.height)).collect();
        }
    }
    let frames = times.len();
    ensure!(frames > 1 && root.len() == frames && world.iter().all(|w| w.len() == frames), "the tracks differ in length");
    // The figure stays in place; the game moves it.
    let (start, end) = (root[0], root[frames - 1]);
    for (k, p) in root.iter_mut().enumerate() {
        let t = k as f32 / (frames - 1) as f32;
        let mut drift = scale(sub(end, start), t);
        drift[1] = 0.0;
        let offset = sub(s.bones[0].head, start);
        *p = add(sub(*p, drift), [offset[0], 0.0, offset[2]]);
    }
    let mut rotations: Vec<Vec<Quat>> = Vec::with_capacity(s.bones.len());
    for (k, b) in s.bones.iter().enumerate() {
        let rest = arm_down(s, k);
        let mut last = [0.0, 0.0, 0.0, 1.0];
        rotations.push(
            (0..frames)
                .map(|f| {
                    let q = b.parent.map_or(world[k][f], |p| qmul(conj(world[p][f]), world[k][f]));
                    let q = qmul(q, rest);
                    // The same turn has two signs; jumping between them spins the bone.
                    let near: f32 = (0..4).map(|i| q[i] * last[i]).sum();
                    last = if near < 0.0 { q.map(|x| -x) } else { q };
                    last
                })
                .collect(),
        );
    }
    Ok(Clip { name: name.into(), times, rotations, root, travel: 0.0 })
}

/// Figures are modelled with their arms out. A walking one lets them hang.
fn arm_down(s: &Skeleton, bone: usize) -> Quat {
    let b = &s.bones[bone];
    let Some(side) = b.name.strip_prefix("upper_arm_") else { return [0.0, 0.0, 0.0, 1.0] };
    let left = cross([0.0, 1.0, 0.0], s.forward);
    let out = scale(left, if side == "L" { 0.24 } else { -0.24 });
    between(sub(b.tail, b.head), add([0.0, -1.0, 0.0], out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rig::Bone;

    /// A stick figure 1.8 m tall: the walk must loop, keep a sole on the ground and move on.
    #[test]
    fn walking_feet_stay_on_the_ground() {
        let mut bones: Vec<Bone> = Vec::new();
        let mut bone = |name: &str, parent: Option<usize>, head: [f32; 3], tail: [f32; 3]| {
            bones.push(Bone { name: name.into(), parent, head, tail });
            bones.len() - 1
        };
        let hips = bone("pelvis", None, [0.0, 0.95, 0.0], [0.0, 1.1, 0.0]);
        for (side, x) in [("L", 0.1), ("R", -0.1)] {
            let thigh = bone(&format!("thigh_{side}"), Some(hips), [x, 0.92, 0.0], [1.4 * x, 0.5, 0.0]);
            let shin = bone(&format!("shin_{side}"), Some(thigh), [1.4 * x, 0.5, 0.0], [1.8 * x, 0.08, 0.0]);
            bone(&format!("foot_{side}"), Some(shin), [1.8 * x, 0.08, 0.0], [1.8 * x, 0.0, 0.18]);
        }
        let s = Skeleton { kind: Kind::Biped, bones, forward: [0.0, 0.0, 1.0], height: 1.8, notes: Vec::new() };
        let c = walk(&s).unwrap();
        assert!((0.8..1.7).contains(&c.travel), "one loop moves on by {}", c.travel);
        for r in &c.rotations {
            assert!((0..4).all(|k| (r[0][k] - r[FRAMES - 1][k]).abs() < 1e-4), "the loop does not close");
        }
        for f in 0..FRAMES {
            let mut low = f32::INFINITY;
            let (mut world, mut place) = (Vec::<Quat>::new(), Vec::<[f32; 3]>::new());
            for (k, b) in s.bones.iter().enumerate() {
                let q = c.rotations[k][f];
                let (w, p) = match b.parent {
                    Some(p) => (qmul(world[p], q), add(place[p], rotate(world[p], sub(b.head, s.bones[p].head)))),
                    None => (q, c.root[f]),
                };
                if b.name.starts_with("foot") {
                    low = [-0.081, 0.18].iter().map(|z| add(p, rotate(w, [0.0, -0.08, *z]))[1]).fold(low, f32::min);
                }
                world.push(w);
                place.push(p);
            }
            assert!(low.abs() < 0.012, "frame {f}: the lowest sole is at {low}");
        }
    }
}

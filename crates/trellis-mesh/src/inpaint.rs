//! OpenCV Telea inpainting port (spec §3.10). OWNER: subagent E.
//!
//! A transcription of `cv::inpaint(..., INPAINT_TELEA)` as released in OpenCV 4.12 to 5.1
//! (`modules/photo/src/inpaint.cpp`, Apache-2.0), including its quirks: the clamped
//! image-gradient stencil at the border, results rounded with `saturate_cast<uchar>(v + 0.5)`
//! (round half to even, so values drift upwards far from known pixels), and unknown pixels the
//! band cannot reach keep their input value. Arithmetic follows the arm64 build (libc++ float
//! overloads, fused multiply-adds where clang contracts them); it matches
//! `opencv-python-headless` 5.1 bit for bit (test `telea_matches_opencv`).
//!
//! The fast-marching order depends only on the mask, so [`TeleaPlan`] computes it once and
//! can inpaint several images (and radii) with the same mask.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use rayon::prelude::*;

const KNOWN: u8 = 0;
const BAND: u8 = 1;
const INSIDE: u8 = 2;
const CHANGE: u8 = 3;

/// Min-priority queue on `(T, insertion order)`, the ordering of OpenCV's `CvPriorityQueueFloat`.
///
/// Fast marching only pushes times `>=` the last popped one, so the packed keys are monotone
/// and a radix heap pops them in exact order. Should a key ever go backwards, the queue
/// switches to a binary heap so the order stays exact.
struct Heap {
    buckets: Vec<Vec<(u64, u32)>>,
    last: u64,
    fallback: Option<BinaryHeap<Reverse<(u64, u32)>>>,
    next_order: u32,
}

impl Heap {
    fn new() -> Self {
        Self { buckets: vec![Vec::new(); 65], last: 0, fallback: None, next_order: 0 }
    }

    #[inline]
    fn bucket(&self, key: u64) -> usize {
        64 - (key ^ self.last).leading_zeros() as usize
    }

    fn push(&mut self, p: u32, t: f32) {
        let mut bits = t.to_bits();
        if bits << 1 == 0 {
            bits = 0;
        }
        bits = if bits & 0x8000_0000 != 0 { !bits } else { bits | 0x8000_0000 };
        let key = ((bits as u64) << 32) | self.next_order as u64;
        self.next_order += 1;
        if key < self.last && self.fallback.is_none() {
            let mut heap = BinaryHeap::new();
            for b in &mut self.buckets {
                heap.extend(b.drain(..).map(Reverse));
            }
            self.fallback = Some(heap);
        }
        match &mut self.fallback {
            Some(heap) => heap.push(Reverse((key, p))),
            None => {
                let b = self.bucket(key);
                self.buckets[b].push((key, p));
            }
        }
    }

    fn pop(&mut self) -> Option<u32> {
        if let Some(heap) = &mut self.fallback {
            return heap.pop().map(|Reverse((_, p))| p);
        }
        if self.buckets[0].is_empty() {
            let i = (1..65).find(|&i| !self.buckets[i].is_empty())?;
            let items = std::mem::take(&mut self.buckets[i]);
            self.last = items.iter().map(|e| e.0).min().unwrap();
            for &e in &items {
                let b = self.bucket(e.0);
                self.buckets[b].push(e);
            }
            self.buckets[i] = items;
            self.buckets[i].clear();
        }
        self.buckets[0].pop().map(|(_, p)| p)
    }
}

#[inline]
fn fma32(a: f32, b: f32, c: f32) -> f32 {
    a.mul_add(b, c)
}

/// `FastMarching_solve` on the bordered grid `f`/`t` (row stride `ew`).
#[inline]
fn solve(f: &[u8], t: &[f32], p1: usize, p2: usize) -> f32 {
    let a11 = t[p1] as f64;
    let a22 = t[p2] as f64;
    let m12 = if a11 > a22 { a22 } else { a11 };
    let sol = if f[p1] != INSIDE {
        if f[p2] != INSIDE {
            let d = a11 - a22;
            if d.abs() >= 1.0 {
                1.0 + m12
            } else {
                (a11 + a22 + (-d).mul_add(d, 2.0).sqrt()) * 0.5
            }
        } else {
            1.0 + a11
        }
    } else if f[p2] != INSIDE {
        1.0 + a22
    } else {
        1.0 + m12
    };
    sol as f32
}

#[inline]
fn fmin(a: f32, b: f32) -> f32 {
    if a > b {
        b
    } else {
        a
    }
}

#[inline]
fn min4_solve(f: &[u8], t: &[f32], p: usize, ew: usize) -> f32 {
    let (up, down, left, right) = (p - ew, p + ew, p - 1, p + 1);
    let a = solve(f, t, up, left);
    let b = solve(f, t, down, left);
    let c = solve(f, t, up, right);
    let d = solve(f, t, down, right);
    fmin(fmin(a, b), fmin(c, d))
}

/// The mask-only part of Telea: the band, the inner fast-marching order and its arrival times.
pub struct TeleaPlan {
    w: usize,
    h: usize,
    /// Bordered `(h+2) x (w+2)` mask: `INSIDE` for unknown pixels, `KNOWN` elsewhere.
    mask: Vec<u8>,
    /// Band pixels (known, 4-adjacent to an unknown pixel) in row-major order.
    band: Vec<u32>,
    /// Unknown pixels in the order Telea inpaints them.
    order: Vec<u32>,
    /// Arrival times: 1e6 for known pixels, 0 on the band, the inner march elsewhere.
    t: Vec<f32>,
    /// Some unknown pixels lie beyond the march's limit and get a flat fill instead.
    far: bool,
}

/// How far from the known pixels a texture gutter is inpainted (texels): what bilinear sampling
/// reaches down to the third mip level. Beyond it nothing is ever seen.
const GUTTER: f32 = 4.0;

impl TeleaPlan {
    pub fn new(w: usize, h: usize, unknown: &[bool]) -> Self {
        Self::within(w, h, unknown, f32::INFINITY)
    }

    /// For texture atlases: inpaints only near the charts and fills the rest with the average colour
    /// of its surroundings, which is what coarse mip levels need.
    pub fn gutters(w: usize, h: usize, unknown: &[bool]) -> Self {
        Self::within(w, h, unknown, GUTTER)
    }

    fn within(w: usize, h: usize, unknown: &[bool], limit: f32) -> Self {
        assert_eq!(unknown.len(), w * h);
        let (ew, eh) = (w + 2, h + 2);
        let mut mask = vec![KNOWN; ew * eh];
        for r in 0..h {
            for c in 0..w {
                if unknown[r * w + c] {
                    mask[(r + 1) * ew + c + 1] = INSIDE;
                }
            }
        }
        let mut t = vec![1.0e6f32; ew * eh];
        let mut band = Vec::new();
        if w > 0 && h > 0 {
            for i in 1..eh - 1 {
                for j in 1..ew - 1 {
                    let p = i * ew + j;
                    if mask[p] != INSIDE
                        && (mask[p - 1] == INSIDE || mask[p + 1] == INSIDE || mask[p - ew] == INSIDE || mask[p + ew] == INSIDE)
                    {
                        band.push(p as u32);
                        t[p] = 0.0;
                    }
                }
            }
        }

        let mut f = mask.clone();
        let mut heap = Heap::new();
        for &p in &band {
            heap.push(p, 0.0);
        }
        let mut order = Vec::new();
        let mut far = false;
        while let Some(pp) = heap.pop() {
            let pp = pp as usize;
            f[pp] = KNOWN;
            let (ii, jj) = (pp / ew, pp % ew);
            for q in 0..4 {
                let (i, j) = match q {
                    0 => (ii as isize - 1, jj as isize),
                    1 => (ii as isize, jj as isize - 1),
                    2 => (ii as isize + 1, jj as isize),
                    _ => (ii as isize, jj as isize + 1),
                };
                if i <= 0 || j <= 0 || i > eh as isize - 1 || j > ew as isize - 1 {
                    continue;
                }
                let p = i as usize * ew + j as usize;
                if f[p] == INSIDE {
                    let dist = min4_solve(&f, &t, p, ew);
                    if dist > limit {
                        far = true;
                        continue;
                    }
                    t[p] = dist;
                    f[p] = BAND;
                    heap.push(p as u32, dist);
                    order.push(p as u32);
                }
            }
        }
        Self { w, h, mask, band, order, t, far }
    }

    /// Arrival times including the outer march (`icvCalcFMM(..., negate=true)`) over known
    /// pixels within `range` (Chebyshev) of an unknown pixel.
    fn times_with_outer(&self, range: usize) -> Vec<f32> {
        let (w, h) = (self.w, self.h);
        let (ew, eh) = (w + 2, h + 2);
        let mut t = self.t.clone();
        if self.band.is_empty() {
            return t;
        }
        // Rect dilation of the unknown mask by `range`, separable, via prefix counts.
        let mut rows = vec![false; ew * eh];
        let mut pre = vec![0u32; ew + 1];
        for i in 1..eh - 1 {
            for j in 0..ew {
                pre[j + 1] = pre[j] + (self.mask[i * ew + j] == INSIDE) as u32;
            }
            for j in 0..ew {
                let lo = j.saturating_sub(range);
                let hi = (j + range + 1).min(ew);
                rows[i * ew + j] = pre[hi] > pre[lo];
            }
        }
        let mut f = vec![KNOWN; ew * eh];
        let mut colpre = vec![0u32; eh + 1];
        for j in 1..ew - 1 {
            for i in 0..eh {
                colpre[i + 1] = colpre[i] + rows[i * ew + j] as u32;
            }
            for i in 1..eh - 1 {
                let p = i * ew + j;
                let lo = i.saturating_sub(range);
                let hi = (i + range + 1).min(eh);
                if colpre[hi] > colpre[lo] && self.mask[p] != INSIDE && t[p] != 0.0 {
                    f[p] = INSIDE;
                }
            }
        }
        drop(rows);

        let mut heap = Heap::new();
        for &p in &self.band {
            heap.push(p, 0.0);
        }
        let mut changed = Vec::with_capacity(self.band.len());
        while let Some(pp) = heap.pop() {
            let pp = pp as usize;
            f[pp] = CHANGE;
            changed.push(pp);
            let (ii, jj) = (pp / ew, pp % ew);
            for q in 0..4 {
                let (i, j) = match q {
                    0 => (ii as isize - 1, jj as isize),
                    1 => (ii as isize, jj as isize - 1),
                    2 => (ii as isize + 1, jj as isize),
                    _ => (ii as isize, jj as isize + 1),
                };
                if i <= 0 || j <= 0 || i > eh as isize || j > ew as isize {
                    continue;
                }
                let p = i as usize * ew + j as usize;
                if f[p] == INSIDE {
                    let dist = min4_solve(&f, &t, p, ew);
                    t[p] = dist;
                    f[p] = BAND;
                    heap.push(p as u32, dist);
                }
            }
        }
        for p in changed {
            t[p] = -t[p];
        }
        t
    }

    /// Telea-inpaints `img` (`h x w x channels` u8). Three channels use OpenCV's 8UC3 path;
    /// any other count is inpainted channel by channel like separate 8UC1 calls.
    pub fn apply(&self, img: &mut [u8], channels: usize, radius: f32) {
        self.apply_impl(img, channels, radius, channels == 3);
    }

    /// `c3` selects the 8UC3 distance weight (double precision `sqrt`).
    pub(crate) fn apply_impl(&self, img: &mut [u8], channels: usize, radius: f32, c3: bool) {
        let (w, h) = (self.w, self.h);
        assert_eq!(img.len(), w * h * channels);
        if self.order.is_empty() || channels == 0 {
            return;
        }
        let range = ((radius as f64).round_ties_even() as i64).clamp(1, 100) as usize;
        let t = self.times_with_outer(range);

        // Disc offsets in OpenCV's (k, l) loop order, centre excluded (always unknown there).
        let r = range as isize;
        let mut disc = Vec::new();
        for dk in -r..=r {
            for dl in -r..=r {
                if dk * dk + dl * dl > r * r || (dk == 0 && dl == 0) {
                    continue;
                }
                let (ry, rx) = (-dk as f32, -dl as f32);
                let len = fma32(rx, rx, ry * ry);
                let dst =
                    if c3 { (1.0f64 / (len as f64 * (len as f64).sqrt())) as f32 } else { (1.0f64 / (len * len.sqrt()) as f64) as f32 };
                disc.push(Tap { dk, dl, dq: dk * (w as isize + 2) + dl, dimg: dk * w as isize + dl, rx, ry, dst });
            }
        }

        match channels {
            1 => self.run::<1>(img, &t, &disc, range),
            3 => self.run::<3>(img, &t, &disc, range),
            4 => self.run::<4>(img, &t, &disc, range),
            _ => {
                for c in 0..channels {
                    let mut one: Vec<u8> = img.iter().skip(c).step_by(channels).copied().collect();
                    self.run::<1>(&mut one, &t, &disc, range);
                    for (dst, v) in img.iter_mut().skip(c).step_by(channels).zip(one) {
                        *dst = v;
                    }
                }
            }
        }
        if self.far {
            self.fill_far(img, channels);
        }
    }

    /// Gives every pixel the march did not reach the mean of the smallest power-of-two block around it
    /// that holds a reached one.
    fn fill_far(&self, img: &mut [u8], channels: usize) {
        let (w, ew) = (self.w, self.w + 2);
        let unreached = |r: usize, c: usize| {
            let p = (r + 1) * ew + c + 1;
            self.mask[p] == INSIDE && self.t[p] == 1.0e6
        };
        // Level k holds, per block of 2^(k+1) pixels, the mean and whether there is one.
        let half = |w: usize, h: usize, get: &(dyn Fn(usize, usize) -> Option<[f32; 4]> + Sync)| -> Vec<Option<[f32; 4]>> {
            let hw = w.div_ceil(2);
            let mut out = vec![None; hw * h.div_ceil(2)];
            out.par_chunks_mut(hw).enumerate().for_each(|(r, row)| {
                for (c, o) in row.iter_mut().enumerate() {
                    let (mut sum, mut n) = ([0f32; 4], 0.0);
                    for (y, x) in [(2 * r, 2 * c), (2 * r, 2 * c + 1), (2 * r + 1, 2 * c), (2 * r + 1, 2 * c + 1)] {
                        if let Some(v) = (y < h && x < w).then(|| get(y, x)).flatten() {
                            sum.iter_mut().zip(v).for_each(|(s, v)| *s += v);
                            n += 1.0;
                        }
                    }
                    *o = (n > 0.0).then(|| sum.map(|s| s / n));
                }
            });
            out
        };
        let mut levels = Vec::new();
        {
            let img = &*img;
            let pixel = |r: usize, c: usize| {
                let at = (r * w + c) * channels;
                (!unreached(r, c)).then(|| std::array::from_fn(|k| if k < channels { img[at + k] as f32 } else { 0.0 }))
            };
            levels.push((w.div_ceil(2), half(w, self.h, &pixel)));
        }
        while levels.last().unwrap().1.len() > 1 {
            let (lw, last) = levels.last().unwrap();
            let next = half(*lw, last.len() / lw, &|r, c| last[r * lw + c]);
            levels.push((lw.div_ceil(2), next));
        }
        img.par_chunks_mut(w * channels).enumerate().for_each(|(r, row)| {
            for (c, px) in row.chunks_exact_mut(channels).enumerate() {
                if unreached(r, c) {
                    let mean = levels.iter().enumerate().find_map(|(k, (lw, l))| l[(r >> (k + 1)) * lw + (c >> (k + 1))]);
                    px.iter_mut().zip(mean.unwrap_or_default()).for_each(|(p, v)| *p = v.round() as u8);
                }
            }
        });
    }

    fn run<const CN: usize>(&self, img: &mut [u8], t: &[f32], disc: &[Tap], range: usize) {
        let (w, h) = (self.w, self.h);
        let (ew, eh) = (w + 2, h + 2);
        let r = range as isize;
        let wi = w as isize;
        // Images narrower than 2 pixels make OpenCV's stencil read past the row end; reading the
        // flat buffer reproduces that, clamped to stay in bounds.
        let last = (w * h) as isize - 1;
        let px = |row: isize, col: isize| -> isize { (row * wi + col).clamp(0, last) };
        let mut f = self.mask.clone();

        for &p in &self.order {
            let p = p as usize;
            let (i, j) = ((p / ew) as isize, (p % ew) as isize);
            let tij = t[p];
            let gx = if f[p + 1] != INSIDE {
                if f[p - 1] != INSIDE {
                    (t[p + 1] - t[p - 1]) * 0.5
                } else {
                    t[p + 1] - tij
                }
            } else if f[p - 1] != INSIDE {
                tij - t[p - 1]
            } else {
                0.0
            };
            let gy = if f[p + ew] != INSIDE {
                if f[p - ew] != INSIDE {
                    (t[p + ew] - t[p - ew]) * 0.5
                } else {
                    t[p + ew] - tij
                }
            } else if f[p - ew] != INSIDE {
                tij - t[p - ew]
            } else {
                0.0
            };

            // Away from the border every stencil read is the plain neighbour.
            let interior = i - r >= 2 && i + r <= eh as isize - 3 && j - r >= 2 && j + r <= ew as isize - 3;
            let base = (i - 1) * wi + (j - 1);
            let mut ia = [0f32; CN];
            let mut jx = [0f32; CN];
            let mut jy = [0f32; CN];
            let mut s = [1.0e-20f32; CN];
            for tap in disc {
                let (k, l) = (i + tap.dk, j + tap.dl);
                if !interior && (k <= 0 || l <= 0 || k >= eh as isize - 1 || l >= ew as isize - 1) {
                    continue;
                }
                let q = (p as isize + tap.dq) as usize;
                if f[q] == INSIDE {
                    continue;
                }
                // OpenCV divides in double; rounding twice is innocuous here (53 >= 2 * 24 + 2).
                let lev = 1.0f32 / (1.0f32 + (t[q] - tij).abs());
                let mut dir = fma32(tap.rx, gx, tap.ry * gy);
                if (dir.abs() as f64) <= 0.01 {
                    dir = 0.000001;
                }
                let wt = (tap.dst * lev * dir).abs();

                let (right, left) = (f[q + 1] != INSIDE, f[q - 1] != INSIDE);
                let (down, up) = (f[q + ew] != INSIDE, f[q - ew] != INSIDE);
                let (o, xa, xb, ya, yb);
                if interior {
                    o = base + tap.dimg;
                    xa = if right { o + 1 } else { o };
                    xb = if left { o - 1 } else { o };
                    ya = if down { o + wi } else { o };
                    yb = if up { o - wi } else { o };
                } else {
                    let km = k - 1 + (k == 1) as isize;
                    let kp = k - 1 - (k == eh as isize - 2) as isize;
                    let lm = l - 1 + (l == 1) as isize;
                    let lp = l - 1 - (l == ew as isize - 2) as isize;
                    o = px(k - 1, l - 1);
                    (xa, xb) = match (right, left) {
                        (true, true) => (px(km, lp + 1), px(km, lm - 1)),
                        (true, false) => (px(km, lp + 1), px(km, lm)),
                        (false, true) => (px(km, lp), px(km, lm - 1)),
                        (false, false) => (o, o),
                    };
                    (ya, yb) = match (down, up) {
                        (true, true) => (px(kp + 1, lm), px(km - 1, lm)),
                        (true, false) => (px(kp + 1, lm), px(km, lm)),
                        (false, true) => (px(kp, lm), px(km - 1, lm)),
                        (false, false) => (o, o),
                    };
                }
                let xs = if right && left {
                    2.0f32
                } else if right || left {
                    1.0
                } else {
                    0.0
                };
                let ys = if down && up {
                    2.0f32
                } else if down || up {
                    1.0
                } else {
                    0.0
                };
                let (o, xa, xb, ya, yb) = (o as usize * CN, xa as usize * CN, xb as usize * CN, ya as usize * CN, yb as usize * CN);
                for c in 0..CN {
                    let gix = (img[xa + c] as i32 - img[xb + c] as i32) as f32 * xs;
                    let giy = (img[ya + c] as i32 - img[yb + c] as i32) as f32 * ys;
                    ia[c] = fma32(wt, img[o + c] as f32, ia[c]);
                    jx[c] = fma32(-wt, gix * tap.rx, jx[c]);
                    jy[c] = fma32(-wt, giy * tap.ry, jy[c]);
                    s[c] += wt;
                }
            }
            let out = px(i - 1, j - 1) as usize * CN;
            for c in 0..CN {
                let norm = fma32(jx[c], jx[c], jy[c] * jy[c]).sqrt() + 1.0e-20;
                let sat = ia[c] / s[c] + (jx[c] + jy[c]) / norm;
                let v = (sat as f64 + 0.5).round_ties_even();
                img[out + c] = v.clamp(0.0, 255.0) as u8;
            }
            f[p] = BAND;
        }
    }
}

struct Tap {
    dk: isize,
    dl: isize,
    /// Offset in the bordered grid.
    dq: isize,
    /// Offset in the image.
    dimg: isize,
    rx: f32,
    ry: f32,
    dst: f32,
}

/// Inpaints every pixel where `unknown` is true. `img` is `w x h x channels` u8.
pub fn inpaint_telea(img: &mut [u8], w: usize, h: usize, channels: usize, unknown: &[bool], radius: f32) {
    if w == 0 || h == 0 {
        return;
    }
    TeleaPlan::new(w, h, unknown).apply(img, channels, radius);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};
    use std::process::Command;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }
    }

    fn python() -> Option<PathBuf> {
        let py = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../reference/.venv/bin/python");
        let ok = Command::new(&py).args(["-c", "import cv2"]).output().map(|o| o.status.success()).unwrap_or(false);
        ok.then_some(py)
    }

    #[allow(clippy::too_many_arguments)]
    fn opencv_inpaint(py: &Path, img: &[u8], w: usize, h: usize, cn: usize, unknown: &[bool], radius: f32, tag: &str) -> Vec<u8> {
        let dir = std::env::temp_dir().join(format!("telea-test-{}-{tag}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (fi, fm, fo) = (dir.join("img.bin"), dir.join("mask.bin"), dir.join("out.bin"));
        std::fs::write(&fi, img).unwrap();
        std::fs::write(&fm, unknown.iter().map(|&b| b as u8).collect::<Vec<_>>()).unwrap();
        let shape = if cn == 1 { format!("({h},{w})") } else { format!("({h},{w},{cn})") };
        let script = format!(
            "import cv2,numpy as np\nimg=np.fromfile(r'{}',np.uint8).reshape{shape}\nm=np.fromfile(r'{}',np.uint8).reshape({h},{w})\n\
             np.ascontiguousarray(cv2.inpaint(img,m,{radius},cv2.INPAINT_TELEA)).tofile(r'{}')",
            fi.display(),
            fm.display(),
            fo.display()
        );
        let out = Command::new(py).args(["-c", &script]).output().unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let res = std::fs::read(&fo).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        res
    }

    fn random_case(rng: &mut Lcg, w: usize, h: usize, cn: usize, kind: u32) -> (Vec<u8>, Vec<bool>) {
        let mut img: Vec<u8> = (0..w * h * cn).map(|_| (rng.next() & 255) as u8).collect();
        if kind % 2 == 1 {
            // smooth gradient with a little noise
            for r in 0..h {
                for c in 0..w {
                    for k in 0..cn {
                        let v = (r * 200 / h + c * 50 / w + k * 3) as u32 + rng.next() % 5;
                        img[(r * w + c) * cn + k] = v.min(255) as u8;
                    }
                }
            }
        }
        let mut unknown = vec![false; w * h];
        match kind / 2 {
            0 => unknown.iter_mut().for_each(|u| *u = rng.next().is_multiple_of(3)),
            1 => {
                // a few blobs
                for _ in 0..4 {
                    let (cr, cc, rad) = (rng.next() as usize % h, rng.next() as usize % w, 2 + rng.next() as usize % 8);
                    for r in 0..h {
                        for c in 0..w {
                            let (dr, dc) = (r as isize - cr as isize, c as isize - cc as isize);
                            if (dr * dr + dc * dc) as usize <= rad * rad {
                                unknown[r * w + c] = true;
                            }
                        }
                    }
                }
            }
            _ => {
                // mostly unknown with small known islands (like a UV atlas background)
                unknown.iter_mut().for_each(|u| *u = true);
                for _ in 0..6 {
                    let (r0, c0) = (rng.next() as usize % h, rng.next() as usize % w);
                    for r in r0..(r0 + 6).min(h) {
                        for c in c0..(c0 + 9).min(w) {
                            unknown[r * w + c] = false;
                        }
                    }
                }
            }
        }
        (img, unknown)
    }

    #[test]
    fn telea_matches_opencv() {
        let Some(py) = python() else {
            eprintln!("skipping: reference/.venv with cv2 not found");
            return;
        };
        let mut rng = Lcg(12345);
        let mut n = 0;
        for &(w, h) in &[(37usize, 29usize), (64, 48), (5, 7), (2, 9), (9, 2), (80, 3), (256, 192)] {
            for kind in 0..6 {
                for &cn in &[1usize, 3] {
                    for &radius in &[1.0f32, 3.0, 5.0] {
                        let (img, unknown) = random_case(&mut rng, w, h, cn, kind);
                        let expect = opencv_inpaint(&py, &img, w, h, cn, &unknown, radius, &format!("{n}"));
                        let mut got = img.clone();
                        inpaint_telea(&mut got, w, h, cn, &unknown, radius);
                        let diff = got.iter().zip(&expect).filter(|(a, b)| a != b).count();
                        assert_eq!(diff, 0, "w={w} h={h} cn={cn} kind={kind} r={radius}: {diff} pixels differ");
                        n += 1;
                    }
                }
            }
        }
        eprintln!("{n} cases match OpenCV exactly");
    }

    #[test]
    fn known_pixels_untouched_and_holes_filled() {
        let (w, h) = (40, 30);
        let mut img = vec![0u8; w * h * 3];
        let mut unknown = vec![false; w * h];
        for r in 0..h {
            for c in 0..w {
                let v = (c * 6) as u8;
                img[(r * w + c) * 3..][..3].copy_from_slice(&[v, 100, 255 - v]);
                if (10..20).contains(&r) && (12..28).contains(&c) {
                    unknown[r * w + c] = true;
                    img[(r * w + c) * 3..][..3].copy_from_slice(&[0, 0, 0]);
                }
            }
        }
        let orig = img.clone();
        inpaint_telea(&mut img, w, h, 3, &unknown, 3.0);
        for p in 0..w * h {
            if !unknown[p] {
                assert_eq!(img[p * 3..p * 3 + 3], orig[p * 3..p * 3 + 3]);
            } else {
                // a horizontal ramp is continued: values stay close to the ramp
                let c = p % w;
                let v = (c * 6) as i32;
                assert!((img[p * 3] as i32 - v).abs() <= 24, "pixel {p}: {} vs {v}", img[p * 3]);
                assert!((img[p * 3 + 1] as i32 - 100).abs() <= 3);
            }
        }
    }

    /// Near the charts the gutter fill is plain Telea; everything else gets a colour in between.
    #[test]
    fn gutters_match_telea_near_the_charts() {
        let (w, h) = (97, 64);
        let known = |i: usize| (i % w) / 6 == 2 || (i / w > 50 && i % w > 90);
        let unknown: Vec<bool> = (0..w * h).map(|i| !known(i)).collect();
        let img: Vec<u8> = (0..w * h * 3).map(|i| if known(i / 3) { 100 + (i % 50) as u8 } else { 0 }).collect();
        let (mut full, mut near) = (img.clone(), img);
        TeleaPlan::new(w, h, &unknown).apply(&mut full, 3, 3.0);
        TeleaPlan::gutters(w, h, &unknown).apply(&mut near, 3, 3.0);
        for i in 0..w * h {
            if (9..=20).contains(&(i % w)) {
                assert_eq!(full[i * 3..i * 3 + 3], near[i * 3..i * 3 + 3], "pixel {i}");
            }
            assert!(near[i * 3..i * 3 + 3].iter().all(|v| (90..=160).contains(v)), "pixel {i}");
        }
    }

    #[test]
    fn plan_reuse_matches_single_channel_calls() {
        let mut rng = Lcg(7);
        let (w, h) = (50, 40);
        let (img3, unknown) = random_case(&mut rng, w, h, 3, 4);
        let plan = TeleaPlan::new(w, h, &unknown);
        let mut joint = img3.clone();
        plan.apply_impl(&mut joint, 3, 1.0, false);
        for c in 0..3 {
            let mut single: Vec<u8> = img3.iter().skip(c).step_by(3).copied().collect();
            inpaint_telea(&mut single, w, h, 1, &unknown, 1.0);
            let got: Vec<u8> = joint.iter().skip(c).step_by(3).copied().collect();
            assert_eq!(got, single);
        }
    }

    #[test]
    #[ignore]
    fn telea_large_timing() {
        let n = 4096;
        let mut unknown = vec![true; n * n];
        let mut img = vec![0u8; n * n * 3];
        let mut rng = Lcg(3);
        // ~30% coverage in small islands
        for _ in 0..60000 {
            let (r0, c0) = (rng.next() as usize % n, rng.next() as usize % n);
            for r in r0..(r0 + 12).min(n) {
                for c in c0..(c0 + 18).min(n) {
                    unknown[r * n + c] = false;
                    img[(r * n + c) * 3] = (r / 16) as u8;
                }
            }
        }
        let t0 = std::time::Instant::now();
        let plan = TeleaPlan::new(n, n, &unknown);
        eprintln!("plan: {:.2}s, {} unknown", t0.elapsed().as_secs_f32(), plan.order.len());
        let t0 = std::time::Instant::now();
        plan.apply(&mut img, 3, 3.0);
        eprintln!("apply c3 r3: {:.2}s", t0.elapsed().as_secs_f32());
        let t0 = std::time::Instant::now();
        let mut one = vec![0u8; n * n * 3];
        plan.apply_impl(&mut one, 3, 1.0, false);
        eprintln!("apply 3x c1 r1: {:.2}s", t0.elapsed().as_secs_f32());
    }
}

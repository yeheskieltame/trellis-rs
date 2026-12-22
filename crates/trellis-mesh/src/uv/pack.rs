//! Packs flat charts into a square texture. Every chart becomes a bitmap of the cells it touches and
//! takes the first free place from the top, biggest charts first, so small ones fill the holes. One
//! word of the atlas tests 64 places at once.

use rayon::prelude::*;

use super::Chart;

/// Cells per side at most; larger textures use cells of several texels.
const MAX_GRID: usize = 2048;

pub struct Packed {
    /// Per chart, the UVs of its vertices in `[0, 1]`.
    pub uvs: Vec<Vec<[f32; 2]>>,
    /// Texels per unit of length.
    pub scale: f32,
}

/// Packs `charts`, laid out at their real size, into `size x size` texels, at least two texels apart,
/// as large as fits.
pub fn pack(charts: &[Chart], size: usize) -> Packed {
    let upright: Vec<Vec<[f32; 2]>> = charts.par_iter().map(|c| align(&c.uv)).collect();
    let shapes: Vec<Shape> = upright.iter().zip(charts).map(|(uv, c)| Shape { uv, faces: &c.faces }).collect();
    let area: f64 = shapes
        .par_iter()
        .map(|s| {
            s.faces
                .iter()
                .map(|f| {
                    let [a, b, c] = f.map(|i| s.uv[i as usize].map(|x| x as f64));
                    0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).abs()
                })
                .sum::<f64>()
        })
        .sum::<f64>()
        .max(1e-30);

    let texels = size.div_ceil(MAX_GRID);
    let (mut grid, pad) = (size.div_ceil(texels), if texels > 1 { 1 } else { 2 });
    loop {
        // `fill` is the share of the texture the charts themselves cover.
        let try_fill = |fill: f64| {
            let scale = (fill * (grid * grid) as f64 / area).sqrt();
            place(&shapes, scale as f32, grid, pad).map(|at| (fill, scale as f32, at))
        };
        let best = |fills: &[f64]| fills.par_iter().filter_map(|&f| try_fill(f)).max_by(|a, b| a.0.total_cmp(&b.0));
        let coarse = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];
        if let Some(found) = best(&coarse) {
            let next = coarse.iter().copied().find(|&f| f > found.0).unwrap_or(1.0);
            let finer: Vec<f64> = (1..8).map(|i| found.0 + (next - found.0) * i as f64 / 8.0).collect();
            let (_, scale, at) = best(&finer).unwrap_or(found);
            let uvs = shapes
                .par_iter()
                .zip(&at)
                .map(|(s, at)| {
                    s.uv.iter().map(|p| std::array::from_fn(|k| ((p[k] * scale + at[k] as f32) / grid as f32).clamp(0.0, 1.0))).collect()
                })
                .collect();
            return Packed { uvs, scale: scale * size as f32 / grid as f32 };
        }
        // More charts than the texture has room for: they have to share texels.
        grid *= 2;
    }
}

struct Shape<'a> {
    uv: &'a [[f32; 2]],
    faces: &'a [[u32; 3]],
}

/// Turns a chart so that its bounding box is smallest and lies on its long side, at the origin.
fn align(uv: &[[f32; 2]]) -> Vec<[f32; 2]> {
    let hull = convex_hull(uv);
    let mut best = (f32::INFINITY, [1.0f32, 0.0]);
    for i in (0..hull.len()).step_by(hull.len().div_ceil(64)) {
        let (a, b) = (hull[i], hull[(i + 1) % hull.len()]);
        let d = [b[0] - a[0], b[1] - a[1]];
        let l = (d[0] * d[0] + d[1] * d[1]).sqrt();
        if !(l > 0.0) {
            continue;
        }
        let d = [d[0] / l, d[1] / l];
        let (lo, hi) = bounds(&hull, d);
        let (w, h) = (hi[0] - lo[0], hi[1] - lo[1]);
        if w * h < best.0 {
            best = (w * h, if w >= h { d } else { [-d[1], d[0]] });
        }
    }
    let (lo, _) = bounds(uv, best.1);
    uv.iter()
        .map(|&p| {
            let q = turn(p, best.1);
            [q[0] - lo[0], q[1] - lo[1]]
        })
        .collect()
}

fn turn(p: [f32; 2], d: [f32; 2]) -> [f32; 2] {
    [p[0] * d[0] + p[1] * d[1], p[1] * d[0] - p[0] * d[1]]
}

fn bounds(points: &[[f32; 2]], d: [f32; 2]) -> ([f32; 2], [f32; 2]) {
    points.iter().fold(([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]), |(lo, hi), &p| {
        let q = turn(p, d);
        ([lo[0].min(q[0]), lo[1].min(q[1])], [hi[0].max(q[0]), hi[1].max(q[1])])
    })
}

/// Andrew's monotone chain.
fn convex_hull(points: &[[f32; 2]]) -> Vec<[f32; 2]> {
    let mut p = points.to_vec();
    p.sort_unstable_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    let mut hull: Vec<[f32; 2]> = Vec::new();
    for _ in 0..2 {
        let base = hull.len();
        for &q in &p {
            while hull.len() >= base + 2 {
                let (a, b) = (hull[hull.len() - 2], hull[hull.len() - 1]);
                if (b[0] - a[0]) * (q[1] - a[1]) - (b[1] - a[1]) * (q[0] - a[0]) > 0.0 {
                    break;
                }
                hull.pop();
            }
            hull.push(q);
        }
        hull.pop();
        p.reverse();
    }
    if hull.is_empty() {
        hull.push(points[0]);
    }
    hull
}

/// The cells a chart touches, as runs `[start, end)` per row.
struct Mask {
    width: usize,
    /// `runs[rows[y]..rows[y + 1]]` belong to row `y`.
    rows: Vec<u32>,
    runs: Vec<(u32, u32)>,
}

impl Mask {
    fn height(&self) -> usize {
        self.rows.len() - 1
    }

    fn row(&self, y: usize) -> &[(u32, u32)] {
        &self.runs[self.rows[y] as usize..self.rows[y + 1] as usize]
    }

    fn new(s: &Shape, scale: f32) -> Self {
        let hi = s.uv.iter().fold([0f32; 2], |m, p| [m[0].max(p[0]), m[1].max(p[1])]);
        let [width, height] = hi.map(|x| (x * scale) as usize + 1);
        let words = width.div_ceil(64);
        let mut bits = vec![0u64; words * height];
        for f in s.faces {
            let p = f.map(|i| s.uv[i as usize].map(|x| x * scale));
            let lo = p[0][1].min(p[1][1]).min(p[2][1]) as usize;
            let hi = (p[0][1].max(p[1][1]).max(p[2][1]) as usize).min(height - 1);
            for y in lo..=hi {
                // Extent of the triangle within this row of cells.
                let (y0, y1) = (y as f32, y as f32 + 1.0);
                let (mut x0, mut x1) = (f32::INFINITY, f32::NEG_INFINITY);
                for k in 0..3 {
                    let (a, b) = (p[k], p[(k + 1) % 3]);
                    if a[1].max(b[1]) < y0 || a[1].min(b[1]) > y1 {
                        continue;
                    }
                    let at = |y: f32| if a[1] == b[1] { a[0] } else { a[0] + (b[0] - a[0]) * ((y - a[1]) / (b[1] - a[1])).clamp(0.0, 1.0) };
                    for x in [at(y0), at(y1), if a[1] == b[1] { b[0] } else { at(y0) }] {
                        x0 = x0.min(x);
                        x1 = x1.max(x);
                    }
                }
                if x0 <= x1 {
                    set(&mut bits[y * words..(y + 1) * words], (x0.max(0.0) as usize).min(width - 1), (x1 as usize).min(width - 1) + 1);
                }
            }
        }
        let (mut rows, mut runs) = (vec![0u32], Vec::new());
        for row in bits.chunks_exact(words) {
            let mut x = 0;
            while let Some(start) = find(row, x, true) {
                let end = find(row, start, false).unwrap_or(width).min(width);
                runs.push((start as u32, end as u32));
                x = end;
            }
            rows.push(runs.len() as u32);
        }
        Mask { width, rows, runs }
    }
}

/// Sets bits `[a, b)`.
fn set(row: &mut [u64], a: usize, b: usize) {
    for w in a / 64..b.div_ceil(64) {
        let lo = a.saturating_sub(w * 64);
        let hi = (b - w * 64).min(64);
        row[w] |= (u64::MAX >> (64 - (hi - lo))) << lo;
    }
}

/// The first bit from `x` on that equals `value`.
fn find(row: &[u64], x: usize, value: bool) -> Option<usize> {
    let mut w = x / 64;
    let mut mask = u64::MAX << (x % 64);
    while w < row.len() {
        let v = (if value { row[w] } else { !row[w] }) & mask;
        if v != 0 {
            return Some(w * 64 + v.trailing_zeros() as usize);
        }
        mask = u64::MAX;
        w += 1;
    }
    None
}

/// `row[x] |= row[x + by]` for every x; what comes in from beyond the end is empty.
fn smear(row: &mut [u64], by: usize) {
    let (w, b) = (by / 64, by % 64);
    for i in 0..row.len() {
        let lo = row.get(i + w).copied().unwrap_or(0) >> b;
        let hi = if b > 0 { row.get(i + w + 1).copied().unwrap_or(0) << (64 - b) } else { 0 };
        row[i] |= lo | hi;
    }
}

/// Positions (in cells) of all charts on a `grid x grid` atlas, or `None` if they do not fit.
fn place(shapes: &[Shape], scale: f32, grid: usize, pad: usize) -> Option<Vec<[u32; 2]>> {
    let masks: Vec<Mask> = shapes.par_iter().map(|s| Mask::new(s, scale)).collect();
    let cells: usize = masks.par_iter().map(|m| m.runs.iter().map(|r| (r.1 - r.0) as usize).sum::<usize>()).sum();
    if cells > grid * grid || masks.iter().any(|m| m.width > grid || m.height() > grid) {
        return None;
    }
    let mut order: Vec<u32> = (0..masks.len() as u32).collect();
    order.sort_by_key(|&i| {
        let m = &masks[i as usize];
        (std::cmp::Reverse((m.height(), m.width)), i)
    });

    let words = grid.div_ceil(64);
    let mut atlas = vec![0u64; words * grid];
    // Longest free run and number of free cells of each row.
    let mut room = vec![(grid as u32, grid as u32); grid];
    let mut free = grid * grid;
    let mut left = cells;
    let mut at = vec![[0u32; 2]; masks.len()];
    let (mut class, mut from) = ((0, 0), 0);
    let (mut taken, mut tmp) = (vec![0u64; words], vec![0u64; words]);
    for &i in &order {
        if left > free {
            return None;
        }
        let m = &masks[i as usize];
        let (w, h) = (m.width, m.height());
        // Charts of about the same size: whatever was too tight for the last one is for this one too.
        let c = (h, (2.0 * (w as f32).log2()) as usize);
        if c != class {
            (class, from) = (c, 0);
        }
        // Rows with the longest runs first: they rule places out soonest.
        let mut rows: Vec<(u32, u32)> =
            (0..h).map(|y| (m.row(y).iter().map(|r| r.1 - r.0).max().unwrap_or(0), y as u32)).filter(|r| r.0 > 0).collect();
        rows.sort_unstable_by_key(|r| std::cmp::Reverse(*r));
        // The first free column when the chart starts in row y.
        let mut column = |y: usize| -> Option<usize> {
            if rows.iter().any(|&(need, r)| need > room[y + r as usize].0) {
                return None;
            }
            // Bit x of `taken`: the chart cannot start in column x.
            taken.fill(0);
            set(&mut taken, grid - w + 1, words * 64);
            for &(_, r) in &rows {
                for &(a, b) in m.row(r as usize) {
                    let row = &atlas[(y + r as usize) * words..][..words];
                    let (s, o) = (a as usize / 64, a as usize % 64);
                    for (k, t) in tmp.iter_mut().enumerate() {
                        let lo = row.get(k + s).copied().unwrap_or(0) >> o;
                        *t = lo | if o > 0 { row.get(k + s + 1).copied().unwrap_or(0) << (64 - o) } else { 0 };
                    }
                    // Any taken cell among the next b - a, by doubling.
                    let (len, mut have) = ((b - a) as usize, 1);
                    while have < len {
                        let step = have.min(len - have);
                        smear(&mut tmp, step);
                        have += step;
                    }
                    taken.iter_mut().zip(&tmp).for_each(|(t, x)| *t |= x);
                }
                if taken.iter().all(|&t| t == u64::MAX) {
                    return None;
                }
            }
            find(&taken, 0, false)
        };
        // Tall charts search in strides, then move up as far as they can.
        let stride = 1 + h / 16;
        let mut y = from;
        let mut x = loop {
            if y + h > grid {
                return None;
            }
            match column(y) {
                Some(x) => break x,
                None => y = if y + h < grid { (y + stride).min(grid - h) } else { grid },
            }
        };
        for _ in 1..stride {
            match y.checked_sub(1).and_then(&mut column) {
                Some(better) => (x, y) = (better, y - 1),
                None => break,
            }
        }
        left -= m.runs.iter().map(|r| (r.1 - r.0) as usize).sum::<usize>();
        from = y;
        at[i as usize] = [x as u32, y as u32];
        // Mark it with its margin.
        for r in 0..h {
            for &(a, b) in m.row(r) {
                let (a, b) = ((x + a as usize).saturating_sub(pad), (x + b as usize + pad).min(grid));
                for y in (y + r).saturating_sub(pad)..(y + r + pad + 1).min(grid) {
                    set(&mut atlas[y * words..][..words], a, b);
                }
            }
        }
        for y in y.saturating_sub(pad)..(y + h + pad).min(grid) {
            let row = &atlas[y * words..][..words];
            let (mut x, mut longest, mut total) = (0, 0, 0);
            while let Some(start) = find(row, x, false).filter(|&s| s < grid) {
                x = find(row, start, true).unwrap_or(grid).min(grid);
                longest = longest.max(x - start);
                total += x - start;
            }
            free -= room[y].1 as usize - total;
            room[y] = (longest as u32, total as u32);
        }
    }
    Some(at)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn charts_keep_their_distance() {
        // Triangles and squares of many sizes.
        let quad: [[u32; 3]; 2] = [[0, 1, 2], [0, 2, 3]];
        let charts: Vec<Chart> = (0..300)
            .map(|i| {
                let s = 0.01 + 0.002 * (i * 37 % 100) as f32;
                Chart { verts: Vec::new(), uv: vec![[0.0, 0.0], [s, 0.0], [s, 0.6 * s], [0.0, 0.6 * s]], faces: quad[..1 + i % 2].to_vec() }
            })
            .collect();
        let size = 512;
        let p = pack(&charts, size);
        let mut owner = vec![usize::MAX; size * size];
        for (i, (c, uv)) in charts.iter().zip(&p.uvs).enumerate() {
            let m = Mask::new(&Shape { uv, faces: &c.faces }, size as f32);
            for y in 0..m.height() {
                for &(a, b) in m.row(y) {
                    for x in a as usize..b as usize {
                        assert!(owner[y * size + x] == usize::MAX || owner[y * size + x] == i, "charts {i} and {}", owner[y * size + x]);
                        owner[y * size + x] = i;
                    }
                }
            }
        }
        for y in 0..size {
            for x in 0..size - 1 {
                let (a, b) = (owner[y * size + x], owner[y * size + x + 1]);
                assert!(a == b || a == usize::MAX || b == usize::MAX, "charts {a} and {b} touch");
            }
        }
        let used = owner.iter().filter(|&&o| o != usize::MAX).count();
        assert!(used * 10 > size * size * 6, "only {used} texels used");
    }
}

//! How good is the UV layout? `uv_quality <texture size> <faces (0 = keep)> <model.glb>...`
//!
//! Coverage: texels in use. Stretch: longest over shortest direction of a triangle on the texture,
//! 1 is perfect. Density spread: how much the texels per area differ between triangles, 1 is even.
//! Touching: chart border texels next to another chart, whose colours can bleed.
use std::time::Instant;
use trellis_mesh::{mesh::*, model::Model, simplify, uv};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (size, target): (usize, usize) = (args[1].parse().unwrap(), args[2].parse().unwrap());
    for path in &args[3..] {
        let mut mesh = Model::load(path.as_ref()).unwrap().mesh;
        trellis_mesh::clean::weld(&mut mesh, 0.0);
        if target > 0 {
            simplify::simplify_with(&mut mesh, target, true);
        }
        let t = Instant::now();
        let m = uv::unwrap_for(&mesh, size as u32);
        let secs = t.elapsed().as_secs_f32();

        // Islands: faces joined through shared vertices.
        let mut parent: Vec<u32> = (0..m.vertices.len() as u32).collect();
        fn find(p: &mut [u32], mut x: u32) -> u32 {
            while p[x as usize] != x {
                p[x as usize] = p[p[x as usize] as usize];
                x = p[x as usize];
            }
            x
        }
        for f in &m.faces {
            for k in 1..3 {
                let (a, b) = (find(&mut parent, f[0]), find(&mut parent, f[k]));
                parent[a.max(b) as usize] = a.min(b);
            }
        }
        let islands = (0..parent.len()).filter(|&i| parent[i] == i as u32).count();

        let mut owner = vec![u32::MAX; size * size];
        let (mut double, mut area, mut stretch, mut log, mut log2, mut flipped) = (0usize, 0f64, 0f64, 0f64, 0f64, 0usize);
        for f in &m.faces {
            let p = f.map(|i| m.uvs[i as usize].map(|x| x as f64 * size as f64));
            let q = f.map(|i| m.vertices[i as usize]);
            let (e1, e2) = (sub(q[1], q[0]), sub(q[2], q[0]));
            let a3 = 0.5 * norm(cross(e1, e2)) as f64;
            let (u1, u2) = ([p[1][0] - p[0][0], p[1][1] - p[0][1]], [p[2][0] - p[0][0], p[2][1] - p[0][1]]);
            let a2 = 0.5 * (u1[0] * u2[1] - u1[1] * u2[0]);
            if a3 > 1e-14 && a2 != 0.0 {
                // Singular values of the map from the triangle's plane to the texture.
                let l = norm(e1) as f64;
                let (x2, y2) = (dot(e1, e2) as f64 / l, 2.0 * a3 / l);
                let (jx, jy): ([f64; 2], [f64; 2]) =
                    (std::array::from_fn(|k| u1[k] / l), std::array::from_fn(|k| (u2[k] - u1[k] / l * x2) / y2));
                let (e, g, h) = (jx[0] * jx[0] + jx[1] * jx[1], jx[0] * jy[0] + jx[1] * jy[1], jy[0] * jy[0] + jy[1] * jy[1]);
                let d = ((e - h) * (e - h) + 4.0 * g * g).sqrt();
                area += a3;
                stretch += a3 * ((e + h + d) / (e + h - d).max(1e-12)).sqrt().min(100.0);
                let k = (a2.abs() / a3).ln();
                log += a3 * k;
                log2 += a3 * k * k;
            }
            flipped += (a2 < 0.0) as usize;
            let id = find(&mut parent, f[0]);
            let lo = |k: usize| p.iter().map(|q| q[k]).fold(f64::MAX, f64::min).floor().max(0.0) as usize;
            let hi = |k: usize| (p.iter().map(|q| q[k]).fold(f64::MIN, f64::max).ceil() as usize).min(size);
            for y in lo(1)..hi(1) {
                for x in lo(0)..hi(0) {
                    let c = [x as f64 + 0.5, y as f64 + 0.5];
                    let inside = (0..3).all(|k| {
                        let (a, b) = (p[k], p[(k + 1) % 3]);
                        a2.signum() * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) > 0.0
                    });
                    if inside {
                        double += (owner[y * size + x] != u32::MAX) as usize;
                        owner[y * size + x] = id;
                    }
                }
            }
        }
        let covered = owner.iter().filter(|&&o| o != u32::MAX).count();
        let (mut border, mut touching) = (0usize, 0usize);
        for i in 0..owner.len() {
            if owner[i] == u32::MAX || i % size == 0 || i % size == size - 1 || i < size || i >= size * (size - 1) {
                continue;
            }
            let near = [owner[i - 1], owner[i + 1], owner[i - size], owner[i + size]];
            border += near.iter().any(|&o| o != owner[i]) as usize;
            touching += near.iter().any(|&o| o != owner[i] && o != u32::MAX) as usize;
        }
        println!(
            "{:<14} {:>7} faces {secs:>6.2}s | islands {islands:>6}, vertices x{:.2} | coverage {:.1}%, texels/unit {:.0} | stretch {:.3}, density spread {:.3} | touching {:.1}%, overlap {double}, flipped {flipped}",
            std::path::Path::new(path).file_stem().unwrap().to_string_lossy(),
            m.faces.len(),
            m.vertices.len() as f64 / mesh.vertices.len() as f64,
            100.0 * covered as f64 / (size * size) as f64,
            (0.5 * log / area).exp(),
            stretch / area,
            ((log2 / area - (log / area).powi(2)).max(0.0).sqrt() * 0.5).exp(),
            100.0 * touching as f64 / border.max(1) as f64,
        );
    }
}

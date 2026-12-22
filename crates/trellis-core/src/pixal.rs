//! Pixal3D (`TencentARC/Pixal3D`, MIT): TRELLIS.2's generators, retrained so that every voxel
//! also receives the image features at the very pixel it projects to. Same decoders, same
//! sampling. This is the part that differs: the camera and the projected features.
//!
//! The object stands upright in the grid (+Y up) and faces the camera on +Z.

use mlx_rs::Array;

use crate::imageops::{resize_lanczos, Image8};
use crate::naf::Naf;
use crate::Result;

pub const PIXAL3D_REPO: &str = "TencentARC/Pixal3D";

/// The photo's camera after cropping to the object: `tan` of half its field of view.
#[derive(Debug, Clone, Copy)]
pub struct Camera {
    pub tan_half: f32,
}

impl Camera {
    /// Pixel (column, row) of a grid point in `-0.5..0.5`, for an image `size` pixels wide.
    fn project(&self, p: [f32; 3], size: f32) -> (f32, f32) {
        // The plane through the object's centre fills the image exactly.
        let distance = 0.5 / self.tan_half;
        let f = size / 2.0 / self.tan_half / (distance - p[2] + 1e-8);
        (f * p[0] + size / 2.0, size / 2.0 - f * p[1])
    }
}

/// Four pixels and weights of a bilinear lookup in a `w x w` map (`grid_sample`, border, half pixel).
fn bilinear(u: f32, v: f32, size: f32, w: usize) -> [((u32, u32), f32); 4] {
    let at = |p: f32| {
        let x = ((p + 0.5) / size * w as f32 - 0.5).clamp(0.0, (w - 1) as f32);
        let i = x.floor();
        (i as u32, (i as u32 + 1).min(w as u32 - 1), x - i)
    };
    let ((c0, c1, fc), (r0, r1, fr)) = (at(u), at(v));
    [((r0, c0), (1.0 - fr) * (1.0 - fc)), ((r0, c1), (1.0 - fr) * fc), ((r1, c0), fr * (1.0 - fc)), ((r1, c1), fr * fc)]
}

/// What one generator is conditioned on.
pub struct Condition {
    /// `[1, 5, 1024]`: DINOv3's class and register tokens.
    pub global: Array,
    /// `[1, N, 1024]`, or `[1, N, 2048]` with the sharpened features.
    pub projected: Array,
}

/// `tokens`: DINOv3 output `[1, 5 + n * n, 1024]` for `rgb` resized to `size`. `coords`: the
/// voxels, in a grid of `grid` cells. `naf`: the upsampler and its output size.
pub fn condition(
    rgb: &Image8,
    size: usize,
    tokens: &Array,
    coords: &[[i32; 3]],
    grid: i32,
    camera: Camera,
    naf: Option<(&Naf, i32)>,
) -> Result<Condition> {
    const PREFIX: usize = 5;
    let channels = tokens.dim(2) as usize;
    let n = size / 16;
    let parts = tokens.split_at_indices(&[PREFIX as i32], 1)?;
    let global = parts[0].clone();
    let flat = tokens.as_slice::<f32>();
    let patches = &flat[PREFIX * channels..];

    // Voxel centres are spread so that the outermost ones touch the faces of the cube.
    let image: Vec<(f32, f32)> =
        coords.iter().map(|c| camera.project(c.map(|i| i as f32 / (grid - 1) as f32 - 0.5), size as f32)).collect();
    let width = channels * if naf.is_some() { 2 } else { 1 };
    let mut out = vec![0f32; coords.len() * width];
    for (o, &(u, v)) in out.chunks_exact_mut(width).zip(&image) {
        for ((r, c), w) in bilinear(u, v, size as f32, n) {
            let p = &patches[(r as usize * n + c as usize) * channels..][..channels];
            o[..channels].iter_mut().zip(p).for_each(|(o, p)| *o += w * p);
        }
    }
    if let Some((naf, target)) = naf {
        let guide = resize_lanczos(rgb, size, size);
        let taps: Vec<_> = image.iter().flat_map(|&(u, v)| bilinear(u, v, size as f32, target as usize)).collect();
        let pixels: Vec<(u32, u32)> = taps.iter().map(|t| t.0).collect();
        let fine = naf.sample(&guide.data, size as i32, patches, n, target, &pixels)?;
        for (o, (taps, fine)) in out.chunks_exact_mut(width).zip(taps.as_chunks::<4>().0.iter().zip(fine.chunks_exact(4 * channels))) {
            for (t, f) in taps.iter().zip(fine.chunks_exact(channels)) {
                o[channels..].iter_mut().zip(f).for_each(|(o, f)| *o += t.1 * f);
            }
        }
    }
    Ok(Condition { global, projected: Array::from_slice(&out, &[1, coords.len() as i32, width as i32]) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_object_fills_the_image() {
        let cam = Camera { tan_half: 0.2 };
        let (u, v) = cam.project([-0.5, 0.5, 0.0], 512.0);
        assert!(u.abs() < 1e-2 && v.abs() < 1e-2, "{u} {v}");
        // Nearer parts look larger.
        assert!(cam.project([0.4, 0.0, 0.4], 512.0).0 > cam.project([0.4, 0.0, -0.4], 512.0).0);
    }

    #[test]
    fn bilinear_weights_sum_to_one_and_stay_inside() {
        for p in [-40.0, 0.0, 255.3, 511.9, 900.0] {
            let t = bilinear(p, p, 512.0, 32);
            assert!((t.iter().map(|t| t.1).sum::<f32>() - 1.0).abs() < 1e-5);
            assert!(t.iter().all(|t| t.0 .0 < 32 && t.0 .1 < 32));
        }
    }
}

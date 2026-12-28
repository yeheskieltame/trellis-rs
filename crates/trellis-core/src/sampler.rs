//! `FlowEulerGuidanceIntervalSampler`: Euler flow sampling with interval CFG and CFG rescale.

use mlx_rs::{ops, Array};
use serde::Deserialize;

use crate::flow::{CrossKv, FlowDit};
use crate::rope::Rope3d;
use crate::Result;

#[derive(Debug, Clone, Deserialize)]
pub struct SamplerParams {
    pub steps: usize,
    pub guidance_strength: f32,
    #[serde(default)]
    pub guidance_rescale: f32,
    pub guidance_interval: [f32; 2],
    pub rescale_t: f32,
    /// Second order steps (Adams-Bashforth): each also uses the velocity of the step before, so fewer
    /// steps reach the same accuracy. The original uses plain Euler steps.
    #[serde(default)]
    pub multistep: bool,
}

pub const SIGMA_MIN: f32 = 1e-5;

/// The `(t, t_prev)` pairs of one sampling run.
pub fn timesteps(steps: usize, rescale_t: f32) -> Vec<(f32, f32)> {
    let seq: Vec<f64> = (0..=steps)
        .map(|i| {
            let t = 1.0 - i as f64 / steps as f64;
            let r = rescale_t as f64;
            r * t / (1.0 + (r - 1.0) * t)
        })
        .collect();
    seq.windows(2).map(|w| (w[0] as f32, w[1] as f32)).collect()
}

/// Something that predicts the flow velocity.
pub trait Denoiser {
    /// Prediction for the positive condition, plus the negative one when `with_neg`.
    fn predict(&mut self, x_t: &Array, t: f32, with_neg: bool) -> Result<(Array, Option<Array>)>;
}

/// A [`FlowDit`] conditioned on an image, with optional channel-concatenated features
/// (the texture model receives the normalised shape latent this way).
pub struct DitDenoiser<'a> {
    pub model: &'a FlowDit,
    pub pos: Vec<CrossKv>,
    /// Both conditions stacked on the batch axis, used when guidance is active.
    pub both: Vec<CrossKv>,
    /// Pixal3D's per-voxel image features, `[1, N, C]`, and the same with the negative (zero) row.
    proj: Option<(Array, Array)>,
    pub rope: Option<Rope3d>,
    pub concat: Option<Array>,
}

impl<'a> DitDenoiser<'a> {
    /// `cond`: `[1, L, C]`. The negative condition is all zeros, as in TRELLIS.2.
    pub fn new(model: &'a FlowDit, cond: &Array, coords: &[[i32; 3]], concat: Option<Array>) -> Result<Self> {
        let neg_cond = ops::zeros_like(cond)?;
        let both_cond = ops::concatenate(&[cond, &neg_cond], 0)?;
        Ok(Self {
            pos: model.prepare_context(cond)?,
            both: model.prepare_context(&both_cond)?,
            rope: model.rope(coords),
            concat,
            proj: None,
            model,
        })
    }

    pub fn with_projected(mut self, proj: Option<Array>) -> Result<Self> {
        self.proj = match proj {
            Some(p) => {
                let both = ops::concatenate(&[&p, &ops::zeros_like(&p)?], 0)?;
                Some((p, both))
            }
            None => None,
        };
        Ok(self)
    }

    fn input(&self, x_t: &Array) -> Result<Array> {
        Ok(match &self.concat {
            Some(c) => ops::concatenate(&[x_t, c], -1)?,
            None => x_t.clone(),
        })
    }
}

impl Denoiser for DitDenoiser<'_> {
    fn predict(&mut self, x_t: &Array, t: f32, with_neg: bool) -> Result<(Array, Option<Array>)> {
        let x = self.input(x_t)?;
        let tt = 1000.0 * t;
        if with_neg {
            let xb = ops::concatenate(&[&x, &x], 0)?;
            let out = self.model.forward_projected(&xb, &[tt, tt], &self.both, self.proj.as_ref().map(|p| &p.1), self.rope.as_ref())?;
            let parts = out.split_equal(2, 0)?;
            Ok((parts[0].clone(), Some(parts[1].clone())))
        } else {
            Ok((self.model.forward_projected(&x, &[tt], &self.pos, self.proj.as_ref().map(|p| &p.0), self.rope.as_ref())?, None))
        }
    }
}

fn pred_to_xstart(x_t: &Array, t: f32, pred: &Array) -> Array {
    x_t * (1.0 - SIGMA_MIN) - pred * (SIGMA_MIN + (1.0 - SIGMA_MIN) * t)
}

fn xstart_to_pred(x_t: &Array, t: f32, x0: &Array) -> Array {
    (x_t * (1.0 - SIGMA_MIN) - x0) / (SIGMA_MIN + (1.0 - SIGMA_MIN) * t)
}

/// Runs the sampler from `noise` (`[1, N, C]` float32) and returns the final sample.
pub fn sample(model: &mut dyn Denoiser, noise: &Array, p: &SamplerParams, mut on_step: impl FnMut(usize, usize)) -> Result<Array> {
    let mut x = noise.clone();
    let pairs = timesteps(p.steps, p.rescale_t);
    let total = pairs.len();
    // Velocity and length of the step before, and whether it was guided.
    let mut before: Option<(Array, f32, bool)> = None;
    for (i, (t, t_prev)) in pairs.into_iter().enumerate() {
        let in_interval = p.guidance_interval[0] <= t && t <= p.guidance_interval[1];
        let g = if in_interval { p.guidance_strength } else { 1.0 };
        let pred = if g == 1.0 {
            model.predict(&x, t, false)?.0
        } else {
            let (pos, neg) = model.predict(&x, t, true)?;
            let neg = neg.expect("negative prediction");
            let mut pred = &pos * g + &neg * (1.0 - g);
            if p.guidance_rescale > 0.0 {
                let x0_pos = pred_to_xstart(&x, t, &pos);
                let x0_cfg = pred_to_xstart(&x, t, &pred);
                let axes: Vec<i32> = (1..x.ndim() as i32).collect();
                let std_pos = ops::std_axes(&x0_pos, &axes, true, 1)?;
                let std_cfg = ops::std_axes(&x0_cfg, &axes, true, 1)?;
                let x0_rescaled = &x0_cfg * &(&std_pos / &std_cfg);
                let r = p.guidance_rescale;
                let x0 = &x0_rescaled * r + &x0_cfg * (1.0 - r);
                pred = xstart_to_pred(&x, t, &x0);
            }
            pred
        };
        let h = t - t_prev;
        // Guidance switches on and off abruptly: never extrapolate across that.
        let step = match &before {
            Some((last, h0, guided)) if p.multistep && *guided == (g != 1.0) => &pred + (&pred - last) * (h / (2.0 * h0)),
            _ => pred.clone(),
        };
        x = &x - &(&step * h);
        x.eval()?;
        before = p.multistep.then_some((pred, h, g != 1.0));
        on_step(i + 1, total);
    }
    Ok(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// dx/dt = x, whose exact solution shrinks x(1) by e on the way to t = 0.
    struct Growth;

    impl Denoiser for Growth {
        fn predict(&mut self, x_t: &Array, _: f32, with_neg: bool) -> Result<(Array, Option<Array>)> {
            Ok((x_t.clone(), with_neg.then(|| x_t.clone())))
        }
    }

    #[test]
    fn six_second_order_steps_beat_twelve_euler_steps() {
        let error = |steps, multistep| {
            let p = SamplerParams {
                steps,
                guidance_strength: 1.0,
                guidance_rescale: 0.0,
                guidance_interval: [0.0, 1.0],
                rescale_t: 1.0,
                multistep,
            };
            let x = sample(&mut Growth, &Array::from_slice(&[1.0f32, 2.0], &[1, 1, 2]), &p, |_, _| ()).unwrap();
            (x.as_slice::<f32>()[0] - (-1f32).exp()).abs()
        };
        assert!(error(6, true) < error(12, false) / 2.0, "{} against {}", error(6, true), error(12, false));
    }
}

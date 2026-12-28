//! The model files each pipeline needs, for setup and health checks.

use crate::pipeline::{PipelineType, DINOV3_REPO, TRELLIS_REPO};
use crate::pixal::PIXAL3D_REPO;

pub const TRELLIS_IMAGE_LARGE_REPO: &str = "microsoft/TRELLIS-image-large";
/// TRELLIS.2 Turbo by Voyager (MIT): the two shape flows distilled to 4 steps without guidance.
pub const TURBO_REPO: &str = "voyager-so/TRELLIS.2-Turbo";
pub const BIREFNET_REPO: &str = "ZhengPeng7/BiRefNet";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelFile {
    pub repo: &'static str,
    pub file: &'static str,
    /// What the file is for, shown to users.
    pub role: &'static str,
    /// The repo requires accepting a license on huggingface.co first.
    pub gated: bool,
}

const fn f(repo: &'static str, file: &'static str, role: &'static str) -> ModelFile {
    ModelFile { repo, file, role, gated: false }
}

const COMMON: &[ModelFile] = &[
    f(TRELLIS_REPO, "pipeline.json", "pipeline config"),
    f(TRELLIS_REPO, "ckpts/ss_flow_img_dit_1_3B_64_bf16.json", "sparse structure flow"),
    f(TRELLIS_REPO, "ckpts/ss_flow_img_dit_1_3B_64_bf16.safetensors", "sparse structure flow"),
    f(TRELLIS_IMAGE_LARGE_REPO, "ckpts/ss_dec_conv3d_16l8_fp16.json", "sparse structure decoder"),
    f(TRELLIS_IMAGE_LARGE_REPO, "ckpts/ss_dec_conv3d_16l8_fp16.safetensors", "sparse structure decoder"),
    f(TRELLIS_REPO, "ckpts/slat_flow_img2shape_dit_1_3B_512_bf16.json", "shape flow 512"),
    f(TRELLIS_REPO, "ckpts/slat_flow_img2shape_dit_1_3B_512_bf16.safetensors", "shape flow 512"),
    f(TRELLIS_REPO, "ckpts/shape_dec_next_dc_f16c32_fp16.json", "shape decoder"),
    f(TRELLIS_REPO, "ckpts/shape_dec_next_dc_f16c32_fp16.safetensors", "shape decoder"),
    f(TRELLIS_REPO, "ckpts/tex_dec_next_dc_f16c32_fp16.json", "texture decoder"),
    f(TRELLIS_REPO, "ckpts/tex_dec_next_dc_f16c32_fp16.safetensors", "texture decoder"),
    ModelFile { repo: DINOV3_REPO, file: "config.json", role: "image encoder (DINOv3)", gated: true },
    ModelFile { repo: DINOV3_REPO, file: "model.safetensors", role: "image encoder (DINOv3)", gated: true },
    f(BIREFNET_REPO, "config.json", "background removal (BiRefNet)"),
    f(BIREFNET_REPO, "model.safetensors", "background removal (BiRefNet)"),
];

const ONLY_512: &[ModelFile] = &[
    f(TRELLIS_REPO, "ckpts/slat_flow_imgshape2tex_dit_1_3B_512_bf16.json", "texture flow 512"),
    f(TRELLIS_REPO, "ckpts/slat_flow_imgshape2tex_dit_1_3B_512_bf16.safetensors", "texture flow 512"),
];

const ONLY_1024: &[ModelFile] = &[
    f(TRELLIS_REPO, "ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16.json", "shape flow 1024"),
    f(TRELLIS_REPO, "ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16.safetensors", "shape flow 1024"),
    f(TRELLIS_REPO, "ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16.json", "texture flow 1024"),
    f(TRELLIS_REPO, "ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16.safetensors", "texture flow 1024"),
];

const TURBO_512: &[ModelFile] = &[
    f(TURBO_REPO, "ckpts/slat_flow_img2shape_dit_1_3B_512_bf16.json", "turbo shape flow 512"),
    f(TURBO_REPO, "ckpts/slat_flow_img2shape_dit_1_3B_512_bf16.safetensors", "turbo shape flow 512"),
];

const TURBO_1024: &[ModelFile] = &[
    f(TURBO_REPO, "ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16.json", "turbo shape flow 1024"),
    f(TURBO_REPO, "ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16.safetensors", "turbo shape flow 1024"),
];

/// Pixal3D's own files; the decoders and encoders are shared with TRELLIS.2.
const ONLY_PIXAL3D: &[ModelFile] = &[
    f(PIXAL3D_REPO, "pipeline.json", "Pixal3D config"),
    f(PIXAL3D_REPO, "ckpts/ss_flow_img_dit_1_3B_64_bf16.json", "Pixal3D sparse structure flow"),
    f(PIXAL3D_REPO, "ckpts/ss_flow_img_dit_1_3B_64_bf16.safetensors", "Pixal3D sparse structure flow"),
    f(PIXAL3D_REPO, "ckpts/slat_flow_img2shape_dit_1_3B_512_bf16.json", "Pixal3D shape flow 512"),
    f(PIXAL3D_REPO, "ckpts/slat_flow_img2shape_dit_1_3B_512_bf16.safetensors", "Pixal3D shape flow 512"),
    f(PIXAL3D_REPO, "ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16.json", "Pixal3D shape flow 1024"),
    f(PIXAL3D_REPO, "ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16.safetensors", "Pixal3D shape flow 1024"),
    f(PIXAL3D_REPO, "ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16.json", "Pixal3D texture flow 1024"),
    f(PIXAL3D_REPO, "ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16.safetensors", "Pixal3D texture flow 1024"),
];

/// Files needed to run `pipeline` (with background removal). `turbo` swaps the shape flows, so the
/// original ones are not needed.
pub fn required(pipeline: PipelineType, turbo: bool) -> Vec<ModelFile> {
    let extra = match pipeline {
        PipelineType::P512 => ONLY_512,
        PipelineType::Cascade1024 => ONLY_1024,
        PipelineType::Pixal3d => ONLY_PIXAL3D,
    };
    let own_flows = pipeline == PipelineType::Pixal3d;
    let shared = COMMON.iter().filter(|m| !(own_flows && m.repo == TRELLIS_REPO && m.file.contains("flow")));
    let mut all: Vec<ModelFile> = shared.chain(extra).copied().collect();
    if turbo && !own_flows {
        all.retain(|m| !m.file.contains("img2shape"));
        all.extend(TURBO_512);
        if pipeline == PipelineType::Cascade1024 {
            all.extend(TURBO_1024);
        }
    }
    all
}

/// Every file the TRELLIS.2 pipelines need, without duplicates. Pixal3D is 22 GB more and optional.
pub fn all() -> Vec<ModelFile> {
    COMMON.iter().chain(ONLY_512).chain(ONLY_1024).copied().collect()
}

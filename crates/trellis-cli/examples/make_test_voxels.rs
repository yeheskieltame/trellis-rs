//! Writes a real decoder output (shape + texture decoders on a random blob latent)
//! to `parity/data/blob.trlvox`, as test input for the mesh stage.

use mlx_rs::{random, Dtype};
use trellis_core::hub;
use trellis_core::slat_decoder::{dual_grid_fields, SlatDecoder};
use trellis_core::sparse::{Layout, SparseTensor};
use trellis_mesh::VoxelOutput;

fn main() -> anyhow::Result<()> {
    trellis_core::init();
    let radius: f32 = std::env::args().nth(1).map(|s| s.parse().unwrap()).unwrap_or(6.0);
    let mut coords = Vec::new();
    for x in 0..32 {
        for y in 0..32 {
            for z in 0..32 {
                let d = ((x as f32 - 15.5).powi(2) + (y as f32 - 15.5).powi(2) + ((z as f32 - 15.5) * 1.6).powi(2)).sqrt();
                if d < radius {
                    coords.push([x, y, z]);
                }
            }
        }
    }
    let n = coords.len() as i32;
    let layout = Layout::new(coords, 32);
    let key = random::key(7)?;
    let shape_lat = random::normal::<f32>(&[n, 32][..], None, None, &key)?;
    let tex_lat = random::normal::<f32>(&[n, 32][..], None, None, &random::key(8)?)?;

    let repo = "microsoft/TRELLIS.2-4B";
    let sd = SlatDecoder::from_files(
        &hub::resolve(repo, "ckpts/shape_dec_next_dc_f16c32_fp16.json")?,
        &hub::resolve(repo, "ckpts/shape_dec_next_dc_f16c32_fp16.safetensors")?,
    )?;
    let shape = sd.forward(&SparseTensor::new(layout.clone(), shape_lat), None)?;
    let fields = dual_grid_fields(&shape.out.feats, 0.5)?;
    drop(sd);
    let td = SlatDecoder::from_files(
        &hub::resolve(repo, "ckpts/tex_dec_next_dc_f16c32_fp16.json")?,
        &hub::resolve(repo, "ckpts/tex_dec_next_dc_f16c32_fp16.safetensors")?,
    )?;
    let tex = td.forward(&SparseTensor::new(layout, tex_lat), Some(&shape.subs))?;
    let attrs = &tex.out.feats.as_dtype(Dtype::Float32)? * 0.5f32 + 0.5f32;
    attrs.eval()?;
    let raw = VoxelOutput {
        resolution: 512,
        coords: shape.out.layout.coords.clone(),
        vertices: fields.vertices,
        intersected: fields.intersected,
        quad_lerp: fields.quad_lerp,
        attrs: attrs.as_slice::<f32>().to_vec(),
        y_up: false,
    };
    let out = std::env::args().nth(2).unwrap_or_else(|| "parity/data/blob.trlvox".into());
    raw.save(std::path::Path::new(&out))?;
    println!("{} latent voxels -> {} output voxels at 512^3", n, raw.len());
    Ok(())
}

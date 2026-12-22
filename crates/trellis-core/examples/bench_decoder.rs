//! Times the shape and texture SLat decoders on a real voxel set.
//!
//! The guide subdivisions are rebuilt from a saved pipeline output (`.trlvox`):
//! the final voxels determine which children exist at every level, so the
//! workload matches the real decode exactly. Latents are random.
//!
//! `bench_decoder [out/example0_1024.trlvox] [shape|tex|both] [--save f.safetensors] [--compare f.safetensors]`
//! `TRELLIS_DECODER_PROFILE=1` prints a per-stage breakdown.

use std::collections::HashMap;
use std::io::Read;
use std::time::Instant;

use mlx_rs::{random, Array, Dtype};
use rustc_hash::FxHashSet;
use trellis_core::hub;
use trellis_core::slat_decoder::SlatDecoder;
use trellis_core::sparse::{channel_to_spatial, profile, Layout, SparseTensor, Subdivision};
use trellis_core::weights::Weights;
use trellis_core::Result;

fn load_coords(path: &str) -> Result<(i32, Vec<[i32; 3]>)> {
    let mut f = std::io::BufReader::new(std::fs::File::open(path)?);
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic)?;
    anyhow::ensure!(&magic == b"TRLVOX01", "{path} is not a trlvox file");
    let mut res = [0u8; 4];
    f.read_exact(&mut res)?;
    let mut len = [0u8; 8];
    f.read_exact(&mut len)?;
    let n = u64::from_le_bytes(len) as usize;
    let mut buf = vec![0u8; n * 4];
    f.read_exact(&mut buf)?;
    let flat: Vec<i32> = buf.as_chunks::<4>().0.iter().map(|b| i32::from_le_bytes(*b)).collect();
    Ok((i32::from_le_bytes(res), flat.as_chunks::<3>().0.iter().map(|c| [c[0], c[1], c[2]]).collect()))
}

fn key(c: [i32; 3]) -> u64 {
    ((c[0] as u64) << 42) | ((c[1] as u64) << 21) | c[2] as u64
}

/// Token layout at `res / 16` and the four guide subdivisions that reproduce `coords`.
fn guide(res: i32, coords: &[[i32; 3]]) -> (std::rc::Rc<Layout>, Vec<Subdivision>) {
    let mut base: Vec<[i32; 3]> = coords.iter().map(|c| c.map(|v| v >> 4)).collect();
    base.sort_unstable();
    base.dedup();
    let root = Layout::new(base, res / 16);
    let mut layout = root.clone();
    let mut subs = Vec::new();
    for level in 0..4 {
        let shift = 3 - level;
        let present: FxHashSet<u64> = coords.iter().map(|c| key(c.map(|v| v >> shift))).collect();
        let mask = layout
            .coords
            .iter()
            .map(|p| {
                (0..8).fold(0u8, |m, s| {
                    let c = [2 * p[0] + (s & 1), 2 * p[1] + ((s >> 1) & 1), 2 * p[2] + ((s >> 2) & 1)];
                    if present.contains(&key(c)) {
                        m | (1 << s)
                    } else {
                        m
                    }
                })
            })
            .collect();
        let sub = Subdivision { mask };
        layout = channel_to_spatial(&layout, &sub).0;
        subs.push(sub);
    }
    assert_eq!(layout.len(), coords.len(), "guide does not reproduce the voxel set");
    (root, subs)
}

fn main() -> Result<()> {
    trellis_core::init();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = args.iter().find(|a| a.ends_with(".trlvox")).cloned().unwrap_or("out/example0_1024.trlvox".into());
    let which = args.iter().find(|a| ["shape", "tex", "both"].contains(&a.as_str())).cloned().unwrap_or("both".into());
    let opt = |flag: &str| args.iter().position(|a| a == flag).map(|i| args[i + 1].clone());

    let t = Instant::now();
    let (res, coords) = load_coords(&path)?;
    let (root, subs) = guide(res, &coords);
    println!(
        "{path}: {} voxels at {res}^3, {} tokens at {}^3 (setup {:.2}s)",
        coords.len(),
        root.len(),
        res / 16,
        t.elapsed().as_secs_f32()
    );
    if args.iter().any(|a| a == "--stats") {
        let mut layout = root.clone();
        for level in 0..=4 {
            let n = layout.len();
            let t = Instant::now();
            let nbr: Vec<i32> = layout.neighbors().as_slice::<i32>().to_vec();
            let secs = t.elapsed().as_secs_f32();
            let active = nbr.iter().filter(|&&j| j != n as i32).count();
            let mut per_k = [0usize; 27];
            for row in nbr.as_chunks::<27>().0.iter() {
                for (k, &j) in row.iter().enumerate() {
                    per_k[k] += (j != n as i32) as usize;
                }
            }
            println!(
                "r{}: {n} voxels, {:.2} active neighbours avg, table {secs:.3}s, per offset {:?}",
                layout.res,
                active as f64 / n as f64,
                per_k.iter().map(|&c| (100 * c / n) as u8).collect::<Vec<_>>()
            );
            if level < 4 {
                layout = channel_to_spatial(&layout, &subs[level]).0;
            }
        }
        return Ok(());
    }
    if let Some(spec) = opt("--conv") {
        // `--conv level,ci,co`: one sparse conv, implicit kernel vs gather + GEMM.
        let p: Vec<i32> = spec.split(',').map(|s| s.parse().unwrap()).collect();
        let mut layout = root.clone();
        for sub in &subs[..p[0] as usize] {
            layout = channel_to_spatial(&layout, sub).0;
        }
        let (ci, co) = (p[1], p[2]);
        let n = layout.len() as i32;
        let f16 = Dtype::Float16;
        let x = random::normal::<f32>(&[n, ci][..], None, None, &random::key(1)?)?.as_dtype(f16)?;
        let w = random::normal::<f32>(&[co, 3, 3, 3, ci][..], None, None, &random::key(2)?)? * (1.0 / (27.0 * ci as f32).sqrt());
        let b = random::normal::<f32>(&[co][..], None, None, &random::key(3)?)?;
        let conv = trellis_core::spconv::SparseConv3d::load(
            &Weights::from_map(HashMap::from([("weight".to_string(), w), ("bias".to_string(), b)])),
            f16,
        )?;
        let st = SparseTensor::new(layout.clone(), x);
        st.layout.neighbors().eval()?;
        let mut outs = Vec::new();
        for mode in ["implicit", "gather"] {
            std::env::set_var("TRELLIS_SPCONV", mode);
            let mut y = conv.forward(&st)?.feats;
            y.eval()?;
            let t = Instant::now();
            let iters = 3;
            for _ in 0..iters {
                y = conv.forward(&st)?.feats;
                y.eval()?;
            }
            let s = t.elapsed().as_secs_f64() / iters as f64;
            let flops = 2.0 * n as f64 * 27.0 * ci as f64 * co as f64;
            println!("r{} {ci}->{co} N={n}: {mode} {:.1} ms, {:.2} TFLOPS dense-equivalent", layout.res, s * 1e3, flops / s / 1e12);
            outs.push(y.as_dtype(Dtype::Float32)?);
        }
        let d = (&outs[0] - &outs[1]).abs()?;
        println!(
            "max|diff|={:.5} mean|diff|={:.6} mean|y|={:.4}",
            d.max(None)?.item_cast::<f32>(),
            d.mean(None)?.item_cast::<f32>(),
            outs[1].abs()?.mean(None)?.item_cast::<f32>()
        );
        return Ok(());
    }
    let latent = random::normal::<f32>(&[root.len() as i32, 32][..], None, None, &random::key(0)?)?;

    let mut saved: HashMap<String, Array> = HashMap::new();
    for kind in ["shape", "tex"] {
        if which != "both" && which != kind {
            continue;
        }
        let stem = if kind == "shape" { "shape_dec_next_dc_f16c32_fp16" } else { "tex_dec_next_dc_f16c32_fp16" };
        let cfg = hub::resolve("microsoft/TRELLIS.2-4B", &format!("ckpts/{stem}.json"))?;
        let w = hub::resolve("microsoft/TRELLIS.2-4B", &format!("ckpts/{stem}.safetensors"))?;
        let (name, c) = SlatDecoder::read_config(&cfg)?;
        let dec = SlatDecoder::load(name, c, &Weights::load(&w)?)?;
        let x = SparseTensor::new(Layout::new(root.coords.clone(), root.res), latent.clone());
        mlx_rs::memory::reset_peak_memory()?;
        let base = mlx_rs::memory::active_memory()?;
        let t = Instant::now();
        let out = dec.forward(&x, Some(&subs))?;
        out.out.feats.eval()?;
        let secs = t.elapsed().as_secs_f32();
        let peak = mlx_rs::memory::peak_memory()?;
        println!(
            "{kind} decoder: {secs:.2}s, {} voxels, peak {:.2} GB above weights ({:.2} GB total)",
            out.out.len(),
            (peak - base) as f64 / 1e9,
            peak as f64 / 1e9
        );
        assert!(out.out.layout.coords == coords, "decoded voxels differ from the input set");
        if profile::enabled() {
            let rows = profile::take();
            let total: f64 = rows.iter().map(|r| r.1).sum();
            for (label, s, n) in rows {
                println!("  {label:<36} {:>8.3}s {:>5.1}%  x{n}", s, 100.0 * s / total);
            }
            println!("  {:<36} {:>8.3}s", "sum", total);
        }
        saved.insert(kind.to_string(), out.out.feats.as_dtype(Dtype::Float32)?);
        drop(out);
        drop(dec);
        mlx_rs::memory::clear_cache()?;
    }

    if let Some(p) = opt("--save") {
        Array::save_safetensors(saved.iter().map(|(k, v)| (k.as_str(), v)), None, &p)?;
        println!("saved {p}");
    }
    if let Some(p) = opt("--compare") {
        let want = Array::load_safetensors(&p)?;
        for (k, got) in &saved {
            let Some(w) = want.get(k) else { continue };
            let d = (got - w).abs()?;
            println!(
                "{k} vs {p}: max|diff|={:.5} mean|diff|={:.6} mean|ref|={:.5}",
                d.max(None)?.item_cast::<f32>(),
                d.mean(None)?.item_cast::<f32>(),
                w.abs()?.mean(None)?.item_cast::<f32>()
            );
        }
    }
    Ok(())
}

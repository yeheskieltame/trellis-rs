fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let t = std::time::Instant::now();
    trellis_mesh::preview::preview_glb(a[1].as_ref(), a[2].as_ref(), &Default::default(), a.get(3).map(|s| s.as_ref()))?;
    println!("{:.2}s", t.elapsed().as_secs_f32());
    Ok(())
}

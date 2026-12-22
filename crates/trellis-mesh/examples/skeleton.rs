//! Prints the skeleton found in each model: `skeleton <model.glb>...`

use trellis_mesh::rig::{find_skeleton, Solid, RESOLUTION};

fn main() -> anyhow::Result<()> {
    for path in std::env::args().skip(1) {
        let model = trellis_mesh::model::Model::load(path.as_ref())?;
        let t = std::time::Instant::now();
        let solid = Solid::new(&model.mesh, RESOLUTION);
        let voxels = t.elapsed();
        match find_skeleton(&solid, None) {
            Ok(s) => {
                let f = s.forward;
                println!("{path}: {:?}, faces {:.2} {:.2}, {:?} + {:?}, {:?}", s.kind, f[0], f[2], voxels, t.elapsed() - voxels, s.notes);
                for b in &s.bones {
                    let p = |p: [f32; 3]| p.map(|x| format!("{x:6.2}")).join(" ");
                    println!("  {:<12} {}  ->  {}", b.name, p(b.head), p(b.tail));
                }
            }
            Err(e) => println!("{path}: {e}"),
        }
    }
    Ok(())
}

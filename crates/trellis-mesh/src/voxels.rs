//! Raw decoder output, saved so the export stage can be rerun without inference.

use std::io::{Read, Write};
use std::path::Path;

use anyhow::{bail, Context};

pub struct VoxelOutput {
    /// Grid edge length (512 for the 512 pipeline).
    pub resolution: i32,
    /// `(x, y, z)` voxel indices.
    pub coords: Vec<[i32; 3]>,
    /// `[N, 3]` dual vertex position inside each voxel, in voxel units.
    pub vertices: Vec<f32>,
    /// `[N, 3]` whether the voxel's +x/+y/+z primal edge crosses the surface.
    pub intersected: Vec<bool>,
    /// `[N]` quad split weight.
    pub quad_lerp: Vec<f32>,
    /// `[N, 6]` base colour RGB, metallic, roughness, alpha in `0..1`.
    pub attrs: Vec<f32>,
    /// The grid is Y up already, like glTF. TRELLIS.2 grids are Z up.
    pub y_up: bool,
}

const MAGIC: &[u8; 8] = b"TRLVOX01";
const MAGIC_Y_UP: &[u8; 8] = b"TRLVOX1Y";

fn write_slice<T: bytemuck::Pod>(w: &mut impl Write, s: &[T]) -> std::io::Result<()> {
    w.write_all(&(s.len() as u64).to_le_bytes())?;
    w.write_all(bytemuck::cast_slice(s))
}

fn read_vec<T: bytemuck::Pod + Default + Clone>(r: &mut impl Read) -> anyhow::Result<Vec<T>> {
    let mut len = [0u8; 8];
    r.read_exact(&mut len)?;
    let n = u64::from_le_bytes(len) as usize;
    let mut v = vec![T::default(); n];
    r.read_exact(bytemuck::cast_slice_mut(&mut v))?;
    Ok(v)
}

impl VoxelOutput {
    pub fn len(&self) -> usize {
        self.coords.len()
    }

    pub fn is_empty(&self) -> bool {
        self.coords.is_empty()
    }

    pub fn save(&self, path: &Path) -> anyhow::Result<()> {
        let mut f = std::io::BufWriter::new(std::fs::File::create(path).with_context(|| format!("creating {}", path.display()))?);
        f.write_all(if self.y_up { MAGIC_Y_UP } else { MAGIC })?;
        f.write_all(&self.resolution.to_le_bytes())?;
        let flat: Vec<i32> = self.coords.iter().flatten().copied().collect();
        write_slice(&mut f, &flat)?;
        write_slice(&mut f, &self.vertices)?;
        let inter: Vec<u8> = self.intersected.iter().map(|&b| b as u8).collect();
        write_slice(&mut f, &inter)?;
        write_slice(&mut f, &self.quad_lerp)?;
        write_slice(&mut f, &self.attrs)?;
        Ok(())
    }

    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let mut f = std::io::BufReader::new(std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?);
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic)?;
        if &magic != MAGIC && &magic != MAGIC_Y_UP {
            bail!("{} is not a trellis raw voxel file", path.display());
        }
        let mut res = [0u8; 4];
        f.read_exact(&mut res)?;
        let flat: Vec<i32> = read_vec(&mut f)?;
        let coords = flat.as_chunks::<3>().0.iter().map(|c| [c[0], c[1], c[2]]).collect();
        let vertices = read_vec(&mut f)?;
        let inter: Vec<u8> = read_vec(&mut f)?;
        let quad_lerp = read_vec(&mut f)?;
        let attrs = read_vec(&mut f)?;
        Ok(Self {
            resolution: i32::from_le_bytes(res),
            coords,
            vertices,
            intersected: inter.into_iter().map(|b| b != 0).collect(),
            quad_lerp,
            attrs,
            y_up: &magic == MAGIC_Y_UP,
        })
    }
}

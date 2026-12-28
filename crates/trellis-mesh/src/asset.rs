//! A finished asset (one textured mesh) and how it is written to disk.

use std::io::Write;
use std::path::Path;

use anyhow::{bail, Context, Result};

use crate::glb::{write_glb, GlbMesh};
use crate::mesh::{Mesh, UvMesh};
use crate::transfer::Maps;

/// Y-up, like glTF.
pub struct Asset {
    pub mesh: UvMesh,
    pub tangents: Vec<[f32; 4]>,
    pub maps: Maps,
    /// Colour, metallic and roughness where there is no map.
    pub factors: ([f32; 4], f32, f32),
    pub double_sided: bool,
    pub alpha_blend: bool,
    /// Every two triangles in a row are a quad: OBJ gets it whole, GLB a note about it.
    pub quads: bool,
}

pub fn encode_png(data: &[u8], size: u32, channels: u32) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let color = if channels == 4 { image::ExtendedColorType::Rgba8 } else { image::ExtendedColorType::Rgb8 };
    image::ImageEncoder::write_image(image::codecs::png::PngEncoder::new(&mut out), data, size, size, color)?;
    Ok(out)
}

impl Asset {
    /// Writes `.glb`, `.obj` (with `.mtl` and PNG maps next to it) or `.stl`. Returns the bytes
    /// written to `path` itself.
    pub fn save(&self, path: &Path) -> Result<u64> {
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        }
        match path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase().as_str() {
            "glb" => self.save_glb(path)?,
            "obj" => self.save_obj(path)?,
            "stl" => crate::model::write_stl(&Mesh::new(self.mesh.vertices.clone(), self.mesh.faces.clone()), path)?,
            e => bail!("cannot write .{e} files; use .glb, .obj or .stl"),
        }
        Ok(std::fs::metadata(path)?.len())
    }

    /// Base colour, ORM and normal map as PNG, encoded in parallel.
    fn pngs(&self) -> Result<[Option<Vec<u8>>; 3]> {
        let m = &self.maps;
        let enc = |d: &Option<Vec<u8>>, ch| d.as_ref().map(|d| encode_png(d, m.size, ch)).transpose();
        let (a, (b, c)) = rayon::join(|| enc(&m.base_color, 4), || rayon::join(|| enc(&m.orm, 3), || enc(&m.normal, 3)));
        Ok([a?, b?, c?])
    }

    fn save_glb(&self, path: &Path) -> Result<()> {
        let [base, orm, normal] = self.pngs()?;
        let m = &self.mesh;
        let (color, metallic, roughness) = self.factors;
        // Maps already contain the factors.
        let factors = (
            if base.is_some() { [1.0; 4] } else { color },
            if base.is_some() { 1.0 } else { metallic },
            if base.is_some() { 1.0 } else { roughness },
        );
        let indices: &[u32] = m.faces.as_flattened();
        write_glb(
            &GlbMesh {
                positions: &m.vertices,
                normals: Some(&m.normals),
                uvs: (!m.uvs.is_empty()).then_some(&m.uvs[..]),
                tangents: normal.is_some().then_some(&self.tangents[..]),
                indices,
                // An occlusion-only map must not change roughness and metallic: those stay factors.
                metallic_roughness_png: orm,
                occlusion: self.maps.has_occlusion,
                base_color_png: base,
                normal_png: normal,
                factors: Some(factors),
                alpha_blend: self.alpha_blend,
                double_sided: self.double_sided,
                quads: self.quads,
            },
            path,
        )
        .with_context(|| format!("writing {}", path.display()))
    }

    fn save_obj(&self, path: &Path) -> Result<()> {
        let stem = path.file_stem().and_then(|s| s.to_str()).context("the output needs a file name")?;
        let m = &self.mesh;
        let mut f = std::io::BufWriter::new(std::fs::File::create(path).with_context(|| format!("creating {}", path.display()))?);
        writeln!(f, "mtllib {stem}.mtl\nusemtl material")?;
        for v in &m.vertices {
            writeln!(f, "v {} {} {}", v[0], v[1], v[2])?;
        }
        for t in &m.uvs {
            writeln!(f, "vt {} {}", t[0], 1.0 - t[1])?;
        }
        for n in &m.normals {
            writeln!(f, "vn {} {} {}", n[0], n[1], n[2])?;
        }
        let mut face = |corners: &[u32]| {
            write!(f, "f")?;
            for i in corners.iter().map(|i| i + 1) {
                if m.uvs.is_empty() {
                    write!(f, " {i}//{i}")?;
                } else {
                    write!(f, " {i}/{i}/{i}")?;
                }
            }
            writeln!(f)
        };
        if self.quads {
            for (pair, quad) in m.faces.chunks(2).zip(crate::quads::pairs(&m.faces)) {
                match quad {
                    Some(q) => face(&q)?,
                    None => pair.iter().try_for_each(|t| face(t))?,
                }
            }
        } else {
            m.faces.iter().try_for_each(|t| face(t))?;
        }
        f.flush()?;
        let (c, metallic, roughness) = self.factors;
        let mut mtl = format!("newmtl material\nKd {} {} {}\nPm {metallic}\nPr {roughness}\n", c[0], c[1], c[2]);
        // ponytail: MTL has no packed ORM slot every program reads, so it is written next to the
        // others but not referenced; use GLB for full PBR.
        for (png, name, key) in
            self.pngs()?.into_iter().zip(["basecolor", "orm", "normal"]).zip(["map_Kd", "#", "norm"]).map(|((p, n), k)| (p, n, k))
        {
            if let Some(png) = png {
                let file = format!("{stem}_{name}.png");
                std::fs::write(path.with_file_name(&file), png)?;
                mtl += &format!("{key} {file}\n");
            }
        }
        std::fs::write(path.with_extension("mtl"), mtl)?;
        Ok(())
    }
}

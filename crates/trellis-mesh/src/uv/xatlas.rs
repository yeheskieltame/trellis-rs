//! Minimal safe wrapper over the vendored xatlas (`xatlas/shim.cpp`).

use std::ffi::c_void;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ChartOptions {
    pub max_chart_area: f32,
    pub max_boundary_length: f32,
    pub normal_deviation_weight: f32,
    pub roundness_weight: f32,
    pub straightness_weight: f32,
    pub normal_seam_weight: f32,
    pub texture_seam_weight: f32,
    pub max_cost: f32,
    pub max_iterations: u32,
    pub use_input_mesh_uvs: bool,
    pub fix_winding: bool,
}

/// `CuMesh/cumesh/xatlas.py` `compute_charts` defaults.
impl Default for ChartOptions {
    fn default() -> Self {
        Self {
            max_chart_area: 0.0,
            max_boundary_length: 0.0,
            normal_deviation_weight: 2.0,
            roundness_weight: 0.01,
            straightness_weight: 6.0,
            normal_seam_weight: 4.0,
            texture_seam_weight: 0.5,
            max_cost: 2.0,
            max_iterations: 1,
            use_input_mesh_uvs: false,
            fix_winding: false,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PackOptions {
    pub max_chart_size: u32,
    pub padding: u32,
    pub texels_per_unit: f32,
    pub resolution: u32,
    pub bilinear: bool,
    pub block_align: bool,
    pub brute_force: bool,
    pub rotate_charts: bool,
    pub rotate_charts_to_axis: bool,
}

/// `CuMesh/cumesh/xatlas.py` `pack_charts` defaults.
impl Default for PackOptions {
    fn default() -> Self {
        Self {
            max_chart_size: 0,
            padding: 0,
            texels_per_unit: 0.0,
            resolution: 0,
            bilinear: true,
            block_align: false,
            brute_force: false,
            rotate_charts: true,
            rotate_charts_to_axis: true,
        }
    }
}

extern "C" {
    fn xa_create() -> *mut c_void;
    fn xa_destroy(atlas: *mut c_void);
    fn xa_add_mesh(
        atlas: *mut c_void,
        positions: *const f32,
        vertex_count: u32,
        indices: *const u32,
        index_count: u32,
        mesh_count_hint: u32,
    ) -> i32;
    fn xa_compute_charts(atlas: *mut c_void, options: *const ChartOptions);
    fn xa_pack_charts(atlas: *mut c_void, options: *const PackOptions);
    fn xa_atlas_info(atlas: *const c_void, out: *mut u32);
    fn xa_mesh_info(atlas: *const c_void, mesh: u32, out: *mut u32);
    fn xa_mesh_chart_faces(atlas: *const c_void, mesh: u32, face_counts: *mut u32);
    fn xa_mesh_read(atlas: *const c_void, mesh: u32, xref: *mut u32, uv: *mut f32, indices: *mut u32);
}

pub struct AtlasInfo {
    pub width: u32,
    pub height: u32,
    pub mesh_count: u32,
    pub chart_count: u32,
}

/// One output mesh: `xref` indexes the input vertices of that mesh, `uv` is in texels.
pub struct OutMesh {
    /// Face count of each xatlas chart of this mesh.
    pub chart_faces: Vec<u32>,
    pub xref: Vec<u32>,
    pub uv: Vec<[f32; 2]>,
    pub faces: Vec<[u32; 3]>,
}

pub struct Atlas {
    ptr: *mut c_void,
}

impl Atlas {
    pub fn new() -> Self {
        let ptr = unsafe { xa_create() };
        assert!(!ptr.is_null());
        Self { ptr }
    }

    pub fn add_mesh(&mut self, positions: &[[f32; 3]], faces: &[[u32; 3]]) -> anyhow::Result<()> {
        let nv = positions.len() as u32;
        anyhow::ensure!(faces.iter().flatten().all(|&i| i < nv), "xatlas AddMesh: index out of range");
        let err = unsafe { xa_add_mesh(self.ptr, positions.as_ptr().cast(), nv, faces.as_ptr().cast(), faces.len() as u32 * 3, 0) };
        anyhow::ensure!(err == 0, "xatlas AddMesh failed with error {err}");
        Ok(())
    }

    pub fn compute_charts(&mut self, options: &ChartOptions) {
        unsafe { xa_compute_charts(self.ptr, options) }
    }

    pub fn pack_charts(&mut self, options: &PackOptions) {
        unsafe { xa_pack_charts(self.ptr, options) }
    }

    pub fn info(&self) -> AtlasInfo {
        let mut out = [0u32; 4];
        unsafe { xa_atlas_info(self.ptr, out.as_mut_ptr()) };
        AtlasInfo { width: out[0], height: out[1], mesh_count: out[2], chart_count: out[3] }
    }

    pub fn mesh(&self, index: u32) -> OutMesh {
        let info = self.info();
        assert!(index < info.mesh_count, "xatlas mesh {index} out of range ({})", info.mesh_count);
        let mut counts = [0u32; 3];
        unsafe { xa_mesh_info(self.ptr, index, counts.as_mut_ptr()) };
        let (nv, ni, nc) = (counts[0] as usize, counts[1] as usize, counts[2] as usize);
        let mut out = OutMesh { chart_faces: vec![0; nc], xref: vec![0; nv], uv: vec![[0.0; 2]; nv], faces: vec![[0; 3]; ni / 3] };
        unsafe {
            xa_mesh_chart_faces(self.ptr, index, out.chart_faces.as_mut_ptr());
            xa_mesh_read(self.ptr, index, out.xref.as_mut_ptr(), out.uv.as_mut_ptr().cast(), out.faces.as_mut_ptr().cast())
        };
        out
    }
}

impl Drop for Atlas {
    fn drop(&mut self) {
        unsafe { xa_destroy(self.ptr) }
    }
}

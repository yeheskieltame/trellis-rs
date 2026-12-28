//! The 3D view: physically based shading, a soft shadow on the floor and skeleton animation, drawn with
//! wgpu into a texture that the page shows like a picture.

use std::sync::Arc;

use anyhow::{ensure, Result};
use bytemuck::{Pod, Zeroable};
use eframe::egui;
use eframe::egui_wgpu::{wgpu, RenderState};
use image::RgbaImage;
use rayon::prelude::*;
use trellis_mesh::model::{Mat4, Model};
use trellis_mesh::rig::play::Pose;
use trellis_mesh::rig::Puppet;
use trellis_mesh::transfer;
use wgpu::util::DeviceExt;

use super::widgets::STAGE;

const SHADER: &str = r"
struct Globals { view: mat4x4f, light: mat4x4f, eye: vec4f, sun: vec4f, stage: vec4f, info: vec4f, center: vec4f }
@group(0) @binding(0) var<uniform> g: Globals;
@group(1) @binding(0) var<storage, read> bones: array<mat4x4f>;

struct Material { color: vec4f, rough: vec4f }
@group(2) @binding(0) var<uniform> mat: Material;
@group(2) @binding(1) var smooth_sampler: sampler;
@group(2) @binding(2) var base_map: texture_2d<f32>;
@group(2) @binding(3) var rough_map: texture_2d<f32>;
@group(2) @binding(4) var normal_map: texture_2d<f32>;

@group(3) @binding(0) var shadow_map: texture_depth_2d;
@group(3) @binding(1) var shadow_sampler: sampler_comparison;

struct In {
  @location(0) pos: vec3f, @location(1) normal: vec3f, @location(2) uv: vec2f, @location(3) tangent: vec4f,
  @location(4) joints: vec4u, @location(5) weights: vec4f,
}
struct Out {
  @builtin(position) clip: vec4f, @location(0) pos: vec3f, @location(1) normal: vec3f, @location(2) uv: vec2f,
  @location(3) tangent: vec4f,
}

fn bend(v: In) -> mat4x4f {
  return bones[v.joints.x] * v.weights.x + bones[v.joints.y] * v.weights.y + bones[v.joints.z] * v.weights.z
    + bones[v.joints.w] * v.weights.w;
}

@vertex fn mesh_vs(v: In) -> Out {
  let m = bend(v);
  var o: Out;
  let p = m * vec4f(v.pos, 1.0);
  o.clip = g.view * p; o.pos = p.xyz; o.uv = v.uv;
  o.normal = (m * vec4f(v.normal, 0.0)).xyz;
  o.tangent = vec4f((m * vec4f(v.tangent.xyz, 0.0)).xyz, v.tangent.w);
  return o;
}

@vertex fn line_vs(v: In) -> @builtin(position) vec4f {
  var p = g.view * bend(v) * vec4f(v.pos, 1.0);
  p.z -= 0.0004 * p.w;
  return p;
}
@fragment fn line_fs() -> @location(0) vec4f { return vec4f(0.08, 0.14, 0.30, 1.0); }

@vertex fn shadow_vs(v: In) -> @builtin(position) vec4f { return g.light * bend(v) * vec4f(v.pos, 1.0); }

// How much of the main lamp arrives: 1 in the open, 0 in full shadow. `soft` is in shadow map texels.
fn lamp(p: vec3f, soft: f32) -> f32 {
  let q = g.light * vec4f(p, 1.0);
  let at = vec2f(q.x * 0.5 + 0.5, 0.5 - q.y * 0.5);
  if (any(at < vec2f(0.0)) || any(at > vec2f(1.0)) || q.z > 1.0) { return 1.0; }
  var sum = 0.0;
  for (var i = 0; i < 32; i++) {
    let r = sqrt((f32(i) + 0.5) / 32.0) * soft / 2048.0;
    let a = f32(i) * 2.399963;
    sum += textureSampleCompareLevel(shadow_map, shadow_sampler, at + r * vec2f(cos(a), sin(a)), q.z - 0.002);
  }
  return sum / 32.0;
}

// A photo studio: soft floor and ceiling light, a large lamp and a cool window on the other side.
fn studio(d: vec3f, r: f32, key: f32) -> vec3f {
  let w = 0.15 + 0.85 * r;
  var c = mix(vec3f(0.30, 0.29, 0.28), vec3f(0.80, 0.84, 0.90), smoothstep(-w, w, d.y));
  c += key * vec3f(3.2, 3.1, 2.9) * (1.0 - 0.75 * r) * smoothstep(0.95 - 0.9 * r, 1.0, dot(d, g.sun.xyz));
  return c + vec3f(0.9, 1.0, 1.2) * (1.0 - 0.75 * r) * smoothstep(0.93 - 0.9 * r, 1.0, dot(d, normalize(vec3f(-0.8, 0.2, 0.3))));
}

@fragment fn mesh_fs(v: Out, @builtin(front_facing) front: bool) -> @location(0) vec4f {
  // Read every map before any branch, as WGSL asks for.
  let base_px = textureSample(base_map, smooth_sampler, v.uv).rgb;
  let rough_px = textureSample(rough_map, smooth_sampler, v.uv).rgb;
  let normal_px = textureSample(normal_map, smooth_sampler, v.uv).xyz * 2.0 - 1.0;
  var n = normalize(v.normal);
  if (mat.rough.z > 0.5) {
    let t = normalize(v.tangent.xyz);
    n = normalize(t * normal_px.x + cross(n, t) * v.tangent.w * normal_px.y + n * normal_px.z);
  }
  if (!front) { n = -n; }
  if (g.info.x == 2.0) { return vec4f(n * 0.5 + 0.5, 1.0); }
  var base = mat.color.rgb * base_px;
  var metal = mat.rough.x * rough_px.b;
  var rough = mat.rough.y * rough_px.g;
  if (g.info.x == 1.0) { base = vec3f(0.55); metal = 0.0; rough = 0.55; }
  rough = clamp(rough, 0.06, 1.0);
  let to_eye = normalize(g.eye.xyz - v.pos);
  let nv = max(dot(n, to_eye), 1e-3);
  let key = lamp(v.pos + n * g.info.z * 0.006, 5.0);
  let sky = mix(vec3f(0.34, 0.33, 0.32), vec3f(0.62, 0.65, 0.70), 0.5 + 0.5 * n.y);
  let diffuse = base * (1.0 - metal) * (sky + 0.85 * key * max(dot(n, g.sun.xyz), 0.0));
  // Karis' fit of the split sum environment BRDF.
  let k = rough * vec4f(-1.0, -0.0275, -0.572, 0.022) + vec4f(1.0, 0.0425, 1.04, -0.04);
  let ab = vec2f(-1.04, 1.04) * (min(k.x * k.x, exp2(-9.28 * nv)) * k.x + k.y) + k.zw;
  let c = diffuse + studio(reflect(-to_eye, n), rough, key) * (mix(vec3f(0.04), base, metal) * ab.x + ab.y);
  return vec4f(pow(c / (1.0 + max(c - 0.8, vec3f(0.0))), vec3f(1.0 / 2.2)), 1.0);
}

struct Floor { @builtin(position) clip: vec4f, @location(0) pos: vec3f }
@vertex fn floor_vs(@builtin(vertex_index) i: u32) -> Floor {
  let corner = vec2f(f32(i & 1u), f32(i >> 1u)) * 2.0 - 1.0;
  let p = vec3f(g.center.x + corner.x * g.info.z * 6.0, g.info.y, g.center.z + corner.y * g.info.z * 6.0);
  return Floor(g.view * vec4f(p, 1.0), p);
}
@fragment fn floor_fs(v: Floor) -> @location(0) vec4f {
  let away = distance(v.pos.xz, g.center.xz) / g.info.z;
  let dark = (1.0 - lamp(v.pos, 16.0)) * (1.0 - smoothstep(1.2, 3.5, away));
  return vec4f(g.stage.rgb * (1.0 - 0.26 * dark), 1.0);
}
";

const COLOR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const SAMPLES: u32 = 4;
const SHADOW_SIZE: u32 = 2048;
/// Half the field of view, in radians.
const HALF_VIEW: f32 = 0.24;
const SUN: [f32; 3] = [0.46, 0.72, 0.52];

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Vertex {
    pos: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
    tangent: [f32; 4],
    joints: [u16; 4],
    weights: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Globals {
    view: Mat4,
    light: Mat4,
    eye: [f32; 4],
    sun: [f32; 4],
    stage: [f32; 4],
    /// Display mode, floor height, radius of the model.
    info: [f32; 4],
    center: [f32; 4],
}

/// What stays the same for every model; also used by the thread that loads them.
pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    globals: wgpu::Buffer,
    globals_group: wgpu::BindGroup,
    bones_layout: wgpu::BindGroupLayout,
    material_layout: wgpu::BindGroupLayout,
    shadow_group: wgpu::BindGroup,
    shadow_view: wgpu::TextureView,
    sampler: wgpu::Sampler,
    mesh: wgpu::RenderPipeline,
    line: wgpu::RenderPipeline,
    floor: wgpu::RenderPipeline,
    shadow: wgpu::RenderPipeline,
}

/// A model on the GPU.
pub struct Scene {
    vertices: wgpu::Buffer,
    faces: wgpu::Buffer,
    edges: wgpu::Buffer,
    edge_count: u32,
    /// Material and its range of indices.
    groups: Vec<(usize, std::ops::Range<u32>)>,
    materials: Vec<wgpu::BindGroup>,
    bones: wgpu::Buffer,
    bones_group: wgpu::BindGroup,
    pub puppet: Option<Puppet>,
    min: [f32; 3],
    max: [f32; 3],
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Texture,
    Shape,
    Normals,
}

#[derive(Clone, Copy, PartialEq)]
pub struct Camera {
    pub yaw: f32,
    pub pitch: f32,
    pub zoom: f32,
    pub pan: [f32; 2],
    /// Moves the picture sideways, in half widths, to make room for a panel.
    pub shift: f32,
    /// The same upwards, in half heights, for the bar below the model.
    pub rise: f32,
}

impl Camera {
    pub const HOME: Self = Self { yaw: 0.45, pitch: 0.14, zoom: 1.0, pan: [0.0; 2], shift: 0.0, rise: 0.0 };

    /// Moves a share of the way to `goal`; true once it is there.
    pub fn glide(&mut self, goal: &Self, dt: f32) -> bool {
        let k = 1.0 - (-dt * 14.0).exp();
        let mut far = 0f32;
        let mut go = |a: &mut f32, b: f32| {
            far = far.max((b - *a).abs());
            *a += (b - *a) * k;
        };
        go(&mut self.yaw, goal.yaw);
        go(&mut self.pitch, goal.pitch);
        go(&mut self.zoom, goal.zoom);
        go(&mut self.pan[0], goal.pan[0]);
        go(&mut self.pan[1], goal.pan[1]);
        go(&mut self.shift, goal.shift);
        go(&mut self.rise, goal.rise);
        if far < 5e-4 {
            *self = *goal;
        }
        far < 5e-4
    }
}

struct Target {
    size: [u32; 2],
    color: wgpu::TextureView,
    many: wgpu::TextureView,
    depth: wgpu::TextureView,
    id: egui::TextureId,
}

pub struct Viewer {
    pub gpu: Arc<Gpu>,
    state: RenderState,
    target: Option<Target>,
    pub mode: Mode,
    pub wire: bool,
    /// View matrix of the last picture, to draw on top of it.
    view: Mat4,
}

fn layout_entry(binding: u32, stage: wgpu::ShaderStages, ty: wgpu::BindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility: stage, ty, count: None }
}

fn buffer_type(uniform: bool) -> wgpu::BindingType {
    let ty = if uniform { wgpu::BufferBindingType::Uniform } else { wgpu::BufferBindingType::Storage { read_only: true } };
    wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None }
}

fn picture_type(sample_type: wgpu::TextureSampleType) -> wgpu::BindingType {
    wgpu::BindingType::Texture { sample_type, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }
}

impl Gpu {
    pub fn new(state: &RenderState) -> Self {
        let device = state.device.clone();
        let module = device
            .create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("studio"), source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
        let both = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let fragment = wgpu::ShaderStages::FRAGMENT;
        let float = wgpu::TextureSampleType::Float { filterable: true };
        let layout = |entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries })
        };
        let globals_layout = layout(&[layout_entry(0, both, buffer_type(true))]);
        let bones_layout = layout(&[layout_entry(0, wgpu::ShaderStages::VERTEX, buffer_type(false))]);
        let material_layout = layout(&[
            layout_entry(0, fragment, buffer_type(true)),
            layout_entry(1, fragment, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
            layout_entry(2, fragment, picture_type(float)),
            layout_entry(3, fragment, picture_type(float)),
            layout_entry(4, fragment, picture_type(float)),
        ]);
        let shadow_layout = layout(&[
            layout_entry(0, fragment, picture_type(wgpu::TextureSampleType::Depth)),
            layout_entry(1, fragment, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison)),
        ]);

        let globals = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let globals_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &globals_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: globals.as_entire_binding() }],
        });
        let shadow_view = texture(&device, [SHADOW_SIZE; 2], DEPTH, 1, wgpu::TextureUsages::TEXTURE_BINDING);
        let shadow_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &shadow_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&shadow_view) },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&device.create_sampler(&wgpu::SamplerDescriptor {
                        mag_filter: wgpu::FilterMode::Linear,
                        min_filter: wgpu::FilterMode::Linear,
                        compare: Some(wgpu::CompareFunction::LessEqual),
                        ..Default::default()
                    })),
                },
            ],
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 8,
            ..Default::default()
        });

        let attributes =
            wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2, 3 => Float32x4, 4 => Uint16x4, 5 => Float32x4];
        let buffers = [Some(wgpu::VertexBufferLayout {
            array_stride: size_of::<Vertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &attributes,
        })];
        let pipeline = |vs: &str, fs: Option<&str>, groups: &[Option<&wgpu::BindGroupLayout>], topology, mesh: bool| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: groups,
                immediate_size: 0,
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(vs),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some(vs),
                    compilation_options: Default::default(),
                    buffers: if mesh { &buffers } else { &[] },
                },
                primitive: wgpu::PrimitiveState { topology, ..Default::default() },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState { count: if fs.is_some() { SAMPLES } else { 1 }, ..Default::default() },
                fragment: fs.map(|fs| wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: const { &[Some(wgpu::ColorTargetState { format: COLOR, blend: None, write_mask: wgpu::ColorWrites::ALL })] },
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        use wgpu::PrimitiveTopology::{LineList, TriangleList, TriangleStrip};
        let (a, b, c, d) = (Some(&globals_layout), Some(&bones_layout), Some(&material_layout), Some(&shadow_layout));
        Self {
            mesh: pipeline("mesh_vs", Some("mesh_fs"), &[a, b, c, d], TriangleList, true),
            line: pipeline("line_vs", Some("line_fs"), &[a, b], LineList, true),
            floor: pipeline("floor_vs", Some("floor_fs"), &[a, None, None, d], TriangleStrip, false),
            shadow: pipeline("shadow_vs", None, &[a, b], TriangleList, true),
            queue: state.queue.clone(),
            globals,
            globals_group,
            bones_layout,
            material_layout,
            shadow_group,
            shadow_view,
            sampler,
            device,
        }
    }

    /// A picture with all its smaller copies, so distant texture does not flicker.
    fn upload(&self, img: &RgbaImage, srgb: bool) -> wgpu::TextureView {
        let (w, h) = img.dimensions();
        let levels = 32 - w.max(h).leading_zeros();
        let format = if srgb { wgpu::TextureFormat::Rgba8UnormSrgb } else { wgpu::TextureFormat::Rgba8Unorm };
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let write = |level: u32, data: &[u8], w: u32, h: u32| {
            self.queue.write_texture(
                wgpu::TexelCopyTextureInfo { mip_level: level, ..texture.as_image_copy() },
                data,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: None },
                wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            );
        };
        write(0, img.as_raw(), w, h);
        let (mut data, mut w, mut h) = (std::borrow::Cow::Borrowed(img.as_raw().as_slice()), w, h);
        for level in 1..levels {
            let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
            data = halve(&data, w as usize, h as usize, nw as usize, nh as usize).into();
            (w, h) = (nw, nh);
            write(level, &data, w, h);
        }
        texture.create_view(&Default::default())
    }

    fn buffer(&self, contents: &[u8], usage: wgpu::BufferUsages) -> Result<wgpu::Buffer> {
        ensure!(contents.len() as u64 <= self.device.limits().max_buffer_size, "The model is too large to show");
        Ok(self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents, usage }))
    }
}

fn halve(data: &[u8], w: usize, h: usize, nw: usize, nh: usize) -> Vec<u8> {
    let mut out = vec![0u8; nw * nh * 4];
    out.par_chunks_mut(nw * 4).enumerate().for_each(|(y, row)| {
        let (y0, y1) = ((2 * y).min(h - 1), (2 * y + 1).min(h - 1));
        for (x, px) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let (x0, x1) = ((2 * x).min(w - 1), (2 * x + 1).min(w - 1));
            for (c, v) in px.iter_mut().enumerate() {
                let at = |x: usize, y: usize| data[(y * w + x) * 4 + c] as u32;
                *v = ((at(x0, y0) + at(x1, y0) + at(x0, y1) + at(x1, y1) + 2) / 4) as u8;
            }
        }
    });
    out
}

fn texture(
    device: &wgpu::Device,
    size: [u32; 2],
    format: wgpu::TextureFormat,
    samples: u32,
    also: wgpu::TextureUsages,
) -> wgpu::TextureView {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: samples,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | also,
        view_formats: &[],
    });
    texture.create_view(&Default::default())
}

impl Scene {
    pub fn new(gpu: &Gpu, m: &Model, puppet: Option<Puppet>) -> Result<Self> {
        let v = &m.mesh.vertices;
        let own;
        let normals = if m.normals.len() == v.len() {
            &m.normals
        } else {
            own = transfer::smooth_normals(&m.mesh);
            &own
        };
        let has_uv = m.uvs.len() == v.len();
        let bumpy = has_uv && m.materials.iter().any(|m| m.normal_tex.is_some());
        let tangents = if bumpy { transfer::tangents(v, normals, &m.uvs, &m.mesh.faces) } else { Vec::new() };
        let vertices: Vec<Vertex> = (0..v.len())
            .into_par_iter()
            .map(|k| Vertex {
                pos: v[k],
                normal: normals[k],
                uv: if has_uv { m.uvs[k] } else { [0.0; 2] },
                tangent: if bumpy { tangents[k] } else { [1.0, 0.0, 0.0, 1.0] },
                joints: puppet.as_ref().map_or([0; 4], |p| p.joints[k]),
                weights: puppet.as_ref().map_or([1.0, 0.0, 0.0, 0.0], |p| p.weights[k]),
            })
            .collect();
        let mut order: Vec<u32> = (0..m.mesh.faces.len() as u32).collect();
        order.sort_by_key(|&f| m.face_material[f as usize]);
        let mut groups: Vec<(usize, std::ops::Range<u32>)> = Vec::new();
        for (i, &f) in order.iter().enumerate() {
            let (mat, i) = (m.face_material[f as usize] as usize, i as u32 * 3);
            match groups.last_mut() {
                Some(g) if g.0 == mat => g.1.end = i + 3,
                _ => groups.push((mat, i..i + 3)),
            }
        }
        let faces: Vec<[u32; 3]> = order.iter().map(|&f| m.mesh.faces[f as usize]).collect();
        let mut edges: Vec<[u32; 2]> = order
            .par_iter()
            .flat_map_iter(|&k| {
                let f = m.mesh.faces[k as usize];
                // The line between the two halves of a quad is none of its edges.
                let inside = m.quads.then_some(if k % 2 == 0 { 2 } else { 0 });
                (0..3).filter(move |e| Some(*e) != inside).map(move |e| (f[e], f[(e + 1) % 3])).map(|(a, b)| [a.min(b), a.max(b)])
            })
            .collect();
        edges.par_sort_unstable();
        edges.dedup();

        let mut seen: Vec<(*const RgbaImage, bool, wgpu::TextureView)> = Vec::new();
        let white = gpu.upload(&RgbaImage::from_pixel(1, 1, image::Rgba([255; 4])), false);
        let materials = m
            .materials
            .iter()
            .map(|mat| {
                let maps =
                    [(&mat.base_color_tex, true), (&mat.metallic_roughness_tex, false), (&mat.normal_tex, false)].map(|(t, srgb)| {
                        let Some(t) = t.as_ref().filter(|_| has_uv) else { return white.clone() };
                        if let Some(s) = seen.iter().find(|s| s.0 == Arc::as_ptr(t) && s.1 == srgb) {
                            return s.2.clone();
                        }
                        let view = gpu.upload(t, srgb);
                        seen.push((Arc::as_ptr(t), srgb, view.clone()));
                        view
                    });
                let bump = f32::from(u8::from(bumpy && mat.normal_tex.is_some()));
                let values: [[f32; 4]; 2] = [mat.base_color, [mat.metallic, mat.roughness, bump, 0.0]];
                let values = gpu.buffer(bytemuck::cast_slice(&values), wgpu::BufferUsages::UNIFORM)?;
                let picture = |binding, k: usize| wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(&maps[k]) };
                Ok(gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &gpu.material_layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: values.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&gpu.sampler) },
                        picture(2, 0),
                        picture(3, 1),
                        picture(4, 2),
                    ],
                }))
            })
            .collect::<Result<Vec<_>>>()?;

        // Without a clip every matrix is the identity, so the model stands as it was saved.
        let still = vec![identity(); 1 + puppet.as_ref().map_or(0, Puppet::bone_count)];
        let bones = gpu.buffer(bytemuck::cast_slice(&still), wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST)?;
        let (min, max) = m.bounds();
        Ok(Self {
            vertices: gpu.buffer(bytemuck::cast_slice(&vertices), wgpu::BufferUsages::VERTEX)?,
            faces: gpu.buffer(bytemuck::cast_slice(&faces), wgpu::BufferUsages::INDEX)?,
            edges: gpu.buffer(bytemuck::cast_slice(&edges), wgpu::BufferUsages::INDEX)?,
            edge_count: edges.len() as u32 * 2,
            groups,
            materials,
            bones_group: gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &gpu.bones_layout,
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: bones.as_entire_binding() }],
            }),
            bones,
            puppet,
            min,
            max,
        })
    }
}

impl Viewer {
    pub fn new(state: &RenderState) -> Self {
        Self { gpu: Arc::new(Gpu::new(state)), state: state.clone(), target: None, mode: Mode::Texture, wire: false, view: identity() }
    }

    fn target(&self, size: [u32; 2]) -> Target {
        let device = &self.gpu.device;
        let color = texture(device, size, COLOR, 1, wgpu::TextureUsages::TEXTURE_BINDING);
        let id = self.state.renderer.write().register_native_texture(device, &color, wgpu::FilterMode::Linear);
        Target {
            size,
            color,
            many: texture(device, size, COLOR, SAMPLES, wgpu::TextureUsages::empty()),
            depth: texture(device, size, DEPTH, SAMPLES, wgpu::TextureUsages::empty()),
            id,
        }
    }

    /// Draws the model at `size` pixels and returns the picture.
    pub fn draw(&mut self, scene: &Scene, camera: &Camera, size: [u32; 2], pose: Option<&Pose>) -> egui::TextureId {
        let most = self.gpu.device.limits().max_texture_dimension_2d;
        let size = size.map(|x| x.clamp(1, most));
        if self.target.as_ref().is_none_or(|t| t.size != size) {
            if let Some(old) = self.target.take() {
                self.state.renderer.write().free_texture(&old.id);
            }
            self.target = Some(self.target(size));
        }
        let target = self.target.as_ref().unwrap();
        self.view = self.render(scene, camera, target, pose, self.mode, self.wire);
        target.id
    }

    /// A small picture of its own, for the list of versions. Free it with [`Viewer::forget`].
    pub fn thumbnail(&self, scene: &Scene) -> egui::TextureId {
        let target = self.target([176, 176]);
        self.render(scene, &Camera::HOME, &target, None, Mode::Texture, false);
        target.id
    }

    pub fn forget(&self, id: egui::TextureId) {
        self.state.renderer.write().free_texture(&id);
    }

    /// Where a point of the model lies in the last picture, from 0 to 1.
    pub fn project(&self, p: [f32; 3]) -> egui::Vec2 {
        let m = &self.view;
        let q: [f32; 4] = std::array::from_fn(|r| m[0][r] * p[0] + m[1][r] * p[1] + m[2][r] * p[2] + m[3][r]);
        egui::vec2(0.5 + 0.5 * q[0] / q[3], 0.5 - 0.5 * q[1] / q[3])
    }

    fn render(&self, scene: &Scene, camera: &Camera, target: &Target, pose: Option<&Pose>, mode: Mode, wire: bool) -> Mat4 {
        let gpu = &self.gpu;
        let center: [f32; 3] = std::array::from_fn(|k| (scene.min[k] + scene.max[k]) * 0.5);
        let radius = (0..3).map(|k| (scene.max[k] - scene.min[k]).powi(2)).sum::<f32>().sqrt().max(1e-9) * 0.5;
        let aspect = target.size[0] as f32 / target.size[1] as f32;
        let (view, eye) = look(camera, center, radius, aspect);
        let globals = Globals {
            view,
            light: light(center, radius * 1.25),
            eye: [eye[0], eye[1], eye[2], 1.0],
            sun: [SUN[0], SUN[1], SUN[2], 0.0].map(|x| x / norm(SUN)),
            stage: STAGE.to_normalized_gamma_f32(),
            info: [mode as u32 as f32, scene.min[1], radius, 0.0],
            center: [center[0], center[1], center[2], 1.0],
        };
        gpu.queue.write_buffer(&gpu.globals, 0, bytemuck::bytes_of(&globals));
        let still;
        let matrices = match pose {
            Some(p) => &p.matrices,
            None => {
                still = vec![identity(); 1 + scene.puppet.as_ref().map_or(0, Puppet::bone_count)];
                &still
            }
        };
        gpu.queue.write_buffer(&scene.bones, 0, bytemuck::cast_slice(matrices));

        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let depth = |view, store| {
            Some(wgpu::RenderPassDepthStencilAttachment {
                view,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store }),
                stencil_ops: None,
            })
        };
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                depth_stencil_attachment: depth(&gpu.shadow_view, wgpu::StoreOp::Store),
                ..Default::default()
            });
            pass.set_pipeline(&gpu.shadow);
            pass.set_bind_group(0, &gpu.globals_group, &[]);
            pass.set_bind_group(1, &scene.bones_group, &[]);
            pass.set_vertex_buffer(0, scene.vertices.slice(..));
            pass.set_index_buffer(scene.faces.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..scene.groups.last().map_or(0, |g| g.1.end), 0, 0..1);
        }
        {
            let [r, g, b, _] = STAGE.to_normalized_gamma_f32().map(f64::from);
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target.many,
                    depth_slice: None,
                    resolve_target: Some(&target.color),
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r, g, b, a: 1.0 }), store: wgpu::StoreOp::Discard },
                })],
                depth_stencil_attachment: depth(&target.depth, wgpu::StoreOp::Discard),
                ..Default::default()
            });
            pass.set_bind_group(0, &gpu.globals_group, &[]);
            pass.set_bind_group(3, &gpu.shadow_group, &[]);
            // From below, the floor would hide the model.
            if eye[1] > scene.min[1] {
                pass.set_pipeline(&gpu.floor);
                pass.draw(0..4, 0..1);
            }
            pass.set_pipeline(&gpu.mesh);
            pass.set_bind_group(1, &scene.bones_group, &[]);
            pass.set_vertex_buffer(0, scene.vertices.slice(..));
            pass.set_index_buffer(scene.faces.slice(..), wgpu::IndexFormat::Uint32);
            for (material, range) in &scene.groups {
                pass.set_bind_group(2, &scene.materials[*material], &[]);
                pass.draw_indexed(range.clone(), 0, 0..1);
            }
            if wire {
                pass.set_pipeline(&gpu.line);
                pass.set_index_buffer(scene.edges.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..scene.edge_count, 0, 0..1);
            }
        }
        gpu.queue.submit([encoder.finish()]);
        view
    }
}

fn identity() -> Mat4 {
    std::array::from_fn(|c| std::array::from_fn(|r| f32::from(u8::from(c == r))))
}

fn norm(a: [f32; 3]) -> f32 {
    dot(a, a).sqrt()
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Two directions square to `back`, the first one level.
fn sides(back: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let l = back[0].hypot(back[2]);
    let right = [back[2] / l, 0.0, -back[0] / l];
    (right, [back[1] * right[2], back[2] * right[0] - back[0] * right[2], -back[1] * right[0]])
}

/// View and projection in one, and where the eye stands.
fn look(c: &Camera, center: [f32; 3], radius: f32, aspect: f32) -> (Mat4, [f32; 3]) {
    let back = [c.yaw.sin() * c.pitch.cos(), c.pitch.sin(), c.yaw.cos() * c.pitch.cos()];
    let (right, up) = sides(back);
    // A panel takes `shift` of the width on each side, so the model has to fit what is left.
    let room = (aspect * (1.0 - c.shift.abs())).min(1.0 - c.rise);
    let dist = radius / HALF_VIEW.sin() / room * c.zoom;
    let target: [f32; 3] = std::array::from_fn(|k| center[k] + (right[k] * c.pan[0] + up[k] * c.pan[1]) * radius);
    let eye: [f32; 3] = std::array::from_fn(|k| target[k] + back[k] * dist);
    let (near, far) = ((dist - radius * 4.0).max(dist * 0.005), dist + radius * 14.0);
    let f = 1.0 / HALF_VIEW.tan();
    let (a, b) = (far / (near - far), near * far / (near - far));
    let columns = [
        [right[0], up[0], back[0]],
        [right[1], up[1], back[1]],
        [right[2], up[2], back[2]],
        [-dot(right, eye), -dot(up, eye), -dot(back, eye)],
    ];
    let view = std::array::from_fn(|k| {
        let [x, y, z] = columns[k];
        [x * f / aspect - z * c.shift, y * f - z * c.rise, z * a + if k == 3 { b } else { 0.0 }, -z]
    });
    (view, eye)
}

/// The lamp's own view of the model, for its shadow.
fn light(center: [f32; 3], radius: f32) -> Mat4 {
    let back = SUN.map(|x| x / norm(SUN));
    let (right, up) = sides(back);
    let mut m: Mat4 =
        std::array::from_fn(
            |k| {
                if k < 3 {
                    [right[k] / radius, up[k] / radius, -back[k] / (4.0 * radius), 0.0]
                } else {
                    [0.0, 0.0, 0.5, 1.0]
                }
            },
        );
    for r in 0..3 {
        m[3][r] -= m[0][r] * center[0] + m[1][r] * center[1] + m[2][r] * center[2];
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    fn apply(m: &Mat4, p: [f32; 3]) -> [f32; 3] {
        let q: [f32; 4] = std::array::from_fn(|r| m[0][r] * p[0] + m[1][r] * p[1] + m[2][r] * p[2] + m[3][r]);
        [q[0] / q[3], q[1] / q[3], q[2] / q[3]]
    }

    #[test]
    fn the_model_is_in_the_middle_and_in_front() {
        for (yaw, pitch, shift) in [(0.0, 0.0, 0.0), (2.0, 1.2, 0.3), (-1.0, -0.9, -0.2)] {
            let camera = Camera { yaw, pitch, shift, ..Camera::HOME };
            let (view, eye) = look(&camera, [1.0, 2.0, 3.0], 0.5, 1.5);
            let p = apply(&view, [1.0, 2.0, 3.0]);
            assert!((p[0] - shift).abs() < 1e-4 && p[1].abs() < 1e-4 && (0.0..1.0).contains(&p[2]), "{p:?}");
            // Nearer to the eye means less depth.
            let near = apply(&view, std::array::from_fn(|k| [1.0, 2.0, 3.0][k] * 0.9 + eye[k] * 0.1));
            assert!(near[2] < p[2]);
        }
        let l = light([1.0, 2.0, 3.0], 0.5);
        let (a, b) = (apply(&l, [1.0, 2.0, 3.0]), apply(&l, std::array::from_fn(|k| [1.0, 2.0, 3.0][k] + SUN[k] * 0.3)));
        assert!(a[0].abs() < 1e-5 && a[1].abs() < 1e-5 && b[0].abs() < 1e-4 && b[2] < a[2]);
    }
}

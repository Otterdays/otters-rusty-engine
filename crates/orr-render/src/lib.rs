//! orr-render — frame graph for the EFW v1 vertical slice (DESIGN §4.5–4.9, §4.12, §6).
//!
//! One frame: offscreen HDR target (RGBA16F + D32 reversed-Z) gets sky → ocean clipmap →
//! submarine → glass arena wall → marine snow/bubbles; a post pass tonemaps + grades into the
//! swapchain; an egui mesh pass draws HUD/dev overlays straight onto the swapchain.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, Result};
use ash::vk;
use bytemuck::{Pod, Zeroable};
use gpu_allocator::MemoryLocation;
use orr_game_api::EfwGameOutput;
use orr_rhi::{create_desc_set_layout, AcquiredFrame, Gpu, GpuBuffer, GpuImage};

pub mod mesh;
mod pipeline;

use mesh::{Local2Vertex, SubVertex};
use pipeline::{Blend, PipelineDesc, VertexLayout};

// ------------------------------------------------------------------ world constants

pub const ARENA_RADIUS: f32 = 240.0;
pub const ARENA_TOP: f32 = 35.0;
pub const ARENA_BOTTOM: f32 = -120.0;
/// Direction *to* the sun (golden hour, low over the horizon).
pub const SUN_DIR: [f32; 3] = [-0.55, 0.26, -0.79];
pub const SUN_RGB: [f32; 3] = [1.0, 0.86, 0.62];
pub const SUN_INTENSITY: f32 = 2.3;
pub const BASE_EXPOSURE: f32 = 0.62;

pub const HDR_FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;
const UBO_SIZE: u64 = 512;
const PARTICLES: u32 = 2200 + 360;
const SLOTS: usize = orr_rhi::MAX_FRAMES;

// ------------------------------------------------------------------ GPU frame uniforms

/// Mirrors `FrameData` in shaders/common.slang (column-major matrices, std140-compatible).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct FrameUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub inv_view_proj: [[f32; 4]; 4],
    pub sub_model: [[f32; 4]; 4],
    pub sub_rot: [[f32; 4]; 4],
    pub camera_pos: [f32; 4],
    pub camera_fwd: [f32; 4],
    pub sun_dir: [f32; 4],
    pub sun_color: [f32; 4],
    pub ocean: [f32; 4],
    pub ocean2: [f32; 4],
    pub sub_forward: [f32; 4],
    pub sub_params: [f32; 4],
    pub viewport: [f32; 4],
    pub misc: [f32; 4],
    pub arena: [f32; 4],
    pub water: [f32; 4],
    pub water2: [f32; 4],
}

/// Live water-shading knobs (F1 overlay); 1.0 is the default look.
#[derive(Clone, Copy, Debug)]
pub struct WaterTuning {
    pub reflection: f32,
    pub glitter: f32,
    pub detail: f32,
    pub wake: f32,
    pub turbidity: f32,
    pub shafts: f32,
    pub caustic: f32,
    pub swell: f32,
}

impl Default for WaterTuning {
    fn default() -> Self {
        Self {
            reflection: 1.0,
            glitter: 1.0,
            detail: 1.0,
            wake: 1.0,
            turbidity: 1.0,
            shafts: 1.0,
            caustic: 1.0,
            swell: 1.0,
        }
    }
}

impl FrameUniforms {
    pub fn build(
        out: &EfwGameOutput,
        viewport: (u32, u32),
        sim_time: f32,
        water: &WaterTuning,
    ) -> Self {
        use glam::{Mat4, Vec3, Vec4};
        let w = viewport.0.max(1) as f32;
        let h = viewport.1.max(1) as f32;
        let aspect = w / h;

        let cam_pos = Vec3::from_array(out.camera.pos);
        let mut cam_fwd = Vec3::from_array(out.camera.forward);
        if cam_fwd.length_squared() < 1e-8 {
            cam_fwd = Vec3::new(0.0, 0.0, -1.0);
        }
        let cam_fwd = cam_fwd.normalize();
        let mut cam_up = Vec3::from_array(out.camera.up);
        if cam_up.length_squared() < 1e-8 {
            cam_up = Vec3::Y;
        }
        let fov = if out.camera.fov_y.is_finite() {
            out.camera.fov_y.clamp(0.25, 2.4)
        } else {
            1.0
        };
        let view = orr_core::math::view_rh(cam_pos, cam_fwd, cam_up);
        let proj = orr_core::math::proj_infinite_reverse_vk(fov, aspect, 0.05);
        let view_proj = proj * view;
        let inv_view_proj = view_proj.inverse();

        let sub_pos = Vec3::from_array(out.sub.pos);
        let r = unit_or(Vec3::from_array(out.sub.right), Vec3::X);
        let u = unit_or(Vec3::from_array(out.sub.up), Vec3::Y);
        let f = unit_or(Vec3::from_array(out.sub.forward), Vec3::Z);
        let sub_rot = Mat4::from_cols(r.extend(0.0), u.extend(0.0), f.extend(0.0), Vec4::W);
        let sub_model = Mat4::from_cols(
            r.extend(0.0),
            u.extend(0.0),
            f.extend(0.0),
            sub_pos.extend(1.0),
        );

        let sun = unit_or(Vec3::from_array(SUN_DIR), Vec3::new(-0.55, 0.26, -0.79));
        let exposure = (BASE_EXPOSURE
            * if out.camera.exposure.is_finite() {
                out.camera.exposure.clamp(0.05, 8.0)
            } else {
                1.0
            })
        .clamp(0.02, 8.0);
        let uw = ((0.35 - cam_pos.y) / 0.7).clamp(0.0, 1.0);
        let wl = (1.0 - cam_pos.y.abs() / 2.0).clamp(0.0, 1.0);

        let o = &out.ocean;
        let time = if o.time.is_finite() { o.time } else { 0.0 };
        let amp = if o.amplitude.is_finite() {
            o.amplitude
        } else {
            1.0
        };
        let chop = if o.choppiness.is_finite() {
            o.choppiness
        } else {
            1.0
        };
        let foam = if o.foam.is_finite() { o.foam } else { 1.0 };
        let wind = if o.wind_angle.is_finite() {
            o.wind_angle
        } else {
            0.0
        };
        let wscale = if o.wave_scale.is_finite() {
            o.wave_scale
        } else {
            1.0
        };

        Self {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: inv_view_proj.to_cols_array_2d(),
            sub_model: sub_model.to_cols_array_2d(),
            sub_rot: sub_rot.to_cols_array_2d(),
            camera_pos: [cam_pos.x, cam_pos.y, cam_pos.z, time],
            camera_fwd: [cam_fwd.x, cam_fwd.y, cam_fwd.z, uw],
            sun_dir: [sun.x, sun.y, sun.z, 0.0],
            sun_color: [SUN_RGB[0], SUN_RGB[1], SUN_RGB[2], SUN_INTENSITY],
            ocean: [amp, chop, foam, time],
            ocean2: [wind, wscale, -cam_pos.y, 0.0],
            sub_forward: [f.x, f.y, f.z, out.sub.throttle],
            sub_params: [
                out.sub.headlights,
                out.sub.prop_angle,
                out.sub.speed,
                out.sub.boost,
            ],
            viewport: [w, h, 1.0 / w, 1.0 / h],
            misc: [sim_time, uw, wl, exposure],
            arena: [ARENA_RADIUS, ARENA_TOP, ARENA_BOTTOM, 0.0],
            water: [water.reflection, water.glitter, water.detail, water.wake],
            water2: [water.turbidity, water.shafts, water.caustic, water.swell],
        }
    }
}

fn unit_or(v: glam::Vec3, fallback: glam::Vec3) -> glam::Vec3 {
    if v.length_squared() > 1e-10 && v.is_finite() {
        v.normalize()
    } else {
        fallback
    }
}

// ------------------------------------------------------------------ shader blobs

/// SPIR-V bytes for every shader stage, keyed by `orr_shader::STAGES[].name`.
#[derive(Clone, Default)]
pub struct ShaderBlobs {
    stages: HashMap<String, Vec<u8>>,
}

impl ShaderBlobs {
    pub fn from_report(report: &orr_shader::CompileReport) -> Result<Self> {
        let errors = report.errors();
        if !errors.is_empty() {
            return Err(anyhow!("shader compilation failed:\n{}", errors.join("\n")));
        }
        let mut stages = HashMap::new();
        for (name, res) in &report.results {
            if let Ok(bytes) = res {
                stages.insert((*name).to_string(), bytes.clone());
            }
        }
        let blobs = Self { stages };
        blobs.validate()?;
        Ok(blobs)
    }

    pub fn from_cache(root: &Path) -> Result<Self> {
        let mut stages = HashMap::new();
        for stage in orr_shader::STAGES {
            let bytes = orr_shader::load_cached(root, stage.name)
                .ok_or_else(|| anyhow!("missing cached SPIR-V for {}", stage.name))?;
            stages.insert(stage.name.to_string(), bytes);
        }
        let blobs = Self { stages };
        blobs.validate()?;
        Ok(blobs)
    }

    fn validate(&self) -> Result<()> {
        for stage in orr_shader::STAGES {
            match self.stages.get(stage.name) {
                Some(b) if b.len() >= 4 && b.len() % 4 == 0 => {}
                Some(_) => return Err(anyhow!("stage {} has invalid SPIR-V length", stage.name)),
                None => return Err(anyhow!("missing shader stage {}", stage.name)),
            }
        }
        Ok(())
    }

    fn get(&self, name: &str) -> Result<&[u8]> {
        self.stages
            .get(name)
            .map(|v| v.as_slice())
            .ok_or_else(|| anyhow!("shader stage {name} missing"))
    }

    /// Replace one stage's bytes (hot reload) and re-validate.
    pub fn set_stage(&mut self, name: &str, bytes: Vec<u8>) -> Result<()> {
        if bytes.len() < 4 || bytes.len() % 4 != 0 {
            return Err(anyhow!("stage {name} has invalid SPIR-V length"));
        }
        self.stages.insert(name.to_string(), bytes);
        Ok(())
    }
}

// ------------------------------------------------------------------ UI frame description

/// One UI vertex; `pos` is in egui points (converted to NDC at upload time).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct UiVertex {
    pub pos: [f32; 2],
    pub uv: [f32; 2],
    pub color: [f32; 4],
}

#[derive(Clone, Debug)]
pub struct UiDrawCmd {
    pub texture: u64,
    /// Clip rectangle in egui points.
    pub clip_min: [f32; 2],
    pub clip_max: [f32; 2],
    pub index_offset: u32,
    pub index_count: u32,
    pub base_vertex: i32,
}

/// Full or partial (patch) upload of an RGBA8 UI texture.
#[derive(Clone, Debug)]
pub struct UiTextureUpdate {
    pub id: u64,
    /// Full texture dimensions in texels.
    pub size: [u32; 2],
    /// Top-left offset of the patch inside the full texture.
    pub pos: [u32; 2],
    /// Patch dimensions in texels.
    pub patch: [u32; 2],
    /// Tightly packed RGBA8 pixels of the patch (`patch[0] * patch[1] * 4` bytes).
    pub rgba: Vec<u8>,
}

#[derive(Clone, Debug, Default)]
pub struct UiFrame {
    pub vertices: Vec<UiVertex>,
    pub indices: Vec<u32>,
    pub draws: Vec<UiDrawCmd>,
    pub pixels_per_point: f32,
    pub textures: Vec<UiTextureUpdate>,
    pub freed: Vec<u64>,
}

// ------------------------------------------------------------------ internal resources

struct Targets {
    hdr: GpuImage,
    depth: GpuImage,
    extent: vk::Extent2D,
}

struct Pipelines {
    sky: vk::Pipeline,
    ocean: vk::Pipeline,
    sub: vk::Pipeline,
    glass: vk::Pipeline,
    particles: vk::Pipeline,
    post: vk::Pipeline,
    ui: vk::Pipeline,
}

struct MeshBuffers {
    vertex: GpuBuffer,
    index: GpuBuffer,
    index_count: u32,
}

struct UiTextureGpu {
    image: GpuImage,
    set: vk::DescriptorSet,
}

enum Deferred {
    Image(GpuImage),
    Set(vk::DescriptorSet),
}

struct PendingUiCopy {
    staging: GpuBuffer,
    image: vk::Image,
    pos: [u32; 2],
    patch: [u32; 2],
    /// True when the image was just created this frame (old contents undefined).
    fresh: bool,
}

struct CaptureState {
    staging: GpuBuffer,
    path: PathBuf,
    width: u32,
    height: u32,
    timeline: u64,
    bgra: bool,
}

// ------------------------------------------------------------------ renderer

pub struct Renderer {
    device: ash::Device,
    blobs: ShaderBlobs,
    swap_format: vk::Format,

    frame_set_layout: vk::DescriptorSetLayout,
    post_set_layout: vk::DescriptorSetLayout,
    ui_set_layout: vk::DescriptorSetLayout,
    scene_layout: vk::PipelineLayout,
    post_layout: vk::PipelineLayout,
    ui_layout: vk::PipelineLayout,
    pool: vk::DescriptorPool,
    sampler: vk::Sampler,

    pipelines: Option<Pipelines>,
    targets: Option<Targets>,
    hdr_first: bool,

    slot_uniforms: Vec<GpuBuffer>,
    slot_frame_sets: Vec<vk::DescriptorSet>,
    post_sets: Vec<vk::DescriptorSet>,

    ocean: Option<MeshBuffers>,
    glass: Option<MeshBuffers>,
    sub: Option<MeshBuffers>,

    // UI state
    ui_textures: HashMap<u64, UiTextureGpu>,
    ui_vb: Vec<GpuBuffer>,
    ui_ib: Vec<GpuBuffer>,
    ui_staging: Vec<Vec<GpuBuffer>>,
    ui_deferred: Vec<Vec<Deferred>>,

    // capture
    capture_request: Option<PathBuf>,
    capture_pending: Option<CaptureState>,
    captured: u64,
}

impl Renderer {
    pub fn new(gpu: &mut Gpu, blobs: &ShaderBlobs, extent: vk::Extent2D) -> Result<Self> {
        blobs.validate()?;
        let device = gpu.device.clone();
        let fvf = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
        let ffs = vk::ShaderStageFlags::FRAGMENT;

        let frame_set_layout =
            create_desc_set_layout(&device, &[(0, vk::DescriptorType::UNIFORM_BUFFER, fvf)])?;
        let post_set_layout = create_desc_set_layout(
            &device,
            &[
                (0, vk::DescriptorType::UNIFORM_BUFFER, fvf),
                (1, vk::DescriptorType::SAMPLED_IMAGE, ffs),
                (2, vk::DescriptorType::SAMPLER, ffs),
            ],
        )?;
        let ui_set_layout = create_desc_set_layout(
            &device,
            &[
                (0, vk::DescriptorType::SAMPLED_IMAGE, ffs),
                (1, vk::DescriptorType::SAMPLER, ffs),
            ],
        )?;

        let scene_layout = create_pipeline_layout(&device, &[frame_set_layout])?;
        let post_layout = create_pipeline_layout(&device, &[post_set_layout])?;
        let ui_layout = create_pipeline_layout(&device, &[ui_set_layout])?;

        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: 16,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLED_IMAGE,
                descriptor_count: 256,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLER,
                descriptor_count: 256,
            },
        ];
        let pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
                    .max_sets(300)
                    .pool_sizes(&pool_sizes),
                None,
            )?
        };

        let sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .min_lod(0.0)
                    .max_lod(0.0),
                None,
            )?
        };

        // Per-slot uniform buffers + descriptor sets.
        let mut slot_uniforms = Vec::with_capacity(SLOTS);
        let mut slot_frame_sets = Vec::with_capacity(SLOTS);
        let mut post_sets = Vec::with_capacity(SLOTS);
        for _ in 0..SLOTS {
            let ubuf = gpu.create_buffer(
                "frame.uniforms",
                UBO_SIZE,
                vk::BufferUsageFlags::UNIFORM_BUFFER,
                MemoryLocation::CpuToGpu,
            )?;
            let fset = alloc_set(&device, pool, frame_set_layout)?;
            let bi = vk::DescriptorBufferInfo::default()
                .buffer(ubuf.buffer)
                .offset(0)
                .range(UBO_SIZE);
            let write = vk::WriteDescriptorSet::default()
                .dst_set(fset)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(std::slice::from_ref(&bi));
            unsafe {
                device.update_descriptor_sets(std::slice::from_ref(&write), &[]);
            }
            slot_uniforms.push(ubuf);
            slot_frame_sets.push(fset);
            post_sets.push(alloc_set(&device, pool, post_set_layout)?);
        }

        // Procedural meshes.
        let (ocean_v, ocean_i) = mesh::build_ocean_grid();
        let ocean = Some(upload_mesh(gpu, "ocean", &ocean_v, &ocean_i)?);
        let (glass_v, glass_i) = mesh::build_glass_wall(ARENA_BOTTOM, ARENA_TOP);
        let glass = Some(upload_mesh(gpu, "glass", &glass_v, &glass_i)?);
        let (sub_v, sub_i) = mesh::build_submarine();
        let sub = Some(upload_mesh(gpu, "sub", &sub_v, &sub_i)?);

        // UI per-slot buffers.
        let mut ui_vb = Vec::with_capacity(SLOTS);
        let mut ui_ib = Vec::with_capacity(SLOTS);
        for _ in 0..SLOTS {
            ui_vb.push(gpu.create_buffer(
                "ui.vb",
                128 * 1024,
                vk::BufferUsageFlags::VERTEX_BUFFER,
                MemoryLocation::CpuToGpu,
            )?);
            ui_ib.push(gpu.create_buffer(
                "ui.ib",
                256 * 1024,
                vk::BufferUsageFlags::INDEX_BUFFER,
                MemoryLocation::CpuToGpu,
            )?);
        }

        let swap_format = gpu.swapchain_format;
        let mut renderer = Self {
            device,
            blobs: blobs.clone(),
            swap_format,
            frame_set_layout,
            post_set_layout,
            ui_set_layout,
            scene_layout,
            post_layout,
            ui_layout,
            pool,
            sampler,
            pipelines: None,
            targets: None,
            hdr_first: true,
            slot_uniforms,
            slot_frame_sets,
            post_sets,
            ocean,
            glass,
            sub,
            ui_textures: HashMap::new(),
            ui_vb,
            ui_ib,
            ui_staging: (0..SLOTS).map(|_| Vec::new()).collect(),
            ui_deferred: (0..SLOTS).map(|_| Vec::new()).collect(),
            capture_request: None,
            capture_pending: None,
            captured: 0,
        };
        renderer.recreate_targets(gpu, extent)?;
        renderer.rebuild_pipelines(gpu, swap_format)?;
        Ok(renderer)
    }

    /// Ask the renderer to copy the next rendered frame into a PNG at `path`.
    pub fn request_capture(&mut self, path: PathBuf) {
        self.capture_request = Some(path);
    }

    pub fn has_capture_request(&self) -> bool {
        self.capture_request.is_some() || self.capture_pending.is_some()
    }

    /// Coarse counters for the dev overlay: (scene passes, triangles submitted).
    pub fn stats(&self) -> (u32, u32) {
        let idx = |m: &Option<MeshBuffers>| m.as_ref().map(|m| m.index_count).unwrap_or(0);
        let tris = (idx(&self.ocean) + idx(&self.glass) + idx(&self.sub)) / 3 + PARTICLES * 2;
        (6, tris)
    }

    /// After `Gpu::end_frame`, waits for the captured frame and writes the PNG. Returns the path written.
    pub fn take_capture(&mut self, gpu: &mut Gpu) -> Result<Option<PathBuf>> {
        let Some(st) = self.capture_pending.take() else {
            return Ok(None);
        };
        gpu.wait_timeline(st.timeline);
        let (w, h) = (st.width as usize, st.height as usize);
        let mut rgba = vec![0u8; w * h * 4];
        if let Some(slice) = st.staging.allocation.mapped_slice() {
            let n = (w * h * 4).min(slice.len());
            rgba[..n].copy_from_slice(&slice[..n]);
        } else {
            gpu.destroy_buffer(st.staging);
            return Err(anyhow!("capture staging buffer is not host-visible"));
        }
        if st.bgra {
            for px in rgba.chunks_exact_mut(4) {
                px.swap(0, 2);
            }
        }
        write_png(&st.path, st.width, st.height, &rgba)?;
        self.captured += 1;
        gpu.destroy_buffer(st.staging);
        log::info!(
            "captured frame -> {} ({}x{})",
            st.path.display(),
            st.width,
            st.height
        );
        Ok(Some(st.path))
    }

    /// Swap in freshly compiled shaders. On failure the previous pipelines stay active.
    pub fn reload_shaders(&mut self, gpu: &mut Gpu, blobs: &ShaderBlobs) -> Result<()> {
        let old = self.blobs.clone();
        self.blobs = blobs.clone();
        match self.rebuild_pipelines(gpu, self.swap_format) {
            Ok(()) => Ok(()),
            Err(e) => {
                self.blobs = old;
                Err(e)
            }
        }
    }

    /// Release every GPU allocation owned by the renderer (buffers, images, descriptor sets).
    /// Device-level objects (pipelines, layouts, sampler, pool) are destroyed by `Drop`.
    /// Idempotent; call while `Gpu` is still alive (ideally after `Gpu::wait_idle`).
    pub fn destroy(&mut self, gpu: &mut Gpu) {
        let pool = self.pool;
        let device = gpu.device.clone();
        log::debug!("renderer.destroy: uniforms");
        for b in self.slot_uniforms.drain(..) {
            gpu.destroy_buffer(b);
        }
        log::debug!("renderer.destroy: ui textures");
        for (_, t) in self.ui_textures.drain() {
            gpu.destroy_image(t.image);
            unsafe {
                let _ = device.free_descriptor_sets(pool, &[t.set]);
            }
        }
        log::debug!("renderer.destroy: ui geometry buffers");
        for b in self.ui_vb.drain(..) {
            gpu.destroy_buffer(b);
        }
        for b in self.ui_ib.drain(..) {
            gpu.destroy_buffer(b);
        }
        log::debug!("renderer.destroy: ui staging");
        for bufs in self.ui_staging.drain(..) {
            for b in bufs {
                gpu.destroy_buffer(b);
            }
        }
        log::debug!("renderer.destroy: ui deferred");
        for list in self.ui_deferred.drain(..) {
            for d in list {
                match d {
                    Deferred::Image(img) => gpu.destroy_image(img),
                    Deferred::Set(set) => unsafe {
                        let _ = device.free_descriptor_sets(pool, &[set]);
                    },
                }
            }
        }
        log::debug!("renderer.destroy: meshes");
        for m in [self.ocean.take(), self.glass.take(), self.sub.take()]
            .into_iter()
            .flatten()
        {
            gpu.destroy_buffer(m.vertex);
            gpu.destroy_buffer(m.index);
        }
        log::debug!("renderer.destroy: targets");
        if let Some(t) = self.targets.take() {
            gpu.destroy_image(t.hdr);
            gpu.destroy_image(t.depth);
        }
        log::debug!("renderer.destroy: capture");
        if let Some(c) = self.capture_pending.take() {
            gpu.destroy_buffer(c.staging);
        }
        log::debug!("renderer.destroy: done");
    }

    fn recreate_targets(&mut self, gpu: &mut Gpu, extent: vk::Extent2D) -> Result<()> {
        // Caller guarantees the queue is idle (swapchain recreation waits for idle).
        let w = extent.width.max(1);
        let h = extent.height.max(1);
        let hdr = gpu.create_image(
            "scene.hdr",
            w,
            h,
            HDR_FORMAT,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
            vk::ImageAspectFlags::COLOR,
            MemoryLocation::GpuOnly,
            false,
        )?;
        let depth = match gpu.create_image(
            "scene.depth",
            w,
            h,
            gpu.depth_format(),
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            vk::ImageAspectFlags::DEPTH,
            MemoryLocation::GpuOnly,
            false,
        ) {
            Ok(d) => d,
            Err(e) => {
                gpu.destroy_image(hdr);
                return Err(e);
            }
        };
        if let Some(old) = self.targets.take() {
            gpu.destroy_image(old.hdr);
            gpu.destroy_image(old.depth);
        }
        // Point each slot's post descriptor set at the new scene target.
        let img_info = vk::DescriptorImageInfo::default()
            .image_view(hdr.view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        let smp_info = vk::DescriptorImageInfo::default().sampler(self.sampler);
        for (slot, &set) in self.post_sets.iter().enumerate() {
            let buf_info = vk::DescriptorBufferInfo::default()
                .buffer(self.slot_uniforms[slot].buffer)
                .offset(0)
                .range(UBO_SIZE);
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .buffer_info(std::slice::from_ref(&buf_info)),
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(std::slice::from_ref(&img_info)),
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(2)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .image_info(std::slice::from_ref(&smp_info)),
            ];
            unsafe {
                self.device.update_descriptor_sets(&writes, &[]);
            }
        }
        log::info!("render targets: {}x{} HDR RGBA16F + D32", w, h);
        self.targets = Some(Targets {
            hdr,
            depth,
            extent: vk::Extent2D {
                width: w,
                height: h,
            },
        });
        self.hdr_first = true;
        Ok(())
    }

    fn rebuild_pipelines(&mut self, gpu: &mut Gpu, swap_format: vk::Format) -> Result<()> {
        let new = self.build_pipelines(gpu, swap_format)?;
        self.destroy_pipelines();
        self.pipelines = Some(new);
        self.swap_format = swap_format;
        Ok(())
    }

    fn build_pipelines(&self, gpu: &Gpu, swap_format: vk::Format) -> Result<Pipelines> {
        let blobs = &self.blobs;
        let depth = Some(gpu.depth_format());
        let mut created: Vec<vk::Pipeline> = Vec::new();
        macro_rules! mk {
            ($desc:expr) => {
                match pipeline::create_gfx_pipeline(gpu, &$desc) {
                    Ok(p) => {
                        created.push(p);
                        p
                    }
                    Err(e) => {
                        unsafe {
                            for p in created.drain(..) {
                                gpu.device.destroy_pipeline(p, None);
                            }
                        }
                        return Err(e);
                    }
                }
            };
        }

        let sky = mk!(PipelineDesc {
            label: "sky",
            layout: self.scene_layout,
            vs: blobs.get("sky_vs")?,
            fs: blobs.get("sky_fs")?,
            color_format: HDR_FORMAT,
            depth_format: depth,
            blend: Blend::Opaque,
            vertices: VertexLayout::None,
            depth_test: false,
            depth_write: false,
        });
        let ocean = mk!(PipelineDesc {
            label: "ocean",
            layout: self.scene_layout,
            vs: blobs.get("ocean_vs")?,
            fs: blobs.get("ocean_fs")?,
            color_format: HDR_FORMAT,
            depth_format: depth,
            blend: Blend::Opaque,
            vertices: VertexLayout::Local2,
            depth_test: true,
            depth_write: true,
        });
        let sub = mk!(PipelineDesc {
            label: "submarine",
            layout: self.scene_layout,
            vs: blobs.get("sub_vs")?,
            fs: blobs.get("sub_fs")?,
            color_format: HDR_FORMAT,
            depth_format: depth,
            blend: Blend::Opaque,
            vertices: VertexLayout::Sub,
            depth_test: true,
            depth_write: true,
        });
        let glass = mk!(PipelineDesc {
            label: "glass",
            layout: self.scene_layout,
            vs: blobs.get("glass_vs")?,
            fs: blobs.get("glass_fs")?,
            color_format: HDR_FORMAT,
            depth_format: depth,
            blend: Blend::Alpha,
            vertices: VertexLayout::Local2,
            depth_test: true,
            depth_write: false,
        });
        let particles = mk!(PipelineDesc {
            label: "particles",
            layout: self.scene_layout,
            vs: blobs.get("particle_vs")?,
            fs: blobs.get("particle_fs")?,
            color_format: HDR_FORMAT,
            depth_format: depth,
            blend: Blend::Additive,
            vertices: VertexLayout::None,
            depth_test: true,
            depth_write: false,
        });
        let post = mk!(PipelineDesc {
            label: "post",
            layout: self.post_layout,
            vs: blobs.get("post_vs")?,
            fs: blobs.get("post_fs")?,
            color_format: swap_format,
            depth_format: None,
            blend: Blend::Opaque,
            vertices: VertexLayout::None,
            depth_test: false,
            depth_write: false,
        });
        let ui = mk!(PipelineDesc {
            label: "ui",
            layout: self.ui_layout,
            vs: blobs.get("ui_vs")?,
            fs: blobs.get("ui_fs")?,
            color_format: swap_format,
            depth_format: None,
            blend: Blend::Premultiplied,
            vertices: VertexLayout::Ui,
            depth_test: false,
            depth_write: false,
        });
        Ok(Pipelines {
            sky,
            ocean,
            sub,
            glass,
            particles,
            post,
            ui,
        })
    }

    fn destroy_pipelines(&mut self) {
        if let Some(p) = self.pipelines.take() {
            unsafe {
                for pipe in [p.sky, p.ocean, p.sub, p.glass, p.particles, p.post, p.ui] {
                    self.device.destroy_pipeline(pipe, None);
                }
            }
        }
    }

    // ---------------------------------------------------------------- UI preparation

    fn free_ui_texture(&mut self, slot: usize, id: u64) {
        if let Some(tex) = self.ui_textures.remove(&id) {
            self.ui_deferred[slot].push(Deferred::Set(tex.set));
            self.ui_deferred[slot].push(Deferred::Image(tex.image));
        }
    }

    fn recycle_slot(&mut self, gpu: &mut Gpu, slot: usize) {
        for b in self.ui_staging[slot].drain(..) {
            gpu.destroy_buffer(b);
        }
        for item in self.ui_deferred[slot].drain(..) {
            match item {
                Deferred::Image(img) => gpu.destroy_image(img),
                Deferred::Set(set) => unsafe {
                    let _ = self.device.free_descriptor_sets(self.pool, &[set]);
                },
            }
        }
    }

    fn alloc_ui_set(&self, gpu: &Gpu, view: vk::ImageView) -> Result<vk::DescriptorSet> {
        let set = alloc_set(&gpu.device, self.pool, self.ui_set_layout)?;
        let img = vk::DescriptorImageInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        let smp = vk::DescriptorImageInfo::default().sampler(self.sampler);
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(std::slice::from_ref(&img)),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .image_info(std::slice::from_ref(&smp)),
        ];
        unsafe {
            gpu.device.update_descriptor_sets(&writes, &[]);
        }
        Ok(set)
    }

    fn prepare_ui(
        &mut self,
        gpu: &mut Gpu,
        slot: usize,
        ui: &UiFrame,
    ) -> Result<Vec<PendingUiCopy>> {
        let mut copies = Vec::new();
        let mut fresh_ids: std::collections::HashSet<u64> = std::collections::HashSet::new();
        for &id in &ui.freed {
            self.free_ui_texture(slot, id);
        }
        for upd in &ui.textures {
            let w = upd.size[0].max(1);
            let h = upd.size[1].max(1);
            let pw = upd.patch[0];
            let ph = upd.patch[1];
            if pw == 0 || ph == 0 {
                continue;
            }
            let need = (pw as usize) * (ph as usize) * 4;
            if upd.rgba.len() < need {
                log::warn!(
                    "ui texture {}: patch data too short ({} < {need})",
                    upd.id,
                    upd.rgba.len()
                );
                continue;
            }
            let full = upd.pos == [0, 0] && pw == w && ph == h;
            if full {
                // Full replacement: retire the old GPU texture and allocate a fresh one.
                if self.ui_textures.contains_key(&upd.id) {
                    self.free_ui_texture(slot, upd.id);
                }
                let image = gpu.create_image(
                    &format!("ui.tex.{}", upd.id),
                    w,
                    h,
                    vk::Format::R8G8B8A8_UNORM,
                    vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                    vk::ImageAspectFlags::COLOR,
                    MemoryLocation::GpuOnly,
                    false,
                )?;
                let set = self.alloc_ui_set(gpu, image.view)?;
                self.ui_textures.insert(upd.id, UiTextureGpu { image, set });
                fresh_ids.insert(upd.id);
            } else if !self.ui_textures.contains_key(&upd.id) {
                log::warn!(
                    "ui texture {}: partial update ({}x{} at {:?}) without base texture; ignoring",
                    upd.id,
                    pw,
                    ph,
                    upd.pos
                );
                continue;
            }
            let image = self.ui_textures.get(&upd.id).unwrap().image.image;
            let staging = gpu.create_buffer(
                "ui.staging",
                need as u64,
                vk::BufferUsageFlags::TRANSFER_SRC,
                MemoryLocation::CpuToGpu,
            )?;
            staging.write(&upd.rgba[..need]);
            // Only the first upload into a freshly created image may use oldLayout=UNDEFINED;
            // patches into a live texture must preserve its existing texels.
            let fresh = fresh_ids.remove(&upd.id);
            copies.push(PendingUiCopy {
                staging,
                image,
                pos: upd.pos,
                patch: [pw, ph],
                fresh,
            });
        }
        Ok(copies)
    }

    fn upload_ui_geometry(
        &mut self,
        gpu: &mut Gpu,
        slot: usize,
        ui: &UiFrame,
        w: u32,
        h: u32,
    ) -> Result<()> {
        if ui.vertices.is_empty() || ui.draws.is_empty() {
            return Ok(());
        }
        let ppp = if ui.pixels_per_point.is_finite() && ui.pixels_per_point > 0.0 {
            ui.pixels_per_point
        } else {
            1.0
        };
        let wf = w as f32;
        let hf = h as f32;
        let mut verts: Vec<UiVertex> = Vec::with_capacity(ui.vertices.len());
        for v in &ui.vertices {
            let px = v.pos[0] * ppp;
            let py = v.pos[1] * ppp;
            verts.push(UiVertex {
                pos: [px / wf * 2.0 - 1.0, py / hf * 2.0 - 1.0],
                uv: v.uv,
                color: v.color,
            });
        }
        let vbytes: &[u8] = bytemuck::cast_slice(&verts);
        let ibytes: &[u8] = bytemuck::cast_slice(&ui.indices);
        if vbytes.len() as u64 > self.ui_vb[slot].size {
            let new_size = (vbytes.len() as u64).next_power_of_two().max(128 * 1024);
            let old = std::mem::replace(
                &mut self.ui_vb[slot],
                gpu.create_buffer(
                    "ui.vb",
                    new_size,
                    vk::BufferUsageFlags::VERTEX_BUFFER,
                    MemoryLocation::CpuToGpu,
                )?,
            );
            gpu.destroy_buffer(old);
        }
        if ibytes.len() as u64 > self.ui_ib[slot].size {
            let new_size = (ibytes.len() as u64).next_power_of_two().max(256 * 1024);
            let old = std::mem::replace(
                &mut self.ui_ib[slot],
                gpu.create_buffer(
                    "ui.ib",
                    new_size,
                    vk::BufferUsageFlags::INDEX_BUFFER,
                    MemoryLocation::CpuToGpu,
                )?,
            );
            gpu.destroy_buffer(old);
        }
        self.ui_vb[slot].write(vbytes);
        self.ui_ib[slot].write(ibytes);
        Ok(())
    }

    // ---------------------------------------------------------------- frame recording

    /// Record the full frame into `frame.command_buffer`. Host then calls `gpu.end_frame(frame)`.
    pub fn render_frame(
        &mut self,
        gpu: &mut Gpu,
        frame: &AcquiredFrame,
        output: &EfwGameOutput,
        ui: &UiFrame,
        sim_time: f32,
        water: &WaterTuning,
    ) -> Result<()> {
        let slot = frame.slot % SLOTS;
        // A swapchain format change means post/UI pipelines must target the new format.
        if gpu.swapchain_format != self.swap_format {
            self.rebuild_pipelines(gpu, gpu.swapchain_format)?;
        }
        let need_targets = match &self.targets {
            Some(t) => t.extent != frame.extent,
            None => true,
        };
        if need_targets {
            self.recreate_targets(gpu, frame.extent)?;
        }

        // The previous frame that used this slot has completed (timeline waited in begin_frame):
        // it is safe to recycle transient resources and reuse this slot's buffers/uniforms.
        self.recycle_slot(gpu, slot);

        let uniforms = FrameUniforms::build(
            output,
            (frame.extent.width, frame.extent.height),
            sim_time,
            water,
        );
        self.slot_uniforms[slot].write(bytemuck::bytes_of(&uniforms));

        let copies = self.prepare_ui(gpu, slot, ui)?;
        self.upload_ui_geometry(gpu, slot, ui, frame.extent.width, frame.extent.height)?;

        // Create the capture staging buffer up-front if a capture was requested.
        let capture_now = if let Some(path) = self.capture_request.take() {
            let size = (frame.extent.width as u64) * (frame.extent.height as u64) * 4;
            let staging = gpu.create_buffer(
                "capture.readback",
                size,
                vk::BufferUsageFlags::TRANSFER_DST,
                MemoryLocation::GpuToCpu,
            )?;
            Some((path, staging))
        } else {
            None
        };

        let extent = frame.extent;
        let width = extent.width.max(1);
        let height = extent.height.max(1);
        let wf = width as f32;
        let hf = height as f32;

        unsafe {
            let device = &self.device;
            let cmd = frame.command_buffer;
            let targets = self.targets.as_ref().unwrap();
            let pipes = self
                .pipelines
                .as_ref()
                .ok_or_else(|| anyhow!("pipelines missing"))?;
            let depth_format = gpu.depth_format();

            // 1) UI texture uploads (independent of the scene pass).
            for copy in &copies {
                let (old_layout, src_stage, src_access) = if copy.fresh {
                    (
                        vk::ImageLayout::UNDEFINED,
                        vk::PipelineStageFlags2::NONE,
                        vk::AccessFlags2::NONE,
                    )
                } else {
                    (
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        vk::PipelineStageFlags2::FRAGMENT_SHADER
                            | vk::PipelineStageFlags2::ALL_TRANSFER,
                        vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::TRANSFER_READ,
                    )
                };
                image_barrier(
                    device,
                    cmd,
                    copy.image,
                    old_layout,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    src_stage,
                    src_access,
                    vk::PipelineStageFlags2::COPY,
                    vk::AccessFlags2::TRANSFER_WRITE,
                    vk::ImageAspectFlags::COLOR,
                );
                let region = vk::BufferImageCopy::default()
                    .buffer_offset(0)
                    .buffer_row_length(0)
                    .buffer_image_height(0)
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_offset(vk::Offset3D {
                        x: copy.pos[0] as i32,
                        y: copy.pos[1] as i32,
                        z: 0,
                    })
                    .image_extent(vk::Extent3D {
                        width: copy.patch[0],
                        height: copy.patch[1],
                        depth: 1,
                    });
                device.cmd_copy_buffer_to_image(
                    cmd,
                    copy.staging.buffer,
                    copy.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    std::slice::from_ref(&region),
                );
                image_barrier(
                    device,
                    cmd,
                    copy.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags2::COPY,
                    vk::AccessFlags2::TRANSFER_WRITE,
                    vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    vk::AccessFlags2::SHADER_READ,
                    vk::ImageAspectFlags::COLOR,
                );
            }

            // 2) Scene target + depth barriers, and swapchain image to color-attachment layout.
            let mut barriers: Vec<vk::ImageMemoryBarrier2> = Vec::with_capacity(4);
            if self.hdr_first {
                barriers.push(make_image_barrier(
                    targets.hdr.image,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::PipelineStageFlags2::NONE,
                    vk::AccessFlags2::NONE,
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    vk::ImageAspectFlags::COLOR,
                ));
                barriers.push(make_image_barrier(
                    targets.depth.image,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                    vk::PipelineStageFlags2::NONE,
                    vk::AccessFlags2::NONE,
                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                    vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE
                        | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ,
                    vk::ImageAspectFlags::DEPTH,
                ));
                self.hdr_first = false;
            } else {
                barriers.push(make_image_barrier(
                    targets.hdr.image,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    vk::AccessFlags2::SHADER_READ,
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    vk::ImageAspectFlags::COLOR,
                ));
                barriers.push(make_image_barrier(
                    targets.depth.image,
                    vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                    vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                    vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE
                        | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ,
                    vk::ImageAspectFlags::DEPTH,
                ));
            }
            // Swapchain image: acquired image is treated as UNDEFINED → color attachment.
            barriers.push(make_image_barrier(
                frame.image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::PipelineStageFlags2::NONE,
                vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                vk::ImageAspectFlags::COLOR,
            ));
            let dep = vk::DependencyInfo::default().image_memory_barriers(&barriers);
            device.cmd_pipeline_barrier2(cmd, &dep);

            // 3) Scene pass (HDR + depth).
            let color_att = vk::RenderingAttachmentInfo::default()
                .image_view(targets.hdr.view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .resolve_mode(vk::ResolveModeFlags::NONE)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: [0.0, 0.0, 0.0, 1.0],
                    },
                });
            let depth_att = vk::RenderingAttachmentInfo::default()
                .image_view(targets.depth.view)
                .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                .resolve_mode(vk::ResolveModeFlags::NONE)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue {
                        depth: 0.0,
                        stencil: 0,
                    },
                });
            let area = vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D {
                    width: targets.extent.width,
                    height: targets.extent.height,
                },
            };
            let scene_info = vk::RenderingInfo::default()
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: targets.extent,
                })
                .layer_count(1)
                .view_mask(0)
                .color_attachments(std::slice::from_ref(&color_att))
                .depth_attachment(&depth_att);
            device.cmd_begin_rendering(cmd, &scene_info);
            let vp = vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: targets.extent.width as f32,
                height: targets.extent.height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            device.cmd_set_viewport(cmd, 0, std::slice::from_ref(&vp));
            device.cmd_set_scissor(cmd, 0, std::slice::from_ref(&area));
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.scene_layout,
                0,
                std::slice::from_ref(&self.slot_frame_sets[slot]),
                &[],
            );

            // Sky
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipes.sky);
            device.cmd_draw(cmd, 3, 1, 0, 0);

            // Ocean
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipes.ocean);
            device.cmd_bind_vertex_buffers(
                cmd,
                0,
                &[self.ocean.as_ref().unwrap().vertex.buffer],
                &[0],
            );
            device.cmd_bind_index_buffer(
                cmd,
                self.ocean.as_ref().unwrap().index.buffer,
                0,
                vk::IndexType::UINT32,
            );
            device.cmd_draw_indexed(cmd, self.ocean.as_ref().unwrap().index_count, 1, 0, 0, 0);

            // Submarine
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipes.sub);
            device.cmd_bind_vertex_buffers(
                cmd,
                0,
                &[self.sub.as_ref().unwrap().vertex.buffer],
                &[0],
            );
            device.cmd_bind_index_buffer(
                cmd,
                self.sub.as_ref().unwrap().index.buffer,
                0,
                vk::IndexType::UINT32,
            );
            device.cmd_draw_indexed(cmd, self.sub.as_ref().unwrap().index_count, 1, 0, 0, 0);

            // Glass arena wall (transparent, no depth write)
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipes.glass);
            device.cmd_bind_vertex_buffers(
                cmd,
                0,
                &[self.glass.as_ref().unwrap().vertex.buffer],
                &[0],
            );
            device.cmd_bind_index_buffer(
                cmd,
                self.glass.as_ref().unwrap().index.buffer,
                0,
                vk::IndexType::UINT32,
            );
            device.cmd_draw_indexed(cmd, self.glass.as_ref().unwrap().index_count, 1, 0, 0, 0);

            // Marine snow + bubbles (GPU driven, additive)
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipes.particles);
            device.cmd_draw(cmd, 6, PARTICLES, 0, 0);

            device.cmd_end_rendering(cmd);

            // 4) HDR scene → post pass on the swapchain image.
            image_barrier(
                device,
                cmd,
                targets.hdr.image,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_READ,
                vk::ImageAspectFlags::COLOR,
            );
            let post_att = vk::RenderingAttachmentInfo::default()
                .image_view(frame.image_view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .resolve_mode(vk::ResolveModeFlags::NONE)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: [0.0, 0.0, 0.0, 1.0],
                    },
                });
            let swap_area = vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent,
            };
            let post_info = vk::RenderingInfo::default()
                .render_area(swap_area)
                .layer_count(1)
                .view_mask(0)
                .color_attachments(std::slice::from_ref(&post_att));
            device.cmd_begin_rendering(cmd, &post_info);
            let swap_vp = vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: wf,
                height: hf,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            device.cmd_set_viewport(cmd, 0, std::slice::from_ref(&swap_vp));
            device.cmd_set_scissor(cmd, 0, std::slice::from_ref(&swap_area));
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipes.post);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.post_layout,
                0,
                std::slice::from_ref(&self.post_sets[slot]),
                &[],
            );
            device.cmd_draw(cmd, 3, 1, 0, 0);
            device.cmd_end_rendering(cmd);

            // 5) UI pass directly on the swapchain image (LOAD).
            if !ui.draws.is_empty() && !ui.vertices.is_empty() {
                let mem = vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                    .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                    .dst_access_mask(
                        vk::AccessFlags2::COLOR_ATTACHMENT_WRITE
                            | vk::AccessFlags2::COLOR_ATTACHMENT_READ,
                    );
                let ui_dep =
                    vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&mem));
                device.cmd_pipeline_barrier2(cmd, &ui_dep);

                let ui_att = vk::RenderingAttachmentInfo::default()
                    .image_view(frame.image_view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .resolve_mode(vk::ResolveModeFlags::NONE)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE);
                let ui_info = vk::RenderingInfo::default()
                    .render_area(swap_area)
                    .layer_count(1)
                    .view_mask(0)
                    .color_attachments(std::slice::from_ref(&ui_att));
                device.cmd_begin_rendering(cmd, &ui_info);
                device.cmd_set_viewport(cmd, 0, std::slice::from_ref(&swap_vp));
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipes.ui);
                device.cmd_bind_vertex_buffers(cmd, 0, &[self.ui_vb[slot].buffer], &[0]);
                device.cmd_bind_index_buffer(
                    cmd,
                    self.ui_ib[slot].buffer,
                    0,
                    vk::IndexType::UINT32,
                );

                let ppp = if ui.pixels_per_point.is_finite() && ui.pixels_per_point > 0.0 {
                    ui.pixels_per_point
                } else {
                    1.0
                };
                for d in &ui.draws {
                    if d.index_count == 0 {
                        continue;
                    }
                    let Some(tex) = self.ui_textures.get(&d.texture) else {
                        continue;
                    };
                    let x0 = (d.clip_min[0] * ppp).floor().max(0.0).min(wf) as i32;
                    let y0 = (d.clip_min[1] * ppp).floor().max(0.0).min(hf) as i32;
                    let x1 = (d.clip_max[0] * ppp).ceil().max(0.0).min(wf) as i32;
                    let y1 = (d.clip_max[1] * ppp).ceil().max(0.0).min(hf) as i32;
                    if x1 <= x0 || y1 <= y0 {
                        continue;
                    }
                    let scissor = vk::Rect2D {
                        offset: vk::Offset2D { x: x0, y: y0 },
                        extent: vk::Extent2D {
                            width: (x1 - x0) as u32,
                            height: (y1 - y0) as u32,
                        },
                    };
                    device.cmd_set_scissor(cmd, 0, std::slice::from_ref(&scissor));
                    device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.ui_layout,
                        0,
                        std::slice::from_ref(&tex.set),
                        &[],
                    );
                    device.cmd_draw_indexed(
                        cmd,
                        d.index_count,
                        1,
                        d.index_offset,
                        d.base_vertex,
                        0,
                    );
                }
                device.cmd_end_rendering(cmd);
            }

            // 6) Swapchain → PRESENT_SRC (with optional capture copy in between).
            let mut final_src_stage = vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT;
            let mut final_src_access = vk::AccessFlags2::COLOR_ATTACHMENT_WRITE;
            let mut final_old_layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
            if let Some((path, staging)) = capture_now {
                image_barrier(
                    device,
                    cmd,
                    frame.image,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    vk::PipelineStageFlags2::COPY,
                    vk::AccessFlags2::TRANSFER_READ,
                    vk::ImageAspectFlags::COLOR,
                );
                let region = vk::BufferImageCopy::default()
                    .buffer_offset(0)
                    .buffer_row_length(0)
                    .buffer_image_height(0)
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
                    .image_extent(vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    });
                device.cmd_copy_image_to_buffer(
                    cmd,
                    frame.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    staging.buffer,
                    std::slice::from_ref(&region),
                );
                final_src_stage = vk::PipelineStageFlags2::COPY;
                final_src_access = vk::AccessFlags2::TRANSFER_READ;
                final_old_layout = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
                let bgra = matches!(
                    gpu.swapchain_format,
                    vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB
                );
                self.capture_pending = Some(CaptureState {
                    staging,
                    path,
                    width,
                    height,
                    timeline: frame.timeline_value,
                    bgra,
                });
            }
            image_barrier(
                device,
                cmd,
                frame.image,
                final_old_layout,
                vk::ImageLayout::PRESENT_SRC_KHR,
                final_src_stage,
                final_src_access,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::NONE,
                vk::ImageAspectFlags::COLOR,
            );

            let _ = depth_format;
        }

        // Staging buffers used for texture uploads must stay alive until this frame's slot
        // comes around again (begin_frame waits on the slot timeline before we recycle them).
        for copy in copies {
            self.ui_staging[slot].push(copy.staging);
        }
        Ok(())
    }
}

impl Drop for Renderer {
    fn drop(&mut self) {
        self.destroy_pipelines();
        unsafe {
            let d = &self.device;
            d.destroy_sampler(self.sampler, None);
            d.destroy_descriptor_pool(self.pool, None);
            d.destroy_pipeline_layout(self.scene_layout, None);
            d.destroy_pipeline_layout(self.post_layout, None);
            d.destroy_pipeline_layout(self.ui_layout, None);
            d.destroy_descriptor_set_layout(self.frame_set_layout, None);
            d.destroy_descriptor_set_layout(self.post_set_layout, None);
            d.destroy_descriptor_set_layout(self.ui_set_layout, None);
        }
    }
}

// ------------------------------------------------------------------ helpers

fn create_pipeline_layout(
    device: &ash::Device,
    set_layouts: &[vk::DescriptorSetLayout],
) -> Result<vk::PipelineLayout> {
    let ci = vk::PipelineLayoutCreateInfo::default().set_layouts(set_layouts);
    Ok(unsafe { device.create_pipeline_layout(&ci, None)? })
}

fn alloc_set(
    device: &ash::Device,
    pool: vk::DescriptorPool,
    layout: vk::DescriptorSetLayout,
) -> Result<vk::DescriptorSet> {
    let layouts = [layout];
    let ci = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(pool)
        .set_layouts(&layouts);
    let sets = unsafe { device.allocate_descriptor_sets(&ci)? };
    sets.into_iter()
        .next()
        .ok_or_else(|| anyhow!("descriptor set allocation returned nothing"))
}

fn upload_mesh<T: Pod>(gpu: &mut Gpu, name: &str, verts: &[T], idx: &[u32]) -> Result<MeshBuffers> {
    let vbytes: &[u8] = bytemuck::cast_slice(verts);
    let ibytes: &[u8] = bytemuck::cast_slice(idx);
    let vertex = gpu.create_buffer(
        &format!("{name}.vb"),
        vbytes.len() as u64,
        vk::BufferUsageFlags::VERTEX_BUFFER,
        MemoryLocation::CpuToGpu,
    )?;
    vertex.write(vbytes);
    let index = gpu.create_buffer(
        &format!("{name}.ib"),
        ibytes.len() as u64,
        vk::BufferUsageFlags::INDEX_BUFFER,
        MemoryLocation::CpuToGpu,
    )?;
    index.write(ibytes);
    Ok(MeshBuffers {
        vertex,
        index,
        index_count: idx.len() as u32,
    })
}

fn make_image_barrier(
    image: vk::Image,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    src_stage: vk::PipelineStageFlags2,
    src_access: vk::AccessFlags2,
    dst_stage: vk::PipelineStageFlags2,
    dst_access: vk::AccessFlags2,
    aspect: vk::ImageAspectFlags,
) -> vk::ImageMemoryBarrier2<'static> {
    vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)
        .old_layout(old_layout)
        .new_layout(new_layout)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(aspect)
                .base_mip_level(0)
                .level_count(1)
                .base_array_layer(0)
                .layer_count(1),
        )
}

#[allow(clippy::too_many_arguments)]
unsafe fn image_barrier(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    src_stage: vk::PipelineStageFlags2,
    src_access: vk::AccessFlags2,
    dst_stage: vk::PipelineStageFlags2,
    dst_access: vk::AccessFlags2,
    aspect: vk::ImageAspectFlags,
) {
    let b = make_image_barrier(
        image, old_layout, new_layout, src_stage, src_access, dst_stage, dst_access, aspect,
    );
    let dep = vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&b));
    device.cmd_pipeline_barrier2(cmd, &dep);
}

fn write_png(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }
    let file =
        std::fs::File::create(path).map_err(|e| anyhow!("create {}: {e}", path.display()))?;
    let w = std::io::BufWriter::new(file);
    let mut enc = png::Encoder::new(w, width, height);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut writer = enc.write_header().map_err(|e| anyhow!("png header: {e}"))?;
    writer
        .write_image_data(rgba)
        .map_err(|e| anyhow!("png write: {e}"))?;
    Ok(())
}

// Keep mesh types referenced so unused-import warnings stay quiet in release builds.
const _: fn() = || {
    let _ = std::mem::size_of::<Local2Vertex>();
    let _ = std::mem::size_of::<SubVertex>();
};

//! orr-rhi — thin zero-overhead Vulkan 1.3 RHI for OttersRustyEngine (DESIGN §4.4).
//! Raw `ash` + `gpu-allocator`: dynamic rendering, timeline semaphores, sync2 barriers.
//! DX12 / Metal backends will be added behind this same surface without shader rewrites.

use anyhow::{anyhow, Context, Result};
use ash::{khr, vk, Device, Entry, Instance};
use gpu_allocator::vulkan::{
    Allocation, AllocationCreateDesc, AllocationScheme, Allocator, AllocatorCreateDesc,
};
use gpu_allocator::MemoryLocation;
use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use std::ffi::c_void;

pub const MAX_FRAMES: usize = 2;

#[derive(Clone, Debug)]
pub struct Caps {
    pub device_name: String,
    pub api_version: u32,
    pub vendor_id: u32,
    pub device_type: vk::PhysicalDeviceType,
    pub vram_mb: u64,
    pub timeline_semaphores: bool,
    pub dynamic_rendering: bool,
    pub synchronization2: bool,
    pub descriptor_indexing: bool,
    pub mesh_shaders: bool,
    pub tier: u8,
}

pub struct GpuBuffer {
    pub buffer: vk::Buffer,
    pub allocation: Allocation,
    pub size: u64,
    pub name: String,
}

impl GpuBuffer {
    /// Write bytes into persistently mapped host-visible memory (must be CpuToGpu allocated).
    pub fn write(&self, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        assert!(
            data.len() as u64 <= self.size,
            "buffer write overflow: {} > {}",
            data.len(),
            self.size
        );
        if let Some(ptr) = self.allocation.mapped_ptr() {
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.as_ptr() as *mut u8, data.len());
            }
        }
    }
}

pub struct GpuImage {
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub allocation: Allocation,
    pub format: vk::Format,
    pub extent: vk::Extent2D,
    pub name: String,
}

pub struct FrameSlot {
    pub command_pool: vk::CommandPool,
    pub command_buffer: vk::CommandBuffer,
    pub acquire_semaphore: vk::Semaphore,
    pub last_timeline: u64,
}

pub struct AcquiredFrame {
    pub slot: usize,
    pub image_index: u32,
    pub image: vk::Image,
    pub image_view: vk::ImageView,
    pub command_buffer: vk::CommandBuffer,
    pub extent: vk::Extent2D,
    pub timeline_value: u64,
}

pub struct Gpu {
    pub entry: Entry,
    pub instance: Instance,
    surface_fn: khr::surface::Instance,
    pub surface: vk::SurfaceKHR,
    pub physical_device: vk::PhysicalDevice,
    pub device: Device,
    pub graphics_queue: vk::Queue,
    pub present_queue: vk::Queue,
    pub graphics_family: u32,
    pub compute_family: u32,
    pub transfer_family: u32,
    pub allocator: Option<Allocator>,
    pub caps: Caps,

    swapchain_fn: khr::swapchain::Device,
    swapchain: vk::SwapchainKHR,
    swapchain_images: Vec<vk::Image>,
    swapchain_views: Vec<vk::ImageView>,
    pub swapchain_format: vk::Format,
    pub swapchain_extent: vk::Extent2D,
    requested_width: u32,
    requested_height: u32,
    pub swapchain_dirty: bool,

    timeline_semaphore: vk::Semaphore,
    next_timeline: u64,
    slots: Vec<FrameSlot>,
    render_done: Vec<vk::Semaphore>,

    pub frame_active: bool,
    pub frame_count: u64,
    depth_format: vk::Format,
}

impl Gpu {
    pub fn new<W: HasWindowHandle>(window: &W, init_width: u32, init_height: u32) -> Result<Self> {
        unsafe { Self::new_inner(window, init_width, init_height) }
    }

    unsafe fn new_inner<W: HasWindowHandle>(
        window: &W,
        init_width: u32,
        init_height: u32,
    ) -> Result<Self> {
        let entry = Entry::load().map_err(|e| anyhow!("failed to load vulkan-1.dll: {e}"))?;

        let raw = window
            .window_handle()
            .map_err(|e| anyhow!("window handle: {e}"))?
            .as_raw();
        let (hwnd, hinstance) = match raw {
            RawWindowHandle::Win32(h) => (h.hwnd.get(), h.hinstance.map(|v| v.get()).unwrap_or(0)),
            _ => {
                return Err(anyhow!(
                    "only Win32 surface creation is implemented in this RHI build"
                ))
            }
        };

        // Instance
        let app_name = c"EXTREME FISH WORLD";
        let engine_name = c"OttersRustyEngine";
        let app_info = vk::ApplicationInfo::default()
            .application_name(app_name)
            .application_version(vk::make_api_version(0, 0, 1, 0))
            .engine_name(engine_name)
            .engine_version(vk::make_api_version(0, 0, 1, 0))
            .api_version(vk::make_api_version(0, 1, 3, 0));
        let ext_ptrs: Vec<*const i8> = vec![
            khr::surface::NAME.as_ptr(),
            khr::win32_surface::NAME.as_ptr(),
        ];
        let inst_ci = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_extension_names(&ext_ptrs);
        let instance = entry
            .create_instance(&inst_ci, None)
            .context("vkCreateInstance failed")?;

        let surface_fn = khr::surface::Instance::new(&entry, &instance);
        let win32_fn = khr::win32_surface::Instance::new(&entry, &instance);
        let surface_ci = vk::Win32SurfaceCreateInfoKHR::default()
            .hwnd(hwnd)
            .hinstance(hinstance);
        let surface = win32_fn
            .create_win32_surface(&surface_ci, None)
            .context("vkCreateWin32SurfaceKHR failed")?;

        // Physical device
        let phys_devices = instance
            .enumerate_physical_devices()
            .context("enumerate_physical_devices")?;
        let mut chosen: Option<(vk::PhysicalDevice, u32, Caps)> = None;
        for pd in phys_devices {
            let props = instance.get_physical_device_properties(pd);
            let families = instance.get_physical_device_queue_family_properties(pd);
            let mut gf = None;
            for (i, f) in families.iter().enumerate() {
                let flags = f.queue_flags;
                if flags.contains(vk::QueueFlags::GRAPHICS)
                    && flags.contains(vk::QueueFlags::COMPUTE)
                    && flags.contains(vk::QueueFlags::TRANSFER)
                {
                    let support = surface_fn
                        .get_physical_device_surface_support(pd, i as u32, surface)
                        .unwrap_or(false);
                    if support {
                        gf = Some(i as u32);
                        break;
                    }
                }
            }
            let Some(gf) = gf else { continue };
            let name = std::ffi::CStr::from_ptr(props.device_name.as_ptr())
                .to_string_lossy()
                .to_string();

            let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default();
            // Query chained feature structs (the loader fills all via pNext).
            let mut query = vk::PhysicalDeviceFeatures2::default();
            query.p_next = &mut f12 as *mut _ as *mut c_void;
            // query Vulkan 12 features
            instance.get_physical_device_features2(pd, &mut query);
            let timeline = f12.timeline_semaphore == vk::TRUE;
            let desc_idx = f12.descriptor_indexing == vk::TRUE;
            let bda = f12.buffer_device_address == vk::TRUE;
            let mut q13 = vk::PhysicalDeviceFeatures2::default();
            q13.p_next = &mut f13 as *mut _ as *mut c_void;
            instance.get_physical_device_features2(pd, &mut q13);
            let dyn_render = f13.dynamic_rendering == vk::TRUE;
            let sync2 = f13.synchronization2 == vk::TRUE;
            let _ = (&mut f2, bda);

            let mut mesh = false;
            // VK_EXT_mesh_shader probe
            let dev_exts = instance
                .enumerate_device_extension_properties(pd)
                .unwrap_or_default();
            for e in &dev_exts {
                let en = std::ffi::CStr::from_ptr(e.extension_name.as_ptr()).to_string_lossy();
                if en == "VK_EXT_mesh_shader" {
                    mesh = true;
                }
            }

            let vram_mb =
                (props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU) as u64 * 4096 + 0; // accurate budget query comes with M5 tiering; iGPU reports shared budget
            let is_discrete = props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU;
            let tier = if !is_discrete {
                0
            } else if vram_mb >= 8000 {
                2
            } else {
                1
            };

            let caps = Caps {
                device_name: name.clone(),
                api_version: props.api_version,
                vendor_id: props.vendor_id,
                device_type: props.device_type,
                vram_mb,
                timeline_semaphores: timeline,
                dynamic_rendering: dyn_render,
                synchronization2: sync2,
                descriptor_indexing: desc_idx,
                mesh_shaders: mesh,
                tier,
            };
            if !timeline || !dyn_render || !sync2 {
                log::warn!(
                    "skipping {}: missing required features (timeline={}, dynamic_rendering={}, sync2={})",
                    caps.device_name, timeline, dyn_render, sync2
                );
                continue;
            }
            let score =
                if is_discrete { 100 } else { 10 } + if name.contains("Intel") { 1 } else { 0 };
            let better = match &chosen {
                None => true,
                Some((_, _, c)) => {
                    let cur: i32 = if c.device_type == vk::PhysicalDeviceType::DISCRETE_GPU {
                        100
                    } else {
                        10
                    };
                    score > cur
                }
            };
            if better {
                chosen = Some((pd, gf, caps));
            }
        }
        let (physical_device, queue_family, caps) = chosen.ok_or_else(|| {
            anyhow!("no suitable Vulkan 1.3 device with timeline+dynamicRendering+sync2")
        })?;
        log::info!(
            "RHI device: {} | api {}.{}.{} | tier {} | timeline={} descIdx={} meshShaders={}",
            caps.device_name,
            vk::api_version_major(caps.api_version),
            vk::api_version_minor(caps.api_version),
            vk::api_version_patch(caps.api_version),
            caps.tier,
            caps.timeline_semaphores,
            caps.descriptor_indexing,
            caps.mesh_shaders
        );

        // Device
        let priorities = [1.0f32];
        let queue_ci = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&priorities);
        let dev_exts: Vec<*const i8> = vec![khr::swapchain::NAME.as_ptr()];
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
            .timeline_semaphore(true)
            .descriptor_indexing(true);
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .synchronization2(true);
        let dev_ci = vk::DeviceCreateInfo::default()
            .queue_create_infos(std::slice::from_ref(&queue_ci))
            .enabled_extension_names(&dev_exts)
            .push_next(&mut f12)
            .push_next(&mut f13);
        let device = instance
            .create_device(physical_device, &dev_ci, None)
            .context("vkCreateDevice failed")?;
        let graphics_queue = device.get_device_queue(queue_family, 0);
        let present_queue = graphics_queue;

        // Allocator
        let allocator = Allocator::new(&AllocatorCreateDesc {
            instance: instance.clone(),
            device: device.clone(),
            physical_device,
            debug_settings: gpu_allocator::AllocatorDebugSettings::default(),
            buffer_device_address: false,
            allocation_sizes: Default::default(),
        })
        .map_err(|e| anyhow!("gpu-allocator init failed: {e:?}"))?;

        // Depth format
        let depth_format = vk::Format::D32_SFLOAT;

        // Timeline semaphore (waits use the core vkWaitSemaphores from Vulkan 1.2:
        // the KHR alias is not exported by every driver, e.g. Intel on Windows).
        let mut timeline_ci = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let sem_ci = vk::SemaphoreCreateInfo::default().push_next(&mut timeline_ci);
        let timeline_semaphore = device.create_semaphore(&sem_ci, None)?;

        // Frame slots
        let mut slots = Vec::with_capacity(MAX_FRAMES);
        for _ in 0..MAX_FRAMES {
            let pool_ci = vk::CommandPoolCreateInfo::default()
                .queue_family_index(queue_family)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
            let command_pool = device.create_command_pool(&pool_ci, None)?;
            let cb_ci = vk::CommandBufferAllocateInfo::default()
                .command_pool(command_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            let cbs = device.allocate_command_buffers(&cb_ci)?;
            let acquire_semaphore =
                device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?;
            slots.push(FrameSlot {
                command_pool,
                command_buffer: cbs[0],
                acquire_semaphore,
                last_timeline: 0,
            });
        }

        let swapchain_fn = khr::swapchain::Device::new(&instance, &device);

        let mut gpu = Self {
            entry,
            instance,
            surface_fn,
            surface,
            physical_device,
            device,
            graphics_queue,
            present_queue,
            graphics_family: queue_family,
            compute_family: queue_family,
            transfer_family: queue_family,
            allocator: Some(allocator),
            caps,
            swapchain_fn,
            swapchain: vk::SwapchainKHR::null(),
            swapchain_images: Vec::new(),
            swapchain_views: Vec::new(),
            swapchain_format: vk::Format::B8G8R8A8_UNORM,
            swapchain_extent: vk::Extent2D {
                width: init_width.max(1),
                height: init_height.max(1),
            },
            requested_width: init_width.max(1),
            requested_height: init_height.max(1),
            swapchain_dirty: false,
            timeline_semaphore,
            next_timeline: 1,
            slots,
            render_done: Vec::new(),
            frame_active: false,
            frame_count: 0,
            depth_format,
        };
        gpu.create_swapchain(init_width, init_height)?;
        Ok(gpu)
    }

    pub fn depth_format(&self) -> vk::Format {
        self.depth_format
    }

    unsafe fn create_swapchain(&mut self, width: u32, height: u32) -> Result<()> {
        // Swapchain (and therefore render target) reconfiguration only happens while idle.
        let _ = self.device.queue_wait_idle(self.graphics_queue);
        self.requested_width = width.max(1);
        self.requested_height = height.max(1);
        let caps = self
            .surface_fn
            .get_physical_device_surface_capabilities(self.physical_device, self.surface)?;
        let formats = self
            .surface_fn
            .get_physical_device_surface_formats(self.physical_device, self.surface)?;
        let present_modes = self
            .surface_fn
            .get_physical_device_surface_present_modes(self.physical_device, self.surface)?;

        // Prefer a UNORM format so our post shader owns gamma (egui colors are sRGB-space).
        let preferred = [
            vk::Format::B8G8R8A8_UNORM,
            vk::Format::R8G8B8A8_UNORM,
            vk::Format::B8G8R8A8_SRGB,
            vk::Format::R8G8B8A8_SRGB,
        ];
        let mut chosen_fmt = formats
            .first()
            .copied()
            .ok_or_else(|| anyhow!("surface reports no formats"))?;
        'outer: for p in preferred {
            for f in &formats {
                if f.format == p {
                    chosen_fmt = *f;
                    break 'outer;
                }
            }
        }
        let present_mode = if present_modes.contains(&vk::PresentModeKHR::MAILBOX) {
            vk::PresentModeKHR::MAILBOX
        } else {
            vk::PresentModeKHR::FIFO
        };

        let mut extent = if caps.current_extent.width != 0 && caps.current_extent.height != 0 {
            caps.current_extent
        } else {
            vk::Extent2D {
                width: self
                    .requested_width
                    .clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                height: self
                    .requested_height
                    .clamp(caps.min_image_extent.height, caps.max_image_extent.height),
            }
        };
        extent.width = extent.width.max(1);
        extent.height = extent.height.max(1);

        let mut image_count = caps.min_image_count + 1;
        if caps.max_image_count > 0 {
            image_count = image_count.min(caps.max_image_count);
        }

        let ci = vk::SwapchainCreateInfoKHR::default()
            .surface(self.surface)
            .min_image_count(image_count)
            .image_format(chosen_fmt.format)
            .image_color_space(chosen_fmt.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(caps.current_transform)
            .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
            .present_mode(present_mode)
            .clipped(true)
            .old_swapchain(self.swapchain);
        let swapchain = self.swapchain_fn.create_swapchain(&ci, None)?;
        if self.swapchain != vk::SwapchainKHR::null() {
            self.swapchain_fn.destroy_swapchain(self.swapchain, None);
        }
        self.swapchain = swapchain;
        self.swapchain_format = chosen_fmt.format;
        self.swapchain_extent = extent;
        self.swapchain_images = self.swapchain_fn.get_swapchain_images(swapchain)?;

        for v in self.swapchain_views.drain(..) {
            self.device.destroy_image_view(v, None);
        }
        for &img in &self.swapchain_images {
            let view_ci = vk::ImageViewCreateInfo::default()
                .image(img)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(self.swapchain_format)
                .subresource_range(
                    vk::ImageSubresourceRange::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .base_mip_level(0)
                        .level_count(1)
                        .base_array_layer(0)
                        .layer_count(1),
                );
            self.swapchain_views
                .push(self.device.create_image_view(&view_ci, None)?);
        }

        for s in self.render_done.drain(..) {
            self.device.destroy_semaphore(s, None);
        }
        for _ in 0..self.swapchain_images.len() {
            self.render_done.push(
                self.device
                    .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?,
            );
        }
        self.swapchain_dirty = false;
        log::info!(
            "swapchain: {}x{} {:?} {:?} images={}",
            extent.width,
            extent.height,
            self.swapchain_format,
            present_mode,
            self.swapchain_images.len()
        );
        Ok(())
    }

    pub fn wait_idle(&self) {
        unsafe {
            let _ = self.device.queue_wait_idle(self.graphics_queue);
        }
    }

    /// Block the host until the timeline semaphore reaches `value` (frame `value` completed).
    pub fn wait_timeline(&self, value: u64) {
        if value == 0 {
            return;
        }
        unsafe {
            let sems = [self.timeline_semaphore];
            let vals = [value];
            let waits = vk::SemaphoreWaitInfo::default()
                .semaphores(&sems)
                .values(&vals);
            let _ = self.device.wait_semaphores(&waits, 5_000_000_000);
        }
    }

    pub fn recreate_swapchain(&mut self, width: u32, height: u32) -> Result<()> {
        unsafe { self.create_swapchain(width, height) }
    }

    pub fn swapchain_image_count(&self) -> usize {
        self.swapchain_images.len()
    }

    /// Acquire the next swapchain image and begin recording into this slot's command buffer.
    /// Returns Ok(None) if the swapchain was out of date and has been recreated.
    pub unsafe fn begin_frame(&mut self) -> Result<Option<AcquiredFrame>> {
        if self.frame_active {
            return Err(anyhow!("begin_frame called while a frame is active"));
        }
        if self.swapchain_dirty {
            let w = self.requested_width;
            let h = self.requested_height;
            self.create_swapchain(w, h)?;
        }
        // Find the oldest frame slot: with MAX_FRAMES=2 we alternate.
        let slot_idx = (self.frame_count as usize) % self.slots.len();
        // Wait for the previous submission that used this slot (timeline).
        let wait_val = self.slots[slot_idx].last_timeline;
        if wait_val > 0 {
            let sems = [self.timeline_semaphore];
            let vals = [wait_val];
            let waits = vk::SemaphoreWaitInfo::default()
                .semaphores(&sems)
                .values(&vals);
            self.device
                .wait_semaphores(&waits, 5_000_000_000)
                .context("timeline wait failed")?;
        }

        let acquire = self.slots[slot_idx].acquire_semaphore;
        let image_index = match self.swapchain_fn.acquire_next_image(
            self.swapchain,
            u64::MAX,
            acquire,
            vk::Fence::null(),
        ) {
            Ok((idx, _suboptimal)) => idx,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                let w = self.requested_width;
                let h = self.requested_height;
                self.create_swapchain(w, h)?;
                return Ok(None);
            }
            Err(e) => return Err(anyhow!("acquire_next_image: {e:?}")),
        };

        let cmd = self.slots[slot_idx].command_buffer;
        self.device.reset_command_pool(
            self.slots[slot_idx].command_pool,
            vk::CommandPoolResetFlags::empty(),
        )?;
        self.device.begin_command_buffer(
            cmd,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )?;

        let timeline_value = self.next_timeline;
        self.next_timeline += 1;
        self.frame_active = true;

        Ok(Some(AcquiredFrame {
            slot: slot_idx,
            image_index,
            image: self.swapchain_images[image_index as usize],
            image_view: self.swapchain_views[image_index as usize],
            command_buffer: cmd,
            extent: self.swapchain_extent,
            timeline_value,
        }))
    }

    /// Submit the recorded command buffer and present the acquired image (DESIGN §4.3 timeline path).
    pub unsafe fn end_frame(&mut self, frame: AcquiredFrame) -> Result<()> {
        if !self.frame_active {
            return Err(anyhow!("end_frame without begin_frame"));
        }
        self.frame_active = false;
        let cmd = frame.command_buffer;
        self.device.end_command_buffer(cmd)?;

        let wait_sem = vk::SemaphoreSubmitInfo::default()
            .semaphore(self.slots[frame.slot].acquire_semaphore)
            .stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
            .value(0);
        let sig_present = vk::SemaphoreSubmitInfo::default()
            .semaphore(self.render_done[frame.image_index as usize])
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .value(0);
        let sig_timeline = vk::SemaphoreSubmitInfo::default()
            .semaphore(self.timeline_semaphore)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .value(frame.timeline_value);
        let cb_info = vk::CommandBufferSubmitInfo::default().command_buffer(cmd);
        let sigs = [sig_present, sig_timeline];
        let submit = vk::SubmitInfo2::default()
            .wait_semaphore_infos(std::slice::from_ref(&wait_sem))
            .command_buffer_infos(std::slice::from_ref(&cb_info))
            .signal_semaphore_infos(&sigs);
        self.device
            .queue_submit2(
                self.graphics_queue,
                std::slice::from_ref(&submit),
                vk::Fence::null(),
            )
            .context("queue_submit2")?;

        self.slots[frame.slot].last_timeline = frame.timeline_value;
        self.frame_count += 1;

        let present = vk::PresentInfoKHR::default()
            .wait_semaphores(std::slice::from_ref(
                &self.render_done[frame.image_index as usize],
            ))
            .swapchains(std::slice::from_ref(&self.swapchain))
            .image_indices(std::slice::from_ref(&frame.image_index));
        match self
            .swapchain_fn
            .queue_present(self.present_queue, &present)
        {
            Ok(false) => {}
            Ok(true) | Err(vk::Result::ERROR_OUT_OF_DATE_KHR) | Err(vk::Result::SUBOPTIMAL_KHR) => {
                self.swapchain_dirty = true;
            }
            Err(e) => return Err(anyhow!("queue_present: {e:?}")),
        }
        Ok(())
    }

    // ---------------------------------------------------------------- resources

    pub fn create_buffer(
        &mut self,
        name: &str,
        size: u64,
        usage: vk::BufferUsageFlags,
        location: MemoryLocation,
    ) -> Result<GpuBuffer> {
        unsafe {
            let ci = vk::BufferCreateInfo::default()
                .size(size.max(16))
                .usage(usage)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let buffer = self.device.create_buffer(&ci, None)?;
            let req = self.device.get_buffer_memory_requirements(buffer);
            let allocator = self
                .allocator
                .as_mut()
                .ok_or_else(|| anyhow!("allocator already released"))?;
            let allocation = allocator
                .allocate(&AllocationCreateDesc {
                    name,
                    requirements: req,
                    location,
                    linear: true,
                    allocation_scheme: AllocationScheme::GpuAllocatorManaged,
                })
                .map_err(|e| anyhow!("alloc buffer {name}: {e:?}"))?;
            self.device
                .bind_buffer_memory(buffer, allocation.memory(), allocation.offset())?;
            Ok(GpuBuffer {
                buffer,
                allocation,
                size: size.max(16),
                name: name.to_string(),
            })
        }
    }

    pub fn destroy_buffer(&mut self, b: GpuBuffer) {
        unsafe {
            self.device.destroy_buffer(b.buffer, None);
        }
        if let Some(a) = self.allocator.as_mut() {
            let _ = a.free(b.allocation);
        }
    }

    pub fn create_image(
        &mut self,
        name: &str,
        width: u32,
        height: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        aspect: vk::ImageAspectFlags,
        location: MemoryLocation,
        linear_tiling: bool,
    ) -> Result<GpuImage> {
        unsafe {
            let tiling = if linear_tiling {
                vk::ImageTiling::LINEAR
            } else {
                vk::ImageTiling::OPTIMAL
            };
            let ci = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(vk::Extent3D {
                    width: width.max(1),
                    height: height.max(1),
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(tiling)
                .usage(usage)
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .initial_layout(vk::ImageLayout::UNDEFINED);
            let image = self.device.create_image(&ci, None)?;
            let req = self.device.get_image_memory_requirements(image);
            let allocator = self
                .allocator
                .as_mut()
                .ok_or_else(|| anyhow!("allocator already released"))?;
            let allocation = allocator
                .allocate(&AllocationCreateDesc {
                    name,
                    requirements: req,
                    location,
                    linear: linear_tiling,
                    allocation_scheme: AllocationScheme::GpuAllocatorManaged,
                })
                .map_err(|e| anyhow!("alloc image {name}: {e:?}"))?;
            self.device
                .bind_image_memory(image, allocation.memory(), allocation.offset())?;
            let view = self.create_image_view(image, format, aspect)?;
            Ok(GpuImage {
                image,
                view,
                allocation,
                format,
                extent: vk::Extent2D {
                    width: width.max(1),
                    height: height.max(1),
                },
                name: name.to_string(),
            })
        }
    }

    pub unsafe fn create_image_view(
        &self,
        image: vk::Image,
        format: vk::Format,
        aspect: vk::ImageAspectFlags,
    ) -> Result<vk::ImageView> {
        let ci = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(aspect)
                    .base_mip_level(0)
                    .level_count(1)
                    .base_array_layer(0)
                    .layer_count(1),
            );
        Ok(self.device.create_image_view(&ci, None)?)
    }

    pub fn destroy_image(&mut self, img: GpuImage) {
        unsafe {
            self.device.destroy_image_view(img.view, None);
            self.device.destroy_image(img.image, None);
        }
        if let Some(a) = self.allocator.as_mut() {
            let _ = a.free(img.allocation);
        }
    }

    pub fn create_shader_module(&self, bytes: &[u8]) -> Result<vk::ShaderModule> {
        if bytes.len() % 4 != 0 {
            return Err(anyhow!("SPIR-V byte length not multiple of 4"));
        }
        let mut words = Vec::with_capacity(bytes.len() / 4);
        for c in bytes.chunks_exact(4) {
            words.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
        unsafe {
            let ci = vk::ShaderModuleCreateInfo::default().code(&words);
            Ok(self.device.create_shader_module(&ci, None)?)
        }
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            // Release the allocator while the device is still alive: its Drop frees the
            // remaining Vulkan memory blocks through the device.
            let _ = self.allocator.take();
            for v in self.swapchain_views.drain(..) {
                self.device.destroy_image_view(v, None);
            }
            if self.swapchain != vk::SwapchainKHR::null() {
                self.swapchain_fn.destroy_swapchain(self.swapchain, None);
            }
            for s in self.render_done.drain(..) {
                self.device.destroy_semaphore(s, None);
            }
            for slot in &self.slots {
                self.device.destroy_semaphore(slot.acquire_semaphore, None);
                self.device.destroy_command_pool(slot.command_pool, None);
            }
            self.device.destroy_semaphore(self.timeline_semaphore, None);
            self.device.destroy_device(None);
            self.surface_fn.destroy_surface(self.surface, None);
            self.instance.destroy_instance(None);
        }
    }
}

// ------------------------------------------------------------------ barrier helpers

pub fn transition_image(
    device: &Device,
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
    let barrier = vk::ImageMemoryBarrier2::default()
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
        );
    let dep = vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&barrier));
    unsafe {
        device.cmd_pipeline_barrier2(cmd, &dep);
    }
}

/// Full-pipeline 2 barrier for general read/write hazards.
pub fn full_barrier(device: &Device, cmd: vk::CommandBuffer) {
    let barrier = vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE);
    let dep = vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&barrier));
    unsafe {
        device.cmd_pipeline_barrier2(cmd, &dep);
    }
}

pub fn create_desc_set_layout(
    device: &Device,
    bindings: &[(u32, vk::DescriptorType, vk::ShaderStageFlags)],
) -> Result<vk::DescriptorSetLayout> {
    let b: Vec<vk::DescriptorSetLayoutBinding> = bindings
        .iter()
        .map(|&(binding, ty, stage)| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(binding)
                .descriptor_type(ty)
                .descriptor_count(1)
                .stage_flags(stage)
        })
        .collect();
    let ci = vk::DescriptorSetLayoutCreateInfo::default().bindings(&b);
    Ok(unsafe { device.create_descriptor_set_layout(&ci, None)? })
}

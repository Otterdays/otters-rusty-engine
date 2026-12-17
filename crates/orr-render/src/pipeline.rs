//! Graphics pipeline construction for dynamic rendering (no VkRenderPass objects).

use anyhow::{anyhow, Result};
use ash::vk;
use orr_rhi::Gpu;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Blend {
    Opaque,
    Alpha,
    Additive,
    Premultiplied,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VertexLayout {
    None,
    Local2,
    Sub,
    Ui,
}

fn blend_state(kind: Blend) -> vk::PipelineColorBlendAttachmentState {
    let mask = vk::ColorComponentFlags::RGBA;
    match kind {
        Blend::Opaque => vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(false)
            .color_write_mask(mask),
        Blend::Alpha => vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .alpha_blend_op(vk::BlendOp::ADD)
            .color_write_mask(mask),
        Blend::Additive => vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::ONE)
            .dst_color_blend_factor(vk::BlendFactor::ONE)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE)
            .alpha_blend_op(vk::BlendOp::ADD)
            .color_write_mask(mask),
        Blend::Premultiplied => vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::ONE)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .alpha_blend_op(vk::BlendOp::ADD)
            .color_write_mask(mask),
    }
}

fn vertex_input(
    layout: VertexLayout,
) -> (
    Vec<vk::VertexInputBindingDescription>,
    Vec<vk::VertexInputAttributeDescription>,
) {
    match layout {
        VertexLayout::None => (Vec::new(), Vec::new()),
        VertexLayout::Local2 => (
            vec![vk::VertexInputBindingDescription {
                binding: 0,
                stride: 8,
                input_rate: vk::VertexInputRate::VERTEX,
            }],
            vec![vk::VertexInputAttributeDescription {
                location: 0,
                binding: 0,
                format: vk::Format::R32G32_SFLOAT,
                offset: 0,
            }],
        ),
        VertexLayout::Sub => (
            vec![vk::VertexInputBindingDescription {
                binding: 0,
                stride: 52,
                input_rate: vk::VertexInputRate::VERTEX,
            }],
            vec![
                vk::VertexInputAttributeDescription {
                    location: 0,
                    binding: 0,
                    format: vk::Format::R32G32B32_SFLOAT,
                    offset: 0,
                },
                vk::VertexInputAttributeDescription {
                    location: 1,
                    binding: 0,
                    format: vk::Format::R32G32B32_SFLOAT,
                    offset: 12,
                },
                vk::VertexInputAttributeDescription {
                    location: 2,
                    binding: 0,
                    format: vk::Format::R32G32B32_SFLOAT,
                    offset: 24,
                },
                vk::VertexInputAttributeDescription {
                    location: 3,
                    binding: 0,
                    format: vk::Format::R32G32B32A32_SFLOAT,
                    offset: 36,
                },
            ],
        ),
        VertexLayout::Ui => (
            vec![vk::VertexInputBindingDescription {
                binding: 0,
                stride: 32,
                input_rate: vk::VertexInputRate::VERTEX,
            }],
            vec![
                vk::VertexInputAttributeDescription {
                    location: 0,
                    binding: 0,
                    format: vk::Format::R32G32_SFLOAT,
                    offset: 0,
                },
                vk::VertexInputAttributeDescription {
                    location: 1,
                    binding: 0,
                    format: vk::Format::R32G32_SFLOAT,
                    offset: 8,
                },
                vk::VertexInputAttributeDescription {
                    location: 2,
                    binding: 0,
                    format: vk::Format::R32G32B32A32_SFLOAT,
                    offset: 16,
                },
            ],
        ),
    }
}

pub struct PipelineDesc<'a> {
    pub label: &'a str,
    pub layout: vk::PipelineLayout,
    pub vs: &'a [u8],
    pub fs: &'a [u8],
    pub color_format: vk::Format,
    pub depth_format: Option<vk::Format>,
    pub blend: Blend,
    pub vertices: VertexLayout,
    pub depth_test: bool,
    pub depth_write: bool,
}

/// Build one graphics pipeline (dynamic viewport + scissor, dynamic rendering).
pub fn create_gfx_pipeline(gpu: &Gpu, desc: &PipelineDesc<'_>) -> Result<vk::Pipeline> {
    unsafe {
        let device = &gpu.device;
        let vs_mod = gpu
            .create_shader_module(desc.vs)
            .map_err(|e| anyhow!("{}: vertex shader module: {e}", desc.label))?;
        let fs_mod = gpu
            .create_shader_module(desc.fs)
            .map_err(|e| anyhow!("{}: fragment shader module: {e}", desc.label))?;
        let entry = std::ffi::CStr::from_bytes_with_nul_unchecked(b"main\0");
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vs_mod)
                .name(entry),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(fs_mod)
                .name(entry),
        ];

        let (bindings, attrs) = vertex_input(desc.vertices);
        let vi = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&bindings)
            .vertex_attribute_descriptions(&attrs);
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST)
            .primitive_restart_enable(false);
        let vp = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let rs = vk::PipelineRasterizationStateCreateInfo::default()
            .depth_clamp_enable(false)
            .rasterizer_discard_enable(false)
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::CLOCKWISE)
            .depth_bias_enable(false)
            .line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1)
            .sample_shading_enable(false);
        let mut ds = vk::PipelineDepthStencilStateCreateInfo::default();
        if desc.depth_format.is_some() {
            ds = ds
                .depth_test_enable(desc.depth_test)
                .depth_write_enable(desc.depth_write)
                .depth_compare_op(vk::CompareOp::GREATER)
                .depth_bounds_test_enable(false)
                .stencil_test_enable(false);
        }
        let attachments = [blend_state(desc.blend)];
        let cb = vk::PipelineColorBlendStateCreateInfo::default()
            .logic_op_enable(false)
            .attachments(&attachments);
        let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dyn_state =
            vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

        let formats = [desc.color_format];
        let mut rendering = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(&formats)
            .depth_attachment_format(desc.depth_format.unwrap_or(vk::Format::UNDEFINED))
            .stencil_attachment_format(vk::Format::UNDEFINED);

        let ci = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .depth_stencil_state(&ds)
            .color_blend_state(&cb)
            .dynamic_state(&dyn_state)
            .layout(desc.layout)
            .push_next(&mut rendering);

        let res = device.create_graphics_pipelines(
            vk::PipelineCache::null(),
            std::slice::from_ref(&ci),
            None,
        );
        device.destroy_shader_module(vs_mod, None);
        device.destroy_shader_module(fs_mod, None);
        match res {
            Ok(pipelines) => Ok(pipelines[0]),
            Err((_, err)) => Err(anyhow!(
                "{}: vkCreateGraphicsPipelines failed: {err:?}",
                desc.label
            )),
        }
    }
}

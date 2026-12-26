//! Headless `wgpu` compute context shared by the Grade, Blur, Merge and
//! Transform nodes.
//!
//! Creating a [`GpuContext`] never creates a window or surface: it only asks
//! for a Vulkan adapter and device. Nodes keep an optional `Arc<GpuContext>`
//! so graph/core construction and unit tests remain independent of GPU setup.

use std::fmt;
use std::sync::mpsc;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};

use super::blur::compute_blur_mid_rect;
use super::clamp::ClampParams;
use super::color_correct::ColorCorrectParams;
use super::glow::GlowParams;
use super::grade::GradeParams;
use super::invert::InvertParams;
use super::merge::{sanitize_mix, MergeParams};
use super::transform::{prepare_transform, TransformParams};
use crate::core::image::{ImageDesc, ImageFormat, ProxyLevel};
use crate::core::rect::{RectD, RectI};

/// Errors returned by the headless GPU runtime.
#[derive(Debug)]
pub enum GpuError {
    NoAdapter(String),
    DeviceRequest(String),
    InvalidInput(String),
    Mapping(String),
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GpuError::NoAdapter(message) => write!(f, "no compatible wgpu adapter: {message}"),
            GpuError::DeviceRequest(message) => write!(f, "wgpu device request failed: {message}"),
            GpuError::InvalidInput(message) => write!(f, "invalid GPU dispatch input: {message}"),
            GpuError::Mapping(message) => write!(f, "GPU readback failed: {message}"),
        }
    }
}

impl std::error::Error for GpuError {}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GradeUniform {
    lift: [f32; 4],
    gamma: [f32; 4],
    gain: [f32; 4],
    multiply: [f32; 4],
    width: u32,
    height: u32,
    _pad: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BlurUniform {
    src_origin: [i32; 2],
    dst_origin: [i32; 2],
    src_size: [u32; 2],
    dst_size: [u32; 2],
    radius: i32,
    sigma: f32,
    _pad: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MergeUniform {
    mode: u32,
    has_mask: u32,
    mix_amount: f32,
    _pad0: f32,
    width: u32,
    height: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TransformUniform {
    src_origin: [i32; 2],
    dst_origin: [i32; 2],
    src_size: [u32; 2],
    dst_size: [u32; 2],
    center: [f32; 2],
    translate: [f32; 2],
    scale: [f32; 2],
    cos_sin: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ColorCorrectUniform {
    saturation: f32,
    contrast: f32,
    exposure: f32,
    temperature: f32,
    tint: f32,
    has_mask: u32,
    width: u32,
    height: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GlowUniform {
    src_origin: [i32; 2],
    dst_origin: [i32; 2],
    orig_origin: [i32; 2],
    src_size: [u32; 2],
    dst_size: [u32; 2],
    orig_size: [u32; 2],
    radius: i32,
    sigma: f32,
    threshold: f32,
    intensity: f32,
    mix_amount: f32,
    _pad: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InvertUniform {
    channels: u32,
    mix_amount: f32,
    width: u32,
    height: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ClampUniform {
    min: [f32; 4],
    max: [f32; 4],
    mix_amount: f32,
    width: u32,
    height: u32,
    _pad: u32,
}

const _: () = assert!(std::mem::size_of::<GradeUniform>() == 80);
const _: () = assert!(std::mem::size_of::<BlurUniform>() == 48);
const _: () = assert!(std::mem::size_of::<MergeUniform>() == 32);
const _: () = assert!(std::mem::size_of::<TransformUniform>() == 64);
const _: () = assert!(std::mem::size_of::<ColorCorrectUniform>() == 32);
const _: () = assert!(std::mem::size_of::<GlowUniform>() == 80);
const _: () = assert!(std::mem::size_of::<InvertUniform>() == 16);
const _: () = assert!(std::mem::size_of::<ClampUniform>() == 48);

/// A lazily usable headless compute device with Grade, Blur, Merge,
/// Transform, ColorCorrect, Glow, Invert and Clamp pipelines.
pub struct GpuContext {
    device: wgpu::Device,
    queue: wgpu::Queue,
    grade_layout: wgpu::BindGroupLayout,
    grade_pipeline: wgpu::ComputePipeline,
    blur_layout: wgpu::BindGroupLayout,
    blur_horizontal_pipeline: wgpu::ComputePipeline,
    blur_vertical_pipeline: wgpu::ComputePipeline,
    merge_layout: wgpu::BindGroupLayout,
    merge_pipeline: wgpu::ComputePipeline,
    transform_layout: wgpu::BindGroupLayout,
    transform_pipeline: wgpu::ComputePipeline,
    color_correct_layout: wgpu::BindGroupLayout,
    color_correct_pipeline: wgpu::ComputePipeline,
    glow_layout: wgpu::BindGroupLayout,
    glow_extract_pipeline: wgpu::ComputePipeline,
    glow_horizontal_pipeline: wgpu::ComputePipeline,
    glow_vertical_mix_pipeline: wgpu::ComputePipeline,
    invert_layout: wgpu::BindGroupLayout,
    invert_pipeline: wgpu::ComputePipeline,
    clamp_layout: wgpu::BindGroupLayout,
    clamp_pipeline: wgpu::ComputePipeline,
}

impl GpuContext {
    /// Create a headless Vulkan compute context and compile the shaders.
    pub fn new() -> Result<Self, GpuError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .map_err(|error| GpuError::NoAdapter(error.to_string()))?;

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("galan-node headless compute"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::Off,
        }))
        .map_err(|error| GpuError::DeviceRequest(error.to_string()))?;

        let storage_entry = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let uniform_entry = |binding: u32, size: u64| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(size),
            },
            count: None,
        };

        let grade_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("grade.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/grade.wgsl").into()),
        });
        let grade_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("grade bind group layout"),
            entries: &[
                uniform_entry(0, std::mem::size_of::<GradeUniform>() as u64),
                storage_entry(1, true),
                storage_entry(2, false),
            ],
        });
        let grade_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("grade pipeline layout"),
                bind_group_layouts: &[Some(&grade_layout)],
                immediate_size: 0,
            });
        let grade_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("grade compute pipeline"),
            layout: Some(&grade_pipeline_layout),
            module: &grade_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let blur_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("blur.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/blur.wgsl").into()),
        });
        let blur_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("blur bind group layout"),
            entries: &[
                uniform_entry(0, std::mem::size_of::<BlurUniform>() as u64),
                storage_entry(1, true),
                storage_entry(2, false),
            ],
        });
        let blur_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("blur pipeline layout"),
            bind_group_layouts: &[Some(&blur_layout)],
            immediate_size: 0,
        });
        let blur_horizontal_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("blur horizontal compute pipeline"),
                layout: Some(&blur_pipeline_layout),
                module: &blur_shader,
                entry_point: Some("blur_horizontal"),
                compilation_options: Default::default(),
                cache: None,
            });
        let blur_vertical_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("blur vertical compute pipeline"),
                layout: Some(&blur_pipeline_layout),
                module: &blur_shader,
                entry_point: Some("blur_vertical"),
                compilation_options: Default::default(),
                cache: None,
            });

        let merge_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("merge.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/merge.wgsl").into()),
        });
        let merge_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("merge bind group layout"),
            entries: &[
                uniform_entry(0, std::mem::size_of::<MergeUniform>() as u64),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
            ],
        });
        let merge_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("merge pipeline layout"),
                bind_group_layouts: &[Some(&merge_layout)],
                immediate_size: 0,
            });
        let merge_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("merge compute pipeline"),
            layout: Some(&merge_pipeline_layout),
            module: &merge_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let transform_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("transform.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/transform.wgsl").into()),
        });
        let transform_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("transform bind group layout"),
            entries: &[
                uniform_entry(0, std::mem::size_of::<TransformUniform>() as u64),
                storage_entry(1, true),
                storage_entry(2, false),
            ],
        });
        let transform_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("transform pipeline layout"),
                bind_group_layouts: &[Some(&transform_layout)],
                immediate_size: 0,
            });
        let transform_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("transform compute pipeline"),
            layout: Some(&transform_pipeline_layout),
            module: &transform_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let color_correct_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("color_correct.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/color_correct.wgsl").into()),
        });
        let color_correct_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("color_correct bind group layout"),
                entries: &[
                    uniform_entry(0, std::mem::size_of::<ColorCorrectUniform>() as u64),
                    storage_entry(1, true),
                    storage_entry(2, true),
                    storage_entry(3, false),
                ],
            });
        let color_correct_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("color_correct pipeline layout"),
                bind_group_layouts: &[Some(&color_correct_layout)],
                immediate_size: 0,
            });
        let color_correct_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("color_correct compute pipeline"),
                layout: Some(&color_correct_pipeline_layout),
                module: &color_correct_shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });

        let glow_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("glow.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/glow.wgsl").into()),
        });
        let glow_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("glow bind group layout"),
            entries: &[
                uniform_entry(0, std::mem::size_of::<GlowUniform>() as u64),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
            ],
        });
        let glow_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("glow pipeline layout"),
            bind_group_layouts: &[Some(&glow_layout)],
            immediate_size: 0,
        });
        let glow_extract_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("glow extract compute pipeline"),
                layout: Some(&glow_pipeline_layout),
                module: &glow_shader,
                entry_point: Some("extract_highlights"),
                compilation_options: Default::default(),
                cache: None,
            });
        let glow_horizontal_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("glow horizontal compute pipeline"),
                layout: Some(&glow_pipeline_layout),
                module: &glow_shader,
                entry_point: Some("blur_horizontal"),
                compilation_options: Default::default(),
                cache: None,
            });
        let glow_vertical_mix_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("glow vertical mix compute pipeline"),
                layout: Some(&glow_pipeline_layout),
                module: &glow_shader,
                entry_point: Some("blur_vertical_mix"),
                compilation_options: Default::default(),
                cache: None,
            });

        let invert_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("invert.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/invert.wgsl").into()),
        });
        let invert_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("invert bind group layout"),
            entries: &[
                uniform_entry(0, std::mem::size_of::<InvertUniform>() as u64),
                storage_entry(1, true),
                storage_entry(2, false),
            ],
        });
        let invert_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("invert pipeline layout"),
                bind_group_layouts: &[Some(&invert_layout)],
                immediate_size: 0,
            });
        let invert_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("invert compute pipeline"),
            layout: Some(&invert_pipeline_layout),
            module: &invert_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let clamp_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("clamp.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/clamp.wgsl").into()),
        });
        let clamp_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("clamp bind group layout"),
            entries: &[
                uniform_entry(0, std::mem::size_of::<ClampUniform>() as u64),
                storage_entry(1, true),
                storage_entry(2, false),
            ],
        });
        let clamp_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("clamp pipeline layout"),
                bind_group_layouts: &[Some(&clamp_layout)],
                immediate_size: 0,
            });
        let clamp_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("clamp compute pipeline"),
            layout: Some(&clamp_pipeline_layout),
            module: &clamp_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        Ok(Self {
            device,
            queue,
            grade_layout,
            grade_pipeline,
            blur_layout,
            blur_horizontal_pipeline,
            blur_vertical_pipeline,
            merge_layout,
            merge_pipeline,
            transform_layout,
            transform_pipeline,
            color_correct_layout,
            color_correct_pipeline,
            glow_layout,
            glow_extract_pipeline,
            glow_horizontal_pipeline,
            glow_vertical_mix_pipeline,
            invert_layout,
            invert_pipeline,
            clamp_layout,
            clamp_pipeline,
        })
    }

    /// Convenience wrapper returning a shareable context.
    pub fn new_shared() -> Result<Arc<Self>, GpuError> {
        Ok(Arc::new(Self::new()?))
    }

    /// Run the linear RGBA32F Grade compute shader and read back the tile.
    pub fn grade(
        &self,
        input: &[u8],
        desc: ImageDesc,
        params: GradeParams,
    ) -> Result<Vec<u8>, GpuError> {
        if desc.format != ImageFormat::Rgba32Float {
            return Err(GpuError::InvalidInput(
                "grade expects RGBA32F tiles".to_string(),
            ));
        }
        if desc.is_empty() {
            return Ok(Vec::new());
        }

        let byte_len = u64::from(desc.width) * u64::from(desc.height) * 16;
        if (input.len() as u64) < byte_len {
            return Err(GpuError::InvalidInput(format!(
                "grade input has {} bytes, expected {byte_len}",
                input.len()
            )));
        }
        self.check_storage_size(byte_len, "grade tile")?;

        let uniform = GradeUniform {
            lift: params.lift,
            gamma: params.gamma,
            gain: params.gain,
            multiply: params.multiply,
            width: desc.width,
            height: desc.height,
            _pad: [0, 0],
        };
        let uniform_buffer = self.uniform_buffer("grade params", bytemuck::bytes_of(&uniform));
        let input_buffer = self.storage_input_buffer("grade input", &input[..byte_len as usize]);
        let output_buffer = self.storage_output_buffer("grade output", byte_len);

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("grade bind group"),
            layout: &self.grade_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: input_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: output_buffer.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("grade encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("grade pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.grade_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(desc.width.div_ceil(8), desc.height.div_ceil(8), 1);
        }

        self.finish_and_read(encoder, &output_buffer, byte_len)
    }

    /// Run the two-pass separable Gaussian blur and read back the output tile.
    ///
    /// `input_rect`/`input_desc` describe the (already RoI-expanded) source
    /// tile. `output_rect`/`output_desc` describe the requested output tile.
    /// The horizontal pass writes an intermediate covering the output RoI
    /// expanded vertically by `radius`; the vertical pass collapses it to the
    /// output RoI without sampling outside the supplied source tile.
    #[allow(clippy::too_many_arguments)]
    pub fn blur(
        &self,
        input: &[u8],
        input_rect: RectI,
        input_desc: ImageDesc,
        output_rect: RectI,
        output_desc: ImageDesc,
        radius: i32,
        sigma: f32,
    ) -> Result<Vec<u8>, GpuError> {
        if input_desc.format != ImageFormat::Rgba32Float
            || output_desc.format != ImageFormat::Rgba32Float
        {
            return Err(GpuError::InvalidInput(
                "blur expects RGBA32F tiles".to_string(),
            ));
        }
        if radius < 0 {
            return Err(GpuError::InvalidInput(format!(
                "blur radius must be non-negative, got {radius}"
            )));
        }
        if input_desc.width as i32 != input_rect.width()
            || input_desc.height as i32 != input_rect.height()
        {
            return Err(GpuError::InvalidInput(
                "blur source descriptor does not match source rect".to_string(),
            ));
        }
        if output_desc.width as i32 != output_rect.width()
            || output_desc.height as i32 != output_rect.height()
        {
            return Err(GpuError::InvalidInput(
                "blur output descriptor does not match output rect".to_string(),
            ));
        }
        if output_desc.is_empty() {
            return Ok(Vec::new());
        }

        let input_len = u64::from(input_desc.width) * u64::from(input_desc.height) * 16;
        if (input.len() as u64) < input_len {
            return Err(GpuError::InvalidInput(format!(
                "blur input has {} bytes, expected {input_len}",
                input.len()
            )));
        }
        let output_len = u64::from(output_desc.width) * u64::from(output_desc.height) * 16;
        // The horizontal intermediate spans the output rect expanded vertically
        // by radius, clipped to the rows supplied by the source tile. Rows
        // outside the source tile must not be treated as valid zero samples by
        // the vertical pass.
        let expanded_top = i64::from(output_rect.y) - i64::from(radius);
        let expanded_bottom =
            i64::from(output_rect.y) + i64::from(output_desc.height) + i64::from(radius);
        let source_top = i64::from(input_rect.y);
        let source_bottom = source_top + i64::from(input_rect.height());
        let mid_top = expanded_top.max(source_top);
        let mid_bottom = expanded_bottom.min(source_bottom);
        if mid_bottom <= mid_top {
            return Ok(vec![0u8; output_desc.byte_size()]);
        }
        let mid_top_i32 = i32::try_from(mid_top).map_err(|_| {
            GpuError::InvalidInput("blur intermediate origin out of range".to_string())
        })?;
        let mid_height = u32::try_from(mid_bottom - mid_top)
            .map_err(|_| GpuError::InvalidInput("blur intermediate height overflow".to_string()))?;
        let mid_len = u64::from(output_desc.width) * u64::from(mid_height) * 16;
        self.check_storage_size(input_len.max(mid_len).max(output_len), "blur tile")?;

        let mid_rect = RectI::new(
            output_rect.x,
            mid_top_i32,
            output_desc.width as i32,
            mid_height as i32,
        );

        let input_buffer = self.storage_input_buffer("blur input", &input[..input_len as usize]);
        let mid_buffer = self.storage_output_buffer("blur intermediate", mid_len);
        let output_buffer = self.storage_output_buffer("blur output", output_len);

        let horizontal_uniform = BlurUniform {
            src_origin: [input_rect.x, input_rect.y],
            dst_origin: [mid_rect.x, mid_rect.y],
            src_size: [input_desc.width, input_desc.height],
            dst_size: [output_desc.width, mid_height],
            radius,
            sigma,
            _pad: [0.0; 2],
        };
        let vertical_uniform = BlurUniform {
            src_origin: [mid_rect.x, mid_rect.y],
            dst_origin: [output_rect.x, output_rect.y],
            src_size: [output_desc.width, mid_height],
            dst_size: [output_desc.width, output_desc.height],
            radius,
            sigma,
            _pad: [0.0; 2],
        };
        let horizontal_params = self.uniform_buffer(
            "blur horizontal params",
            bytemuck::bytes_of(&horizontal_uniform),
        );
        let vertical_params = self.uniform_buffer(
            "blur vertical params",
            bytemuck::bytes_of(&vertical_uniform),
        );

        let horizontal_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("blur horizontal bind group"),
            layout: &self.blur_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: horizontal_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: input_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: mid_buffer.as_entire_binding(),
                },
            ],
        });
        let vertical_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("blur vertical bind group"),
            layout: &self.blur_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: vertical_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: mid_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: output_buffer.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("blur encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("blur horizontal pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.blur_horizontal_pipeline);
            pass.set_bind_group(0, &horizontal_bind_group, &[]);
            pass.dispatch_workgroups(output_desc.width.div_ceil(8), mid_height.div_ceil(8), 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("blur vertical pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.blur_vertical_pipeline);
            pass.set_bind_group(0, &vertical_bind_group, &[]);
            pass.dispatch_workgroups(
                output_desc.width.div_ceil(8),
                output_desc.height.div_ceil(8),
                1,
            );
        }

        self.finish_and_read(encoder, &output_buffer, output_len)
    }

    /// Run the linear RGBA32F Merge compute shader and read back the tile.
    pub fn merge(
        &self,
        background: &[u8],
        foreground: &[u8],
        mask: Option<&[u8]>,
        desc: ImageDesc,
        params: MergeParams,
    ) -> Result<Vec<u8>, GpuError> {
        if desc.format != ImageFormat::Rgba32Float {
            return Err(GpuError::InvalidInput(
                "merge expects RGBA32F tiles".to_string(),
            ));
        }
        if desc.is_empty() {
            return Ok(Vec::new());
        }
        let byte_len = u64::from(desc.width) * u64::from(desc.height) * 16;
        let byte_len_usize = byte_len as usize;
        if background.len() < byte_len_usize {
            return Err(GpuError::InvalidInput(format!(
                "merge background has {} bytes, expected {byte_len}",
                background.len()
            )));
        }
        if foreground.len() < byte_len_usize {
            return Err(GpuError::InvalidInput(format!(
                "merge foreground has {} bytes, expected {byte_len}",
                foreground.len()
            )));
        }
        if let Some(mask) = mask {
            if mask.len() < byte_len_usize {
                return Err(GpuError::InvalidInput(format!(
                    "merge mask has {} bytes, expected {byte_len}",
                    mask.len()
                )));
            }
        }
        self.check_storage_size(byte_len, "merge tile")?;

        let uniform = MergeUniform {
            mode: params.mode.as_u32(),
            has_mask: u32::from(mask.is_some()),
            mix_amount: sanitize_mix(params.mix),
            _pad0: 0.0,
            width: desc.width,
            height: desc.height,
            _pad1: 0,
            _pad2: 0,
        };
        let uniform_buffer = self.uniform_buffer("merge params", bytemuck::bytes_of(&uniform));
        let background_buffer =
            self.storage_input_buffer("merge background", &background[..byte_len_usize]);
        let foreground_buffer =
            self.storage_input_buffer("merge foreground", &foreground[..byte_len_usize]);
        let mask_buffer =
            mask.map(|bytes| self.storage_input_buffer("merge mask", &bytes[..byte_len_usize]));
        let output_buffer = self.storage_output_buffer("merge output", byte_len);

        let mask_resource = mask_buffer
            .as_ref()
            .unwrap_or(&background_buffer)
            .as_entire_binding();
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("merge bind group"),
            layout: &self.merge_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: background_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: foreground_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: mask_resource,
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: output_buffer.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("merge encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("merge pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.merge_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(desc.width.div_ceil(8), desc.height.div_ceil(8), 1);
        }

        self.finish_and_read(encoder, &output_buffer, byte_len)
    }

    /// Run the 2D Transform compute shader and read back the output tile.
    #[allow(clippy::too_many_arguments)]
    pub fn transform(
        &self,
        input: &[u8],
        input_rect: RectI,
        input_desc: ImageDesc,
        output_rect: RectI,
        output_desc: ImageDesc,
        rod: RectD,
        params: TransformParams,
        proxy: ProxyLevel,
    ) -> Result<Vec<u8>, GpuError> {
        if input_desc.format != ImageFormat::Rgba32Float
            || output_desc.format != ImageFormat::Rgba32Float
        {
            return Err(GpuError::InvalidInput(
                "transform expects RGBA32F tiles".to_string(),
            ));
        }
        if input_desc.width as i32 != input_rect.width()
            || input_desc.height as i32 != input_rect.height()
        {
            return Err(GpuError::InvalidInput(
                "transform source descriptor does not match source rect".to_string(),
            ));
        }
        if output_desc.width as i32 != output_rect.width()
            || output_desc.height as i32 != output_rect.height()
        {
            return Err(GpuError::InvalidInput(
                "transform output descriptor does not match output rect".to_string(),
            ));
        }
        if output_desc.is_empty() {
            return Ok(Vec::new());
        }
        let input_len = u64::from(input_desc.width) * u64::from(input_desc.height) * 16;
        let input_len_usize = input_len as usize;
        if input.len() < input_len_usize {
            return Err(GpuError::InvalidInput(format!(
                "transform input has {} bytes, expected {input_len}",
                input.len()
            )));
        }
        let output_len = u64::from(output_desc.width) * u64::from(output_desc.height) * 16;
        self.check_storage_size(input_len.max(output_len), "transform tile")?;

        let prepared = prepare_transform(rod, params, proxy);
        let uniform = TransformUniform {
            src_origin: [input_rect.x, input_rect.y],
            dst_origin: [output_rect.x, output_rect.y],
            src_size: [input_desc.width, input_desc.height],
            dst_size: [output_desc.width, output_desc.height],
            center: prepared.center,
            translate: prepared.translate,
            scale: prepared.scale,
            cos_sin: [prepared.cos, prepared.sin],
        };
        let uniform_buffer = self.uniform_buffer("transform params", bytemuck::bytes_of(&uniform));
        let input_buffer = self.storage_input_buffer("transform input", &input[..input_len_usize]);
        let output_buffer = self.storage_output_buffer("transform output", output_len);

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("transform bind group"),
            layout: &self.transform_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: input_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: output_buffer.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("transform encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("transform pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.transform_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(
                output_desc.width.div_ceil(8),
                output_desc.height.div_ceil(8),
                1,
            );
        }

        self.finish_and_read(encoder, &output_buffer, output_len)
    }

    /// Run the linear RGBA32F ColorCorrect compute shader and read back the tile.
    pub fn color_correct(
        &self,
        input: &[u8],
        mask: Option<&[u8]>,
        desc: ImageDesc,
        params: ColorCorrectParams,
    ) -> Result<Vec<u8>, GpuError> {
        if desc.format != ImageFormat::Rgba32Float {
            return Err(GpuError::InvalidInput(
                "color_correct expects RGBA32F tiles".to_string(),
            ));
        }
        if desc.is_empty() {
            return Ok(Vec::new());
        }
        let byte_len = u64::from(desc.width) * u64::from(desc.height) * 16;
        let byte_len_usize = byte_len as usize;
        if input.len() < byte_len_usize {
            return Err(GpuError::InvalidInput(format!(
                "color_correct input has {} bytes, expected {byte_len}",
                input.len()
            )));
        }
        if let Some(mask) = mask {
            if mask.len() < byte_len_usize {
                return Err(GpuError::InvalidInput(format!(
                    "color_correct mask has {} bytes, expected {byte_len}",
                    mask.len()
                )));
            }
        }
        self.check_storage_size(byte_len, "color_correct tile")?;

        let params = params.sanitized();
        let uniform = ColorCorrectUniform {
            saturation: params.saturation,
            contrast: params.contrast,
            exposure: params.exposure,
            temperature: params.temperature,
            tint: params.tint,
            has_mask: u32::from(mask.is_some()),
            width: desc.width,
            height: desc.height,
        };
        let uniform_buffer =
            self.uniform_buffer("color_correct params", bytemuck::bytes_of(&uniform));
        let input_buffer =
            self.storage_input_buffer("color_correct input", &input[..byte_len_usize]);
        let mask_buffer = mask
            .map(|bytes| self.storage_input_buffer("color_correct mask", &bytes[..byte_len_usize]));
        let output_buffer = self.storage_output_buffer("color_correct output", byte_len);

        let mask_resource = mask_buffer
            .as_ref()
            .unwrap_or(&input_buffer)
            .as_entire_binding();
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("color_correct bind group"),
            layout: &self.color_correct_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: input_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: mask_resource,
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: output_buffer.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("color_correct encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("color_correct pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.color_correct_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(desc.width.div_ceil(8), desc.height.div_ceil(8), 1);
        }

        self.finish_and_read(encoder, &output_buffer, byte_len)
    }

    /// Run the three-pass linear RGBA32F Glow compute shader and read back the tile.
    #[allow(clippy::too_many_arguments)]
    pub fn glow(
        &self,
        input: &[u8],
        input_rect: RectI,
        input_desc: ImageDesc,
        output_rect: RectI,
        output_desc: ImageDesc,
        radius: i32,
        sigma: f32,
        params: GlowParams,
    ) -> Result<Vec<u8>, GpuError> {
        if input_desc.format != ImageFormat::Rgba32Float
            || output_desc.format != ImageFormat::Rgba32Float
        {
            return Err(GpuError::InvalidInput(
                "glow expects RGBA32F tiles".to_string(),
            ));
        }
        if radius < 0 {
            return Err(GpuError::InvalidInput(format!(
                "glow radius must be non-negative, got {radius}"
            )));
        }
        if input_desc.width as i32 != input_rect.width()
            || input_desc.height as i32 != input_rect.height()
        {
            return Err(GpuError::InvalidInput(
                "glow source descriptor does not match source rect".to_string(),
            ));
        }
        if output_desc.width as i32 != output_rect.width()
            || output_desc.height as i32 != output_rect.height()
        {
            return Err(GpuError::InvalidInput(
                "glow output descriptor does not match output rect".to_string(),
            ));
        }
        if output_desc.is_empty() {
            return Ok(Vec::new());
        }

        let input_len = u64::from(input_desc.width) * u64::from(input_desc.height) * 16;
        if (input.len() as u64) < input_len {
            return Err(GpuError::InvalidInput(format!(
                "glow input has {} bytes, expected {input_len}",
                input.len()
            )));
        }
        let Some((mid_rect, mid_height)) =
            compute_blur_mid_rect(input_rect, output_rect, output_desc, radius)
        else {
            return Ok(vec![0u8; output_desc.byte_size()]);
        };
        let mid_len = u64::from(output_desc.width) * u64::from(mid_height) * 16;
        let output_len = u64::from(output_desc.width) * u64::from(output_desc.height) * 16;
        self.check_storage_size(input_len.max(mid_len).max(output_len), "glow tile")?;

        let params = params.sanitized();
        let input_buffer = self.storage_input_buffer("glow input", &input[..input_len as usize]);
        let extracted_buffer = self.storage_rw_buffer("glow extracted", input_len);
        let mid_buffer = self.storage_rw_buffer("glow intermediate", mid_len);
        let output_buffer = self.storage_output_buffer("glow output", output_len);

        let make_uniform = |src_origin, dst_origin, src_size, dst_size| GlowUniform {
            src_origin,
            dst_origin,
            orig_origin: [input_rect.x, input_rect.y],
            src_size,
            dst_size,
            orig_size: [input_desc.width, input_desc.height],
            radius,
            sigma,
            threshold: params.threshold,
            intensity: params.intensity,
            mix_amount: params.mix,
            _pad: [0.0; 3],
        };

        let extract_uniform = make_uniform(
            [input_rect.x, input_rect.y],
            [input_rect.x, input_rect.y],
            [input_desc.width, input_desc.height],
            [input_desc.width, input_desc.height],
        );
        let horizontal_uniform = make_uniform(
            [input_rect.x, input_rect.y],
            [mid_rect.x, mid_rect.y],
            [input_desc.width, input_desc.height],
            [output_desc.width, mid_height],
        );
        let vertical_uniform = make_uniform(
            [mid_rect.x, mid_rect.y],
            [output_rect.x, output_rect.y],
            [output_desc.width, mid_height],
            [output_desc.width, output_desc.height],
        );

        let extract_params =
            self.uniform_buffer("glow extract params", bytemuck::bytes_of(&extract_uniform));
        let horizontal_params = self.uniform_buffer(
            "glow horizontal params",
            bytemuck::bytes_of(&horizontal_uniform),
        );
        let vertical_params = self.uniform_buffer(
            "glow vertical params",
            bytemuck::bytes_of(&vertical_uniform),
        );

        let make_bind_group = |label,
                               uniform_buf: &wgpu::Buffer,
                               src_buf: &wgpu::Buffer,
                               orig_buf: &wgpu::Buffer,
                               dst_buf: &wgpu::Buffer| {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &self.glow_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: src_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: orig_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: dst_buf.as_entire_binding(),
                    },
                ],
            })
        };

        let extract_bg = make_bind_group(
            "glow extract bind group",
            &extract_params,
            &input_buffer,
            &input_buffer,
            &extracted_buffer,
        );
        let horizontal_bg = make_bind_group(
            "glow horizontal bind group",
            &horizontal_params,
            &extracted_buffer,
            &input_buffer,
            &mid_buffer,
        );
        let vertical_bg = make_bind_group(
            "glow vertical bind group",
            &vertical_params,
            &mid_buffer,
            &input_buffer,
            &output_buffer,
        );

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("glow encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("glow extract pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.glow_extract_pipeline);
            pass.set_bind_group(0, &extract_bg, &[]);
            pass.dispatch_workgroups(
                input_desc.width.div_ceil(8),
                input_desc.height.div_ceil(8),
                1,
            );
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("glow horizontal pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.glow_horizontal_pipeline);
            pass.set_bind_group(0, &horizontal_bg, &[]);
            pass.dispatch_workgroups(output_desc.width.div_ceil(8), mid_height.div_ceil(8), 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("glow vertical mix pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.glow_vertical_mix_pipeline);
            pass.set_bind_group(0, &vertical_bg, &[]);
            pass.dispatch_workgroups(
                output_desc.width.div_ceil(8),
                output_desc.height.div_ceil(8),
                1,
            );
        }

        self.finish_and_read(encoder, &output_buffer, output_len)
    }

    /// Run the linear RGBA32F Invert compute shader and read back the tile.
    pub fn invert(
        &self,
        input: &[u8],
        desc: ImageDesc,
        params: InvertParams,
    ) -> Result<Vec<u8>, GpuError> {
        if desc.format != ImageFormat::Rgba32Float {
            return Err(GpuError::InvalidInput(
                "invert expects RGBA32F tiles".to_string(),
            ));
        }
        if desc.is_empty() {
            return Ok(Vec::new());
        }
        let byte_len = u64::from(desc.width) * u64::from(desc.height) * 16;
        let byte_len_usize = byte_len as usize;
        if input.len() < byte_len_usize {
            return Err(GpuError::InvalidInput(format!(
                "invert input has {} bytes, expected {byte_len}",
                input.len()
            )));
        }
        self.check_storage_size(byte_len, "invert tile")?;

        let params = params.sanitized();
        let uniform = InvertUniform {
            channels: params.channels.as_u32(),
            mix_amount: params.mix,
            width: desc.width,
            height: desc.height,
        };
        let uniform_buffer = self.uniform_buffer("invert params", bytemuck::bytes_of(&uniform));
        let input_buffer = self.storage_input_buffer("invert input", &input[..byte_len_usize]);
        let output_buffer = self.storage_output_buffer("invert output", byte_len);

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("invert bind group"),
            layout: &self.invert_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: input_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: output_buffer.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("invert encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("invert pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.invert_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(desc.width.div_ceil(8), desc.height.div_ceil(8), 1);
        }

        self.finish_and_read(encoder, &output_buffer, byte_len)
    }

    /// Run the linear RGBA32F Clamp compute shader and read back the tile.
    pub fn clamp(
        &self,
        input: &[u8],
        desc: ImageDesc,
        params: ClampParams,
    ) -> Result<Vec<u8>, GpuError> {
        if desc.format != ImageFormat::Rgba32Float {
            return Err(GpuError::InvalidInput(
                "clamp expects RGBA32F tiles".to_string(),
            ));
        }
        if desc.is_empty() {
            return Ok(Vec::new());
        }
        let byte_len = u64::from(desc.width) * u64::from(desc.height) * 16;
        let byte_len_usize = byte_len as usize;
        if input.len() < byte_len_usize {
            return Err(GpuError::InvalidInput(format!(
                "clamp input has {} bytes, expected {byte_len}",
                input.len()
            )));
        }
        self.check_storage_size(byte_len, "clamp tile")?;

        let params = params.sanitized();
        let uniform = ClampUniform {
            min: params.min,
            max: params.max,
            mix_amount: params.mix,
            width: desc.width,
            height: desc.height,
            _pad: 0,
        };
        let uniform_buffer = self.uniform_buffer("clamp params", bytemuck::bytes_of(&uniform));
        let input_buffer = self.storage_input_buffer("clamp input", &input[..byte_len_usize]);
        let output_buffer = self.storage_output_buffer("clamp output", byte_len);

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("clamp bind group"),
            layout: &self.clamp_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: input_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: output_buffer.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("clamp encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("clamp pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.clamp_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(desc.width.div_ceil(8), desc.height.div_ceil(8), 1);
        }

        self.finish_and_read(encoder, &output_buffer, byte_len)
    }

    fn check_storage_size(&self, byte_len: u64, label: &str) -> Result<(), GpuError> {
        let limit = u64::from(self.device.limits().max_storage_buffer_binding_size);
        if byte_len > limit {
            return Err(GpuError::InvalidInput(format!(
                "{label} needs {byte_len} bytes, device storage binding limit is {limit}"
            )));
        }
        Ok(())
    }

    fn uniform_buffer(&self, label: &str, data: &[u8]) -> wgpu::Buffer {
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: data.len() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&buffer, 0, data);
        buffer
    }

    fn storage_input_buffer(&self, label: &str, data: &[u8]) -> wgpu::Buffer {
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: data.len() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&buffer, 0, data);
        buffer
    }

    fn storage_rw_buffer(&self, label: &str, byte_len: u64) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: byte_len,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        })
    }

    fn storage_output_buffer(&self, label: &str, byte_len: u64) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: byte_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    fn finish_and_read(
        &self,
        encoder: wgpu::CommandEncoder,
        source: &wgpu::Buffer,
        byte_len: u64,
    ) -> Result<Vec<u8>, GpuError> {
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("compute readback staging"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = encoder;
        encoder.copy_buffer_to_buffer(source, 0, &staging, 0, byte_len);
        let _submission = self.queue.submit(Some(encoder.finish()));

        let (sender, receiver) = mpsc::channel();
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|error| GpuError::Mapping(format!("device poll failed: {error}")))?;
        let callback = receiver
            .recv()
            .map_err(|error| GpuError::Mapping(format!("map callback dropped: {error}")))?;
        callback.map_err(|error| GpuError::Mapping(format!("map failed: {error}")))?;

        let bytes = {
            let view = staging
                .slice(..)
                .get_mapped_range()
                .map_err(|error| GpuError::Mapping(format!("mapped range failed: {error}")))?;
            view.to_vec()
        };
        staging.unmap();
        Ok(bytes)
    }
}

/// Convenience helper converting a tile descriptor into the byte length of a
/// tightly packed RGBA32F buffer, checked for overflow.
pub fn tile_byte_len(desc: ImageDesc) -> Option<u64> {
    if desc.format != ImageFormat::Rgba32Float {
        return None;
    }
    u64::from(desc.width)
        .checked_mul(u64::from(desc.height))?
        .checked_mul(16)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::image::TileData;
    use crate::graph::{EvalContext, Node, NodeId};
    use crate::nodes::blur::blur_bytes_cpu;
    use crate::nodes::clamp::{clamp_bytes_cpu, ClampNode, ClampParams};
    use crate::nodes::color_correct::{
        color_correct_bytes_cpu, ColorCorrectNode, ColorCorrectParams,
    };
    use crate::nodes::glow::{glow_bytes_cpu, GlowNode, GlowParams};
    use crate::nodes::grade::grade_bytes_cpu;
    use crate::nodes::invert::{invert_bytes_cpu, InvertChannels, InvertNode, InvertParams};
    use crate::nodes::merge::{merge_bytes_cpu, BlendMode, MergeParams};
    use crate::nodes::transform::{transform_bytes_cpu, TransformParams};

    fn to_vec4(bytes: &[u8]) -> Vec<[f32; 4]> {
        bytes
            .chunks_exact(16)
            .map(|chunk| {
                [
                    f32::from_le_bytes(chunk[0..4].try_into().unwrap()),
                    f32::from_le_bytes(chunk[4..8].try_into().unwrap()),
                    f32::from_le_bytes(chunk[8..12].try_into().unwrap()),
                    f32::from_le_bytes(chunk[12..16].try_into().unwrap()),
                ]
            })
            .collect()
    }

    fn assert_close(actual: &[u8], expected: &[u8], tolerance: f32) {
        assert_eq!(actual.len(), expected.len());
        for (index, (a, e)) in to_vec4(actual).iter().zip(to_vec4(expected)).enumerate() {
            for channel in 0..4 {
                assert!(
                    (a[channel] - e[channel]).abs() <= tolerance,
                    "pixel {index} channel {channel}: gpu={} cpu={}",
                    a[channel],
                    e[channel]
                );
            }
        }
    }

    #[test]
    fn gpu_pipelines_match_cpu_when_headless_adapter_is_available() {
        let gpu = match GpuContext::new() {
            Ok(gpu) => gpu,
            Err(error) => {
                eprintln!("skipping GPU pipeline test: {error}");
                return;
            }
        };

        let params = GradeParams {
            lift: [0.02, 0.0, -0.01, 0.0],
            gamma: [1.8, 1.0, 2.2, 1.0],
            gain: [1.2, 0.8, 1.0, 1.0],
            multiply: [0.9, 1.1, 0.7, 1.0],
        };
        let grade_desc = ImageDesc::new(8, 6, ImageFormat::Rgba32Float);
        let mut grade_input = Vec::new();
        for index in 0..(8 * 6) {
            let pixel = [
                (index % 8) as f32 / 8.0,
                (index / 8) as f32 / 6.0,
                ((index * 7) % 11) as f32 / 11.0,
                1.0,
            ];
            crate::nodes::append_pixel(&mut grade_input, pixel);
        }
        let gpu_grade = gpu
            .grade(&grade_input, grade_desc, params)
            .expect("gpu grade");
        let cpu_grade = grade_bytes_cpu(&grade_input, grade_desc, params);
        assert_close(&gpu_grade, &cpu_grade, 2e-4);

        let input_rect = RectI::new(1, 1, 9, 8);
        let output_rect = RectI::new(3, 3, 5, 4);
        let input_desc = ImageDesc::new(9, 8, ImageFormat::Rgba32Float);
        let output_desc = ImageDesc::new(5, 4, ImageFormat::Rgba32Float);
        let mut blur_input = Vec::new();
        for y in 0..8 {
            for x in 0..9 {
                let pixel = [(x as f32 + 1.0) / 10.0, (y as f32 + 1.0) / 9.0, 0.6, 1.0];
                crate::nodes::append_pixel(&mut blur_input, pixel);
            }
        }
        let gpu_blur = gpu
            .blur(
                &blur_input,
                input_rect,
                input_desc,
                output_rect,
                output_desc,
                2,
                1.0,
            )
            .expect("gpu blur");
        let cpu_blur = blur_bytes_cpu(
            &blur_input,
            input_rect,
            input_desc,
            output_rect,
            output_desc,
            2,
            1.0,
        );
        assert_close(&gpu_blur, &cpu_blur, 2e-4);

        // Merge: every blend mode with and without an optional mask.
        let merge_desc = ImageDesc::new(8, 6, ImageFormat::Rgba32Float);
        let mut merge_background = Vec::new();
        let mut merge_foreground = Vec::new();
        let mut merge_mask = Vec::new();
        for index in 0..(8 * 6) {
            let bg = [
                (index % 8) as f32 / 7.0,
                (index / 8) as f32 / 5.0,
                0.2 + 0.1 * (index % 3) as f32,
                0.35 + 0.1 * (index % 4) as f32,
            ];
            let fg = [
                0.9 - 0.05 * (index % 7) as f32,
                0.15 + 0.12 * (index % 5) as f32,
                (index % 4) as f32 / 4.0,
                0.25 + 0.2 * (index % 3) as f32,
            ];
            let mask = [
                0.1 + 0.08 * (index % 6) as f32,
                0.2 + 0.05 * (index % 4) as f32,
                0.3,
                0.4 + 0.15 * (index % 3) as f32,
            ];
            crate::nodes::append_pixel(&mut merge_background, bg);
            crate::nodes::append_pixel(&mut merge_foreground, fg);
            crate::nodes::append_pixel(&mut merge_mask, mask);
        }
        for mode in BlendMode::ALL {
            let params = MergeParams { mode, mix: 0.72 };
            let gpu_merge = gpu
                .merge(
                    &merge_background,
                    &merge_foreground,
                    Some(&merge_mask),
                    merge_desc,
                    params,
                )
                .expect("gpu merge with mask");
            let cpu_merge = merge_bytes_cpu(
                &merge_background,
                &merge_foreground,
                Some(&merge_mask),
                merge_desc,
                params,
            );
            assert_close(&gpu_merge, &cpu_merge, 3e-4);

            let gpu_merge_no_mask = gpu
                .merge(
                    &merge_background,
                    &merge_foreground,
                    None,
                    merge_desc,
                    params,
                )
                .expect("gpu merge without mask");
            let cpu_merge_no_mask = merge_bytes_cpu(
                &merge_background,
                &merge_foreground,
                None,
                merge_desc,
                params,
            );
            assert_close(&gpu_merge_no_mask, &cpu_merge_no_mask, 3e-4);
        }

        // Transform: translate, rotate and non-uniform scale in one pass.
        let transform_input_rect = RectI::new(1, 1, 9, 8);
        let transform_output_rect = RectI::new(2, 2, 6, 5);
        let transform_input_desc = ImageDesc::new(9, 8, ImageFormat::Rgba32Float);
        let transform_output_desc = ImageDesc::new(6, 5, ImageFormat::Rgba32Float);
        let mut transform_input = Vec::new();
        for y in 0..8 {
            for x in 0..9 {
                let pixel = [
                    (x as f32 + 0.5) / 9.0,
                    (y as f32 + 0.5) / 8.0,
                    ((x + y) % 5) as f32 / 4.0,
                    0.4 + 0.05 * ((x + 2 * y) % 9) as f32,
                ];
                crate::nodes::append_pixel(&mut transform_input, pixel);
            }
        }
        let transform_params = TransformParams {
            translate: [1.25, -0.5],
            rotate: 17.0,
            scale: [1.4, 0.8],
        };
        let transform_rod = transform_input_rect.to_d();
        let gpu_transform = gpu
            .transform(
                &transform_input,
                transform_input_rect,
                transform_input_desc,
                transform_output_rect,
                transform_output_desc,
                transform_rod,
                transform_params,
                ProxyLevel::FULL,
            )
            .expect("gpu transform");
        let cpu_transform = transform_bytes_cpu(
            &transform_input,
            transform_input_rect,
            transform_input_desc,
            transform_output_rect,
            transform_output_desc,
            transform_rod,
            transform_params,
            ProxyLevel::FULL,
        );
        assert_close(&gpu_transform, &cpu_transform, 3e-4);

        // A constant opaque source stays flat across the output; the expanded
        // RoI prevents dark tile-edge halos.
        let white_input = crate::nodes::encode_pixels(&vec![[1.0f32, 1.0, 1.0, 1.0]; 9 * 8]);
        let gpu_white = gpu
            .blur(
                &white_input,
                input_rect,
                input_desc,
                output_rect,
                output_desc,
                2,
                1.0,
            )
            .expect("gpu blur on white");
        for pixel in to_vec4(&gpu_white) {
            for channel in pixel {
                assert!((channel - 1.0).abs() < 1e-4, "edge halo value {channel}");
            }
        }
    }

    #[test]
    fn new_vfx_nodes_gpu_pipelines_match_cpu_and_identity_when_adapter_available() {
        let gpu = match GpuContext::new_shared() {
            Ok(gpu) => gpu,
            Err(error) => {
                eprintln!("skipping new VFX node GPU parity test: {error}");
                return;
            }
        };

        // 1. ColorCorrect: non-trivial settings with and without mask, plus identity.
        let cc_desc = ImageDesc::new(8, 6, ImageFormat::Rgba32Float);
        let cc_rect = RectI::new(0, 0, 8, 6);
        let cc_rod = cc_rect.to_d();
        let mut cc_input = Vec::new();
        let mut cc_mask = Vec::new();
        for index in 0..(8 * 6) {
            crate::nodes::append_pixel(
                &mut cc_input,
                [
                    (index % 8) as f32 / 7.0,
                    0.1 + (index / 8) as f32 / 6.0,
                    0.05 + ((index * 3) % 7) as f32 / 6.0,
                    0.25 + 0.15 * (index % 5) as f32,
                ],
            );
            crate::nodes::append_pixel(
                &mut cc_mask,
                [
                    0.2 + 0.1 * (index % 6) as f32,
                    0.4 + 0.08 * (index % 5) as f32,
                    0.1,
                    0.3 + 0.15 * (index % 4) as f32,
                ],
            );
        }
        let cc_params = ColorCorrectParams {
            saturation: 1.35,
            contrast: 1.4,
            exposure: 0.65,
            temperature: 0.4,
            tint: -0.25,
        };
        assert_close(
            &gpu.color_correct(&cc_input, None, cc_desc, cc_params)
                .expect("gpu color_correct"),
            &color_correct_bytes_cpu(&cc_input, None, cc_desc, cc_params),
            2e-4,
        );
        assert_close(
            &gpu.color_correct(&cc_input, Some(&cc_mask), cc_desc, cc_params)
                .expect("gpu color_correct masked"),
            &color_correct_bytes_cpu(&cc_input, Some(&cc_mask), cc_desc, cc_params),
            2e-4,
        );
        assert_close(
            &gpu.color_correct(&cc_input, None, cc_desc, ColorCorrectParams::identity())
                .expect("gpu color_correct identity"),
            &cc_input,
            1e-5,
        );
        let cc_gpu_node =
            ColorCorrectNode::new(NodeId::new(10), cc_rod, cc_params).with_gpu(gpu.clone());
        let cc_cpu_node = cc_gpu_node.clone().without_gpu();
        let cc_ctx = EvalContext {
            node_id: NodeId::new(10),
            frame: 0,
            proxy: ProxyLevel::FULL,
            roi: cc_rect,
            desc: cc_desc,
        };
        let cc_in_tile = TileData::new(cc_rect, cc_desc, cc_input.clone());
        let cc_mask_tile = TileData::new(cc_rect, cc_desc, cc_mask);
        assert_close(
            &cc_gpu_node
                .evaluate(&cc_ctx, &[cc_in_tile.clone(), cc_mask_tile.clone()])
                .bytes,
            &cc_cpu_node
                .evaluate(&cc_ctx, &[cc_in_tile, cc_mask_tile])
                .bytes,
            2e-4,
        );

        // 2. Glow: expanded RoI highlight extract + separable blur + additive mix, plus identity.
        let glow_input_rect = RectI::new(1, 1, 9, 8);
        let glow_output_rect = RectI::new(3, 3, 5, 4);
        let glow_input_desc = ImageDesc::new(9, 8, ImageFormat::Rgba32Float);
        let glow_output_desc = ImageDesc::new(5, 4, ImageFormat::Rgba32Float);
        let mut glow_input = Vec::new();
        for y in 0..8 {
            for x in 0..9 {
                let hotspot = if x == 4 && y == 4 { 3.5 } else { 0.2 };
                crate::nodes::append_pixel(
                    &mut glow_input,
                    [
                        hotspot + (x as f32) * 0.05,
                        0.15 + (y as f32) * 0.1,
                        hotspot * 0.6,
                        0.5 + ((x + y) % 5) as f32 * 0.1,
                    ],
                );
            }
        }
        let glow_params = GlowParams {
            threshold: 0.7,
            radius: 2.0,
            intensity: 1.5,
            mix: 0.8,
        };
        assert_close(
            &gpu.glow(
                &glow_input,
                glow_input_rect,
                glow_input_desc,
                glow_output_rect,
                glow_output_desc,
                2,
                1.0,
                glow_params,
            )
            .expect("gpu glow"),
            &glow_bytes_cpu(
                &glow_input,
                glow_input_rect,
                glow_input_desc,
                glow_output_rect,
                glow_output_desc,
                2,
                1.0,
                glow_params,
            ),
            2e-4,
        );
        let glow_gpu_node = GlowNode::new(NodeId::new(11), glow_input_rect.to_d(), glow_params)
            .with_gpu(gpu.clone());
        let glow_cpu_node = glow_gpu_node.clone().without_gpu();
        let glow_ctx = EvalContext {
            node_id: NodeId::new(11),
            frame: 0,
            proxy: ProxyLevel::FULL,
            roi: glow_output_rect,
            desc: glow_output_desc,
        };
        let glow_in_tile = TileData::new(glow_input_rect, glow_input_desc, glow_input.clone());
        assert_close(
            &glow_gpu_node
                .evaluate(&glow_ctx, &[glow_in_tile.clone()])
                .bytes,
            &glow_cpu_node.evaluate(&glow_ctx, &[glow_in_tile]).bytes,
            2e-4,
        );
        assert_close(
            &gpu.glow(
                &glow_input,
                glow_input_rect,
                glow_input_desc,
                glow_input_rect,
                glow_input_desc,
                2,
                1.0,
                GlowParams::identity(),
            )
            .expect("gpu glow identity"),
            &glow_input,
            1e-5,
        );

        // 3. Invert: all channel modes + mix + identity.
        for channels in InvertChannels::ALL {
            let params = InvertParams {
                channels,
                mix: 0.65,
            };
            assert_close(
                &gpu.invert(&cc_input, cc_desc, params).expect("gpu invert"),
                &invert_bytes_cpu(&cc_input, cc_desc, params),
                2e-4,
            );
        }
        assert_close(
            &gpu.invert(&cc_input, cc_desc, InvertParams::identity())
                .expect("gpu invert identity"),
            &cc_input,
            1e-5,
        );
        let inv_gpu_node = InvertNode::new(
            NodeId::new(12),
            cc_rod,
            InvertParams {
                channels: InvertChannels::Rgba,
                mix: 0.75,
            },
        )
        .with_gpu(gpu.clone());
        let inv_cpu_node = inv_gpu_node.clone().without_gpu();
        let inv_tile = TileData::new(cc_rect, cc_desc, cc_input.clone());
        assert_close(
            &inv_gpu_node.evaluate(&cc_ctx, &[inv_tile.clone()]).bytes,
            &inv_cpu_node.evaluate(&cc_ctx, &[inv_tile]).bytes,
            2e-4,
        );

        // 4. Clamp: per-channel min/max + mix + identity.
        let mut clamp_input = Vec::new();
        for index in 0..(8 * 6) {
            crate::nodes::append_pixel(
                &mut clamp_input,
                [
                    -0.3 + (index % 10) as f32 * 0.2,
                    0.05 + (index % 7) as f32 * 0.25,
                    1.5 - (index % 9) as f32 * 0.25,
                    -0.1 + (index % 6) as f32 * 0.3,
                ],
            );
        }
        let clamp_params = ClampParams {
            min: [0.0, 0.2, 0.1, 0.0],
            max: [0.85, 0.9, 1.0, 1.0],
            mix: 0.7,
        };
        assert_close(
            &gpu.clamp(&clamp_input, cc_desc, clamp_params)
                .expect("gpu clamp"),
            &clamp_bytes_cpu(&clamp_input, cc_desc, clamp_params),
            2e-4,
        );
        assert_close(
            &gpu.clamp(&clamp_input, cc_desc, ClampParams::identity())
                .expect("gpu clamp identity"),
            &clamp_input,
            1e-5,
        );
        let clamp_gpu_node = ClampNode::new(NodeId::new(13), cc_rod, clamp_params).with_gpu(gpu);
        let clamp_cpu_node = clamp_gpu_node.clone().without_gpu();
        let clamp_tile = TileData::new(cc_rect, cc_desc, clamp_input);
        assert_close(
            &clamp_gpu_node
                .evaluate(&cc_ctx, &[clamp_tile.clone()])
                .bytes,
            &clamp_cpu_node.evaluate(&cc_ctx, &[clamp_tile]).bytes,
            2e-4,
        );
    }
}

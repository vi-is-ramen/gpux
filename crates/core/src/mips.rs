//! Mipmap generation by repeated filtered downsampling.

use crate::{error::Result, format::PixelFormat, gpu::Gpu, pod::cast_slice, shader, util::shield};

/// Fullscreen blit: samples the previous mip level with a linear filter.
const BLIT: &str = r#"
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> VsOut {
    var p = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var out: VsOut;
    out.pos = vec4<f32>(p[i], 0.0, 1.0);
    out.uv = vec2<f32>(p[i].x * 0.5 + 0.5, 0.5 - p[i].y * 0.5);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return textureSample(src, samp, in.uv);
}
"#;

/// Like [`BLIT`] for volumes: `z.x` is the depth coordinate of the slice
/// being written, in 0..1.
const BLIT3D: &str = r#"
@group(0) @binding(0) var src: texture_3d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> z: vec4<f32>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> VsOut {
    var p = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var out: VsOut;
    out.pos = vec4<f32>(p[i], 0.0, 1.0);
    out.uv = vec2<f32>(p[i].x * 0.5 + 0.5, 0.5 - p[i].y * 0.5);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return textureSample(src, samp, vec3<f32>(in.uv, z.x));
}
"#;

/// Render pipeline of a blit shader writing `format`.
fn make_pipeline(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    format: PixelFormat,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("gpux-mips"),
        layout: None,
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(format.to_wgpu().into())],
        }),
        multiview_mask: None,
        cache: None,
    })
}

/// Linear clamping sampler of the blits.
fn make_sampler(device: &wgpu::Device) -> wgpu::Sampler {
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("gpux-mips"),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    })
}

/// View of one mip level (and slice/layer for arrays) with `dimension`.
fn view(
    texture: &wgpu::Texture,
    dimension: wgpu::TextureViewDimension,
    level: u32,
    layer: u32,
) -> wgpu::TextureView {
    texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(dimension),
        base_mip_level: level,
        mip_level_count: Some(1),
        base_array_layer: layer,
        array_layer_count: if dimension == wgpu::TextureViewDimension::D3 {
            None
        } else {
            Some(1)
        },
        ..Default::default()
    })
}

/// Records one fullscreen blit into `target` (slice `slice` of a volume).
fn blit(
    encoder: &mut wgpu::CommandEncoder,
    pipeline: &wgpu::RenderPipeline,
    group: &wgpu::BindGroup,
    target: &wgpu::TextureView,
    slice: Option<u32>,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("gpux-mips"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target,
            depth_slice: slice,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                store: wgpu::StoreOp::Store,
            },
        })],
        ..Default::default()
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, group, &[]);
    pass.draw(0..3, 0..1);
}

/// Fills mip levels `1..levels` of one slice/layer of `texture` from level 0.
pub(crate) fn generate(
    gpu: &Gpu,
    texture: &wgpu::Texture,
    format: PixelFormat,
    levels: u32,
    layer: u32,
) -> Result<()> {
    if levels <= 1 {
        return Ok(());
    }
    let module = shader::compile(gpu, Some("gpux-mips"), BLIT)?;
    let encoder = shield(|| {
        let device = gpu.device();
        let pipeline = make_pipeline(device, &module, format);
        let sampler = make_sampler(device);
        let layout = pipeline.get_bind_group_layout(0);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        for level in 1..levels {
            let source = view(texture, wgpu::TextureViewDimension::D2, level - 1, layer);
            let target = view(texture, wgpu::TextureViewDimension::D2, level, layer);
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&source),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&sampler),
                    },
                ],
            });
            blit(&mut encoder, &pipeline, &group, &target, None);
        }
        Ok(encoder)
    })?;
    gpu.submit_encoder(encoder)
}

/// Fills mip levels `1..levels` of a volume texture of `depth` slices from
/// level 0, slice by slice, with trilinear sampling of the previous level.
pub(crate) fn generate_volume(
    gpu: &Gpu,
    texture: &wgpu::Texture,
    format: PixelFormat,
    levels: u32,
    depth: u32,
) -> Result<()> {
    if levels <= 1 {
        return Ok(());
    }
    let module = shader::compile(gpu, Some("gpux-mips-3d"), BLIT3D)?;
    let encoder = shield(|| {
        let device = gpu.device();
        let pipeline = make_pipeline(device, &module, format);
        let sampler = make_sampler(device);
        let layout = pipeline.get_bind_group_layout(0);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        for level in 1..levels {
            let slices = (depth >> level).max(1);
            let source = view(texture, wgpu::TextureViewDimension::D3, level - 1, 0);
            let target = view(texture, wgpu::TextureViewDimension::D3, level, 0);
            for z in 0..slices {
                // One uniform buffer per slice: all writes happen before the
                // single submit, so they cannot share one.
                let z_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("gpux-mips-z"),
                    size: 16,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let coord = (z as f32 + 0.5) / slices as f32;
                gpu.queue()
                    .write_buffer(&z_buffer, 0, cast_slice(&[coord, 0.0f32, 0.0, 0.0]));
                let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&source),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: z_buffer.as_entire_binding(),
                        },
                    ],
                });
                blit(&mut encoder, &pipeline, &group, &target, Some(z));
            }
        }
        Ok(encoder)
    })?;
    gpu.submit_encoder(encoder)
}

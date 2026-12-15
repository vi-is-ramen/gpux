//! Render programs and drawing.

use mac::struc;

use crate::{
    binding::{self, Binding, Compare},
    buffer::Buffer,
    error::{Error, ErrorKind, Result},
    format::PixelFormat,
    gpu::{Feature, Gpu},
    image::Image,
    query::{self, OcclusionMark, TimestampMark},
    shader,
    util::shield,
};

/// How fragment colors combine with the pixels already in the target.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Blend {
    /// The new color replaces the old one.
    #[default]
    Replace,
    /// Standard alpha blending (source over).
    Alpha,
    /// New and old colors (and alphas) are added.
    Additive,
}

impl Blend {
    /// Backend blend state; `None` means no blending.
    fn to_wgpu(self) -> Option<wgpu::BlendState> {
        match self {
            Self::Replace => None,
            Self::Alpha => Some(wgpu::BlendState::ALPHA_BLENDING),
            Self::Additive => {
                let add = wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                };
                Some(wgpu::BlendState {
                    color: add,
                    alpha: add,
                })
            }
        }
    }
}

/// How a pipeline uses the stencil channel of its depth image.
///
/// The stencil channel holds one value per pixel, 0 to 255. The pipeline
/// carries no value of its own: the reference value comes from each draw
/// (`DrawSpec::stencil_ref`, default 1), and values are initialized by
/// `DrawSpec::stencil_clear`. Contract:
///
/// * `Off`: the stencil channel is neither read nor written.
/// * `Write`: a fragment that passes the depth test (when the pipeline has
///   depth testing) stores `stencil_ref` in its pixel. A fragment that fails
///   the depth test stores nothing. A draw without `stencil_ref` therefore
///   stamps 1.
/// * `Test`: a fragment is drawn only where the stored value equals
///   `stencil_ref`; the stored values never change.
///
/// Contents are undefined until cleared, so the first draw of a frame
/// should give `stencil_clear`. Values above 255 are `OutOfBounds`, and a
/// stencil pipeline needs a `Depth24PlusStencil8` depth image.
///
/// This is the shorthand; [`StencilSpec`] describes arbitrary operations
/// and replaces it when given to `PipelineSpec::stencil_ops`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum StencilMode {
    /// The stencil channel is not used.
    #[default]
    Off,
    /// Drawn pixels store the reference value in the stencil channel.
    Write,
    /// Only pixels whose stencil value equals the reference value are drawn.
    Test,
}

impl StencilMode {
    /// Backend stencil state.
    fn to_wgpu(self) -> wgpu::StencilState {
        let (compare, pass_op) = match self {
            Self::Off => return wgpu::StencilState::default(),
            Self::Write => (
                wgpu::CompareFunction::Always,
                wgpu::StencilOperation::Replace,
            ),
            Self::Test => (wgpu::CompareFunction::Equal, wgpu::StencilOperation::Keep),
        };
        let face = wgpu::StencilFaceState {
            compare,
            fail_op: wgpu::StencilOperation::Keep,
            depth_fail_op: wgpu::StencilOperation::Keep,
            pass_op,
        };
        wgpu::StencilState {
            front: face,
            back: face,
            read_mask: 0xff,
            write_mask: 0xff,
        }
    }
}

/// What a stencil operation does with the value stored in the stencil
/// channel. Applied per fragment, depending on the outcome of the tests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum StencilOp {
    /// Leave the stored value alone.
    #[default]
    Keep,
    /// Store zero.
    Zero,
    /// Store the reference value of the draw (`DrawSpec::stencil_ref`).
    Replace,
    /// Flip every bit of the stored value.
    Invert,
    /// Add one, saturating at 255.
    IncrementClamp,
    /// Subtract one, saturating at zero.
    DecrementClamp,
    /// Add one, wrapping 255 to zero.
    IncrementWrap,
    /// Subtract one, wrapping zero to 255.
    DecrementWrap,
}

impl StencilOp {
    /// Backend stencil operation.
    fn to_wgpu(self) -> wgpu::StencilOperation {
        match self {
            Self::Keep => wgpu::StencilOperation::Keep,
            Self::Zero => wgpu::StencilOperation::Zero,
            Self::Replace => wgpu::StencilOperation::Replace,
            Self::Invert => wgpu::StencilOperation::Invert,
            Self::IncrementClamp => wgpu::StencilOperation::IncrementClamp,
            Self::DecrementClamp => wgpu::StencilOperation::DecrementClamp,
            Self::IncrementWrap => wgpu::StencilOperation::IncrementWrap,
            Self::DecrementWrap => wgpu::StencilOperation::DecrementWrap,
        }
    }
}

/// One face of the stencil test: how the stored value is compared with
/// `DrawSpec::stencil_ref`, and what happens on each outcome. Construct
/// with `StencilFace::build()`; every option has a default.
#[struc(build)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StencilFace {
    /// Comparison against the reference value.
    #[get]
    #[default = Compare::Always]
    compare: Compare,
    /// Operation when the stencil test fails.
    #[get]
    #[default]
    fail: StencilOp,
    /// Operation when the stencil test passes and the depth test fails.
    #[get]
    #[default]
    depth_fail: StencilOp,
    /// Operation when both tests pass.
    #[get]
    #[default]
    pass: StencilOp,
}

impl Default for StencilFace {
    /// A face that always passes and changes nothing.
    fn default() -> Self {
        Self {
            compare: Compare::Always,
            fail: StencilOp::Keep,
            depth_fail: StencilOp::Keep,
            pass: StencilOp::Keep,
        }
    }
}

impl StencilFace {
    /// Backend face state.
    fn to_wgpu(self) -> wgpu::StencilFaceState {
        wgpu::StencilFaceState {
            compare: self.compare.to_wgpu(),
            fail_op: self.fail.to_wgpu(),
            depth_fail_op: self.depth_fail.to_wgpu(),
            pass_op: self.pass.to_wgpu(),
        }
    }
}

/// Full stencil state of a pipeline. Construct with `StencilSpec::build()`;
/// every option has a default. Giving it to `PipelineSpec::stencil_ops`
/// replaces the shorthand `PipelineSpec::stencil` and makes the pipeline
/// need a `Depth24PlusStencil8` image. The reference value stays per draw.
#[struc(build)]
#[derive(Clone, Debug)]
pub struct StencilSpec {
    /// State of front-facing triangles. gpux does not cull, so this is the
    /// state of every triangle unless `back` is given.
    #[get]
    #[default]
    front: StencilFace,
    /// State of back-facing triangles; `None` repeats `front`.
    #[get]
    back: Option<StencilFace>,
    /// Bits kept when comparing, 0 to 255.
    #[get]
    #[default = 0xff]
    read_mask: u32,
    /// Bits an operation may change, 0 to 255.
    #[get]
    #[default = 0xff]
    write_mask: u32,
}

impl StencilSpec {
    /// Backend stencil state.
    fn to_wgpu(&self) -> wgpu::StencilState {
        wgpu::StencilState {
            front: self.front.to_wgpu(),
            back: self.back.unwrap_or(self.front).to_wgpu(),
            read_mask: self.read_mask,
            write_mask: self.write_mask,
        }
    }
}

/// Which channels of a color target a draw writes. Construct with
/// `Writes::build()` (every channel by default) or use [`Writes::all`],
/// [`Writes::rgb`], [`Writes::alpha`] and [`Writes::none`].
#[struc(build)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Writes {
    /// Write the red channel.
    #[get]
    #[default = true]
    red: bool,
    /// Write the green channel.
    #[get]
    #[default = true]
    green: bool,
    /// Write the blue channel.
    #[get]
    #[default = true]
    blue: bool,
    /// Write the alpha channel.
    #[get]
    #[default = true]
    alpha: bool,
}

impl Writes {
    /// Every channel: the default.
    pub fn all() -> Writes {
        Writes::build().finish()
    }

    /// Color channels only; the alpha of the target is kept.
    pub fn rgb() -> Writes {
        Writes::build().alpha(false).finish()
    }

    /// Alpha channel only: coverage-only rendering into a color target.
    pub fn a() -> Writes {
        Writes::build().red(false).green(false).blue(false).finish()
    }

    /// No channel: the draw only affects depth and stencil.
    pub fn none() -> Writes {
        Writes::build()
            .red(false)
            .green(false)
            .blue(false)
            .alpha(false)
            .finish()
    }

    /// Backend write mask.
    fn to_wgpu(self) -> wgpu::ColorWrites {
        let mut out = wgpu::ColorWrites::empty();
        if self.red {
            out |= wgpu::ColorWrites::RED;
        }
        if self.green {
            out |= wgpu::ColorWrites::GREEN;
        }
        if self.blue {
            out |= wgpu::ColorWrites::BLUE;
        }
        if self.alpha {
            out |= wgpu::ColorWrites::ALPHA;
        }
        out
    }
}

/// One color target of a pipeline. Construct with `TargetSpec::build()`;
/// every option has a default.
#[struc(build)]
#[derive(Clone, Debug)]
pub struct TargetSpec {
    /// Pixel format of the target.
    #[get]
    #[default]
    format: PixelFormat,
    /// How colors combine with the target.
    #[get]
    #[default]
    blend: Blend,
    /// Channels the draw writes.
    #[get]
    #[default = Writes::all()]
    writes: Writes,
}

/// A rectangle of the target a draw is restricted to, in target pixels.
/// Construct with `Scissor::build()`; `width` and `height` are required.
/// Fragments outside the rectangle are discarded before blending; clears
/// are not affected by it.
#[struc(build)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scissor {
    /// Left edge in pixels.
    #[get]
    #[default]
    x: u32,
    /// Top edge in pixels.
    #[get]
    #[default]
    y: u32,
    /// Width in pixels; zero draws nothing.
    #[get]
    width: u32,
    /// Height in pixels; zero draws nothing.
    #[get]
    height: u32,
}

/// Source and settings of a render program. Construct with
/// `PipelineSpec::build()`; `code` is required.
#[struc(build)]
#[derive(Clone, Debug)]
pub struct PipelineSpec {
    /// WGSL source code holding both stages.
    #[get]
    code: String,
    /// Name of the vertex entry point function.
    #[get]
    #[default = String::from("vs_main")]
    vertex_entry: String,
    /// Name of the fragment entry point function.
    #[get]
    #[default = String::from("fs_main")]
    fragment_entry: String,
    /// Format of the first color target this pipeline draws into.
    #[get]
    #[default = PixelFormat::Rgba8]
    format: PixelFormat,
    /// How colors combine with the first target.
    #[get]
    #[default]
    blend: Blend,
    /// Channels written in the first target. Targets described in
    /// `extra_targets` carry their own mask.
    #[get]
    #[default = Writes::all()]
    writes: Writes,
    /// Color targets after the first, in `@location(1..)` order. The first
    /// target is always described by `format`, `blend` and `writes`.
    #[get]
    #[default]
    extra_targets: Vec<TargetSpec>,
    /// Enable depth testing: a fragment is drawn only if it is nearer than
    /// what the depth image holds.
    #[get]
    #[default]
    depth: bool,
    /// Whether drawn fragments update the depth image. Only meaningful with
    /// `depth(true)`. Without a value, depth is written when `blend` is
    /// `Replace` and left alone when the pipeline blends, so that
    /// translucent or additive geometry is hidden by opaque geometry but
    /// does not hide what is drawn after it. Give `true` or `false` to
    /// override.
    #[get]
    depth_write: Option<bool>,
    /// Stencil usage; see [`StencilMode`]. Anything but `Off` makes the
    /// pipeline need a `Depth24PlusStencil8` image; depth testing is then
    /// optional.
    #[get]
    #[default]
    stencil: StencilMode,
    /// Arbitrary stencil state. When given it replaces `stencil` and makes
    /// the pipeline need a `Depth24PlusStencil8` image.
    #[get]
    stencil_ops: Option<StencilSpec>,
    /// Samples per pixel of the targets (1 for none). Must equal the
    /// `samples` of the image or canvas drawn into.
    #[get]
    #[default = 1]
    samples: u32,
    /// Turn the fragment alpha into sample coverage. Only meaningful with
    /// `samples` above 1; it is how cut-out alpha becomes antialiased edges.
    #[get]
    #[default]
    alpha_to_coverage: bool,
    /// Optional debug label.
    #[get]
    label: Option<String>,
}

/// Parameters of one draw. Construct with `DrawSpec::build()`; every field
/// is optional, but a draw needs `vertices` or `indirect`.
///
/// gpux draws triangle lists without vertex buffers: the vertex stage
/// computes positions from `@builtin(vertex_index)`,
/// `@builtin(instance_index)` and the bound resources. Binding i of group 0
/// is `@group(0) @binding(i)`, counting `buffers` first and `bindings` after
/// them (use [`Binding::none`] to skip a number). `shared` bindings form
/// group 1.
///
/// Inconsistencies between the spec and the pipeline are reported before
/// anything is recorded: a depth image the pipeline cannot use, a missing
/// one, a depth image of another size or sample count than the target,
/// color targets that do not match the pipeline, a scissor rectangle
/// outside the target, `depth_clear` or `stencil_clear` without the matching
/// channel, stencil values above 255 and too short index or indirect
/// buffers.
#[struc(build)]
#[derive(Clone, Debug)]
pub struct DrawSpec {
    /// Number of vertices per instance (or of indices, with `indices`).
    /// Either this or `indirect` is required.
    #[get]
    vertices: Option<u32>,
    /// Number of instances.
    #[get]
    #[default = 1]
    instances: u32,
    /// Restrict the draw to this rectangle of the target. Without it the
    /// whole target is drawn. Clears ignore it.
    #[get]
    scissor: Option<Scissor>,
    /// Color to clear the targets with first (RGBA). Without it the existing
    /// contents are kept. It applies to every color target of the draw.
    #[get]
    clear: Option<[f64; 4]>,
    /// Depth to clear the depth image with first, 0 to 1. Without it the
    /// existing depth is kept. Needs a depth image.
    #[get]
    depth_clear: Option<f32>,
    /// Stencil value (0 to 255) to clear the stencil channel with first.
    /// Without it the existing stencil is kept. Needs a
    /// `Depth24PlusStencil8` depth image.
    #[get]
    stencil_clear: Option<u32>,
    /// Reference value (0 to 255) of the stencil operations of the pipeline;
    /// see [`StencilMode`] and [`StencilSpec`].
    #[get]
    #[default = 1]
    stencil_ref: u32,
    /// Buffers bound first, in binding order.
    #[get]
    #[default]
    buffers: Vec<Buffer>,
    /// Buffers, images and samplers bound after `buffers`.
    #[get]
    #[default]
    bindings: Vec<Binding>,
    /// Resources bound to group 1, numbered from 0. Use it for resources
    /// shared by many draws, so `bindings` can stay per-draw.
    #[get]
    #[default]
    shared: Vec<Binding>,
    /// Index buffer of `u32` values. The vertex stage then runs once per
    /// index and `@builtin(vertex_index)` is the index value.
    #[get]
    indices: Option<Buffer>,
    /// Depth image: `Depth32Float` for depth testing alone,
    /// `Depth24PlusStencil8` when the pipeline uses the stencil. Same size
    /// and sample count as the target.
    #[get]
    depth: Option<Image>,
    /// Additional color targets, in `@location(1..)` order after the image
    /// or frame being drawn. Each is drawn at its level 0, layer 0, and must
    /// have the format the pipeline expects and the size and sample count
    /// of the first target.
    #[get]
    #[default]
    extra_targets: Vec<Image>,
    /// Buffer of `u32` words describing the draw, typically filled by a
    /// kernel. Overrides `vertices`. Plain draws read four words
    /// (vertex count, instance count, first vertex, first instance);
    /// indexed draws read five (index count, instance count, first
    /// index, base vertex, first instance).
    #[get]
    indirect: Option<Buffer>,
    /// Byte offset of the indirect words within `indirect`.
    #[get]
    #[default]
    indirect_offset: u64,
    /// With `indirect`: buffer whose first `u32` (at `indirect_count_offset`)
    /// is the number of draws to run, at most `max_draws`. The draws are
    /// consecutive records in `indirect`. Needs
    /// [`Feature::IndirectCount`](crate::Feature::IndirectCount).
    #[get]
    indirect_count: Option<Buffer>,
    /// Byte offset of the count within `indirect_count`.
    #[get]
    #[default]
    indirect_count_offset: u64,
    /// Upper bound of draws read from `indirect` when `indirect_count` is set.
    #[get]
    #[default = 1]
    max_draws: u32,
    /// Counts the samples that pass the tests of this draw into a slot.
    #[get]
    occlusion: Option<OcclusionMark>,
    /// Writes a timestamp at the beginning of the draw pass.
    #[get]
    timestamp_start: Option<TimestampMark>,
    /// Writes a timestamp at the end of the draw pass.
    #[get]
    timestamp_end: Option<TimestampMark>,
}

/// A compiled render program bound to one [`Gpu`].
#[derive(Clone, Debug)]
pub struct Pipeline {
    /// Owning GPU connection.
    gpu: Gpu,
    /// Compiled shader module.
    #[cfg_attr(not(feature = "unsafe-raw"), allow(dead_code))]
    module: wgpu::ShaderModule,
    /// Render pipeline with automatically derived layout.
    raw: wgpu::RenderPipeline,
    /// Formats of every color target, in location order.
    formats: Vec<PixelFormat>,
    /// Format of the depth image the pipeline needs, if any.
    depth_format: Option<PixelFormat>,
    /// Whether the stencil channel is read or written.
    stencil: bool,
    /// Samples per pixel of the targets.
    samples: u32,
}

impl Pipeline {
    /// Compiles `spec` for `gpu`; see [`Gpu::create_pipeline`].
    pub(crate) fn create(gpu: &Gpu, spec: &PipelineSpec) -> Result<Pipeline> {
        if spec.samples == 0 {
            return Err(Error::new(
                ErrorKind::OutOfBounds,
                "the sample count must be at least 1",
            ));
        }
        let formats: Vec<PixelFormat> = core::iter::once(spec.format)
            .chain(spec.extra_targets.iter().map(|target| target.format))
            .collect();
        let limits = gpu.device().limits();
        if formats.len() > limits.max_color_attachments as usize {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "the device supports fewer color targets than this pipeline",
            ));
        }
        let bytes: u32 = formats.iter().map(|format| format.block_bytes()).sum();
        if bytes > limits.max_color_attachment_bytes_per_sample {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "the color targets together are too wide for this device",
            ));
        }
        for format in &formats {
            if let Some(feature) = format.feature()
                && !gpu.supports(feature)
            {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    "a target format needs a feature that was not granted",
                ));
            }
            if format.is_depth() || format.is_compressed() {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    "a pipeline needs color target formats that can be drawn into",
                ));
            }
        }
        if let Some(stencil) = &spec.stencil_ops
            && (stencil.read_mask > 0xff || stencil.write_mask > 0xff)
        {
            return Err(Error::new(
                ErrorKind::OutOfBounds,
                "stencil masks must be between 0 and 255",
            ));
        }
        let pipeline = Self::compile(gpu, spec, formats)?;
        gpu.check()?;
        Ok(pipeline)
    }

    /// Format of the first color target this pipeline draws into.
    pub fn format(&self) -> PixelFormat {
        self.formats[0]
    }

    /// Formats of every color target, in `@location` order.
    pub fn formats(&self) -> &[PixelFormat] {
        &self.formats
    }

    /// Samples per pixel of the targets this pipeline draws into.
    pub fn samples(&self) -> u32 {
        self.samples
    }

    /// Compiles the shader and builds the render pipeline.
    fn compile(gpu: &Gpu, spec: &PipelineSpec, formats: Vec<PixelFormat>) -> Result<Pipeline> {
        let stencil = spec.stencil_ops.is_some() || spec.stencil != StencilMode::Off;
        let depth_format = if stencil {
            Some(PixelFormat::Depth24PlusStencil8)
        } else if spec.depth {
            Some(PixelFormat::Depth32Float)
        } else {
            None
        };
        let module = shader::compile(gpu, spec.label.as_deref(), &spec.code)?;
        let write = spec.depth && spec.depth_write.unwrap_or(spec.blend == Blend::Replace);
        shield(|| {
            let device = gpu.device();
            let depth_stencil = depth_format.map(|format| wgpu::DepthStencilState {
                format: format.to_wgpu(),
                depth_write_enabled: Some(write),
                depth_compare: Some(if spec.depth {
                    wgpu::CompareFunction::Less
                } else {
                    wgpu::CompareFunction::Always
                }),
                stencil: match &spec.stencil_ops {
                    Some(ops) => ops.to_wgpu(),
                    None => spec.stencil.to_wgpu(),
                },
                bias: wgpu::DepthBiasState::default(),
            });
            let mut targets = vec![Some(wgpu::ColorTargetState {
                format: spec.format.to_wgpu(),
                blend: spec.blend.to_wgpu(),
                write_mask: spec.writes.to_wgpu(),
            })];
            for target in &spec.extra_targets {
                targets.push(Some(wgpu::ColorTargetState {
                    format: target.format.to_wgpu(),
                    blend: target.blend.to_wgpu(),
                    write_mask: target.writes.to_wgpu(),
                }));
            }
            let raw = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: spec.label.as_deref(),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some(spec.vertex_entry.as_str()),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil,
                multisample: wgpu::MultisampleState {
                    count: spec.samples,
                    mask: !0,
                    alpha_to_coverage_enabled: spec.alpha_to_coverage,
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(spec.fragment_entry.as_str()),
                    compilation_options: Default::default(),
                    targets: &targets,
                }),
                multiview_mask: None,
                cache: None,
            });
            Ok(Pipeline {
                gpu: gpu.clone(),
                module,
                raw,
                formats,
                depth_format,
                stencil,
                samples: spec.samples,
            })
        })
    }

    /// Raw backend objects: `(shader module, render pipeline)`.
    ///
    /// # Safety
    ///
    /// Do not destroy the objects; the pipeline layout is derived from the
    /// shader, and gpux assumes bind groups 0 and 1 hold only buffers,
    /// images and samplers.
    #[cfg(feature = "unsafe-raw")]
    pub unsafe fn as_raw(&self) -> (&wgpu::ShaderModule, &wgpu::RenderPipeline) {
        (&self.module, &self.raw)
    }
}

/// What a render pass draws into.
pub(crate) struct Target<'a> {
    /// View drawn into (the multisampled one for multisampled targets).
    pub(crate) view: &'a wgpu::TextureView,
    /// Single-sample view the result is resolved to, for multisampled targets.
    pub(crate) resolve: Option<&'a wgpu::TextureView>,
    /// Format of the target.
    pub(crate) format: PixelFormat,
    /// Samples per pixel.
    pub(crate) samples: u32,
    /// Size of the drawn level in pixels.
    pub(crate) size: (u32, u32),
    /// Slice of a 3D target to draw into.
    pub(crate) slice: Option<u32>,
}

/// A [`Target`] that owns its views.
pub(crate) struct OwnedTarget {
    /// View drawn into.
    pub(crate) view: wgpu::TextureView,
    /// Resolve view for multisampled targets.
    pub(crate) resolve: Option<wgpu::TextureView>,
    /// Format of the target.
    pub(crate) format: PixelFormat,
    /// Samples per pixel.
    pub(crate) samples: u32,
    /// Size of the drawn level in pixels.
    pub(crate) size: (u32, u32),
    /// Slice of a 3D target to draw into.
    pub(crate) slice: Option<u32>,
}

impl OwnedTarget {
    /// Borrowed form for recording.
    pub(crate) fn borrow(&self) -> Target<'_> {
        Target {
            view: &self.view,
            resolve: self.resolve.as_ref(),
            format: self.format,
            samples: self.samples,
            size: self.size,
            slice: self.slice,
        }
    }
}

/// Builds the error of a failed consistency check.
fn invalid(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::Validation, message)
}

/// Checks `spec` against `pipeline` and `target`; nothing is recorded yet.
fn validate(
    gpu: &Gpu,
    pipeline: &Pipeline,
    target: &Target<'_>,
    spec: &DrawSpec,
    bindings: &[Binding],
) -> Result<()> {
    binding::ensure_same_gpu(gpu, bindings)?;
    binding::ensure_same_gpu(gpu, &spec.shared)?;
    let foreign = !gpu.same(&pipeline.gpu)
        || spec.indices.as_ref().is_some_and(|b| !gpu.same(b.gpu()))
        || spec.indirect.as_ref().is_some_and(|b| !gpu.same(b.gpu()))
        || spec
            .indirect_count
            .as_ref()
            .is_some_and(|b| !gpu.same(b.gpu()))
        || spec.depth.as_ref().is_some_and(|i| !gpu.same(i.gpu()));
    if foreign {
        return Err(Error::new(
            ErrorKind::ForeignResource,
            "pipeline, index, indirect or depth resource belongs to a different Gpu",
        ));
    }
    if pipeline.formats[0] != target.format {
        return Err(invalid(format!(
            "pipeline renders to {:?} but the target is {:?}",
            pipeline.formats[0], target.format
        )));
    }
    if pipeline.samples != target.samples {
        return Err(invalid(format!(
            "pipeline has {} samples but the target has {}",
            pipeline.samples, target.samples
        )));
    }
    if spec.extra_targets.len() + 1 != pipeline.formats.len() {
        return Err(invalid(format!(
            "the pipeline has {} color targets but the draw names {}",
            pipeline.formats.len(),
            spec.extra_targets.len() + 1
        )));
    }
    for (index, image) in spec.extra_targets.iter().enumerate() {
        if !gpu.same(image.gpu()) {
            return Err(Error::new(
                ErrorKind::ForeignResource,
                "an extra color target belongs to a different Gpu",
            ));
        }
        let expected = pipeline.formats[index + 1];
        if image.format() != expected {
            return Err(invalid(format!(
                "target {} must be {expected:?}, got {:?}",
                index + 1,
                image.format()
            )));
        }
        if image.samples() != target.samples || (image.width(), image.height()) != target.size {
            return Err(invalid(
                "every color target must have the size and sample count of the first one",
            ));
        }
    }
    if let Some(scissor) = &spec.scissor {
        let fits = scissor
            .x
            .checked_add(scissor.width)
            .is_some_and(|end| end <= target.size.0)
            && scissor
                .y
                .checked_add(scissor.height)
                .is_some_and(|end| end <= target.size.1);
        if !fits {
            return Err(Error::new(
                ErrorKind::OutOfBounds,
                "the scissor rectangle exceeds the target",
            ));
        }
    }
    if pipeline.depth_format.is_some() != spec.depth.is_some() {
        return Err(invalid(
            "a pipeline with depth or stencil testing needs a depth image, and a pipeline without must not get one",
        ));
    }
    match (&spec.depth, pipeline.depth_format) {
        (Some(depth), Some(expected)) => {
            if depth.format() != expected {
                return Err(invalid(format!(
                    "the pipeline needs a {expected:?} depth image, got {:?}",
                    depth.format()
                )));
            }
            if depth.samples() != target.samples {
                return Err(invalid(
                    "the depth image and the target must have the same sample count",
                ));
            }
            if (depth.width(), depth.height()) != target.size {
                return Err(invalid(format!(
                    "the depth image is {}x{} but the target is {}x{}",
                    depth.width(),
                    depth.height(),
                    target.size.0,
                    target.size.1
                )));
            }
        }
        _ => {
            if spec.depth_clear.is_some() {
                return Err(invalid("`depth_clear` needs a depth image"));
            }
            if spec.stencil_clear.is_some() {
                return Err(invalid("`stencil_clear` needs a Depth24PlusStencil8 image"));
            }
        }
    }
    if spec.stencil_clear.is_some() && !pipeline.depth_format.is_some_and(PixelFormat::has_stencil)
    {
        return Err(invalid(
            "`stencil_clear` needs a pipeline with stencil usage and a Depth24PlusStencil8 image",
        ));
    }
    if spec.depth_clear.is_some_and(|d| !(0.0..=1.0).contains(&d)) {
        return Err(Error::new(
            ErrorKind::OutOfBounds,
            "`depth_clear` must be between 0 and 1",
        ));
    }
    if spec.stencil_ref > 0xff || spec.stencil_clear.is_some_and(|v| v > 0xff) {
        return Err(Error::new(
            ErrorKind::OutOfBounds,
            "stencil values must be between 0 and 255",
        ));
    }
    if spec.vertices.is_none() && spec.indirect.is_none() {
        return Err(invalid("a draw needs `vertices` or an `indirect` buffer"));
    }
    if let Some(indices) = &spec.indices {
        if indices.len() & 3 != 0 {
            return Err(Error::new(
                ErrorKind::Misaligned,
                "an index buffer holds whole `u32` values",
            ));
        }
        if spec.indirect.is_none()
            && let Some(vertices) = spec.vertices
            && u64::from(vertices) * 4 > indices.len()
        {
            return Err(Error::new(
                ErrorKind::OutOfBounds,
                "the draw reads more indices than the index buffer holds",
            ));
        }
    }
    if let Some(indirect) = &spec.indirect {
        if spec.indirect_offset & 3 != 0 {
            return Err(Error::new(
                ErrorKind::Misaligned,
                "the indirect offset must be a multiple of 4",
            ));
        }
        let stride: u64 = if spec.indices.is_some() { 20 } else { 16 };
        let draws = if spec.indirect_count.is_some() {
            u64::from(spec.max_draws)
        } else {
            1
        };
        if spec
            .indirect_offset
            .saturating_add(stride.saturating_mul(draws))
            > indirect.len()
        {
            return Err(Error::new(
                ErrorKind::OutOfBounds,
                "the indirect buffer is too small for the draw",
            ));
        }
    }
    if let Some(count) = &spec.indirect_count {
        if !gpu.supports(Feature::IndirectCount) {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "indirect counts need Feature::IndirectCount; ask for it in GpuOptions",
            ));
        }
        if spec.indirect.is_none() || spec.max_draws == 0 {
            return Err(invalid(
                "`indirect_count` needs an `indirect` buffer and a non-zero `max_draws`",
            ));
        }
        if spec.indirect_count_offset & 3 != 0 {
            return Err(Error::new(
                ErrorKind::Misaligned,
                "the count offset must be a multiple of 4",
            ));
        }
        if spec.indirect_count_offset.saturating_add(4) > count.len() {
            return Err(Error::new(
                ErrorKind::OutOfBounds,
                "the count buffer is too small",
            ));
        }
    }
    if let Some(mark) = &spec.occlusion {
        query::ensure_occlusion(gpu, mark)?;
    }
    Ok(())
}

/// Records one render pass drawing `spec` into `target` on `encoder`.
///
/// `fallback_clear` is used when the spec has no clear color (it lets
/// frames of a window clear their undefined initial contents). It applies
/// to the first target only; extra targets always follow `spec.clear`.
pub(crate) fn record_draw(
    gpu: &Gpu,
    encoder: &mut wgpu::CommandEncoder,
    pipeline: &Pipeline,
    target: &Target<'_>,
    spec: &DrawSpec,
    fallback_clear: Option<[f64; 4]>,
) -> Result<()> {
    let mut bindings: Vec<Binding> = spec.buffers.iter().map(Binding::buffer).collect();
    bindings.extend(spec.bindings.iter().cloned());
    validate(gpu, pipeline, target, spec, &bindings)?;
    let timestamps =
        query::timestamp_writes(gpu, &spec.timestamp_start, &spec.timestamp_end, "draw")?;
    let extras: Vec<OwnedTarget> = spec
        .extra_targets
        .iter()
        .map(|image| image.draw_target(0, 0))
        .collect::<Result<_>>()?;
    let clear_of = |color: Option<[f64; 4]>| match color {
        Some([r, g, b, a]) => wgpu::LoadOp::Clear(wgpu::Color { r, g, b, a }),
        None => wgpu::LoadOp::Load,
    };
    let load = clear_of(spec.clear.or(fallback_clear));
    let depth_load = match spec.depth_clear {
        Some(value) => wgpu::LoadOp::Clear(value),
        None => wgpu::LoadOp::Load,
    };
    let stencil_load = match spec.stencil_clear {
        Some(value) => wgpu::LoadOp::Clear(value),
        None => wgpu::LoadOp::Load,
    };
    shield(|| {
        let groups = binding::make_groups(
            gpu,
            &|index| pipeline.raw.get_bind_group_layout(index),
            &bindings,
            &spec.shared,
        )?;
        let mut attachments = vec![Some(wgpu::RenderPassColorAttachment {
            view: target.view,
            depth_slice: target.slice,
            resolve_target: target.resolve,
            ops: wgpu::Operations {
                load,
                store: wgpu::StoreOp::Store,
            },
        })];
        for extra in &extras {
            attachments.push(Some(wgpu::RenderPassColorAttachment {
                view: &extra.view,
                depth_slice: extra.slice,
                resolve_target: extra.resolve.as_ref(),
                ops: wgpu::Operations {
                    load: clear_of(spec.clear),
                    store: wgpu::StoreOp::Store,
                },
            }));
        }
        let depth_view = spec.depth.as_ref().map(Image::attachment_view);
        let has_stencil = pipeline.depth_format.is_some_and(PixelFormat::has_stencil);
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("gpux-draw"),
                color_attachments: &attachments,
                depth_stencil_attachment: depth_view.as_ref().map(|view| {
                    wgpu::RenderPassDepthStencilAttachment {
                        view,
                        depth_ops: Some(wgpu::Operations {
                            load: depth_load,
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: has_stencil.then_some(wgpu::Operations {
                            load: stencil_load,
                            store: wgpu::StoreOp::Store,
                        }),
                    }
                }),
                timestamp_writes: timestamps.as_ref().map(|(set, begin, end)| {
                    wgpu::RenderPassTimestampWrites {
                        query_set: set.set(),
                        beginning_of_pass_write_index: *begin,
                        end_of_pass_write_index: *end,
                    }
                }),
                occlusion_query_set: spec.occlusion.as_ref().map(|mark| mark.parts().0.set()),
                ..Default::default()
            });
            pass.set_pipeline(&pipeline.raw);
            for (index, group) in groups.iter().enumerate() {
                pass.set_bind_group(index as u32, group, &[]);
            }
            if let Some(scissor) = &spec.scissor {
                pass.set_scissor_rect(scissor.x, scissor.y, scissor.width, scissor.height);
            }
            if pipeline.stencil {
                pass.set_stencil_reference(spec.stencil_ref);
            }
            if let Some(indices) = &spec.indices {
                pass.set_index_buffer(
                    indices.raw().slice(..indices.len()),
                    wgpu::IndexFormat::Uint32,
                );
            }
            if let Some(mark) = &spec.occlusion {
                pass.begin_occlusion_query(mark.parts().1);
            }
            let vertices = spec.vertices.unwrap_or(0);
            match (&spec.indices, &spec.indirect, &spec.indirect_count) {
                (Some(_), None, _) => pass.draw_indexed(0..vertices, 0, 0..spec.instances),
                (None, None, _) => pass.draw(0..vertices, 0..spec.instances),
                (Some(_), Some(indirect), None) => {
                    pass.draw_indexed_indirect(indirect.raw(), spec.indirect_offset);
                }
                (None, Some(indirect), None) => {
                    pass.draw_indirect(indirect.raw(), spec.indirect_offset);
                }
                (Some(_), Some(indirect), Some(count)) => pass.multi_draw_indexed_indirect_count(
                    indirect.raw(),
                    spec.indirect_offset,
                    count.raw(),
                    spec.indirect_count_offset,
                    spec.max_draws,
                ),
                (None, Some(indirect), Some(count)) => pass.multi_draw_indirect_count(
                    indirect.raw(),
                    spec.indirect_offset,
                    count.raw(),
                    spec.indirect_count_offset,
                    spec.max_draws,
                ),
            }
            if spec.occlusion.is_some() {
                pass.end_occlusion_query();
            }
        }
        Ok(())
    })?;
    gpu.note_draw();
    Ok(())
}

/// Records and submits one render pass drawing `spec` into `target`.
pub(crate) fn draw_to_view(
    gpu: &Gpu,
    pipeline: &Pipeline,
    target: &Target<'_>,
    spec: &DrawSpec,
    fallback_clear: Option<[f64; 4]>,
) -> Result<()> {
    let mut encoder = shield(|| {
        Ok(gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default()))
    })?;
    record_draw(gpu, &mut encoder, pipeline, target, spec, fallback_clear)?;
    gpu.submit_encoder(encoder)
}

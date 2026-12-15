//! Resources that can be bound to shaders: buffers, images and samplers.

use mac::struc;

use crate::{
    buffer::Buffer,
    error::{Error, ErrorKind, Result},
    gpu::Gpu,
    image::Image,
    util::shield,
};

/// How a sampler blends neighboring pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Filter {
    /// Linear interpolation (smooth).
    #[default]
    Linear,
    /// Nearest pixel (blocky).
    Nearest,
}

/// What a sampler does outside of the 0..1 coordinate range.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Wrap {
    /// Repeat the edge pixels.
    #[default]
    Clamp,
    /// Tile the image.
    Repeat,
    /// Tile the image, mirroring every other tile.
    Mirror,
    /// Clamp outside of the 0..1 range to a border color. Needs
    /// [`Feature::BorderSampling`](crate::Feature::BorderSampling).
    Border,
}

/// Color outside of the 0..1 range for [`Wrap::Border`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BorderColor {
    /// Transparent black (0, 0, 0, 0).
    #[default]
    TransparentBlack,
    /// Opaque black (0, 0, 0, 1).
    OpaqueBlack,
    /// Opaque white (1, 1, 1, 1).
    OpaqueWhite,
}

impl BorderColor {
    /// Backend border color.
    fn to_wgpu(self) -> wgpu::SamplerBorderColor {
        match self {
            Self::TransparentBlack => wgpu::SamplerBorderColor::TransparentBlack,
            Self::OpaqueBlack => wgpu::SamplerBorderColor::OpaqueBlack,
            Self::OpaqueWhite => wgpu::SamplerBorderColor::OpaqueWhite,
        }
    }
}

/// Comparison of a comparison sampler (for example shadow mapping): the
/// sampled depth is compared with a reference value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Compare {
    /// Never passes.
    Never,
    /// Passes if the reference is less than the sampled value.
    Less,
    /// Passes if the reference equals the sampled value.
    Equal,
    /// Passes if the reference is less than or equal to the sampled value.
    LessEqual,
    /// Passes if the reference is greater than the sampled value.
    Greater,
    /// Passes if the reference differs from the sampled value.
    NotEqual,
    /// Passes if the reference is greater than or equal to the sampled value.
    GreaterEqual,
    /// Always passes.
    Always,
}

impl Compare {
    /// Backend comparison function.
    pub(crate) fn to_wgpu(self) -> wgpu::CompareFunction {
        match self {
            Self::Never => wgpu::CompareFunction::Never,
            Self::Less => wgpu::CompareFunction::Less,
            Self::Equal => wgpu::CompareFunction::Equal,
            Self::LessEqual => wgpu::CompareFunction::LessEqual,
            Self::Greater => wgpu::CompareFunction::Greater,
            Self::NotEqual => wgpu::CompareFunction::NotEqual,
            Self::GreaterEqual => wgpu::CompareFunction::GreaterEqual,
            Self::Always => wgpu::CompareFunction::Always,
        }
    }
}

/// Settings of a [`Sampler`]. Construct with `SamplerSpec::build()`; every
/// option has a default.
#[struc(build)]
#[derive(Clone, Debug)]
pub struct SamplerSpec {
    /// Filtering used when magnifying and minifying.
    #[get]
    #[default]
    filter: Filter,
    /// Filtering between mip levels.
    #[get]
    #[default]
    mipmap: Filter,
    /// Behavior outside of the 0..1 range, on every axis.
    #[get]
    #[default]
    wrap: Wrap,
    /// Border color for [`Wrap::Border`].
    #[get]
    #[default]
    border: BorderColor,
    /// Anisotropic filtering level, 1 (off) to 16. Values above 1 require
    /// every filter to be `Linear`.
    #[get]
    #[default = 1]
    anisotropy: u16,
    /// Makes this a comparison sampler.
    #[get]
    compare: Option<Compare>,
    /// Lowest mip level that is used (default 0).
    #[get]
    min_lod: Option<f32>,
    /// Highest mip level that is used (default: all).
    #[get]
    max_lod: Option<f32>,
}

/// Describes how shaders read images. Bind it with [`Binding::sampler`].
#[derive(Clone, Debug)]
pub struct Sampler {
    /// Owning GPU connection.
    gpu: Gpu,
    /// Backend sampler.
    raw: wgpu::Sampler,
}

impl Sampler {
    /// Creates a sampler; see [`Gpu::create_sampler`].
    pub(crate) fn create(gpu: &Gpu, spec: &SamplerSpec) -> Result<Sampler> {
        let filter = match spec.filter {
            Filter::Linear => wgpu::FilterMode::Linear,
            Filter::Nearest => wgpu::FilterMode::Nearest,
        };
        let mipmap = match spec.mipmap {
            Filter::Linear => wgpu::MipmapFilterMode::Linear,
            Filter::Nearest => wgpu::MipmapFilterMode::Nearest,
        };
        let address = match spec.wrap {
            Wrap::Clamp => wgpu::AddressMode::ClampToEdge,
            Wrap::Repeat => wgpu::AddressMode::Repeat,
            Wrap::Mirror => wgpu::AddressMode::MirrorRepeat,
            Wrap::Border => {
                if !gpu.supports(crate::gpu::Feature::BorderSampling) {
                    return Err(Error::new(
                        ErrorKind::Unsupported,
                        "Wrap::Border needs Feature::BorderSampling; ask for it in GpuOptions",
                    ));
                }
                wgpu::AddressMode::ClampToBorder
            }
        };
        let raw = shield(|| {
            Ok(gpu.device().create_sampler(&wgpu::SamplerDescriptor {
                label: Some("gpux-sampler"),
                address_mode_u: address,
                address_mode_v: address,
                address_mode_w: address,
                mag_filter: filter,
                min_filter: filter,
                mipmap_filter: mipmap,
                lod_min_clamp: spec.min_lod.unwrap_or(0.0),
                lod_max_clamp: spec.max_lod.unwrap_or(32.0),
                compare: spec.compare.map(Compare::to_wgpu),
                anisotropy_clamp: spec.anisotropy.max(1),
                border_color: (spec.wrap == Wrap::Border).then(|| spec.border.to_wgpu()),
            }))
        })?;
        gpu.check()?;
        Ok(Sampler {
            gpu: gpu.clone(),
            raw,
        })
    }

    /// Raw backend sampler.
    ///
    /// # Safety
    ///
    /// Do not destroy it.
    #[cfg(feature = "unsafe-raw")]
    pub unsafe fn as_raw(&self) -> (&wgpu::Sampler,) {
        (&self.raw,)
    }
}

/// What a [`Binding`] holds.
#[derive(Clone, Debug)]
enum Kind {
    /// A free slot: nothing is bound, the slot number is only reserved.
    None,
    /// A whole buffer.
    Buffer(Buffer),
    /// A whole image, seen with the view dimension of its kind and all its
    /// mip levels.
    Image(Image),
    /// A sampler.
    Sampler(Sampler),
}

/// One resource bound to a shader. Bindings are numbered in the order they
/// are given: the i-th binding is `@group(0) @binding(i)`.
///
/// Buffers are bound as buffers, images as textures (or as storage textures
/// if the image was created with `storage(true)` and the shader declares
/// one), samplers as samplers.
#[derive(Clone, Debug)]
pub struct Binding {
    /// The bound resource.
    kind: Kind,
}

impl Binding {
    /// Binds a buffer.
    pub fn buffer(buffer: &Buffer) -> Binding {
        Binding {
            kind: Kind::Buffer(buffer.clone()),
        }
    }

    /// Binds an image.
    pub fn image(image: &Image) -> Binding {
        Binding {
            kind: Kind::Image(image.clone()),
        }
    }

    /// Binds a sampler.
    pub fn sampler(sampler: &Sampler) -> Binding {
        Binding {
            kind: Kind::Sampler(sampler.clone()),
        }
    }

    /// A free slot. Bindings are numbered by position, so this keeps the
    /// numbers of the following bindings while binding nothing; use it for
    /// a slot the shader does not declare (its layout is derived from the
    /// shader, and an entry for an undeclared slot would be rejected).
    pub fn none() -> Binding {
        Binding { kind: Kind::None }
    }

    /// GPU connection of the bound resource, if any.
    fn gpu(&self) -> Option<&Gpu> {
        match &self.kind {
            Kind::None => None,
            Kind::Buffer(b) => Some(b.gpu()),
            Kind::Image(i) => Some(i.gpu()),
            Kind::Sampler(s) => Some(&s.gpu),
        }
    }
}

impl From<&Buffer> for Binding {
    fn from(buffer: &Buffer) -> Self {
        Binding::buffer(buffer)
    }
}

impl From<&Image> for Binding {
    fn from(image: &Image) -> Self {
        Binding::image(image)
    }
}

impl From<&Sampler> for Binding {
    fn from(sampler: &Sampler) -> Self {
        Binding::sampler(sampler)
    }
}

/// Fails with [`ErrorKind::ForeignResource`] if any binding belongs to a
/// different GPU connection than `gpu`.
pub(crate) fn ensure_same_gpu(gpu: &Gpu, bindings: &[Binding]) -> Result<()> {
    if bindings
        .iter()
        .filter_map(Binding::gpu)
        .any(|other| !gpu.same(other))
    {
        return Err(Error::new(
            ErrorKind::ForeignResource,
            "a bound resource belongs to a different Gpu",
        ));
    }
    Ok(())
}

/// Whether the slice binds nothing at all.
fn all_free(bindings: &[Binding]) -> bool {
    bindings.iter().all(|b| matches!(b.kind, Kind::None))
}

/// Builds one bind group from `bindings`; free slots add no entry.
pub(crate) fn make_bind_group(
    gpu: &Gpu,
    layout: &wgpu::BindGroupLayout,
    bindings: &[Binding],
) -> Result<wgpu::BindGroup> {
    let views: Vec<Option<wgpu::TextureView>> = bindings
        .iter()
        .map(|binding| match &binding.kind {
            Kind::Image(image) => Some(image.raw().create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(image.kind().view_dimension()),
                // Depth/stencil images are bound as their depth aspect.
                aspect: if image.format().has_stencil() {
                    wgpu::TextureAspect::DepthOnly
                } else {
                    wgpu::TextureAspect::All
                },
                ..Default::default()
            })),
            _ => None,
        })
        .collect();
    let mut entries = Vec::with_capacity(bindings.len());
    for (index, (binding, view)) in bindings.iter().zip(&views).enumerate() {
        let slot = u32::try_from(index)
            .map_err(|_| Error::new(ErrorKind::OutOfBounds, "too many bindings"))?;
        let resource = match (&binding.kind, view) {
            (Kind::None, _) => continue,
            (Kind::Buffer(buffer), _) => buffer.raw().as_entire_binding(),
            (Kind::Sampler(sampler), _) => wgpu::BindingResource::Sampler(&sampler.raw),
            (Kind::Image(_), Some(view)) => wgpu::BindingResource::TextureView(view),
            (Kind::Image(_), None) => {
                return Err(Error::new(
                    ErrorKind::Internal,
                    "image view was not created",
                ));
            }
        };
        entries.push(wgpu::BindGroupEntry {
            binding: slot,
            resource,
        });
    }
    Ok(gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout,
        entries: &entries,
    }))
}

/// Builds the bind groups of a command: group 0 from `bindings` and, if
/// `shared` is not empty, group 1 from `shared`. The result is empty when
/// nothing is bound; the i-th group is set as group i.
pub(crate) fn make_groups(
    gpu: &Gpu,
    layout_of: &dyn Fn(u32) -> wgpu::BindGroupLayout,
    bindings: &[Binding],
    shared: &[Binding],
) -> Result<Vec<wgpu::BindGroup>> {
    if all_free(bindings) && all_free(shared) {
        return Ok(Vec::new());
    }
    let mut groups = vec![make_bind_group(gpu, &layout_of(0), bindings)?];
    if !all_free(shared) {
        groups.push(make_bind_group(gpu, &layout_of(1), shared)?);
    }
    Ok(groups)
}

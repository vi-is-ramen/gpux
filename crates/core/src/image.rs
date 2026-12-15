//! Pixel storage: flat images, volumes, layers and cube maps.

use std::sync::Arc;

use mac::struc;

use crate::{
    error::{Error, ErrorKind, Result},
    format::PixelFormat,
    gpu::Gpu,
    mips,
    pipeline::{self, DrawSpec, OwnedTarget, Pipeline},
    pod::{self, Pod},
    util::shield,
    wait::{self, MapSlot, MapWait},
};

/// Shape of an [`Image`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ImageKind {
    /// One flat rectangle (the classic 2D texture).
    #[default]
    Flat,
    /// A 3D block of pixels: the given number of slices along z.
    Volume(u32),
    /// A stack of the given number of same-sized 2D layers.
    Layers(u32),
    /// A cube map: six square faces, one per direction.
    Cube,
}

impl ImageKind {
    /// Number of z slices (more than 1 only for volumes).
    fn depth(self) -> u32 {
        match self {
            Self::Volume(depth) => depth,
            _ => 1,
        }
    }

    /// Number of array layers (6 for cube maps).
    fn layers(self) -> u32 {
        match self {
            Self::Layers(layers) => layers,
            Self::Cube => 6,
            _ => 1,
        }
    }

    /// Total number of addressable slices and layers.
    fn slices(self) -> u32 {
        self.depth() * self.layers()
    }

    /// Backend texture dimension.
    fn dimension(self) -> wgpu::TextureDimension {
        match self {
            Self::Volume(_) => wgpu::TextureDimension::D3,
            _ => wgpu::TextureDimension::D2,
        }
    }

    /// Backend view dimension for whole-image bindings.
    pub(crate) fn view_dimension(self) -> wgpu::TextureViewDimension {
        match self {
            Self::Volume(_) => wgpu::TextureViewDimension::D3,
            Self::Layers(_) => wgpu::TextureViewDimension::D2Array,
            Self::Cube => wgpu::TextureViewDimension::Cube,
            Self::Flat => wgpu::TextureViewDimension::D2,
        }
    }
}

/// Size, format and layout of an [`Image`]. Construct with
/// `ImageSpec::build()`; `width` and `height` are required.
#[struc(build)]
#[derive(Clone, Debug)]
pub struct ImageSpec {
    /// Width in pixels, non-zero.
    #[get]
    width: u32,
    /// Height in pixels, non-zero.
    #[get]
    height: u32,
    /// Pixel format.
    #[get]
    #[default = PixelFormat::Rgba8]
    format: PixelFormat,
    /// Allow shaders to write the image as a storage texture. Not every
    /// format supports it; unsupported combinations are `Validation` errors.
    #[get]
    #[default]
    storage: bool,
    /// Number of mip levels: 1 (default) for none, or 0 for a full chain
    /// down to a single pixel. Level `n` has half the size of level `n - 1`.
    #[get]
    #[default = 1]
    mip_levels: u32,
    /// Number of samples per pixel for multisampled drawing: 1 (default) or
    /// more (usually 4). Multisampled images cannot have mip levels. Color
    /// images resolve automatically, so reading, binding and copying always
    /// see the resolved pixels.
    #[get]
    #[default = 1]
    samples: u32,
    /// Shape of the image.
    #[get]
    #[default]
    kind: ImageKind,
}

/// A rectangle of one mip level of an [`Image`]. Construct with
/// `Region::build()`; `width` and `height` are required, the origin and the
/// level default to zero. For compressed formats every field must be a
/// multiple of the block size.
#[struc(build)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    /// Left edge in pixels.
    #[get]
    #[default]
    pub(crate) x: u32,
    /// Top edge in pixels.
    #[get]
    #[default]
    pub(crate) y: u32,
    /// First volume slice or array/cube layer touched.
    #[get]
    #[default]
    pub(crate) z: u32,
    /// Width in pixels.
    #[get]
    pub(crate) width: u32,
    /// Height in pixels.
    #[get]
    pub(crate) height: u32,
    /// Mip level; coordinates and size refer to that level.
    #[get]
    #[default]
    pub(crate) level: u32,
    /// Number of volume slices or array/cube layers touched.
    #[get]
    #[default = 1]
    pub(crate) layers: u32,
}

impl Region {
    /// The whole of level 0 with `layers` slices or layers.
    pub(crate) fn full(width: u32, height: u32, layers: u32) -> Region {
        Region {
            x: 0,
            y: 0,
            z: 0,
            width,
            height,
            level: 0,
            layers,
        }
    }
}

/// Usage flags of a color image's main texture: sampled and copied in both
/// directions, drawn into if the format allows, optionally written by
/// shaders.
fn color_usage(storage: bool, renderable: bool) -> wgpu::TextureUsages {
    let mut usage = wgpu::TextureUsages::TEXTURE_BINDING
        | wgpu::TextureUsages::COPY_SRC
        | wgpu::TextureUsages::COPY_DST;
    if renderable {
        usage |= wgpu::TextureUsages::RENDER_ATTACHMENT;
    }
    if storage {
        usage |= wgpu::TextureUsages::STORAGE_BINDING;
    }
    usage
}

/// Rounds a row size up to the backend's copy alignment.
fn align_row(bytes: u32) -> Option<u32> {
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    bytes.checked_add(align - 1).map(|v| v & !(align - 1))
}

/// View of one mip level and one slice/layer, usable as a render
/// attachment.
fn level_view(
    texture: &wgpu::Texture,
    kind: ImageKind,
    level: u32,
    layer: u32,
) -> Result<wgpu::TextureView> {
    shield(|| {
        Ok(match kind {
            // 3D textures have no array layers; the pass picks the slice
            // (`depth_slice` of the color attachment).
            ImageKind::Volume(_) => texture.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D3),
                base_mip_level: level,
                mip_level_count: Some(1),
                ..Default::default()
            }),
            _ => texture.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_mip_level: level,
                mip_level_count: Some(1),
                base_array_layer: layer,
                array_layer_count: Some(1),
                ..Default::default()
            }),
        })
    })
}

/// A texture readback in flight: a staging buffer being mapped.
pub(crate) struct Readback {
    /// Staging buffer holding the copied rows.
    staging: wgpu::Buffer,
    /// Mailbox completed when the mapping finished.
    slot: Arc<MapSlot>,
    /// Row size in the staging buffer.
    padded: usize,
    /// Row size returned to the caller.
    unpadded: usize,
    /// Number of rows (block rows, over all layers).
    total_rows: usize,
}

/// Submits the copy of `region` of `texture` into a staging buffer and
/// requests its mapping. The region must be validated by the caller.
/// Returns `None` for an empty region.
pub(crate) fn start_texture_read(
    gpu: &Gpu,
    texture: &wgpu::Texture,
    format: PixelFormat,
    region: &Region,
) -> Result<Option<Readback>> {
    if region.width == 0 || region.height == 0 || region.layers == 0 {
        return Ok(None);
    }
    let too_big = || Error::new(ErrorKind::OutOfBounds, "image row is too large");
    let (block_w, block_h) = format.block_extent();
    let unpadded = region
        .width
        .div_ceil(block_w)
        .checked_mul(format.block_bytes())
        .ok_or_else(too_big)?;
    let padded = align_row(unpadded).ok_or_else(too_big)?;
    let rows = region.height.div_ceil(block_h);
    let size = u64::from(padded) * u64::from(rows) * u64::from(region.layers);
    let slot = Arc::new(MapSlot::default());
    let (staging, encoder) = shield(|| {
        let device = gpu.device();
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpux-image-readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: region.level,
                origin: wgpu::Origin3d {
                    x: region.x,
                    y: region.y,
                    z: region.z,
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(rows),
                },
            },
            wgpu::Extent3d {
                width: region.width,
                height: region.height,
                depth_or_array_layers: region.layers,
            },
        );
        Ok((staging, encoder))
    })?;
    gpu.submit_encoder(encoder)?;
    shield(|| {
        let callback_slot = Arc::clone(&slot);
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                callback_slot.complete(result.map_err(|e| e.to_string()));
            });
        Ok(())
    })?;
    let to_usize = |n: u32| usize::try_from(n).map_err(|_| too_big());
    Ok(Some(Readback {
        staging,
        slot,
        padded: to_usize(padded)?,
        unpadded: to_usize(unpadded)?,
        total_rows: to_usize(rows)?
            .checked_mul(to_usize(region.layers)?)
            .ok_or_else(too_big)?,
    }))
}

/// Removes row padding from the mapped staging data and releases it.
pub(crate) fn finish_texture_read(
    gpu: &Gpu,
    readback: Readback,
    waited: core::result::Result<(), String>,
) -> Result<Vec<u8>> {
    if let Some(err) = gpu.lost_error() {
        return Err(err);
    }
    waited.map_err(|message| Error::new(ErrorKind::Mapping, message))?;
    let rows = {
        let view = readback
            .staging
            .slice(..)
            .get_mapped_range()
            .map_err(|e| Error::new(ErrorKind::Validation, e.to_string()))?;
        let bytes: &[u8] = &view;
        let mut out = Vec::with_capacity(readback.unpadded.saturating_mul(readback.total_rows));
        let mut count = 0usize;
        for row in bytes.chunks(readback.padded) {
            if let Some(pixels) = row.get(..readback.unpadded) {
                out.extend_from_slice(pixels);
                count += 1;
            }
        }
        (count == readback.total_rows).then_some(out)
    };
    readback.staging.unmap();
    let data = rows
        .ok_or_else(|| Error::new(ErrorKind::Internal, "mapped range shorter than the region"))?;
    gpu.note_read(data.len() as u64);
    gpu.check()?;
    Ok(data)
}

/// Reads `region` of `texture` back to the CPU, tightly packed.
pub(crate) async fn read_texture(
    gpu: &Gpu,
    texture: &wgpu::Texture,
    format: PixelFormat,
    region: &Region,
) -> Result<Vec<u8>> {
    let Some(readback) = start_texture_read(gpu, texture, format, region)? else {
        return Ok(Vec::new());
    };
    let waited = MapWait::new(Arc::clone(&readback.slot), gpu.device().clone()).await;
    finish_texture_read(gpu, readback, waited)
}

/// Blocking variant of [`read_texture`].
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn read_texture_blocking(
    gpu: &Gpu,
    texture: &wgpu::Texture,
    format: PixelFormat,
    region: &Region,
) -> Result<Vec<u8>> {
    let Some(readback) = start_texture_read(gpu, texture, format, region)? else {
        return Ok(Vec::new());
    };
    let waited = wait::wait_blocking(gpu.device(), &readback.slot)
        .map_err(|e| gpu.lost_error().unwrap_or(e))?;
    finish_texture_read(gpu, readback, waited)
}

/// A grid of pixels living on the GPU: flat, a volume, a stack of layers or
/// a cube map.
///
/// Rows are tightly packed at the API level: writes and reads never expose
/// backend row padding. Cloning yields another handle to the same pixels.
///
/// Depth images (see [`PixelFormat::is_depth`]) are render targets only:
/// they cannot be written, read or given mip levels, except that they can be
/// bound to shaders (for example as shadow maps).
#[derive(Clone, Debug)]
pub struct Image {
    /// Owning GPU connection.
    gpu: Gpu,
    /// Main backend texture: the readable, bindable one. For multisampled
    /// depth images it is the multisampled texture itself.
    raw: wgpu::Texture,
    /// Hidden multisampled color texture, drawn into and resolved to `raw`.
    msaa: Option<wgpu::Texture>,
    /// Width in pixels.
    width: u32,
    /// Height in pixels.
    height: u32,
    /// Pixel format.
    format: PixelFormat,
    /// Number of mip levels.
    mip_levels: u32,
    /// Samples per pixel.
    samples: u32,
    /// Shape of the image.
    kind: ImageKind,
}

impl Image {
    /// Creates an image; see [`Gpu::create_image`].
    #[allow(clippy::manual_is_multiple_of)] // is_multiple_of is newer than rust-version
    pub(crate) fn create(gpu: &Gpu, spec: &ImageSpec) -> Result<Image> {
        let kind = spec.kind;
        let depth = spec.format.is_depth();
        let compressed = spec.format.is_compressed();
        if spec.width == 0 || spec.height == 0 || kind.slices() == 0 {
            return Err(Error::new(
                ErrorKind::OutOfBounds,
                "image size must be non-zero",
            ));
        }
        if spec.samples == 0 {
            return Err(Error::new(
                ErrorKind::OutOfBounds,
                "the sample count must be at least 1",
            ));
        }
        if let Some(feature) = spec.format.feature()
            && !gpu.supports(feature)
        {
            return Err(Error::new(
                ErrorKind::Unsupported,
                format!(
                    "{:?} needs {feature:?}; ask for it in GpuOptions",
                    spec.format
                ),
            ));
        }
        if compressed {
            let (block_w, block_h) = spec.format.block_extent();
            if spec.width % block_w != 0 || spec.height % block_h != 0 {
                return Err(Error::new(
                    ErrorKind::Misaligned,
                    "compressed images must be a multiple of the 4x4 block in size",
                ));
            }
            if spec.storage || spec.samples > 1 || matches!(kind, ImageKind::Volume(_)) {
                return Err(Error::new(
                    ErrorKind::Validation,
                    "compressed images cannot be storage, multisampled or volumes",
                ));
            }
        }
        if kind == ImageKind::Cube && spec.width != spec.height {
            return Err(Error::new(
                ErrorKind::Validation,
                "cube map faces must be square",
            ));
        }
        if kind != ImageKind::Flat && spec.samples > 1 {
            return Err(Error::new(
                ErrorKind::Validation,
                "only flat images can be multisampled",
            ));
        }
        if kind == ImageKind::Cube && spec.storage {
            return Err(Error::new(
                ErrorKind::Validation,
                "cube maps cannot be storage images",
            ));
        }
        if depth && kind != ImageKind::Flat {
            return Err(Error::new(
                ErrorKind::Validation,
                "depth images must be flat",
            ));
        }
        let full_chain = 32
            - spec
                .width
                .max(spec.height)
                .max(kind.depth())
                .leading_zeros();
        let mips = if spec.mip_levels == 0 {
            full_chain
        } else {
            spec.mip_levels
        };
        if mips > full_chain {
            return Err(Error::new(
                ErrorKind::OutOfBounds,
                format!(
                    "an image of {}x{} has at most {full_chain} mip levels",
                    spec.width, spec.height
                ),
            ));
        }
        if spec.samples > 1 && mips > 1 {
            return Err(Error::new(
                ErrorKind::Validation,
                "multisampled images cannot have mip levels",
            ));
        }
        if depth && mips > 1 {
            return Err(Error::new(
                ErrorKind::Validation,
                "depth images cannot have mip levels",
            ));
        }
        let size = wgpu::Extent3d {
            width: spec.width,
            height: spec.height,
            depth_or_array_layers: kind.slices(),
        };
        let (raw, msaa) = shield(|| {
            let device = gpu.device();
            let make = |sample_count: u32, mip_level_count: u32, usage: wgpu::TextureUsages| {
                device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("gpux-image"),
                    size,
                    mip_level_count,
                    sample_count,
                    dimension: kind.dimension(),
                    format: spec.format.to_wgpu(),
                    usage,
                    view_formats: &[],
                    texture_binding_view_dimension: Some(kind.view_dimension()),
                })
            };
            if depth {
                let usage =
                    wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
                Ok((make(spec.samples, 1, usage), None))
            } else {
                let raw = make(1, mips, color_usage(spec.storage, !compressed));
                let msaa = (spec.samples > 1)
                    .then(|| make(spec.samples, 1, wgpu::TextureUsages::RENDER_ATTACHMENT));
                Ok((raw, msaa))
            }
        })?;
        gpu.check()?;
        Ok(Image {
            gpu: gpu.clone(),
            raw,
            msaa,
            width: spec.width,
            height: spec.height,
            format: spec.format,
            kind,
            mip_levels: mips,
            samples: spec.samples,
        })
    }

    /// Shape of the image.
    pub fn kind(&self) -> ImageKind {
        self.kind
    }

    /// Number of z slices (1 unless the image is a volume).
    pub fn depth(&self) -> u32 {
        self.kind.depth()
    }

    /// Number of array layers (6 for cube maps, 1 for flat and volumes).
    pub fn layers(&self) -> u32 {
        self.kind.layers()
    }

    /// Width in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Height in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Pixel format.
    pub fn format(&self) -> PixelFormat {
        self.format
    }

    /// Number of mip levels (1 means no mip chain).
    pub fn mip_levels(&self) -> u32 {
        self.mip_levels
    }

    /// Samples per pixel (1 means not multisampled).
    pub fn samples(&self) -> u32 {
        self.samples
    }

    /// Main backend texture, for use inside the crate.
    pub(crate) fn raw(&self) -> &wgpu::Texture {
        &self.raw
    }

    /// Owning GPU connection.
    pub(crate) fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    /// View usable as a depth attachment (mip level 0).
    pub(crate) fn attachment_view(&self) -> wgpu::TextureView {
        self.raw.create_view(&wgpu::TextureViewDescriptor {
            base_mip_level: 0,
            mip_level_count: Some(1),
            ..Default::default()
        })
    }

    /// Fails for depth images, whose contents cannot be copied.
    pub(crate) fn ensure_color(&self) -> Result<()> {
        if self.format.is_depth() {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "depth images are render targets only",
            ));
        }
        Ok(())
    }

    /// Size of a mip level in pixels.
    fn level_size(&self, level: u32) -> Result<(u32, u32)> {
        if level >= self.mip_levels {
            return Err(Error::new(
                ErrorKind::OutOfBounds,
                format!(
                    "mip level {level} does not exist (the image has {})",
                    self.mip_levels
                ),
            ));
        }
        Ok(((self.width >> level).max(1), (self.height >> level).max(1)))
    }

    /// The whole of mip level 0, every slice and layer.
    fn full_region(&self) -> Region {
        Region::full(self.width, self.height, self.kind.slices())
    }

    /// Checks that `region` lies inside its mip level (and is block aligned
    /// for compressed formats). Empty regions are always accepted.
    #[allow(clippy::manual_is_multiple_of)] // is_multiple_of is newer than rust-version
    pub(crate) fn check_region(&self, region: &Region) -> Result<()> {
        if region.width == 0 || region.height == 0 || region.layers == 0 {
            return Ok(());
        }
        let (level_width, level_height) = self.level_size(region.level)?;
        let fits_xy = region
            .x
            .checked_add(region.width)
            .is_some_and(|end| end <= level_width)
            && region
                .y
                .checked_add(region.height)
                .is_some_and(|end| end <= level_height);
        let fits_z = region
            .z
            .checked_add(region.layers)
            .is_some_and(|end| end <= self.kind.slices());
        if !(fits_xy && fits_z) {
            return Err(Error::new(
                ErrorKind::OutOfBounds,
                "the region exceeds the image",
            ));
        }
        let (block_w, block_h) = self.format.block_extent();
        if region.x % block_w != 0
            || region.width % block_w != 0
            || region.y % block_h != 0
            || region.height % block_h != 0
        {
            return Err(Error::new(
                ErrorKind::Misaligned,
                "regions of compressed images must be multiples of the 4x4 block",
            ));
        }
        Ok(())
    }

    /// Size in bytes of `width` pixels of one row (of blocks).
    pub(crate) fn row_bytes(&self, width: u32) -> Result<u32> {
        width
            .div_ceil(self.format.block_extent().0)
            .checked_mul(self.format.block_bytes())
            .ok_or_else(|| Error::new(ErrorKind::OutOfBounds, "image row is too large"))
    }

    /// Number of rows (of blocks) in `height` pixels.
    pub(crate) fn block_rows(&self, height: u32) -> u32 {
        height.div_ceil(self.format.block_extent().1)
    }

    /// Backend copy location of a region.
    pub(crate) fn copy_info(&self, region: &Region) -> wgpu::TexelCopyTextureInfo<'_> {
        wgpu::TexelCopyTextureInfo {
            texture: &self.raw,
            mip_level: region.level,
            origin: wgpu::Origin3d {
                x: region.x,
                y: region.y,
                z: region.z,
            },
            aspect: wgpu::TextureAspect::All,
        }
    }

    /// Replaces all pixels of level 0. `data` must hold exactly the tightly
    /// packed bytes of every slice and layer.
    pub fn write(&self, data: &[u8]) -> Result<()> {
        self.write_region(&self.full_region(), data)
    }

    /// Replaces the pixels of `region`. `data` must hold exactly the tightly
    /// packed bytes of the region (rows of blocks for compressed formats,
    /// every slice and layer of the region). An empty region is a no-op.
    pub fn write_region(&self, region: &Region, data: &[u8]) -> Result<()> {
        self.ensure_color()?;
        self.check_region(region)?;
        if region.width == 0 || region.height == 0 || region.layers == 0 {
            return Ok(());
        }
        let row = self.row_bytes(region.width)?;
        let rows = self.block_rows(region.height);
        let expected = u64::from(row) * u64::from(rows) * u64::from(region.layers);
        let actual = u64::try_from(data.len()).unwrap_or(u64::MAX);
        if actual != expected {
            return Err(Error::new(
                ErrorKind::OutOfBounds,
                format!("expected exactly {expected} bytes, got {actual}"),
            ));
        }
        shield(|| {
            self.gpu.queue().write_texture(
                self.copy_info(region),
                data,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    // Required by the backend whenever more than one slice
                    // is copied.
                    rows_per_image: Some(rows),
                },
                wgpu::Extent3d {
                    width: region.width,
                    height: region.height,
                    depth_or_array_layers: region.layers,
                },
            );
            Ok(())
        })?;
        self.gpu.note_written(expected);
        self.gpu.check()
    }

    /// Typed variant of [`Image::write`].
    pub fn write_slice<T: Pod>(&self, values: &[T]) -> Result<()> {
        self.write(pod::cast_slice(values))
    }

    /// Copies all pixels of level 0 back to the CPU, tightly packed.
    pub async fn read(&self) -> Result<Vec<u8>> {
        self.read_region(&self.full_region()).await
    }

    /// Copies the pixels of `region` back to the CPU, tightly packed.
    pub async fn read_region(&self, region: &Region) -> Result<Vec<u8>> {
        self.ensure_color()?;
        self.check_region(region)?;
        read_texture(&self.gpu, &self.raw, self.format, region).await
    }

    /// Blocking variant of [`Image::read`]. Not available on wasm.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_blocking(&self) -> Result<Vec<u8>> {
        self.read_region_blocking(&self.full_region())
    }

    /// Blocking variant of [`Image::read_region`]. Not available on wasm.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_region_blocking(&self, region: &Region) -> Result<Vec<u8>> {
        self.ensure_color()?;
        self.check_region(region)?;
        read_texture_blocking(&self.gpu, &self.raw, self.format, region)
    }

    /// Typed variant of [`Image::read_blocking`]. Not available on wasm.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_as_blocking<T: Pod>(&self) -> Result<Vec<T>> {
        pod::vec_from_bytes(&self.read_blocking()?)
    }

    /// What a draw into one mip level and one slice/layer renders to. For
    /// volumes `layer` is the z slice.
    pub(crate) fn draw_target(&self, level: u32, layer: u32) -> Result<OwnedTarget> {
        self.ensure_color()?;
        if self.format.is_compressed() {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "compressed images cannot be drawn into",
            ));
        }
        let size = self.level_size(level)?;
        let bound = match self.kind {
            ImageKind::Volume(depth) => (depth >> level).max(1),
            other => other.slices(),
        };
        if layer >= bound {
            return Err(Error::new(
                ErrorKind::OutOfBounds,
                format!("layer {layer} does not exist (the image has {bound})"),
            ));
        }
        if self.samples > 1 && layer != 0 {
            return Err(Error::new(
                ErrorKind::Validation,
                "multisampled images can only be drawn into as a whole",
            ));
        }
        let (view, resolve) = match &self.msaa {
            Some(msaa) => (
                level_view(msaa, self.kind, 0, 0)?,
                Some(level_view(&self.raw, self.kind, level, layer)?),
            ),
            None => (level_view(&self.raw, self.kind, level, layer)?, None),
        };
        Ok(OwnedTarget {
            view,
            resolve,
            format: self.format,
            samples: self.samples,
            size,
            slice: matches!(self.kind, ImageKind::Volume(_)).then_some(layer),
        })
    }

    /// Draws into one mip level and one slice/layer of this image; see
    /// [`DrawSpec`]. For volumes `layer` is the z slice. Multisampled
    /// images only have level 0 and layer 0.
    pub fn draw_at(
        &self,
        level: u32,
        layer: u32,
        pipeline: &Pipeline,
        spec: &DrawSpec,
    ) -> Result<()> {
        let target = self.draw_target(level, layer)?;
        pipeline::draw_to_view(&self.gpu, pipeline, &target.borrow(), spec, None)
    }

    /// Draws into level 0, layer 0 of this image; see [`DrawSpec`].
    /// Multisampled images are resolved after the draw.
    pub fn draw(&self, pipeline: &Pipeline, spec: &DrawSpec) -> Result<()> {
        self.draw_at(0, 0, pipeline, spec)
    }

    /// Fills the mip levels above 0 by repeated linear downsampling of
    /// level 0, for every slice and layer (volumes are filtered in 3D).
    /// Needs a format that can be rendered to and filtered: compressed and
    /// integer formats are `Unsupported`, and 32-bit float formats need
    /// [`Feature::Float32Filterable`](crate::Feature::Float32Filterable).
    pub fn generate_mips(&self) -> Result<()> {
        self.ensure_color()?;
        if self.format.is_compressed() || self.format.is_integer() {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "mip generation needs a renderable, filterable color format",
            ));
        }
        match self.kind {
            ImageKind::Volume(depth) => {
                mips::generate_volume(&self.gpu, &self.raw, self.format, self.mip_levels, depth)
            }
            _ => {
                for slice in 0..self.kind.slices() {
                    mips::generate(&self.gpu, &self.raw, self.format, self.mip_levels, slice)?;
                }
                Ok(())
            }
        }
    }

    /// Raw backend texture (the main, resolved one).
    ///
    /// # Safety
    ///
    /// The texture has texture-binding and copy usages, plus
    /// render-attachment unless the format is compressed (render-attachment
    /// and texture-binding only for depth images). Do not destroy it.
    #[cfg(feature = "unsafe-raw")]
    pub unsafe fn as_raw(&self) -> (&wgpu::Texture,) {
        (&self.raw,)
    }
}

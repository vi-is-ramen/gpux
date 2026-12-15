//! Command batches: several operations in one submit, and copies between
//! buffers and images.

use std::fmt;

use crate::{
    buffer::Buffer,
    error::{Error, ErrorKind, Result},
    gpu::Gpu,
    image::{Image, Region},
    kernel::{DispatchSpec, Kernel},
    pipeline::{self, DrawSpec, Pipeline},
    util::{round_up4, shield},
};

/// A recorder of GPU operations that are submitted together.
///
/// Operations run in the order they were recorded. Nothing happens until
/// [`Batch::submit`]; dropping a batch discards it. A failed call leaves
/// the operations recorded before it in place. Every operation is
/// validated when it is recorded, so a batch that was accepted does not
/// fail later for reasons gpux can check.
///
/// ```no_run
/// # extern crate gpux_core as gpux;
/// # fn demo(gpu: &gpux::Gpu, a: &gpux::Buffer, b: &gpux::Buffer) -> gpux::Result<()> {
/// let mut batch = gpu.batch()?;
/// batch.copy_buffer(a, 0, b, 0, a.len())?;
/// batch.submit()?;
/// # Ok(())
/// # }
/// ```
pub struct Batch {
    /// Owning GPU connection.
    gpu: Gpu,
    /// Backend encoder collecting the commands.
    encoder: wgpu::CommandEncoder,
}

impl fmt::Debug for Batch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Batch").finish_non_exhaustive()
    }
}

impl Gpu {
    /// Starts recording a [`Batch`].
    pub fn batch(&self) -> Result<Batch> {
        let encoder = shield(|| {
            Ok(self
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default()))
        })?;
        Ok(Batch {
            gpu: self.clone(),
            encoder,
        })
    }
}

/// Error for a range outside of a resource.
fn out_of_bounds() -> Error {
    Error::new(ErrorKind::OutOfBounds, "the range exceeds the resource")
}

impl Batch {
    /// Fails if a resource belongs to another GPU connection.
    fn same(&self, other: &Gpu) -> Result<()> {
        if self.gpu.same(other) {
            Ok(())
        } else {
            Err(Error::new(
                ErrorKind::ForeignResource,
                "a resource belongs to a different Gpu",
            ))
        }
    }

    /// Copies `len` bytes between buffers. Offsets must be multiples of 4;
    /// `len` must be a multiple of 4 unless the range ends at the end of
    /// both buffers. The ranges of one buffer must not overlap.
    pub fn copy_buffer(
        &mut self,
        src: &Buffer,
        src_offset: u64,
        dst: &Buffer,
        dst_offset: u64,
        len: u64,
    ) -> Result<&mut Self> {
        self.same(src.gpu())?;
        self.same(dst.gpu())?;
        let src_end = src_offset.checked_add(len).ok_or_else(out_of_bounds)?;
        let dst_end = dst_offset.checked_add(len).ok_or_else(out_of_bounds)?;
        if src_end > src.len() || dst_end > dst.len() {
            return Err(out_of_bounds());
        }
        if len == 0 {
            return Ok(self);
        }
        if src_offset & 3 != 0 || dst_offset & 3 != 0 {
            return Err(Error::new(
                ErrorKind::Misaligned,
                "buffer copy offsets must be multiples of 4",
            ));
        }
        let size = if len & 3 == 0 {
            len
        } else if src_end == src.len() && dst_end == dst.len() {
            round_up4(len).ok_or_else(out_of_bounds)?
        } else {
            return Err(Error::new(
                ErrorKind::Misaligned,
                "a copy length that is not a multiple of 4 must reach the end of both buffers",
            ));
        };
        let encoder = &mut self.encoder;
        shield(|| {
            encoder.copy_buffer_to_buffer(src.raw(), src_offset, dst.raw(), dst_offset, size);
            Ok(())
        })?;
        Ok(self)
    }

    /// Copies tightly packed pixels from `src` (starting at byte `offset`)
    /// into `region` of `dst`. The buffer layout is the layout of
    /// [`Image::write_region`]. `offset` must be a multiple of 4 and of the
    /// pixel (block) size.
    ///
    /// Rows whose size is a multiple of 256 bytes are copied with one
    /// command; other rows are copied one by one, which needs the row size
    /// to be a multiple of 4 and of the block size.
    pub fn copy_buffer_to_image(
        &mut self,
        src: &Buffer,
        offset: u64,
        dst: &Image,
        region: &Region,
    ) -> Result<&mut Self> {
        self.buffer_image(src, offset, dst, region, true)?;
        Ok(self)
    }

    /// Copies `region` of `src` into `dst` starting at byte `offset`, tightly
    /// packed like [`Image::read_region`]; the alignment rules are those of
    /// [`Batch::copy_buffer_to_image`].
    pub fn copy_image_to_buffer(
        &mut self,
        src: &Image,
        region: &Region,
        dst: &Buffer,
        offset: u64,
    ) -> Result<&mut Self> {
        self.buffer_image(dst, offset, src, region, false)?;
        Ok(self)
    }

    /// Shared implementation of both buffer/image copies.
    fn buffer_image(
        &mut self,
        buffer: &Buffer,
        offset: u64,
        image: &Image,
        region: &Region,
        to_image: bool,
    ) -> Result<()> {
        self.same(buffer.gpu())?;
        self.same(image.gpu())?;
        image.ensure_color()?;
        image.check_region(region)?;
        if region.width == 0 || region.height == 0 || region.layers == 0 {
            return Ok(());
        }
        let row = image.row_bytes(region.width)?;
        let rows = image.block_rows(region.height);
        let total = u64::from(row) * u64::from(rows) * u64::from(region.layers);
        if offset
            .checked_add(total)
            .is_none_or(|end| end > buffer.len())
        {
            return Err(out_of_bounds());
        }
        let align = u64::from(image.format().block_bytes().max(4));
        if !offset.is_multiple_of(align) {
            return Err(Error::new(
                ErrorKind::Misaligned,
                format!("the buffer offset must be a multiple of {align}"),
            ));
        }
        let single = row % wgpu::COPY_BYTES_PER_ROW_ALIGNMENT == 0;
        if !single && u64::from(row) % align != 0 {
            return Err(Error::new(
                ErrorKind::Misaligned,
                format!(
                    "a row of {row} bytes is neither a multiple of 256 nor of {align}; pad the buffer rows"
                ),
            ));
        }
        let block_h = image.format().block_extent().1;
        let encoder = &mut self.encoder;
        shield(|| {
            let copy = |encoder: &mut wgpu::CommandEncoder,
                        texture: wgpu::TexelCopyTextureInfo<'_>,
                        layout: wgpu::TexelCopyBufferLayout,
                        extent: wgpu::Extent3d| {
                let buffer_info = wgpu::TexelCopyBufferInfo {
                    buffer: buffer.raw(),
                    layout,
                };
                if to_image {
                    encoder.copy_buffer_to_texture(buffer_info, texture, extent);
                } else {
                    encoder.copy_texture_to_buffer(texture, buffer_info, extent);
                }
            };
            if single {
                copy(
                    encoder,
                    image.copy_info(region),
                    wgpu::TexelCopyBufferLayout {
                        offset,
                        bytes_per_row: Some(row),
                        rows_per_image: Some(rows),
                    },
                    wgpu::Extent3d {
                        width: region.width,
                        height: region.height,
                        depth_or_array_layers: region.layers,
                    },
                );
            } else {
                for layer in 0..region.layers {
                    for r in 0..rows {
                        let at = Region {
                            y: region.y + r * block_h,
                            z: region.z + layer,
                            ..*region
                        };
                        let row_offset = offset
                            + (u64::from(layer) * u64::from(rows) + u64::from(r)) * u64::from(row);
                        copy(
                            encoder,
                            image.copy_info(&at),
                            wgpu::TexelCopyBufferLayout {
                                offset: row_offset,
                                bytes_per_row: None,
                                rows_per_image: None,
                            },
                            wgpu::Extent3d {
                                width: region.width,
                                height: block_h,
                                depth_or_array_layers: 1,
                            },
                        );
                    }
                }
            }
            Ok(())
        })
    }

    /// Copies `src_region` of `src` to the place of `dst` named by
    /// `dst_region`. Only the origin, slice and level of `dst_region` are
    /// used; its size must equal the size of `src_region`. Both images need
    /// the same format; multisampled images copy their resolved pixels.
    pub fn copy_image(
        &mut self,
        src: &Image,
        src_region: &Region,
        dst: &Image,
        dst_region: &Region,
    ) -> Result<&mut Self> {
        self.same(src.gpu())?;
        self.same(dst.gpu())?;
        src.ensure_color()?;
        dst.ensure_color()?;
        if src.format() != dst.format() {
            return Err(Error::new(
                ErrorKind::Validation,
                "images of different formats cannot be copied",
            ));
        }
        if (src_region.width(), src_region.height(), src_region.layers())
            != (dst_region.width(), dst_region.height(), dst_region.layers())
        {
            return Err(Error::new(
                ErrorKind::Validation,
                "the source and destination regions must have the same size",
            ));
        }
        src.check_region(src_region)?;
        dst.check_region(dst_region)?;
        if *src_region.width() == 0 || *src_region.height() == 0 || *src_region.layers() == 0 {
            return Ok(self);
        }
        let encoder = &mut self.encoder;
        shield(|| {
            encoder.copy_texture_to_texture(
                src.copy_info(src_region),
                dst.copy_info(dst_region),
                wgpu::Extent3d {
                    width: *src_region.width(),
                    height: *src_region.height(),
                    depth_or_array_layers: *src_region.layers(),
                },
            );
            Ok(())
        })?;
        Ok(self)
    }

    /// Records one dispatch of `kernel`; see [`Kernel::run`].
    pub fn dispatch(&mut self, kernel: &Kernel, spec: &DispatchSpec) -> Result<&mut Self> {
        kernel.record(&mut self.encoder, spec)?;
        Ok(self)
    }

    /// Records one draw into `image` (level 0, layer 0); see [`Image::draw`].
    pub fn draw(
        &mut self,
        image: &Image,
        pipeline: &Pipeline,
        spec: &DrawSpec,
    ) -> Result<&mut Self> {
        self.draw_at(image, 0, 0, pipeline, spec)
    }

    /// Records one draw into a level and slice/layer of `image`; see
    /// [`Image::draw_at`].
    pub fn draw_at(
        &mut self,
        image: &Image,
        level: u32,
        layer: u32,
        pipeline: &Pipeline,
        spec: &DrawSpec,
    ) -> Result<&mut Self> {
        self.same(image.gpu())?;
        let target = image.draw_target(level, layer)?;
        pipeline::record_draw(
            &self.gpu,
            &mut self.encoder,
            pipeline,
            &target.borrow(),
            spec,
            None,
        )?;
        Ok(self)
    }

    /// Submits everything recorded in one queue submission.
    pub fn submit(self) -> Result<()> {
        self.gpu.submit_encoder(self.encoder)
    }
}

impl Buffer {
    /// Copies a range of this buffer into `dst`; see [`Batch::copy_buffer`].
    pub fn copy_to(&self, src_offset: u64, dst: &Buffer, dst_offset: u64, len: u64) -> Result<()> {
        let mut batch = self.gpu().batch()?;
        batch.copy_buffer(self, src_offset, dst, dst_offset, len)?;
        batch.submit()
    }
}

impl Image {
    /// Copies `src_region` of this image into `dst`; see [`Batch::copy_image`].
    pub fn copy_to(&self, src_region: &Region, dst: &Image, dst_region: &Region) -> Result<()> {
        let mut batch = self.gpu().batch()?;
        batch.copy_image(self, src_region, dst, dst_region)?;
        batch.submit()
    }
}

//! GPU memory.

use std::sync::Arc;

use crate::{
    error::{Error, ErrorKind, Result},
    gpu::Gpu,
    pod::{self, Pod},
    util::{round_up4, shield},
    wait::{self, MapSlot, MapWait},
};

/// Usage flags given to every gpux buffer: it can be bound as storage or
/// uniform data, used as an index buffer, and copied in both directions.
fn usage() -> wgpu::BufferUsages {
    wgpu::BufferUsages::STORAGE
        | wgpu::BufferUsages::UNIFORM
        | wgpu::BufferUsages::INDEX
        | wgpu::BufferUsages::INDIRECT
        | wgpu::BufferUsages::QUERY_RESOLVE
        | wgpu::BufferUsages::COPY_SRC
        | wgpu::BufferUsages::COPY_DST
}

/// Physical size of a buffer with logical length `len` (multiple of four,
/// never zero).
fn padded_size(len: u64) -> Result<u64> {
    round_up4(len)
        .map(|n| n.max(4))
        .ok_or_else(|| Error::new(ErrorKind::OutOfBounds, "buffer is too large"))
}

/// A readback in flight: a staging buffer being mapped.
struct PendingRead {
    /// Staging buffer holding the copied bytes.
    staging: wgpu::Buffer,
    /// Mailbox completed when the mapping finished.
    slot: Arc<MapSlot>,
    /// Number of leading staging bytes to skip (alignment padding).
    skip: usize,
    /// Number of bytes to return.
    len: usize,
}

/// A block of GPU memory addressed in bytes.
///
/// Cloning yields another handle to the same memory.
#[derive(Clone, Debug)]
pub struct Buffer {
    /// Owning GPU connection.
    gpu: Gpu,
    /// Backend buffer; its size is `padded_size(len)`.
    raw: wgpu::Buffer,
    /// Logical length in bytes.
    len: u64,
}

impl Buffer {
    /// Creates a buffer; see [`Gpu::create_buffer`].
    pub(crate) fn create(gpu: &Gpu, len: u64) -> Result<Buffer> {
        let size = padded_size(len)?;
        let raw = shield(|| {
            Ok(gpu.device().create_buffer(&wgpu::BufferDescriptor {
                label: Some("gpux-buffer"),
                size,
                usage: usage(),
                mapped_at_creation: false,
            }))
        })?;
        gpu.check()?;
        Ok(Buffer {
            gpu: gpu.clone(),
            raw,
            len,
        })
    }

    /// Logical length in bytes.
    pub fn len(&self) -> u64 {
        self.len
    }

    /// Whether the buffer has zero length.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Backend buffer, for use inside the crate.
    pub(crate) fn raw(&self) -> &wgpu::Buffer {
        &self.raw
    }

    /// Owning GPU connection.
    pub(crate) fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    /// Writes `data` at byte `offset`.
    ///
    /// `offset` must be a multiple of four. The length of `data` must be a
    /// multiple of four unless the write ends exactly at the end of the
    /// buffer.
    pub fn write(&self, offset: u64, data: &[u8]) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        let oob = || Error::new(ErrorKind::OutOfBounds, "write exceeds the buffer");
        let n = u64::try_from(data.len()).map_err(|_| oob())?;
        let end = offset.checked_add(n).ok_or_else(oob)?;
        if end > self.len {
            return Err(oob());
        }
        if offset & 3 != 0 {
            return Err(Error::new(
                ErrorKind::Misaligned,
                "write offset must be a multiple of 4",
            ));
        }
        let tail = n & 3 != 0;
        if tail && end != self.len {
            return Err(Error::new(
                ErrorKind::Misaligned,
                "write length must be a multiple of 4 unless it reaches the end of the buffer",
            ));
        }
        shield(|| {
            if tail {
                let mut padded = data.to_vec();
                padded.resize(data.len() + ((4 - data.len() % 4) % 4), 0);
                self.gpu.queue().write_buffer(&self.raw, offset, &padded);
            } else {
                self.gpu.queue().write_buffer(&self.raw, offset, data);
            }
            Ok(())
        })?;
        self.gpu.note_written(n);
        self.gpu.check()
    }

    /// Writes `values` as raw bytes at byte `offset`; alignment rules are
    /// those of [`Buffer::write`].
    pub fn write_slice<T: Pod>(&self, offset: u64, values: &[T]) -> Result<()> {
        self.write(offset, pod::cast_slice(values))
    }

    /// Copies the whole buffer back to the CPU.
    pub async fn read(&self) -> Result<Vec<u8>> {
        self.read_range(0, self.len).await
    }

    /// Copies `len` bytes starting at byte `offset` back to the CPU. Any
    /// offset and length inside the buffer are allowed.
    pub async fn read_range(&self, offset: u64, len: u64) -> Result<Vec<u8>> {
        let Some(pending) = self.start_read(offset, len)? else {
            return Ok(Vec::new());
        };
        let waited = MapWait::new(Arc::clone(&pending.slot), self.gpu.device().clone()).await;
        self.finish_read(pending, waited)
    }

    /// Blocking variant of [`Buffer::read`]. Not available on wasm.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_blocking(&self) -> Result<Vec<u8>> {
        self.read_range_blocking(0, self.len)
    }

    /// Blocking variant of [`Buffer::read_range`]. Not available on wasm.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_range_blocking(&self, offset: u64, len: u64) -> Result<Vec<u8>> {
        let Some(pending) = self.start_read(offset, len)? else {
            return Ok(Vec::new());
        };
        let waited = wait::wait_blocking(self.gpu.device(), &pending.slot)
            .map_err(|e| self.gpu.lost_error().unwrap_or(e))?;
        self.finish_read(pending, waited)
    }

    /// Reads the whole buffer as values of `T`.
    ///
    /// Fails with [`ErrorKind::Misaligned`] if the buffer length is not a
    /// multiple of `size_of::<T>()`.
    pub async fn read_as<T: Pod>(&self) -> Result<Vec<T>> {
        pod::vec_from_bytes(&self.read().await?)
    }

    /// Blocking variant of [`Buffer::read_as`]. Not available on wasm.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_as_blocking<T: Pod>(&self) -> Result<Vec<T>> {
        pod::vec_from_bytes(&self.read_blocking()?)
    }

    /// Submits the copy into a staging buffer and requests its mapping.
    /// Returns `None` when there is nothing to read.
    fn start_read(&self, offset: u64, len: u64) -> Result<Option<PendingRead>> {
        let oob = || Error::new(ErrorKind::OutOfBounds, "read exceeds the buffer");
        let end = offset
            .checked_add(len)
            .filter(|end| *end <= self.len)
            .ok_or_else(oob)?;
        if len == 0 {
            return Ok(None);
        }
        let start = offset & !3;
        let aligned_end = round_up4(end).ok_or_else(oob)?;
        let size = aligned_end - start;
        let skip = usize::try_from(offset - start).map_err(|_| oob())?;
        let len = usize::try_from(len).map_err(|_| oob())?;
        let slot = Arc::new(MapSlot::default());
        let (staging, encoder) = shield(|| {
            let device = self.gpu.device();
            let staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gpux-readback"),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut encoder =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            encoder.copy_buffer_to_buffer(&self.raw, start, &staging, 0, size);
            Ok((staging, encoder))
        })?;
        self.gpu.submit_encoder(encoder)?;
        shield(|| {
            let callback_slot = Arc::clone(&slot);
            staging
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |result| {
                    callback_slot.complete(result.map_err(|e| e.to_string()));
                });
            Ok(())
        })?;
        Ok(Some(PendingRead {
            staging,
            slot,
            skip,
            len,
        }))
    }

    /// Copies the mapped staging data out and releases it.
    fn finish_read(
        &self,
        pending: PendingRead,
        waited: core::result::Result<(), String>,
    ) -> Result<Vec<u8>> {
        if let Some(err) = self.gpu.lost_error() {
            return Err(err);
        }
        waited.map_err(|message| Error::new(ErrorKind::Mapping, message))?;
        let copied = {
            let view = pending
                .staging
                .slice(..)
                .get_mapped_range()
                .map_err(|e| Error::new(ErrorKind::Validation, e.to_string()))?;
            let bytes: &[u8] = &view;
            bytes
                .get(pending.skip..pending.skip + pending.len)
                .map(<[u8]>::to_vec)
        };
        pending.staging.unmap();
        let data = copied.ok_or_else(|| {
            Error::new(ErrorKind::Internal, "mapped range shorter than requested")
        })?;
        self.gpu.note_read(data.len() as u64);
        self.gpu.check()?;
        Ok(data)
    }

    /// Raw backend buffer.
    ///
    /// # Safety
    ///
    /// The buffer is `padded_size(len)` bytes long (a multiple of four, at
    /// least four) and has storage, uniform, index and copy usages. Do not
    /// destroy it, and do not rely on bytes past [`Buffer::len`].
    #[cfg(feature = "unsafe-raw")]
    pub unsafe fn as_raw(&self) -> (&wgpu::Buffer,) {
        (&self.raw,)
    }
}

//! GPU timestamp and occlusion measurement.
//!
//! A [`Timestamps`] set is a row of slots; draws and dispatches write the GPU
//! clock into slots they name ([`TimestampMark`]). Values are raw ticks:
//! multiply by [`Gpu::timestamp_period`](crate::Gpu::timestamp_period) to get
//! nanoseconds. An [`Occlusion`] set counts the samples that passed the tests
//! of one draw ([`OcclusionMark`]).

use std::sync::Arc;

use mac::struc;

use crate::{
    buffer::Buffer,
    error::{Error, ErrorKind, Result},
    gpu::{Feature, Gpu},
    util::shield,
};

/// Backend query set and the buffer it is resolved into.
#[derive(Clone, Debug)]
struct Slots {
    /// Owning GPU connection.
    gpu: Gpu,
    /// Backend query set.
    set: wgpu::QuerySet,
    /// Buffer the set is resolved into on read (8 bytes per slot).
    resolve: Buffer,
    /// Number of slots.
    count: u32,
    /// Identity token: clones share it.
    id: Arc<()>,
}

impl Slots {
    /// Creates `count` slots of type `ty`.
    fn create(gpu: &Gpu, count: u32, ty: wgpu::QueryType, label: &'static str) -> Result<Slots> {
        if count == 0 {
            return Err(Error::new(
                ErrorKind::OutOfBounds,
                "a query set needs at least one slot",
            ));
        }
        let set = shield(|| {
            Ok(gpu.device().create_query_set(&wgpu::QuerySetDescriptor {
                label: Some(label),
                ty,
                count,
            }))
        })?;
        let resolve = Buffer::create(gpu, u64::from(count) * 8)?;
        gpu.check()?;
        Ok(Slots {
            gpu: gpu.clone(),
            set,
            resolve,
            count,
            id: Arc::new(()),
        })
    }

    /// Submits a resolve of all slots into the internal buffer.
    fn submit_resolve(&self) -> Result<()> {
        let encoder = shield(|| {
            let mut encoder = self
                .gpu
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            encoder.resolve_query_set(&self.set, 0..self.count, self.resolve.raw(), 0);
            Ok(encoder)
        })?;
        self.gpu.submit_encoder(encoder)
    }
}

/// Settings of a [`Timestamps`] set. Construct with
/// `TimestampSpec::build()`; `count` is required.
#[struc(build)]
#[derive(Clone, Debug)]
pub struct TimestampSpec {
    /// Number of timestamp slots, non-zero.
    #[get]
    count: u32,
}

/// A row of GPU timestamp slots.
///
/// Cloning yields another handle to the same slots.
#[derive(Clone, Debug)]
pub struct Timestamps {
    /// The slots.
    slots: Slots,
}

impl Timestamps {
    /// Creates a set; see [`Gpu::create_timestamps`].
    pub(crate) fn create(gpu: &Gpu, spec: &TimestampSpec) -> Result<Timestamps> {
        if !gpu.supports(Feature::Timestamps) {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "timestamps need Feature::Timestamps; ask for it in GpuOptions",
            ));
        }
        let slots = Slots::create(
            gpu,
            spec.count,
            wgpu::QueryType::Timestamp,
            "gpux-timestamps",
        )?;
        Ok(Timestamps { slots })
    }

    /// Number of slots.
    pub fn count(&self) -> u32 {
        self.slots.count
    }

    /// Backend query set, for use inside the crate.
    pub(crate) fn set(&self) -> &wgpu::QuerySet {
        &self.slots.set
    }

    /// Owning GPU connection.
    pub(crate) fn gpu(&self) -> &Gpu {
        &self.slots.gpu
    }

    /// Whether both handles refer to the same slots.
    fn same(&self, other: &Timestamps) -> bool {
        Arc::ptr_eq(&self.slots.id, &other.slots.id)
    }

    /// Resolves all slots and returns the raw ticks, in slot order.
    pub async fn read(&self) -> Result<Vec<u64>> {
        self.slots.submit_resolve()?;
        self.slots.resolve.read_as().await
    }

    /// Blocking variant of [`Timestamps::read`]. Not available on wasm.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_blocking(&self) -> Result<Vec<u64>> {
        self.slots.submit_resolve()?;
        self.slots.resolve.read_as_blocking()
    }

    /// Raw backend query set.
    ///
    /// # Safety
    ///
    /// Do not destroy it, and do not resolve it yourself while gpux
    /// reads may be in flight.
    #[cfg(feature = "unsafe-raw")]
    pub unsafe fn as_raw(&self) -> (&wgpu::QuerySet,) {
        (&self.slots.set,)
    }
}

/// One slot of a [`Timestamps`] set. A draw or dispatch that names a start
/// mark gets the GPU clock at the beginning of its pass, with an end mark at
/// its end. Both marks must belong to the same set and differ in slot.
#[derive(Clone, Debug)]
pub struct TimestampMark {
    /// Set owning the slot.
    set: Timestamps,
    /// Slot index within the set.
    slot: u32,
}

impl TimestampMark {
    /// Names `slot` of `set`. The slot is checked when the draw or
    /// dispatch is recorded.
    pub fn new(set: &Timestamps, slot: u32) -> TimestampMark {
        TimestampMark {
            set: set.clone(),
            slot,
        }
    }
}

/// Fails if `mark` cannot be written by commands of `gpu`.
pub(crate) fn ensure_mark(gpu: &Gpu, mark: &TimestampMark, what: &str) -> Result<()> {
    if !gpu.same(mark.set.gpu()) {
        return Err(Error::new(
            ErrorKind::ForeignResource,
            format!("the timestamp set belongs to a different Gpu ({what})"),
        ));
    }
    if mark.slot >= mark.set.count() {
        return Err(Error::new(
            ErrorKind::OutOfBounds,
            format!("timestamp slot {} does not exist ({what})", mark.slot),
        ));
    }
    Ok(())
}

/// Validates the marks of a pass and returns the set with the slot to write
/// at the beginning and at the end of the pass, if any mark is present.
#[allow(clippy::type_complexity)]
pub(crate) fn timestamp_writes<'a>(
    gpu: &Gpu,
    start: &'a Option<TimestampMark>,
    end: &'a Option<TimestampMark>,
    what: &str,
) -> Result<Option<(&'a Timestamps, Option<u32>, Option<u32>)>> {
    for mark in [start, end].into_iter().flatten() {
        ensure_mark(gpu, mark, what)?;
    }
    match (start, end) {
        (None, None) => Ok(None),
        (Some(s), None) => Ok(Some((&s.set, Some(s.slot), None))),
        (None, Some(e)) => Ok(Some((&e.set, None, Some(e.slot)))),
        (Some(s), Some(e)) => {
            if !s.set.same(&e.set) || s.slot == e.slot {
                return Err(Error::new(
                    ErrorKind::Validation,
                    format!(
                        "the start and end marks of a {what} must be different slots of one set"
                    ),
                ));
            }
            Ok(Some((&s.set, Some(s.slot), Some(e.slot))))
        }
    }
}

/// Settings of an [`Occlusion`] set. Construct with
/// `OcclusionSpec::build()`; `count` is required.
#[struc(build)]
#[derive(Clone, Debug)]
pub struct OcclusionSpec {
    /// Number of occlusion slots, non-zero.
    #[get]
    count: u32,
}

/// A row of occlusion slots. A draw that names a slot with an
/// [`OcclusionMark`] stores the number of samples that passed the depth and
/// stencil tests (zero means fully hidden).
///
/// Cloning yields another handle to the same slots.
#[derive(Clone, Debug)]
pub struct Occlusion {
    /// The slots.
    slots: Slots,
}

impl Occlusion {
    /// Creates a set; see [`Gpu::create_occlusion`].
    pub(crate) fn create(gpu: &Gpu, spec: &OcclusionSpec) -> Result<Occlusion> {
        let slots = Slots::create(
            gpu,
            spec.count,
            wgpu::QueryType::Occlusion,
            "gpux-occlusion",
        )?;
        Ok(Occlusion { slots })
    }

    /// Number of slots.
    pub fn count(&self) -> u32 {
        self.slots.count
    }

    /// Backend query set, for use inside the crate.
    pub(crate) fn set(&self) -> &wgpu::QuerySet {
        &self.slots.set
    }

    /// Resolves all slots and returns the passed sample counts.
    pub async fn read(&self) -> Result<Vec<u64>> {
        self.slots.submit_resolve()?;
        self.slots.resolve.read_as().await
    }

    /// Blocking variant of [`Occlusion::read`]. Not available on wasm.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_blocking(&self) -> Result<Vec<u64>> {
        self.slots.submit_resolve()?;
        self.slots.resolve.read_as_blocking()
    }

    /// Raw backend query set.
    ///
    /// # Safety
    ///
    /// Do not destroy it, and do not resolve it yourself while gpux
    /// reads may be in flight.
    #[cfg(feature = "unsafe-raw")]
    pub unsafe fn as_raw(&self) -> (&wgpu::QuerySet,) {
        (&self.slots.set,)
    }
}

/// One slot of an [`Occlusion`] set, named by a draw.
#[derive(Clone, Debug)]
pub struct OcclusionMark {
    /// Set owning the slot.
    set: Occlusion,
    /// Slot index within the set.
    slot: u32,
}

impl OcclusionMark {
    /// Names `slot` of `set`. The slot is checked when the draw is recorded.
    pub fn new(set: &Occlusion, slot: u32) -> OcclusionMark {
        OcclusionMark {
            set: set.clone(),
            slot,
        }
    }

    /// Set and slot, for use inside the crate.
    pub(crate) fn parts(&self) -> (&Occlusion, u32) {
        (&self.set, self.slot)
    }
}

/// Fails if `mark` cannot be written by a draw of `gpu`.
pub(crate) fn ensure_occlusion(gpu: &Gpu, mark: &OcclusionMark) -> Result<()> {
    if !gpu.same(&mark.set.slots.gpu) {
        return Err(Error::new(
            ErrorKind::ForeignResource,
            "the occlusion set belongs to a different Gpu",
        ));
    }
    if mark.slot >= mark.set.count() {
        return Err(Error::new(
            ErrorKind::OutOfBounds,
            format!("occlusion slot {} does not exist", mark.slot),
        ));
    }
    Ok(())
}

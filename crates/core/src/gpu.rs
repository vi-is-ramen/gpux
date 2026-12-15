//! The [`Gpu`] handle: adapter, device, queue and the error sink.

use crate::{
    Canvas, Kernel, KernelSpec, Pipeline, PipelineSpec, Pod,
    binding::{Sampler, SamplerSpec},
    buffer::Buffer,
    canvas::CanvasSpec,
    error::{Error, ErrorKind, Result},
    image::{Image, ImageSpec},
    pod,
    query::{Occlusion, OcclusionSpec},
    query::{TimestampSpec, Timestamps},
    util::{lock, shield},
};
use mac::struc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::{
    fmt,
    sync::{Arc, Mutex},
};

use raw_window_handle::{DisplayHandle, HandleError, HasDisplayHandle};

/// Maximum number of latched error messages; further ones are dropped.
const SINK_CAP: usize = 64;

/// A connection to the windowing system (the "display"): needed at GPU
/// creation by the GL/GLES backend on Linux to present to windows, and
/// harmless elsewhere. With winit, pass the owned display handle of the event
/// loop. Ignored on wasm.
#[derive(Clone)]
pub struct DisplaySource {
    /// Shared display provider.
    inner: Arc<dyn HasDisplayHandle + Send + Sync>,
}

impl DisplaySource {
    /// Wraps any display handle provider.
    pub fn new<D: HasDisplayHandle + Send + Sync + 'static>(display: D) -> DisplaySource {
        DisplaySource {
            inner: Arc::new(display),
        }
    }

    /// Adapter handed to the backend.
    fn shared(&self) -> SharedDisplay {
        SharedDisplay(Arc::clone(&self.inner))
    }
}

impl fmt::Debug for DisplaySource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DisplaySource").finish_non_exhaustive()
    }
}

/// Backend-facing wrapper of a [`DisplaySource`]: debuggable, thread safe.
#[derive(Clone)]
struct SharedDisplay(Arc<dyn HasDisplayHandle + Send + Sync>);

impl fmt::Debug for SharedDisplay {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedDisplay").finish_non_exhaustive()
    }
}

impl HasDisplayHandle for SharedDisplay {
    fn display_handle(&self) -> core::result::Result<DisplayHandle<'_>, HandleError> {
        self.0.display_handle()
    }
}

pub(crate) trait NewSurfaceClosure:
    FnOnce(&wgpu::Instance) -> Result<wgpu::Surface<'static>>
{
}

// trait aliasing / auto trait hack
impl<T> NewSurfaceClosure for T where T: FnOnce(&wgpu::Instance) -> Result<wgpu::Surface<'static>> {}

/// A window surface created before the adapter is chosen, together with the
/// display it belongs to.
pub(crate) struct Early {
    /// Display of the window, used when the options carry none.
    pub(crate) display: Option<DisplaySource>,
    /// Creates the surface from the instance.
    pub(crate) make_surface: Box<dyn NewSurfaceClosure>,
}

/// Which kind of GPU to prefer when several are available.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Preference {
    /// Prefer the fastest adapter.
    #[default]
    Performance,
    /// Prefer the most power-efficient adapter.
    LowPower,
}

/// Coarse classification of a GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DeviceKind {
    /// A discrete GPU.
    Discrete,
    /// A GPU integrated with the CPU.
    Integrated,
    /// A virtualized GPU.
    Virtual,
    /// A CPU-based software implementation.
    Software,
    /// Anything else.
    Unknown,
}

/// An optional GPU capability that needs a device feature.
///
/// Ask for features with [`GpuOptions::features`]; gpux requests the ones
/// the adapter supports and silently drops the rest. Check what was
/// granted with [`Gpu::supports`]; operations needing a missing feature
/// fail with [`ErrorKind::Unsupported`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Feature {
    /// Texture coordinates outside 0..1 clamp to a border color
    /// ([`Wrap::Border`](crate::Wrap::Border)).
    BorderSampling,
    /// GPU timestamps around draws and dispatches ([`Timestamps`](crate::Timestamps)).
    Timestamps,
    /// Indirect draws whose count comes from a buffer
    /// (`DrawSpec::indirect_count`).
    IndirectCount,
    /// Linear filtering of 32-bit float images such as
    /// [`PixelFormat::Rgba32Float`](crate::PixelFormat::Rgba32Float).
    Float32Filterable,
    /// BC compressed pixel formats ([`PixelFormat::Bc1Rgba`](crate::PixelFormat::Bc1Rgba) and friends).
    TextureCompressionBc,
}

impl Feature {
    /// Backend feature behind this capability.
    pub(crate) fn to_wgpu(self) -> wgpu::Features {
        match self {
            Self::BorderSampling => wgpu::Features::ADDRESS_MODE_CLAMP_TO_BORDER,
            Self::Timestamps => wgpu::Features::TIMESTAMP_QUERY,
            Self::IndirectCount => wgpu::Features::MULTI_DRAW_INDIRECT_COUNT,
            Self::Float32Filterable => wgpu::Features::FLOAT32_FILTERABLE,
            Self::TextureCompressionBc => wgpu::Features::TEXTURE_COMPRESSION_BC,
        }
    }
}

/// Options for [`Gpu::open`]. Construct with `GpuOptions::build()`.
#[struc(build)]
#[derive(Clone, Debug)]
pub struct GpuOptions {
    /// Adapter preference.
    #[get]
    #[default = Preference::Performance]
    preference: Preference,
    /// Only accept software (fallback) adapters.
    #[get]
    #[default]
    software_only: bool,
    /// Optional capabilities to enable where the adapter supports them;
    /// unsupported wishes are dropped (check with [`Gpu::supports`]).
    #[get]
    #[default]
    features: Vec<Feature>,
    /// Connection to the windowing system; see [`DisplaySource`]. Needed for
    /// windows on the GL/GLES backend on Linux when the GPU is opened with
    /// [`Gpu::open`]. [`Canvas::open`](crate::Canvas::open) supplies it
    /// automatically.
    #[get]
    display: Option<DisplaySource>,
}

/// Description of the GPU behind a [`Gpu`].
#[struc]
#[derive(Clone, Debug)]
pub struct GpuInfo {
    /// Marketing name of the adapter.
    #[get]
    name: String,
    /// Coarse kind of the adapter.
    #[get]
    kind: DeviceKind,
    /// Name of the graphics API in use; informational, not stable text.
    #[get]
    backend: String,
}

/// Counters of the work a [`Gpu`] did since it was opened (or since
/// [`Gpu::reset_metrics`]). They count gpux calls, not backend internals.
#[struc]
#[derive(Clone, Copy, Debug)]
pub struct GpuMetrics {
    /// Queue submissions.
    #[get]
    submits: u64,
    /// Draws recorded.
    #[get]
    draws: u64,
    /// Dispatches recorded.
    #[get]
    dispatches: u64,
    /// Bytes uploaded with buffer and image writes.
    #[get]
    bytes_written: u64,
    /// Bytes read back to the CPU.
    #[get]
    bytes_read: u64,
}

/// Live counters behind [`GpuMetrics`].
#[derive(Debug, Default)]
struct Counters {
    /// Queue submissions.
    submits: AtomicU64,
    /// Draws recorded.
    draws: AtomicU64,
    /// Dispatches recorded.
    dispatches: AtomicU64,
    /// Bytes uploaded.
    written: AtomicU64,
    /// Bytes read back.
    read: AtomicU64,
}

/// Latch for errors and device loss reported asynchronously by the backend.
#[derive(Debug, Default)]
struct Sink {
    /// Validation messages in arrival order.
    items: Mutex<Vec<String>>,
    /// Description of the device loss, once it happened.
    lost: Mutex<Option<String>>,
}

impl Sink {
    /// Records a message unless the sink is full.
    fn push(&self, message: String) {
        let mut items = lock(&self.items);
        if items.len() < SINK_CAP {
            items.push(message);
        }
    }

    /// Removes and returns all messages, or `None` if there are none.
    fn take_all(&self) -> Option<Vec<String>> {
        let mut items = lock(&self.items);
        if items.is_empty() {
            None
        } else {
            Some(std::mem::take(&mut *items))
        }
    }

    /// Records that the device is lost; the first report wins.
    fn mark_lost(&self, message: String) {
        let mut lost = lock(&self.lost);
        if lost.is_none() {
            *lost = Some(message);
        }
    }

    /// Description of the device loss, if it happened.
    fn lost(&self) -> Option<String> {
        lock(&self.lost).clone()
    }
}

/// Shared state behind every clone of a [`Gpu`].
#[derive(Debug)]
struct Shared {
    /// Backend instance, kept alive for `unsafe-raw` users.
    instance: wgpu::Instance,
    /// Backend adapter, kept for `unsafe-raw` users.
    adapter: wgpu::Adapter,
    /// Backend device.
    device: wgpu::Device,
    /// Backend queue.
    queue: wgpu::Queue,
    /// Error latch fed by the uncaptured-error handler.
    sink: Arc<Sink>,
    /// Cached adapter description.
    info: GpuInfo,
    features: wgpu::Features,
    /// Options the GPU was opened with, kept for [`Gpu::reopen`].
    options: GpuOptions,
    /// Work counters.
    counters: Counters,
}

/// A connection to one GPU. Cheap to clone; clones share the same device.
///
/// gpux never panics on backend errors. Invalid usage is latched and reported
/// as an [`Error`] by the next call that checks (every mutating call does a
/// best-effort check; [`Gpu::check`] and readbacks are authoritative).
#[derive(Clone, Debug)]
pub struct Gpu {
    /// Shared state.
    shared: Arc<Shared>,
}

/// Opens a GPU according to `options`.
pub async fn open_with(
    options: GpuOptions,
    early: Option<Early>,
) -> Result<(Gpu, Option<wgpu::Surface<'static>>)> {
    if wgpu::Instance::enabled_backend_features().is_empty() {
        return Err(Error::new(
            ErrorKind::Unsupported,
            "no graphics backend is enabled for this target",
        ));
    }
    let (window_display, make_surface) = match early {
        Some(early) => (early.display, Some(early.make_surface)),
        None => (None, None),
    };
    let display = options.display.clone().or(window_display);
    let instance = shield(|| {
        #[cfg(not(target_arch = "wasm32"))]
        let descriptor = match &display {
            Some(display) => {
                wgpu::InstanceDescriptor::new_with_display_handle(Box::new(display.shared()))
            }
            None => wgpu::InstanceDescriptor::new_without_display_handle(),
        };
        #[cfg(target_arch = "wasm32")]
        let descriptor = {
            let _ = &display;
            wgpu::InstanceDescriptor::new_without_display_handle()
        };
        Ok(wgpu::Instance::new(descriptor))
    })?;
    let surface = match make_surface {
        Some(make) => Some(make(&instance)?),
        None => None,
    };
    let power_preference = match options.preference {
        Preference::Performance => wgpu::PowerPreference::HighPerformance,
        Preference::LowPower => wgpu::PowerPreference::LowPower,
    };
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference,
            force_fallback_adapter: options.software_only,
            compatible_surface: surface.as_ref(),
            ..Default::default()
        })
        .await
        .map_err(|e| Error::new(ErrorKind::NoAdapter, e.to_string()))?;
    let mut features = wgpu::Features::empty();
    for feature in &options.features {
        let raw = feature.to_wgpu();
        if adapter.features().contains(raw) {
            features |= raw;
        }
    }
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("gpux"),
            required_features: features,
            required_limits: adapter.limits(),
            ..Default::default()
        })
        .await
        .map_err(|e| Error::new(ErrorKind::NoDevice, e.to_string()))?;

    let sink = Arc::new(Sink::default());
    let handler_sink = Arc::clone(&sink);
    device.on_uncaptured_error(Arc::new(move |error: wgpu::Error| {
        handler_sink.push(error.to_string());
    }));
    let lost_sink = Arc::clone(&sink);
    device.set_device_lost_callback(move |reason, message| {
        lost_sink.mark_lost(format!("{reason:?}: {message}"));
    });

    let raw_info = device.adapter_info();
    let kind = match raw_info.device_type {
        wgpu::DeviceType::DiscreteGpu => DeviceKind::Discrete,
        wgpu::DeviceType::IntegratedGpu => DeviceKind::Integrated,
        wgpu::DeviceType::VirtualGpu => DeviceKind::Virtual,
        wgpu::DeviceType::Cpu => DeviceKind::Software,
        _ => DeviceKind::Unknown,
    };
    let info = GpuInfo {
        name: raw_info.name.clone(),
        kind,
        backend: format!("{:?}", raw_info.backend),
    };

    Ok((
        Gpu {
            shared: Arc::new(Shared {
                instance,
                adapter,
                device,
                queue,
                sink,
                info,
                features,
                options,
                counters: Counters::default(),
            }),
        },
        surface,
    ))
}

impl Gpu {
    /// Opens a GPU according to `options`.
    ///
    /// To present to a window, prefer [`Canvas::open`](crate::Canvas::open),
    /// which chooses an adapter that can present to the window.
    pub async fn open(options: GpuOptions) -> Result<Gpu> {
        open_with(options, None).await.map(|(gpu, _)| gpu)
    }

    /// Blocking variant of [`Gpu::open`]. Not available on wasm.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open_blocking(options: GpuOptions) -> Result<Gpu> {
        crate::wait::block_on(Self::open(options))
    }

    /// Creates a sampler; see [`SamplerSpec`].
    pub fn create_sampler(&self, spec: &SamplerSpec) -> Result<Sampler> {
        Sampler::create(self, spec)
    }

    /// Compiles a compute program; see [`KernelSpec`].
    pub fn create_kernel(&self, spec: &KernelSpec) -> Result<Kernel> {
        Kernel::create(self, spec)
    }

    /// Compiles a render program; see [`PipelineSpec`].
    pub fn create_pipeline(&self, spec: &PipelineSpec) -> Result<Pipeline> {
        Pipeline::create(self, spec)
    }

    /// Creates a window canvas; see [`CanvasSpec`]. To open the GPU and the
    /// canvas together (recommended), see [`Canvas::open`].
    pub fn create_canvas(&self, spec: &CanvasSpec) -> Result<Canvas> {
        Canvas::create(self, spec)
    }

    /// Creates a set of GPU timestamp slots; see [`TimestampSpec`].
    pub fn create_timestamps(&self, spec: &TimestampSpec) -> Result<Timestamps> {
        Timestamps::create(self, spec)
    }

    /// Whether the device was granted `feature` (requested through
    /// [`GpuOptions::features`], limited by the adapter).
    pub fn supports(&self, feature: Feature) -> bool {
        self.shared.features.contains(feature.to_wgpu())
    }

    /// Nanoseconds per raw tick of [`Timestamps`] values. On backends that
    /// already report nanoseconds this is 1.0.
    pub fn timestamp_period(&self) -> f32 {
        self.shared.queue.get_timestamp_period()
    }

    /// Description of the GPU in use.
    pub fn info(&self) -> &GpuInfo {
        &self.shared.info
    }

    /// Whether the device was lost. A lost `Gpu` never recovers; open a new
    /// one with [`Gpu::open`] and recreate buffers and kernels.
    pub fn is_lost(&self) -> bool {
        self.shared.sink.lost().is_some()
    }

    /// The device-lost error, if the device was lost.
    pub(crate) fn lost_error(&self) -> Option<Error> {
        self.shared
            .sink
            .lost()
            .map(|message| Error::new(ErrorKind::DeviceLost, message))
    }

    /// Reports (and clears) all errors latched since the last check.
    ///
    /// A lost device takes priority and is reported on every call, since
    /// it is permanent. Validation noise that follows a loss is discarded.
    pub fn check(&self) -> Result<()> {
        let latched = self.shared.sink.take_all();
        if let Some(err) = self.lost_error() {
            return Err(err);
        }
        match latched {
            None => Ok(()),
            Some(messages) => Err(Error::new(ErrorKind::Validation, messages.join("; "))),
        }
    }

    /// Waits until all submitted work finished, then runs [`Gpu::check`].
    /// Not available on wasm (the browser cannot block).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn wait_idle(&self) -> Result<()> {
        shield(|| {
            self.shared
                .device
                .poll(wgpu::PollType::wait_indefinitely())
                .map(|_| ())
                .map_err(|e| Error::new(ErrorKind::Backend, e.to_string()))
        })
        .map_err(|e| self.lost_error().unwrap_or(e))?;
        self.check()
    }

    /// Creates a zero-initialized buffer of `len` bytes.
    pub fn create_buffer(&self, len: u64) -> Result<Buffer> {
        Buffer::create(self, len)
    }

    /// Creates a buffer holding a copy of `data`.
    pub fn create_buffer_with(&self, data: &[u8]) -> Result<Buffer> {
        let len = u64::try_from(data.len())
            .map_err(|_| Error::new(ErrorKind::OutOfBounds, "data is too large"))?;
        let buffer = self.create_buffer(len)?;
        buffer.write(0, data)?;
        Ok(buffer)
    }

    /// Whether `other` is a clone of the same GPU connection.
    pub(crate) fn same(&self, other: &Gpu) -> bool {
        Arc::ptr_eq(&self.shared, &other.shared)
    }

    /// Backend device.
    pub(crate) fn device(&self) -> &wgpu::Device {
        &self.shared.device
    }

    /// Backend queue.
    pub(crate) fn queue(&self) -> &wgpu::Queue {
        &self.shared.queue
    }

    /// Raw backend handles: `(instance, adapter, device, queue)`.
    ///
    /// # Safety
    ///
    /// Using the handles must not violate gpux invariants: do not destroy
    /// the device, replace its uncaptured-error handler, or submit work that
    /// leaves gpux-owned buffers in states gpux does not expect. Backend
    /// errors raised through raw handles still land in gpux's error sink.
    #[cfg(feature = "unsafe-raw")]
    pub unsafe fn as_raw(&self) -> (&wgpu::Instance, &wgpu::Adapter, &wgpu::Device, &wgpu::Queue) {
        (
            &self.shared.instance,
            &self.shared.adapter,
            &self.shared.device,
            &self.shared.queue,
        )
    }

    /// Creates a buffer holding the raw bytes of `values`.
    pub fn create_buffer_from<T: Pod>(&self, values: &[T]) -> Result<Buffer> {
        self.create_buffer_with(pod::cast_slice(values))
    }

    /// Creates an image; see [`ImageSpec`].
    pub fn create_image(&self, spec: &ImageSpec) -> Result<Image> {
        Image::create(self, spec)
    }

    /// Backend instance.
    pub(crate) fn instance(&self) -> &wgpu::Instance {
        &self.shared.instance
    }

    /// Backend adapter.
    pub(crate) fn adapter(&self) -> &wgpu::Adapter {
        &self.shared.adapter
    }

    /// Creates a set of occlusion slots; see [`OcclusionSpec`].
    pub fn create_occlusion(&self, spec: &OcclusionSpec) -> Result<Occlusion> {
        Occlusion::create(self, spec)
    }

    /// Snapshot of the work counters.
    pub fn metrics(&self) -> GpuMetrics {
        let c = &self.shared.counters;
        GpuMetrics {
            submits: c.submits.load(Ordering::Relaxed),
            draws: c.draws.load(Ordering::Relaxed),
            dispatches: c.dispatches.load(Ordering::Relaxed),
            bytes_written: c.written.load(Ordering::Relaxed),
            bytes_read: c.read.load(Ordering::Relaxed),
        }
    }

    /// Sets all work counters to zero.
    pub fn reset_metrics(&self) {
        let c = &self.shared.counters;
        for counter in [&c.submits, &c.draws, &c.dispatches, &c.written, &c.read] {
            counter.store(0, Ordering::Relaxed);
        }
    }

    /// Why the device was lost (driver text, not stable), if it was.
    pub fn lost_reason(&self) -> Option<String> {
        self.shared.sink.lost()
    }

    /// Opens a fresh GPU with the options this one was opened with. Use it
    /// to recover from [`ErrorKind::DeviceLost`], then recreate every
    /// resource. A GPU opened by [`Canvas::open`](crate::Canvas::open) is
    /// reopened without the window-compatibility constraint; recreate the
    /// canvas with [`Gpu::create_canvas`] and check its format.
    pub async fn reopen(&self) -> Result<Gpu> {
        Gpu::open(self.shared.options.clone()).await
    }

    /// Blocking variant of [`Gpu::reopen`]. Not available on wasm.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn reopen_blocking(&self) -> Result<Gpu> {
        Gpu::open_blocking(self.shared.options.clone())
    }

    /// Finishes and submits one encoder, then runs [`Gpu::check`]. A lost
    /// device is reported before the backend is touched.
    pub(crate) fn submit_encoder(&self, encoder: wgpu::CommandEncoder) -> Result<()> {
        if let Some(err) = self.lost_error() {
            return Err(err);
        }
        shield(|| {
            let buffer = encoder.finish();
            self.shared.queue.submit(std::iter::once(buffer));
            Ok(())
        })?;
        self.shared.counters.submits.fetch_add(1, Ordering::Relaxed);
        self.check()
    }

    /// Counts one recorded draw.
    pub(crate) fn note_draw(&self) {
        self.shared.counters.draws.fetch_add(1, Ordering::Relaxed);
    }

    /// Counts one recorded dispatch.
    pub(crate) fn note_dispatch(&self) {
        self.shared
            .counters
            .dispatches
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Counts uploaded bytes.
    pub(crate) fn note_written(&self, bytes: u64) {
        self.shared
            .counters
            .written
            .fetch_add(bytes, Ordering::Relaxed);
    }

    /// Counts bytes read back.
    pub(crate) fn note_read(&self, bytes: u64) {
        self.shared
            .counters
            .read
            .fetch_add(bytes, Ordering::Relaxed);
    }
}

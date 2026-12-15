//! gpux implementation detail.
//!
//! Everything public here is re-exported (selectively) by the `gpux` facade.
//! See `docs/ARCHITECTURE.md` for the design.

#![cfg_attr(not(feature = "unsafe-raw"), deny(unsafe_code))]

/// The underlying wgpu crate, exposed only for `unsafe-raw` users.
#[cfg(feature = "unsafe-raw")]
pub extern crate wgpu as w;

/// The `raw-window-handle` crate used by [`Window`] and [`DisplaySource`],
/// re-exported so users can match its version.
pub extern crate raw_window_handle;

mod batch;
mod binding;
mod buffer;
mod canvas;
mod error;
mod format;
mod gpu;
mod image;
mod kernel;
mod mips;
mod pipeline;
mod pod;
mod query;
mod shader;
mod util;
mod wait;

pub use batch::Batch;
pub use gpu::GpuMetrics;
pub use query::{NewOcclusionSpec, NewOcclusionSpecError, Occlusion, OcclusionMark, OcclusionSpec};
// (keep every other existing `pub use` line as it is)

pub use binding::{
    Binding, BorderColor, Compare, Filter, NewSamplerSpec, Sampler, SamplerSpec, Wrap,
};
pub use buffer::Buffer;
pub use canvas::{
    AlphaMode, Canvas, CanvasSpec, Frame, NewCanvasSpec, NewCanvasSpecError, PresentMode, Window,
    WindowRef,
};
pub use error::{Error, ErrorKind, Result};
pub use format::PixelFormat;
pub use gpu::{
    DeviceKind, DisplaySource, Feature, Gpu, GpuInfo, GpuOptions, NewGpuOptions, Preference,
};
pub use image::{
    Image, ImageKind, ImageSpec, NewImageSpec, NewImageSpecError, NewRegion, NewRegionError, Region,
};
pub use kernel::{
    DispatchSpec, Kernel, KernelSpec, NewDispatchSpec, NewKernelSpec, NewKernelSpecError,
};
pub use pipeline::{
    Blend, DrawSpec, NewDrawSpec, NewPipelineSpec, NewPipelineSpecError, NewScissor,
    NewScissorError, NewStencilFace, NewStencilSpec, NewTargetSpec, NewWrites, Pipeline,
    PipelineSpec, Scissor, StencilFace, StencilMode, StencilOp, StencilSpec, TargetSpec, Writes,
};
/// The `Pod` trait and its derive macro share a name, like `serde::Serialize`.
pub use pod::{Pod, bytes_of, cast_slice, vec_from_bytes};
pub use query::{
    NewTimestampSpec, NewTimestampSpecError, TimestampMark, TimestampSpec, Timestamps,
};

/// Derive macro for [`Pod`]; see the trait for the rules. Inside this crate
/// use `#[pod(crate = crate)]`, in tests `#[pod(crate = gpux_core)]`.
pub use mac::{Pod, build};

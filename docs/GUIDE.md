# The gpux guide and reference

gpux is a stable vocabulary for GPU work. You depend on gpux, never on wgpu.
This document is both a tutorial and a reference: read sections 1-4 to get
running, then jump to the type you need.

For internals see `ARCHITECTURE.md`; for the stability rules see `STRATEGY.md`
and `VERSIONING.md`.

## Contents

- [1. What gpux is](#1-what-gpux-is)
- [2. Install and feature flags](#2-install-and-feature-flags)
- [3. Mental model and API map](#3-mental-model-and-api-map)
- [4. Ten-minute tour](#4-ten-minute-tour)
  - [4.1 Compute](#41-compute) - [4.2 Draw into an image](#42-draw-into-an-image) - [4.3 A window](#43-a-window)
- [5. Opening a GPU](#5-opening-a-gpu)
  - [5.1 Options](#51-options) - [5.2 Adapter description](#52-adapter-description) - [5.3 Displays and windows](#53-displays-and-windows)
- [6. Errors, device loss, surface loss](#6-errors-device-loss-surface-loss)
  - [6.1 When errors surface](#61-when-errors-surface) - [6.2 Device loss](#62-device-loss) - [6.3 Surface loss](#63-surface-loss)
- [7. Buffers](#7-buffers)
  - [7.1 Write rules](#71-the-three-write-rules) - [7.2 Reads](#72-reads-have-no-alignment-rules) - [7.3 Typed access](#73-typed-access) - [7.4 Usages](#74-every-buffer-can-do-everything)
- [8. Plain data and WGSL layout](#8-plain-data-pod-and-wgsl-layout)
  - [8.1 Derive](#81-derive) - [8.2 Storage layout](#82-wgsl-storage-layout) - [8.3 Uniform blocks](#83-uniform-blocks-are-stricter)
- [9. Bindings](#9-bindings)
  - [9.1 Numbering](#91-numbering) - [9.2 Free slots](#92-free-slots) - [9.3 Images in WGSL](#93-how-images-appear-in-wgsl)
- [10. Kernels and dispatch](#10-kernels-and-dispatch)
  - [10.1 KernelSpec](#101-kernelspec) - [10.2 DispatchSpec](#102-dispatchspec) - [10.3 Workgroup counts](#103-workgroup-counts-are-not-item-counts) - [10.4 Indirect](#104-indirect-dispatch) - [10.5 Ordering](#105-ordering)
- [11. Images](#11-images)
  - [11.1 ImageSpec](#111-imagespec) - [11.2 Rows](#112-rows-are-tightly-packed) - [11.3 Regions](#113-regions) - [11.4 Mip levels](#114-mip-levels) - [11.5 Multisampling](#115-multisampling) - [11.6 Kinds](#116-kinds) - [11.7 Depth images](#117-depth-images-are-render-targets-only)
- [12. Pixel formats](#12-pixel-formats)
- [13. Samplers](#13-samplers)
- [14. Pipelines](#14-pipelines)
  - [14.1 Vertex pulling](#141-the-vertex-stage-pulls-data)
- [15. Draws](#15-draws)
  - [15.1 Validation](#151-what-is-checked-before-recording) - [15.2 Indexed and instanced](#152-indexed-and-instanced) - [15.3 Indirect](#153-indirect-and-gpu-driven-draws)
- [16. Depth, stencil, blending, multisampling](#16-depth-stencil-blending-multisampling)
  - [16.1 Depth](#161-depth) - [16.2 Stencil](#162-stencil) - [16.3 Blending](#163-blending) - [16.4 Multisampling](#164-multisampling)
- [17. Canvas and windows](#17-canvas-and-windows)
  - [17.1 CanvasSpec](#171-canvasspec) - [17.2 Frame loop](#172-the-frame-loop) - [17.3 winit skeleton](#173-winit-skeleton) - [17.4 Screenshots](#174-screenshots)
- [18. Queries](#18-queries-timestamps-and-occlusion)
  - [18.1 Timestamps](#181-timestamps) - [18.2 Occlusion](#182-occlusion)
- [19. Batches and copies](#19-batches-and-copies)
  - [19.1 Copy rules](#191-copy-rules)
- [20. Async, blocking and threads](#20-async-blocking-and-threads)
- [21. Specs, builders and macros](#21-specs-builders-and-macros)
  - [21.1 build!](#211-build) - [21.2 Reusing specs](#212-reusing-specs)
- [22. Metrics and profiling](#22-metrics-and-profiling)
- [23. The escape hatch](#23-the-escape-hatch-unsafe-raw)
- [24. Testing your code](#24-testing-your-code)
- [25. Cookbook](#25-cookbook-common-patterns)
  - [25.1 Per-frame parameters](#251-per-frame-parameters) - [25.2 Ring buffer](#252-ring-buffer-uploads) - [25.3 Ping-pong](#253-ping-pong-compute) - [25.4 One value](#254-read-one-value) - [25.5 GPU-driven counts](#255-gpu-driven-particle-count-no-readback) - [25.6 Atlas](#256-texture-atlas-with-mips) - [25.7 Shadows](#257-shadow-mapping) - [25.8 Post-process](#258-post-process) - [25.9 Transparency](#259-transparency-ordering) - [25.10 Outline](#2510-stencil-outline) - [25.11 Arrays and cubes](#2511-array-and-cube-textures) - [25.12 Volumes](#2512-volume-sampling-in-compute) - [25.13 Culling](#2513-occlusion-driven-culling) - [25.14 Surface loss](#2514-rebuild-after-surface-loss) - [25.15 Thumbnail](#2515-headless-thumbnail)
- [26. Common mistakes](#26-common-mistakes)
  - Buffers and data: [1](#261-a-buffer-write-fails-with-misaligned) [2](#262-an-image-write-fails-with-outofbounds) [3](#263-struct-data-looks-scrambled-on-the-gpu) [4](#264-a-uniform-block-looks-shifted) [5](#265-derivepod-rejects-the-struct) [6](#266-reading-or-writing-a-depth-image-is-unsupported)
  - Bindings: [7](#267-bind-group-creation-fails-validation) [8](#268-the-shader-reads-the-wrong-resource) [9](#269-foreignresource)
  - Draw validation: [10](#2610-a-draw-fails-format-mismatch) [11](#2611-a-draw-fails-sample-count-mismatch) [12](#2612-a-draw-fails-needs-a-depth-image) [13](#2613-a-draw-fails-must-not-get-one) [14](#2614-nothing-renders-after-the-first-frame) [15](#2615-a-stencil-test-matches-nothing) [16](#2616-half-the-scene-is-missing) [17](#2617-winding-order-seems-to-do-nothing) [18](#2618-blended-objects-hide-later-geometry) [19](#2619-sampling-a-float-or-integer-image-fails-validation)
  - Images: [20](#2620-generate_mips-returns-unsupported) [21](#2621-mip-levels-look-stale) [22](#2622-a-cube-map-is-rejected) [23](#2623-a-multisampled-image-is-rejected) [24](#2624-drawing-into-one-layer-of-a-multisampled-image-fails) [25](#2625-a-region-is-outofbounds-although-it-looks-inside)
  - Canvas: [26](#2626-the-window-stays-black) [27](#2627-compile-error-cannot-resize-while-drawing) [28](#2628-drawn-contents-never-appear-on-screen) [29](#2629-frameread-is-unsupported)
  - Queries: [30](#2630-timestamps-are-unsupported) [31](#2631-a-timestamp-delta-is-nonsense) [32](#2632-different-slots-of-one-set) [33](#2633-an-occlusion-count-is-four-times-too-big)
  - Indirect and indexed: [34](#2634-an-indirect-draw-does-nothing) [35](#2635-an-indirect-buffer-is-outofbounds) [36](#2636-indirect_count-is-unsupported) [37](#2637-an-indexed-draw-draws-too-much-or-too-little)
  - Copies and batches: [38](#2638-a-copy-fails-with-misaligned) [39](#2639-a-batch-did-nothing) [40](#2640-a-draw-inside-a-batch-has-no-clear)
  - Runtime and platform: [41](#2641-the-frame-loop-is-slow) [42](#2642-a-blocking-call-stalls-an-async-task) [43](#2643-every-failure-is-errorkindbackend) [44](#2644-gles-on-linux-cannot-present) [45](#2645-unsupported-when-creating-a-canvas)
- [27. Performance checklist](#27-performance-checklist)
- [28. Cheat sheet](#29-cheat-sheet)
- [29. Stencil operations, multiple targets, scissoring](#30-stencil-operations-multiple-targets-scissoring)
- [30. Showcase: a photorealistic path tracer](#31-showcase-a-photorealistic-path-tracer)

---

## 1. What gpux is

A thin, opinionated layer over wgpu with three promises:

* **No wgpu type in the public API.** When wgpu breaks, gpux absorbs it in a
  minor release and your code keeps compiling.
* **Errors are values.** No backend failure panics. Everything returns
  `gpux::Result<T>`.
* **You describe intent, not backend state.** No usage flags, no bind group
  layouts, no pipeline layouts, no vertex buffer layouts, no render pass
  objects. You give sizes, formats, sample counts and resources.

What is deliberately fixed (these are the parts of wgpu that churn most):

| Fixed choice | Consequence |
|---|---|
| Every buffer has every usage | Any buffer is storage, uniform, index, indirect, copy source and destination. |
| Layouts are derived from the shader | Binding `i` of a group is `@group(g) @binding(i)`. |
| Triangle lists, no vertex buffers | Geometry is pulled from storage buffers in the vertex stage. |
| No culling, no topology options | Winding order does not matter. |
| Depth is `Less`, depth range is 0..1 | Use a projection that maps to [0, 1], not OpenGL's [-1, 1]. |
| The canvas picks the surface format | Build pipelines from `canvas.format()`, never from a guess. |

## 2. Install and feature flags

```toml
[dependencies]
gpux = "0.1"
```

Defaults enable `std`, `wgsl`, and the desktop backends `dx12`, `metal`,
`gles`, `vulkan`, `webgpu`. A slim build:

```toml
gpux = { version = "0.1", default-features = false, features = ["std", "vulkan", "wgsl"] }
```

| Feature | Meaning |
|---|---|
| `dx12`, `metal`, `vulkan`, `gles` | Native backends. |
| `webgpu`, `webgl` | Browser backends (imply `web`). |
| `angle`, `vulkan-portability` | ANGLE / MoltenVK paths on macOS. |
| `wgsl` | Accept WGSL. Without it `create_kernel`, `create_pipeline` and `generate_mips` return `Unsupported`. |
| `spirv`, `glsl` | Forwarded to wgpu; gpux does not accept them yet. |
| `std` | Forwarded to wgpu. |
| `noop`, `custom` | Testing / custom backends. |
| `serde`, `trace`, `counters`, `static-dxc`, `strict_asserts`, `drm`, `exhaust`, `fragile-send-sync-non-atomic-wasm` | Passed through to wgpu. |
| `unsafe-raw` | `as_raw` escape hatches, see section 23. |

Device capabilities are **not** cargo features. Ask for them at runtime with
`GpuOptions::features` (section 5).

Re-exports: `gpux::raw_window_handle` (match its version when you implement
window traits) and, with `unsafe-raw`, `gpux::w` (the exact wgpu crate).

## 3. Mental model and API map

Nine concepts cover everything:

| Concept | Type | One line |
|---|---|---|
| Connection | `Gpu` | Owns the device; creates everything; cheap `Clone`. |
| Memory | `Buffer` | Bytes on the GPU. |
| Pixels | `Image` | 2D / 3D / array / cube pixels with mips and MSAA. |
| Filtering | `Sampler` | How shaders read images. |
| Slot | `Binding` | One buffer, image or sampler bound to a shader. |
| Compute | `Kernel` | A WGSL compute program. |
| Render | `Pipeline` | A WGSL vertex+fragment program. |
| Window | `Canvas`, `Frame` | A surface and one frame of it. |
| Recording | `Batch` | Several operations, one submission. |

Everything else is a spec (builder input), a mark (query slot), or a value
enum.

Complete public surface:

```text
gpu:      Gpu, GpuOptions, NewGpuOptions, GpuInfo, GpuMetrics, Preference,
          DeviceKind, Feature, DisplaySource
memory:   Buffer, Pod (+ derive), bytes_of, cast_slice, vec_from_bytes
pixels:   Image, ImageSpec, NewImageSpec, NewImageSpecError, ImageKind,
          Region, NewRegion, NewRegionError, PixelFormat
binding:  Binding, Sampler, SamplerSpec, NewSamplerSpec,
          Filter, Wrap, BorderColor, Compare
compute:  Kernel, KernelSpec, NewKernelSpec, NewKernelSpecError,
          DispatchSpec, NewDispatchSpec
render:   Pipeline, PipelineSpec, NewPipelineSpec, NewPipelineSpecError,
          DrawSpec, NewDrawSpec, Blend, StencilMode
window:   Canvas, CanvasSpec, NewCanvasSpec, NewCanvasSpecError, Frame,
          Window, WindowRef, PresentMode, AlphaMode
queries:  Timestamps, TimestampSpec, NewTimestampSpec, NewTimestampSpecError,
          TimestampMark, Occlusion, OcclusionSpec, NewOcclusionSpec,
          NewOcclusionSpecError, OcclusionMark
batch:    Batch
errors:   Error, ErrorKind, Result
macros:   Pod (derive), build!
```

Three rules that shape every call:

1. Resources are created by their owner: `gpu.create_*(&spec)`. There is no
   `Type::new(&gpu, ...)`.
2. Anything with options takes a spec built with `Type::build()...finish()`.
3. Enums are `#[non_exhaustive]`: always keep a `_` arm when matching.

Resources remember their `Gpu`. Mixing two `Gpu` values is
`ErrorKind::ForeignResource`, checked before the backend is touched.

## 4. Ten-minute tour

### 4.1 Compute

```rust
use gpux::{Gpu, GpuOptions, KernelSpec};

const DOUBLE: &str = r#"
@group(0) @binding(0) var<storage, read_write> data: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= arrayLength(&data) { return; }
    data[i] = data[i] * 2u;
}
"#;

fn main() -> gpux::Result<()> {
    let gpu = Gpu::open_blocking(GpuOptions::build().finish())?;
    println!("running on {}", gpu.info().name());

    let data = gpu.create_buffer_from(&[1u32, 2, 3, 4, 5])?;
    let spec = KernelSpec::build()
        .code(DOUBLE.to_owned())
        .finish()
        .expect("code was provided");
    let kernel = gpu.create_kernel(&spec)?;

    let items = (data.len() / 4) as u32;
    kernel.dispatch(&[&data], [items.div_ceil(64), 1, 1])?;

    assert_eq!(data.read_as_blocking::<u32>()?, [2, 4, 6, 8, 10]);
    Ok(())
}
```

Work is queued, not finished, when `dispatch` returns. Reading the buffer
submits a copy and waits, so the result is correct without any explicit sync.

### 4.2 Draw into an image

```rust
use gpux::{DrawSpec, ImageSpec, PipelineSpec};

const FILL: &str = r#"
@group(0) @binding(0) var<storage, read> color: vec4<f32>;
@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var p = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    return vec4<f32>(p[i], 0.0, 1.0);
}
@fragment
fn fs_main() -> @location(0) vec4<f32> { return color; }
"#;

# fn demo(gpu: &gpux::Gpu) -> gpux::Result<()> {
let image = gpu.create_image(&ImageSpec::build().width(64).height(64).finish().unwrap())?;
let pipeline = gpu.create_pipeline(&PipelineSpec::build().code(FILL.to_owned()).finish().unwrap())?;
let color = gpu.create_buffer_from(&[0.1f32, 0.7, 0.3, 1.0])?;

let draw = DrawSpec::build()
    .vertices(3)
    .clear([0.0, 0.0, 0.0, 1.0])
    .buffers(vec![color])
    .finish();
image.draw(&pipeline, &draw)?;

let pixels = image.read_blocking()?; // tightly packed RGBA8, 64 * 64 * 4 bytes
# Ok(()) }
```

That three-vertex triangle covers the whole target; it is the standard gpux
fullscreen pass.

### 4.3 A window

```rust
# use std::sync::Arc;
# use gpux::{Canvas, CanvasSpec, DrawSpec, GpuOptions, PipelineSpec};
# fn demo(window: Arc<winit::window::Window>, shader: &str) -> gpux::Result<()> {
let (w, h) = { let s = window.inner_size(); (s.width.max(1), s.height.max(1)) };
let spec = CanvasSpec::build()
    .window_of(window.clone())
    .size((w, h))
    .finish()
    .unwrap();
let (gpu, mut canvas) = Canvas::open_blocking(GpuOptions::build().finish(), &spec)?;

let pipeline = gpu.create_pipeline(
    &PipelineSpec::build()
        .code(shader.to_owned())
        .format(canvas.format())   // the canvas chose it
        .samples(canvas.samples())
        .finish()
        .unwrap(),
)?;

let draw = DrawSpec::build().vertices(3).clear([0.05, 0.06, 0.1, 1.0]).finish();
if let Some(mut frame) = canvas.next_frame()? {
    frame.draw(&pipeline, &draw)?;
    frame.present()?;
}
# Ok(()) }
```

Note `size((w, h))` takes a tuple.

## 5. Opening a GPU

```rust
Gpu::open(GpuOptions) -> Result<Gpu>            // async
Gpu::open_blocking(GpuOptions) -> Result<Gpu>   // not on wasm
gpu.reopen() / gpu.reopen_blocking()            // same options, fresh device
gpu.create_buffer(u64) / create_buffer_with(&[u8]) / create_buffer_from(&[T])
gpu.create_image(&ImageSpec) / create_sampler(&SamplerSpec)
gpu.create_kernel(&KernelSpec) / create_pipeline(&PipelineSpec)
gpu.create_canvas(&CanvasSpec)
gpu.create_timestamps(&TimestampSpec) / create_occlusion(&OcclusionSpec)
gpu.batch() -> Result<Batch>
gpu.supports(Feature) -> bool
gpu.timestamp_period() -> f32
gpu.info() -> &GpuInfo
gpu.metrics() -> GpuMetrics ; gpu.reset_metrics()
gpu.is_lost() -> bool ; gpu.lost_reason() -> Option<String>
gpu.check() -> Result<()> ; gpu.wait_idle() -> Result<()>   // wait_idle: not wasm
```

### 5.1 Options

| Setter | Type | Default | Notes |
|---|---|---|---|
| `preference` | `Preference` | `Performance` | `LowPower` prefers the integrated GPU. |
| `software_only` | `bool` | `false` | Only fallback adapters (lavapipe, WARP). |
| `features` | `Vec<Feature>` | empty | Wishes; unsupported ones are dropped silently. |
| `display` | `DisplaySource` | none | Windowing connection, see 5.3. |

All optional, so `finish()` returns `GpuOptions` directly.

```rust
use gpux::{Feature, GpuOptions, Preference};

let options = GpuOptions::build()
    .preference(Preference::LowPower)
    .features(vec![Feature::Timestamps, Feature::IndirectCount])
    .finish();
let gpu = Gpu::open_blocking(options)?;
if !gpu.supports(Feature::Timestamps) {
    // fall back to CPU timing
}
```

| `Feature` | Unlocks |
|---|---|
| `BorderSampling` | `Wrap::Border` with `BorderColor`. |
| `Timestamps` | `Timestamps`, `TimestampMark`. |
| `IndirectCount` | `DrawSpec::indirect_count`. |
| `Float32Filterable` | Linear filtering of 32-bit float images. |
| `TextureCompressionBc` | The `Bc*` pixel formats. |

Requesting a feature never fails; using it without it fails with
`Unsupported` (or a backend `Validation` for filtering).

### 5.2 Adapter description

```rust
let info = gpu.info();
println!("{} ({:?}, {})", info.name(), info.kind(), info.backend());
```

`name()`, `kind()`, `backend()` return references (`&String`, `&DeviceKind`,
`&String`). `DeviceKind` is `Discrete`, `Integrated`, `Virtual`, `Software`,
`Unknown`. `backend()` is informational text, not a stable format.

### 5.3 Displays and windows

Two ways to start:

* **Recommended:** `Canvas::open(options, &spec)`. It creates the surface
  first, picks an adapter that can present to it, and passes the window's
  display to the backend. Nothing else to do.
* **GPU first:** `Gpu::open(options)` then `gpu.create_canvas(&spec)`. On
  Linux with GL/GLES you must give the display connection yourself, and the
  adapter may turn out to be unable to present (`Unsupported`).

```rust
use gpux::{DisplaySource, Gpu, GpuOptions};
let options = GpuOptions::build()
    .display(DisplaySource::new(event_loop.owned_display_handle()))
    .finish();
let gpu = Gpu::open_blocking(options)?;
```

`DisplaySource::new` accepts any `raw_window_handle::HasDisplayHandle` that is
`Send + Sync + 'static`. Ignored on wasm.

## 6. Errors, device loss, surface loss

```rust
pub type Result<T, E = Error> = core::result::Result<T, E>;
error.kind() -> ErrorKind
error.detail() -> &str     // human text, NOT stable, do not parse
```

| Kind | Typical cause | What to do |
|---|---|---|
| `Unsupported` | Missing feature/backend, depth image copy, format restriction | Change the request or degrade gracefully. |
| `NoAdapter`, `NoDevice` | No usable GPU | Report and exit, or retry with `software_only`. |
| `Validation` | Backend rejected something, or gpux found a mismatch | Fix the code; it is a bug, not a runtime condition. |
| `OutOfBounds` | Offset, length, region, mip level, slot, stencil value | Fix the arithmetic. |
| `Misaligned` | Offset/length alignment rule | Round or pad. |
| `ForeignResource` | Resources from two `Gpu` values | Recreate on one `Gpu`. |
| `Mapping` | Readback failed | Retry or treat as loss. |
| `Backend` | Unclassified failure, including a caught panic | Report. |
| `DeviceLost` | Driver reset / GPU removed | Permanent: reopen and recreate everything. |
| `SurfaceLost` | Window surface gone | Recreate only the canvas. |
| `Internal` | A gpux invariant broke | File a bug. |

`ErrorKind` is `#[non_exhaustive]`:

```rust
match buffer.write(1, &[0; 4]) {
    Err(e) if e.kind() == gpux::ErrorKind::Misaligned => { /* fix offset */ }
    Err(e) => return Err(e),
    Ok(()) => {}
}
```

### 6.1 When errors surface

gpux installs a non-panicking error sink. Every mutating call ends with a
best-effort `check()` that drains it. On native backends most validation is
synchronous, so the error is attributed to the call that caused it. On the
web it can surface later; `gpu.check()`, `gpu.wait_idle()` and any readback
are authoritative.

Misuse gpux can detect itself (bounds, alignment, foreign resources,
format/sample/depth mismatches, stencil ranges, indirect buffer sizes) is
reported **before** anything is recorded, with a precise kind.

### 6.2 Device loss

```rust
if gpu.is_lost() {
    eprintln!("device lost: {:?}", gpu.lost_reason());
    gpu = gpu.reopen_blocking()?;
    // every Buffer, Image, Sampler, Kernel, Pipeline, query set and Canvas
    // made from the old handle is dead: recreate them all.
}
```

A lost device never recovers; `check()` returns `DeviceLost` forever.
`reopen` reuses the original options, but without the window-compatibility
constraint, so recreate the canvas with `gpu.create_canvas` and re-check its
format.

### 6.3 Surface loss

```rust
match world.frame() {
    Err(e) if e.kind() == ErrorKind::SurfaceLost => {
        let (w, h) = canvas.size();
        let fresh = gpu.create_canvas(&canvas_spec.with_size((w, h)))?;
        if fresh.format() != canvas.format() || fresh.samples() != canvas.samples() {
            pipes = build_pipes(&gpu, fresh.format(), fresh.samples())?;
        }
        canvas = fresh;
        depth = make_depth(&gpu, w, h)?;   // attachments follow the window
    }
    Err(e) if e.kind() == ErrorKind::DeviceLost => return Err(e),
    other => other?,
}
```

Buffers, images, kernels and pipelines survive surface loss.

## 7. Buffers

```rust
buffer.len() -> u64 ; buffer.is_empty() -> bool
buffer.write(offset: u64, &[u8]) -> Result<()>
buffer.write_slice<T: Pod>(offset: u64, &[T]) -> Result<()>
buffer.read() / read_blocking() -> Result<Vec<u8>>
buffer.read_range(offset, len) / read_range_blocking(offset, len)
buffer.read_as::<T>() / read_as_blocking::<T>() -> Result<Vec<T>>
buffer.copy_to(src_offset, dst: &Buffer, dst_offset, len) -> Result<()>
```

`read*` are async, `*_blocking` are not available on wasm. Cloning a buffer
gives another handle to the same memory.

### 7.1 The three write rules

Checked before the GPU is touched:

1. The write must fit: `offset + data.len() <= len` (`OutOfBounds`).
2. `offset % 4 == 0` (`Misaligned`).
3. `data.len() % 4 == 0`, **unless** the write ends exactly at `len`
   (`Misaligned`).

```rust
let b = gpu.create_buffer(16)?;
b.write(0, &[1, 2, 3, 4])?;      // ok
b.write(12, &[9, 8, 7])?;        // ok: 3 bytes, but ends at len
b.write(8, &[9, 8, 7])?;         // Misaligned: tail not at the end
b.write(1, &[0; 4])?;            // Misaligned offset
b.write(12, &[0; 8])?;           // OutOfBounds
```

The real allocation is `max(4, round_up4(len))`; the padding is invisible and
must not be relied on.

### 7.2 Reads have no alignment rules

```rust
let data: Vec<u8> = (0..16).collect();
let b = gpu.create_buffer_with(&data)?;
assert_eq!(b.read_range_blocking(3, 6)?, [3, 4, 5, 6, 7, 8]);
assert!(b.read_range_blocking(16, 0)?.is_empty());
```

gpux copies an aligned superset into a staging buffer and slices out exactly
what you asked for. A range outside the buffer is `OutOfBounds`.

### 7.3 Typed access

```rust
let pairs = gpu.create_buffer_from(&[1u32, 2, 3])?;
let back: Vec<u32> = pairs.read_as_blocking()?;
```

`read_as::<T>` fails with `Misaligned` if the byte length is not a multiple of
`size_of::<T>()`, and with `Unsupported` for zero-sized `T`.

### 7.4 Every buffer can do everything

There are no usage flags. The same buffer can be a storage array, a uniform
block, an index buffer, an indirect argument record and a copy source in one
frame. The only alignment you must respect for uniforms is WGSL's own
(section 8.3).

## 8. Plain data (`Pod`) and WGSL layout

`Pod` marks types that are safe to view as bytes. Implemented for `u8..u128`,
`i8..i128`, `f32`, `f64` and `[T; N]`. **Not** `usize`, `isize`, `bool`, `char`,
enums, references or tuples.

### 8.1 Derive

```rust
use gpux::Pod;

#[repr(C)]
#[derive(Clone, Copy, Pod)]
struct Particle {
    pos: [f32; 3],
    _pad0: f32,
    vel: [f32; 3],
    life: f32,
}
```

The derive checks at compile time: struct without generics, `#[repr(C)]` or
`#[repr(transparent)]`, every field `Pod`, and **no padding** (size equals the
sum of field sizes). If it complains, add explicit padding fields.

Through another crate path: `#[pod(crate = my_crate::gpux)]`. The derive emits
an `unsafe impl`, so it does not work under `#![forbid(unsafe_code)]`.

Free functions: `bytes_of(&T) -> &[u8]`, `cast_slice(&[T]) -> &[u8]`,
`vec_from_bytes::<T>(&[u8]) -> Result<Vec<T>>` (copies, so source alignment
never matters).

Data crosses in native byte order; big-endian hosts are unsupported.

### 8.2 WGSL storage layout

Mirror these rules with padding fields:

| WGSL type | Align | Size |
|---|---|---|
| `f32`, `u32`, `i32` | 4 | 4 |
| `vec2<T>` | 8 | 8 |
| `vec3<T>` | 16 | 12 |
| `vec4<T>` | 16 | 16 |
| `mat4x4<f32>` | 16 | 64 |
| `array<T>` | align of `T` | stride = roundUp(align, size) |
| struct | max member align | roundUp(align, last offset + size) |

The classic trap is two `vec3` in a row: WGSL puts them at 0 and 16, Rust at 0
and 12.

```rust
// WRONG: 24 bytes, WGSL expects 32
#[repr(C)] #[derive(Clone, Copy, Pod)]
struct Bad { a: [f32; 3], b: [f32; 3] }

// RIGHT
#[repr(C)] #[derive(Clone, Copy, Pod)]
struct Good { a: [f32; 3], _p0: f32, b: [f32; 3], _p1: f32 }
```

The `Particle` above matches

```wgsl
struct Particle { pos: vec3<f32>, vel: vec3<f32>, life: f32 };  // size 32
```

### 8.3 Uniform blocks are stricter

In `var<uniform>`, struct members are rounded up to 16 and array strides must
be 16. A `vec3` in a uniform consumes 16 bytes. Keep uniform buffers a
multiple of 16 bytes long (gpux only pads to 4).

```rust
#[repr(C)]
#[derive(Clone, Copy, Pod)]
struct Camera {
    view_proj: [[f32; 4]; 4], // 64
    eye: [f32; 3],            // 12
    _pad: f32,                // 4  -> 80 bytes, multiple of 16
}
```

```wgsl
struct Camera { view_proj: mat4x4<f32>, eye: vec3<f32> };
@group(0) @binding(0) var<uniform> cam: Camera;
```

Rule of thumb: use storage buffers for arrays and structs, uniforms for one
small block of `vec4`s.

## 9. Bindings

```rust
Binding::buffer(&Buffer) -> Binding
Binding::image(&Image) -> Binding
Binding::sampler(&Sampler) -> Binding
Binding::none() -> Binding            // reserve a number, bind nothing
Binding::from(&buffer | &image | &sampler)
```

A `Binding` is a gpux value, not a backend object. Cloning is cheap.

### 9.1 Numbering

* `DispatchSpec::bindings` -> group 0, in order.
* `DrawSpec::buffers` first, then `DrawSpec::bindings` -> group 0, in order.
* `DrawSpec::shared` and `DispatchSpec::shared` -> group 1, numbered from 0.

```wgsl
@group(0) @binding(0) var<storage, read_write> data: array<u32>;
@group(0) @binding(1) var tex: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
@group(1) @binding(0) var<storage, read> params: vec4<f32>;
```

```rust
let draw = DrawSpec::build()
    .vertices(3)
    .buffers(vec![mesh_buf])                       // group 0 binding 0
    .bindings(vec![Binding::image(&atlas),         // group 0 binding 1
                   Binding::sampler(&linear)])     // group 0 binding 2
    .shared(vec![Binding::buffer(&params)])        // group 1 binding 0
    .finish();
```

Use `shared` for resources that stay the same across many draws or
dispatches; it keeps the per-call `bindings` short.

> Snapshot note: in the current build `DispatchSpec::shared` is stored but not
> yet bound by the dispatcher. Until `Kernel::record` forwards it, put those
> resources at the end of `bindings` instead. `DrawSpec::shared` works.

### 9.2 Free slots

The layout comes from the shader, so an entry for a slot the shader does not
declare is rejected. Reserve the number instead:

```wgsl
@group(0) @binding(0) var<storage, read> a: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;
```

```rust
kernel.dispatch_bindings(
    &[Binding::buffer(&a), Binding::none(), Binding::buffer(&out)],
    [1, 1, 1],
)?;
```

### 9.3 How images appear in WGSL

The view dimension follows `ImageKind`, and all mip levels are visible:

| `ImageKind` | WGSL declaration |
|---|---|
| `Flat` | `texture_2d<f32>` |
| `Layers(n)` | `texture_2d_array<f32>` |
| `Cube` | `texture_cube<f32>` |
| `Volume(n)` | `texture_3d<f32>` |
| depth format | `texture_depth_2d` (+ `sampler_comparison`) |
| integer format | `texture_2d<u32>` / `<i32>`, `textureLoad` only |
| `storage(true)` | `texture_storage_2d<rgba8unorm, write>` |

A storage image and a sampled image are the same binding; the shader decides
which kind it wants, and `ImageSpec::storage` allows the storage kind.

Depth/stencil images bind their depth aspect; the stencil channel is not
readable from shaders.

## 10. Kernels and dispatch

```rust
gpu.create_kernel(&KernelSpec) -> Result<Kernel>
kernel.dispatch(&[&Buffer], [u32; 3]) -> Result<()>
kernel.dispatch_bindings(&[Binding], [u32; 3]) -> Result<()>
kernel.run(&DispatchSpec) -> Result<()>
```

### 10.1 `KernelSpec`

| Setter | Type | Default |
|---|---|---|
| `code` | `String` (WGSL) | required |
| `entry` | `String` | `"main"` |
| `label` | `String` | none |

`finish()` returns `Result<KernelSpec, NewKernelSpecError>`. Compile errors
are `Validation` and quote the line, column and source text.

### 10.2 `DispatchSpec`

| Setter | Type | Default |
|---|---|---|
| `groups` | `[u32; 3]` | none |
| `bindings` | `Vec<Binding>` | empty (group 0) |
| `shared` | `Vec<Binding>` | empty (group 1) |
| `indirect` | `Buffer` | none; overrides `groups` |
| `indirect_offset` | `u64` | 0 |
| `timestamp_start` / `timestamp_end` | `TimestampMark` | none |

Every field is optional, so `finish()` returns `DispatchSpec` directly.
A dispatch needs `groups` or `indirect`, otherwise `Validation`.

```rust
let spec = DispatchSpec::build()
    .groups([n.div_ceil(64), 1, 1])
    .bindings(vec![Binding::buffer(&pos), Binding::buffer(&vel)])
    .finish();
kernel.run(&spec)?;
```

### 10.3 Workgroup counts are not item counts

```rust
let items = buffer.len() as u32 / std::mem::size_of::<Item>() as u32;
let groups = [items.div_ceil(64), 1, 1];   // @workgroup_size(64)
```

Always guard the tail in the shader:

```wgsl
if gid.x >= arrayLength(&data) { return; }
```

### 10.4 Indirect dispatch

Three `u32` workgroup counts read from a buffer, typically written by an
earlier kernel. No feature needed.

```rust
let args = gpu.create_buffer_from(&[64u32, 1, 1])?;
let spec = DispatchSpec::build()
    .bindings(vec![Binding::buffer(&data)])
    .indirect(args)
    .indirect_offset(0)
    .finish();
kernel.run(&spec)?;
```

Rules: offset multiple of 4, and `offset + 12 <= buffer.len()`.

### 10.5 Ordering

Operations on one `Gpu` run in submission order, and gpux inserts the
barriers. A kernel writing a buffer that the next draw reads needs no explicit
sync. Reading back to the CPU waits.

## 11. Images

```rust
gpu.create_image(&ImageSpec) -> Result<Image>
image.kind() / depth() / layers() / width() / height() / format()
image.mip_levels() / samples()
image.write(&[u8]) ; image.write_slice(&[T]) ; image.write_region(&Region, &[u8])
image.read() / read_blocking()
image.read_region(&Region) / read_region_blocking(&Region)
image.read_as_blocking::<T>()
image.draw(&Pipeline, &DrawSpec) ; image.draw_at(level, layer, &Pipeline, &DrawSpec)
image.generate_mips()
image.copy_to(&src_region, &dst_image, &dst_region)
```

### 11.1 `ImageSpec`

| Setter | Default | Rules |
|---|---|---|
| `width`, `height` | required | non-zero |
| `format` | `Rgba8` | see section 12 |
| `storage` | `false` | shaders may write it; not for compressed or cube |
| `mip_levels` | 1 | 0 = full chain; not with MSAA or depth |
| `samples` | 1 | 4 typical; only flat images; no mips |
| `kind` | `Flat` | `Volume(n)`, `Layers(n)`, `Cube` |

`finish()` returns `Result<ImageSpec, NewImageSpecError>`.

### 11.2 Rows are tightly packed

Writes and reads never expose backend row padding. `write` requires exactly
`row_bytes * rows * layers` bytes for the region, or `OutOfBounds`.

```rust
let image = gpu.create_image(&ImageSpec::build().width(3).height(2).finish().unwrap())?;
let pixels: Vec<u8> = (0..24).collect();   // 3 * 2 * 4, no 256-byte padding
image.write(&pixels)?;
assert_eq!(image.read_blocking()?, pixels);
```

### 11.3 Regions

```rust
Region::build()
    .x(8).y(8)        // origin, default 0
    .z(0)             // volume slice or array/cube layer, default 0
    .width(16).height(16)  // required
    .level(0)         // mip level, default 0
    .layers(1)        // slices/layers touched, default 1
    .finish()?
```

Coordinates and sizes are in **that mip level's** pixels. An empty region is
a no-op. Outside the level or the slice count is `OutOfBounds`.

```rust
let tile = Region::build().x(0).y(0).width(128).height(128).finish().unwrap();
atlas.write_region(&tile, &grass_rgba)?;
```

### 11.4 Mip levels

`mip_levels(0)` builds a full chain down to 1x1; level `k` is half of `k-1`.
Fill level 0, then:

```rust
image.generate_mips()?;
```

It needs a renderable, filterable color format. Compressed and integer
formats are `Unsupported`; 32-bit float formats need
`Feature::Float32Filterable`. Volumes are filtered in 3D, arrays and cube maps
per layer. Writing level 0 again does **not** refresh the chain: call
`generate_mips` again, or fill levels yourself with `write_region(.level(k))`.

### 11.5 Multisampling

`samples(4)` keeps a hidden multisampled texture; every draw resolves into
level 0 of the readable one, so reads, bindings and copies always see
resolved pixels. Pipelines and depth images must use the same sample count.
Multisampled images have one level and one layer, and cannot have mips.

### 11.6 Kinds

```rust
use gpux::ImageKind;
ImageSpec::build().width(64).height(64).kind(ImageKind::Layers(6)).finish()?;
ImageSpec::build().width(64).height(64).kind(ImageKind::Cube).finish()?;   // square
ImageSpec::build().width(32).height(32).kind(ImageKind::Volume(16)).finish()?;
```

* `layers()` is 6 for cube, `n` for `Layers(n)`, 1 otherwise.
* `depth()` is `n` for volumes, 1 otherwise.
* Only flat images can be multisampled; depth images must be flat.
* Drawing into a volume: `draw_at(level, z_slice, ...)`.
* Drawing into an array/cube: `draw_at(level, layer, ...)`.

### 11.7 Depth images are render targets only

`Depth32Float` and `Depth24PlusStencil8` cannot be written, read, copied or
given mips (`Unsupported`). They can be drawn into and bound as shadow maps.

## 12. Pixel formats

`PixelFormat` is gpux-owned and `#[non_exhaustive]`.

| Format | Bytes | Notes |
|---|---|---|
| `Rgba8` / `Rgba8Srgb` | 4 | default; storage-capable |
| `Bgra8` / `Bgra8Srgb` | 4 | typical window format |
| `R8` | 1 | single channel, good for masks and shadow scratch |
| `Rg8` | 2 | |
| `R16Float` | 2 | |
| `Rgba16Float` | 8 | HDR targets |
| `R32Float`, `Rg32Float`, `Rgba32Float` | 4 / 8 / 16 | filtering needs `Float32Filterable` |
| `R32Uint`, `R32Sint`, `Rgba8Uint`, `Rgba32Uint` | 4 / 4 / 4 / 16 | integer: `textureLoad` only, no mips |
| `Bc1Rgba(Srgb)` | 8 per 4x4 block | needs `TextureCompressionBc` |
| `Bc3Rgba(Srgb)`, `Bc7Rgba(Srgb)` | 16 per 4x4 block | same |
| `Depth32Float` | 4 | depth attachment, sampleable |
| `Depth24PlusStencil8` | 4 | depth + stencil attachment |

Helpers: `is_compressed()`, `is_integer()`, `is_depth()`, `has_stencil()`,
`is_srgb()`, `block_extent() -> (u32, u32)`, `block_bytes() -> u32`,
`bytes_per_pixel() -> u32` (rounded up for compressed).

Compressed rules: sizes and regions are multiples of 4x4; no storage, no
MSAA, no volumes, no drawing, no mip generation. They are sampled and copied
only, and `write_region` takes whole blocks.

Not every backend supports every format/usage combination; unsupported ones
come back as `Validation`.

## 13. Samplers

```rust
gpu.create_sampler(&SamplerSpec) -> Result<Sampler>
```

| Setter | Default | Notes |
|---|---|---|
| `filter` | `Filter::Linear` | magnify/minify |
| `mipmap` | `Filter::Linear` | between levels |
| `wrap` | `Wrap::Clamp` | `Repeat`, `Mirror`, `Border` |
| `border` | `BorderColor::TransparentBlack` | only with `Border` |
| `anisotropy` | 1 | 1..16; above 1 needs all filters `Linear` |
| `compare` | none | `Compare::Less` makes a comparison sampler |
| `min_lod` / `max_lod` | 0 / all | clamp the mip range |

All optional: `finish()` returns `SamplerSpec`.

```rust
use gpux::{Compare, Filter, SamplerSpec, Wrap};

let tiling = gpu.create_sampler(&SamplerSpec::build()
    .filter(Filter::Linear).mipmap(Filter::Linear)
    .wrap(Wrap::Repeat).anisotropy(8).finish())?;

let shadow = gpu.create_sampler(&SamplerSpec::build()
    .compare(Compare::Less).wrap(Wrap::Clamp).finish())?;
```

`Wrap::Border` needs `Feature::BorderSampling`, otherwise `Unsupported`.
Samplers are opaque: create once, bind many times.

## 14. Pipelines

```rust
gpu.create_pipeline(&PipelineSpec) -> Result<Pipeline>
pipeline.format() -> PixelFormat
pipeline.samples() -> u32
```

| Setter | Default | Notes |
|---|---|---|
| `code` | required | one WGSL module with both stages |
| `vertex_entry` | `"vs_main"` | |
| `fragment_entry` | `"fs_main"` | |
| `format` | `Rgba8` | must equal the target's format |
| `blend` | `Blend::Replace` | `Alpha`, `Additive` |
| `depth` | `false` | `Less` test |
| `depth_write` | auto | `true` for `Replace`, `false` when blending |
| `stencil` | `StencilMode::Off` | `Write`, `Test` |
| `samples` | 1 | must equal the target's sample count |
| `label` | none | |

`finish()` returns `Result<PipelineSpec, NewPipelineSpecError>`.

A pipeline needs a color target format that can be drawn into: depth and
compressed formats are rejected. The depth attachment format is derived:
`Depth24PlusStencil8` when stencil is on, else `Depth32Float` when depth is
on, else none.

Pipelines are expensive to build. Create them once, rebuild only when the
target format or sample count changes.

### 14.1 The vertex stage pulls data

There are no vertex buffers. Read geometry from storage buffers:

```wgsl
struct Vertex { pos: vec3<f32>, nrm: vec3<f32>, uv: vec2<f32> };
@group(0) @binding(0) var<storage, read> verts: array<Vertex>;

@vertex
fn vs_main(@builtin(vertex_index) vi: u32,
           @builtin(instance_index) ii: u32) -> @builtin(position) vec4<f32> {
    let v = verts[vi];
    return cam.view_proj * vec4<f32>(v.pos, 1.0);
}
```

Reading storage buffers in the vertex stage needs a backend that allows it;
GLES/WebGL2 downlevel does not.

## 15. Draws

`DrawSpec` describes one draw. Every field is optional, so `finish()` returns
`DrawSpec` directly; a draw needs `vertices` or `indirect`.

| Setter | Default | Meaning |
|---|---|---|
| `vertices` | none | vertex count, or index count with `indices` |
| `instances` | 1 | |
| `clear` | none | `[f64; 4]` RGBA clear of the target |
| `depth_clear` | none | 0..1, needs a depth image |
| `stencil_clear` | none | 0..255, needs a stencil pipeline |
| `stencil_ref` | 1 | reference value for `Write`/`Test` |
| `buffers` | empty | bound first in group 0 |
| `bindings` | empty | bound after `buffers` |
| `shared` | empty | group 1 |
| `indices` | none | `u32` index buffer |
| `depth` | none | depth image, same size and samples as target |
| `indirect` | none | overrides `vertices` |
| `indirect_offset` | 0 | multiple of 4 |
| `indirect_count` | none | count buffer, needs `IndirectCount` |
| `indirect_count_offset` | 0 | multiple of 4 |
| `max_draws` | 1 | upper bound for `indirect_count` |
| `occlusion` | none | `OcclusionMark` |
| `timestamp_start` / `timestamp_end` | none | `TimestampMark` |

Where you draw:

```rust
image.draw(&pipeline, &spec)?;                  // level 0, layer 0
image.draw_at(level, layer, &pipeline, &spec)?; // chosen level and slice
frame.draw(&pipeline, &spec)?;                  // the window
batch.draw(&image, &pipeline, &spec)?;          // recorded, not submitted
batch.draw_at(&image, level, layer, &pipeline, &spec)?;
```

### 15.1 What is checked before recording

* every resource belongs to the same `Gpu`;
* pipeline format == target format, pipeline samples == target samples;
* a depth image is present exactly when the pipeline needs one;
* the depth image has the format the pipeline needs, the target's sample
  count and the target's size;
* `depth_clear` needs a depth image, `stencil_clear` needs a stencil pipeline
  and a `Depth24PlusStencil8` image;
* `depth_clear` in 0..=1, stencil values <= 255;
* `vertices` or `indirect` present;
* index buffer length is a multiple of 4 and holds at least `vertices`
  indices;
* indirect records fit: 16 bytes per draw, 20 when indexed, times the number
  of draws;
* `indirect_count` needs the feature, an `indirect` buffer, `max_draws > 0`
  and 4 bytes at its offset;
* query marks exist and belong to this `Gpu`.

All of these are `Validation`, `OutOfBounds`, `Misaligned`, `Unsupported` or
`ForeignResource` - never a backend surprise.

### 15.2 Indexed and instanced

```rust
let draw = DrawSpec::build()
    .vertices(indices_len)      // number of INDICES, not vertices
    .instances(64)
    .buffers(vec![cam.clone(), verts.clone()])
    .indices(index_buf.clone())
    .depth(depth.clone())
    .depth_clear(1.0)
    .finish();
```

With `indices`, `@builtin(vertex_index)` is the index value. `instances(n)`
repeats the draw; tell copies apart with `@builtin(instance_index)`.

### 15.3 Indirect and GPU-driven draws

```rust
// plain: vertex_count, instance_count, first_vertex, first_instance
// indexed: index_count, instance_count, first_index, base_vertex, first_instance
let args = gpu.create_buffer_from(&[6u32, 0, 0, 0])?;
let draw = DrawSpec::build().indirect(args.clone()).buffers(vec![...]).finish();
```

With `Feature::IndirectCount`, run as many consecutive records as a count
buffer says, up to `max_draws`:

```rust
let draw = DrawSpec::build()
    .indirect(records.clone())
    .indirect_count(count.clone())
    .max_draws(1024)
    .finish();
```

This is how a compute kernel decides how much to draw without a CPU readback
(section 25.5).

## 16. Depth, stencil, blending, multisampling

### 16.1 Depth

`depth(true)` draws a fragment only if it is nearer (`Less`). Whether it
updates the depth image is `depth_write`: by default yes for `Blend::Replace`
and no for `Alpha`/`Additive`, so blended geometry is hidden by opaque
geometry but does not hide what comes after.

```rust
let depth = gpu.create_image(&ImageSpec::build()
    .width(w).height(h).format(PixelFormat::Depth32Float).finish().unwrap())?;

let draw = DrawSpec::build()
    .vertices(n)
    .clear([0.0, 0.0, 0.0, 1.0])
    .depth_clear(1.0)              // clear once per frame, on the first draw
    .depth(depth.clone())
    .finish();
```

Depth range is 0..1. A projection that produces [-1, 1] clips half your scene.

### 16.2 Stencil

The stencil channel holds one byte per pixel. The pipeline carries the mode,
the draw carries the value:

* `StencilMode::Write`: fragments that pass the depth test store `stencil_ref`.
* `StencilMode::Test`: fragments are drawn only where the stored value equals
  `stencil_ref`; nothing is written.

```rust
let mask = DrawSpec::build().vertices(6).stencil_clear(0).stencil_ref(1)
    .depth(stencil_depth.clone()).finish();
target.draw(&writer_pipeline, &mask)?;

let only_masked = DrawSpec::build().vertices(3).stencil_ref(1)
    .depth(stencil_depth.clone()).finish();
target.draw(&tester_pipeline, &only_masked)?;
```

Use a `Depth24PlusStencil8` image. Clear the stencil on the first draw of a
frame; its contents are undefined otherwise.

### 16.3 Blending

| `Blend` | Effect |
|---|---|
| `Replace` | new color wins, alpha included |
| `Alpha` | standard source-over (`src_alpha`, `1 - src_alpha`) |
| `Additive` | colors and alphas add |

There is no premultiplied mode; premultiply in the shader if you need it and
use `Additive`.

### 16.4 Multisampling

Give the pipeline `.samples(4)` and the image or canvas `.samples(4)`; the
depth image must match. A mismatch is `Validation`, not a silent downgrade.

## 17. Canvas and windows

```rust
Canvas::open(GpuOptions, &CanvasSpec) -> Result<(Gpu, Canvas)>       // async
Canvas::open_blocking(...)                                           // not wasm
gpu.create_canvas(&CanvasSpec) -> Result<Canvas>
canvas.format() -> PixelFormat ; canvas.samples() -> u32 ; canvas.size() -> (u32, u32)
canvas.resize(w, h) -> Result<()>
canvas.next_frame() -> Result<Option<Frame>>
frame.width() / height() / format()
frame.draw(&Pipeline, &DrawSpec) -> Result<()>
frame.read() / read_blocking() -> Result<Vec<u8>>     // needs readable(true)
frame.present() -> Result<()>
```

### 17.1 `CanvasSpec`

| Setter | Default | Notes |
|---|---|---|
| `window_of(Arc<W>)` or `window(WindowRef)` | required | anything with raw-window-handle |
| `size((w, h))` or `width(w)`, `height(h)` | required | tuple form for `size` |
| `present` | `PresentMode::Vsync` | `LowLatency`, `Immediate`; safe fallbacks |
| `alpha` | `AlphaMode::Opaque` | `Transparent` where supported |
| `samples` | 1 | pipelines must match |
| `readable` | `false` | allow `Frame::read`; may be `Unsupported` |

`finish()` returns `Result<CanvasSpec, NewCanvasSpecError>`.
`spec.with_size((w, h))` clones the spec with a new size - keep the spec
around to recreate the canvas after surface loss.

`Window` is implemented automatically for every type providing
`HasWindowHandle + HasDisplayHandle` (plus `Send + Sync + 'static` off wasm),
so `Arc<winit::window::Window>` just works.

### 17.2 The frame loop

```rust
match canvas.next_frame() {
    Ok(Some(mut frame)) => {
        frame.draw(&pipeline, &draw)?;
        frame.present()?;
    }
    Ok(None) => {}                       // minimized, occluded or late: skip
    Err(e) if e.kind() == ErrorKind::SurfaceLost => { /* recreate canvas */ }
    Err(e) => return Err(e),
}
```

* A `Frame` borrows the canvas mutably: the compiler forbids `resize` and
  `next_frame` while it is alive. Dropping it without `present` discards it.
* The first draw of a frame clears to opaque black unless you pass `clear`,
  because fresh surface contents are undefined.
* `resize(0, 0)` is allowed and pauses drawing.
* Recreate depth images on resize; they must match the window size.

### 17.3 winit skeleton

```rust
struct App { world: Option<World> }

impl ApplicationHandler for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.world.is_some() { return; }
        let window = Arc::new(el.create_window(
            WindowAttributes::default().with_title("app")).unwrap());
        self.world = Some(World::new(window.clone()).unwrap());
        window.request_redraw();
    }
    fn window_event(&mut self, el: &ActiveEventLoop, _: WindowId, ev: WindowEvent) {
        match ev {
            WindowEvent::CloseRequested => el.exit(),
            WindowEvent::Resized(s) => { let _ = self.world.as_mut().unwrap().resize(s.width, s.height); }
            WindowEvent::RedrawRequested => {
                let w = self.world.as_mut().unwrap();
                let _ = w.frame();
                w.window.request_redraw();
            }
            _ => {}
        }
    }
}
```

Create windows only after `resumed`; request the next redraw at the end of
each frame.

### 17.4 Screenshots

```rust
let spec = CanvasSpec::build().window_of(win.clone()).size((w, h)).readable(true).finish()?;
// ...
if let Some(mut frame) = canvas.next_frame()? {
    frame.draw(&pipeline, &draw)?;
    let png_source = frame.read_blocking()?;  // tightly packed, canvas.format()
    frame.present()?;
}
```

`readable(true)` fails with `Unsupported` where the window system cannot copy
from its images. Read **before** presenting. For headless capture, draw into
an `Image` instead.

## 18. Queries: timestamps and occlusion

### 18.1 Timestamps

```rust
let set = gpu.create_timestamps(&TimestampSpec::build().count(4).finish().unwrap())?;
let draw = DrawSpec::build()
    .vertices(3)
    .timestamp_start(TimestampMark::new(&set, 0))
    .timestamp_end(TimestampMark::new(&set, 1))
    .finish();
target.draw(&pipeline, &draw)?;

let ticks = set.read_blocking()?;             // Vec<u64>, one per slot
let ns = (ticks[1] - ticks[0]) as f32 * gpu.timestamp_period();
```

* Needs `Feature::Timestamps`; `create_timestamps` is `Unsupported` without it.
* Marks are checked when the operation is recorded: slot must exist, both
  marks must be in the same set and in different slots.
* Values are raw ticks. Multiply by `gpu.timestamp_period()` for nanoseconds.
* `read` resolves **all** slots; slots nobody wrote are undefined.
* Dispatches take the same marks in `DispatchSpec`.

### 18.2 Occlusion

```rust
let set = gpu.create_occlusion(&OcclusionSpec::build().count(1).finish().unwrap())?;
let draw = DrawSpec::build().vertices(n).occlusion(OcclusionMark::new(&set, 0)).finish();
target.draw(&pipeline, &draw)?;
let samples = set.read_blocking()?[0];   // 0 means fully hidden
```

Counts **samples** that passed depth and stencil, so with 4x MSAA a fully
visible pixel counts 4. No feature needed. Reading submits a resolve, so do
it once per frame at most, and use last frame's result to drive culling.

## 19. Batches and copies

```rust
let mut batch = gpu.batch()?;
batch.copy_buffer(&a, 0, &b, 0, len)?
     .copy_buffer_to_image(&pixels, 0, &image, &region)?
     .dispatch(&kernel, &dispatch_spec)?
     .draw(&target, &pipeline, &draw_spec)?;
batch.submit()?;   // one queue submission
```

```rust
batch.copy_image_to_buffer(&image, &region, &buffer, offset)
batch.copy_image(&src, &src_region, &dst, &dst_region)
batch.draw_at(&image, level, layer, &pipeline, &spec)
buffer.copy_to(src_offset, &dst, dst_offset, len)   // single-copy shortcut
image.copy_to(&src_region, &dst, &dst_region)
```

Operations run in recorded order and are validated when recorded. A failed
call leaves earlier operations in place. Dropping a batch discards it.
Nothing happens until `submit`.

### 19.1 Copy rules

| Copy | Rules |
|---|---|
| buffer -> buffer | offsets multiple of 4; length multiple of 4 unless it reaches the end of **both** buffers; ranges of one buffer must not overlap |
| buffer <-> image | buffer offset multiple of `max(block_bytes, 4)`; tightly packed rows like `write_region`; row size must be a multiple of 256 (fast path) or of the block/4 alignment (row-by-row path); color images only |
| image -> image | same format, same region size, color images only; origin, level and slice of both regions are honored |

Zero-length copies and empty regions are no-ops. Depth images cannot be
copied (`Unsupported`).

```rust
// Rows of 3 RGBA8 pixels = 12 bytes: not a multiple of 256, but of 4,
// so gpux copies row by row.
let whole = Region::build().width(3).height(2).finish().unwrap();
let mut batch = gpu.batch()?;
batch.copy_buffer_to_image(&src, 0, &image, &whole)?;
batch.copy_image_to_buffer(&image, &whole, &back, 0)?;
batch.submit()?;
```

## 20. Async, blocking and threads

| Async | Blocking (not on wasm) |
|---|---|
| `Gpu::open`, `reopen` | `open_blocking`, `reopen_blocking` |
| `Canvas::open` | `open_blocking` |
| `Buffer::read`, `read_range`, `read_as` | `read_blocking`, `read_range_blocking`, `read_as_blocking` |
| `Image::read`, `read_region` | `read_blocking`, `read_region_blocking`, `read_as_blocking` |
| `Timestamps::read`, `Occlusion::read` | `read_blocking` |
| `Frame::read` | `read_blocking` |
| - | `Gpu::wait_idle` |

No executor dependency: the futures drive the device themselves. On native
targets an awaited read busy-polls, so **prefer the blocking variants outside
an async runtime**. On the web only the async forms exist and the browser
wakes the task.

`Gpu` and resource handles are cheap and thread-safe on native targets; share
them freely. `Canvas`/`Frame` follow your windowing library's rules (usually
one thread).

## 21. Specs, builders and macros

Every option struct is generated by `#[struc(build)]`:

* `Type::build()` starts a builder named `NewType`;
* one setter per field, named like the field, taking the exact type
  (`Option<T>` fields take `T`);
* `finish()` returns the value, or `Result<Value, NewTypeError>` when some
  field is required; `error.field()` names the missing one;
* `#[get]` fields also have getters on the finished spec, returning `&T`
  (`Option<&T>` for optional fields).

| Spec | Required | `finish()` |
|---|---|---|
| `GpuOptions` | - | value |
| `SamplerSpec` | - | value |
| `DispatchSpec` | - | value |
| `DrawSpec` | - | value |
| `KernelSpec` | `code` | `Result` |
| `PipelineSpec` | `code` | `Result` |
| `ImageSpec` | `width`, `height` | `Result` |
| `Region` | `width`, `height` | `Result` |
| `CanvasSpec` | `window`, `width`, `height` | `Result` |
| `TimestampSpec`, `OcclusionSpec` | `count` | `Result` |

Extras beyond plain setters: `NewCanvasSpec::window_of(Arc<W>)`,
`NewCanvasSpec::size((w, h))`, `CanvasSpec::with_size((w, h))`.

### 21.1 `build!`

```rust
let spec = gpux::build! {
    PipelineSpec;
    code = SHADER.to_owned(),
    format = canvas.format(),
    samples = canvas.samples(),
}.expect("code provided");
```

It expands to `PipelineSpec::build().code(..).format(..).samples(..).finish()`.
Trailing commas are fine.

### 21.2 Reusing specs

Specs are `Clone`. Build once, clone and adjust:

```rust
let base = ImageSpec::build().width(256).height(256).mip_levels(0).finish().unwrap();
let color = gpu.create_image(&base)?;
let hdr = gpu.create_image(&ImageSpec { ..base.clone() }); // not allowed: opaque
```

Fields are private, so adjust through the builder or keep one spec per
variant. `CanvasSpec::with_size` is the one provided "modify" helper.

## 22. Metrics and profiling

```rust
gpu.reset_metrics();
// ... work ...
let m = gpu.metrics();
println!("submits {} draws {} dispatches {} up {} down {}",
    m.submits(), m.draws(), m.dispatches(), m.bytes_written(), m.bytes_read());
```

All getters return `&u64`; dereference to compare. They count **gpux calls**,
not backend internals: a batch of ten dispatches is ten dispatches and one
submit. Use them to catch accidental per-frame submissions and readbacks; use
timestamps for GPU time.

```rust
gpu.wait_idle()?;             // finish everything, then check for errors
gpu.reset_metrics();
let t = std::time::Instant::now();
// ... one frame ...
gpu.wait_idle()?;
println!("{:?}", t.elapsed());
```

## 23. The escape hatch: `unsafe-raw`

With the feature on, these return tuples of raw wgpu references:

```rust
unsafe { gpu.as_raw() }      // (&Instance, &Adapter, &Device, &Queue)
unsafe { buffer.as_raw() }   // (&Buffer,)
unsafe { image.as_raw() }    // (&Texture,)   the resolved, readable one
unsafe { sampler.as_raw() }  // (&Sampler,)
unsafe { kernel.as_raw() }   // (&ShaderModule, &ComputePipeline)
unsafe { pipeline.as_raw() } // (&ShaderModule, &RenderPipeline)
unsafe { canvas.as_raw() }   // (&Surface,)
unsafe { frame.as_raw() }    // (&SurfaceTexture,)
unsafe { set.as_raw() }      // (&QuerySet,)
```

The wgpu crate itself is re-exported as `gpux::w`. Anything you build from
these handles is outside the stability promise. Read each function's
`# Safety` section: do not destroy objects, do not replace the error handler,
do not present or reconfigure behind gpux's back. Backend errors raised
through raw handles still land in gpux's sink.

## 24. Testing your code

* Draw into an `Image`, not a `Canvas`: images need no window and can be read
  back and asserted pixel by pixel.
* Force a software adapter in CI: `GpuOptions::build().software_only(true)`.
  On Linux install `mesa-vulkan-drivers` (lavapipe).
* Skip gracefully when there is no adapter:

```rust
fn open() -> Option<gpux::Gpu> {
    match gpux::Gpu::open_blocking(gpux::GpuOptions::build().finish()) {
        Ok(gpu) => Some(gpu),
        Err(e) => { eprintln!("skipping: {e}"); None }
    }
}
```

* gpux's own suite uses `GPUX_REQUIRE_GPU=1` (missing adapter is a failure)
  and `GPUX_SOFTWARE=1` (software only). Run GPU tests single-threaded:
  `cargo test -- --test-threads=1`.
* Keep `panic = "unwind"` in test profiles: gpux converts backend panics into
  `ErrorKind::Backend`, which cannot work under `panic = "abort"`.

## 25. Cookbook: common patterns

### 25.1 Per-frame parameters

One small buffer, rewritten each frame, bound as storage or uniform.

```rust
#[repr(C)] #[derive(Clone, Copy, Pod)]
struct Frame { view_proj: [[f32; 4]; 4], eye: [f32; 3], time: f32 }

let params = gpu.create_buffer_from(&[Frame { view_proj: vp, eye, time: 0.0 }])?;
// each frame:
params.write_slice(0, &[Frame { view_proj: vp, eye, time }])?;
```

### 25.2 Ring-buffer uploads

Append without rewriting everything (particle spawns, dynamic vertices):

```rust
let offset = (cursor * std::mem::size_of::<Particle>()) as u64;
buf.write_slice(offset, &fresh)?;
cursor = (cursor + fresh.len()) % CAPACITY;
```

`size_of::<Particle>()` must be a multiple of 4 for the offset rule to hold;
`Pod` structs of `f32`/`u32` always are.

### 25.3 Ping-pong compute

Two buffers, swap roles each step, batch the steps:

```rust
let mut a = gpu.create_buffer_from(&initial)?;
let mut b = gpu.create_buffer(a.len())?;
let mut batch = gpu.batch()?;
for _ in 0..8 {
    let spec = DispatchSpec::build()
        .groups([groups, 1, 1])
        .bindings(vec![Binding::buffer(&a), Binding::buffer(&b)])
        .finish();
    batch.dispatch(&step_kernel, &spec)?;
    std::mem::swap(&mut a, &mut b);
}
batch.submit()?;
```

### 25.4 Read one value

```rust
let bytes = counter.read_range_blocking(0, 4)?;
let n = u32::from_ne_bytes(bytes.try_into().unwrap());
```

Or `read_as_blocking::<u32>()` for the whole buffer. Every readback submits
and waits, so keep them out of the hot loop.

### 25.5 GPU-driven particle count (no readback)

A kernel compacts live particles and writes the indirect record; the draw
reads it. The CPU never learns the count.

```wgsl
struct Args { vertices: u32, instances: atomic<u32>, first_vertex: u32, first_instance: u32 };
@group(0) @binding(2) var<storage, read_write> args: Args;
@group(0) @binding(3) var<storage, read_write> alive: array<u32>;
// ...
if p.life > 0.0 {
    let slot = atomicAdd(&args.instances, 1u);
    alive[slot] = i;
}
```

```rust
args.write_slice(0, &[6u32, 0, 0, 0])?;       // reset the counter
kernel.dispatch_bindings(&[parts, sim, args_b, alive_b], [n.div_ceil(64), 1, 1])?;
let draw = DrawSpec::build().indirect(args.clone()).buffers(vec![cam, parts, alive]).finish();
frame.draw(&particle_pipeline, &draw)?;
```

### 25.6 Texture atlas with mips

```rust
let atlas = gpu.create_image(&ImageSpec::build()
    .width(256).height(256).mip_levels(0).finish().unwrap())?;
for (tile, (x, y)) in tiles.iter().zip(spots) {
    let r = Region::build().x(x).y(y).width(128).height(128).finish().unwrap();
    atlas.write_region(&r, tile)?;
}
atlas.generate_mips()?;
let sampler = gpu.create_sampler(&SamplerSpec::build()
    .wrap(Wrap::Repeat).anisotropy(8).finish())?;
```

Sample with `fract(uv) * 0.5 + tile_origin` and inset tiles by half a texel to
avoid bleeding at high mip levels.

### 25.7 Shadow mapping

Two passes and a comparison sampler:

```rust
// 1. light pass: depth(true) pipeline, scratch color target, depth = shadow map
let cast = DrawSpec::build().vertices(n).clear([0.0; 4]).depth_clear(1.0)
    .depth(shadow.clone()).bindings(vec![/* placeholder depth, NOT shadow */]).finish();
scratch.draw(&shadow_pipeline, &cast)?;

// 2. main pass: bind the map and a comparison sampler
let lit = DrawSpec::build().vertices(n).depth_clear(1.0).depth(main_depth.clone())
    .bindings(vec![Binding::image(&shadow), Binding::sampler(&cmp)]).finish();
```

```wgsl
let lit = textureSampleCompare(shadow_map, cmp, uv, depth_from_light - 0.002);
```

A pass must not bind the image it draws into: give the light pass a
placeholder depth texture. A static scene and light need one shadow pass, not
one per frame.

### 25.8 Post-process

Render to an image, then sample it in a fullscreen pass. Two draws, never one:

```rust
scene.draw(&scene_pipeline, &scene_draw)?;
let blit = DrawSpec::build().vertices(3)
    .bindings(vec![Binding::image(&scene), Binding::sampler(&linear)])
    .finish();
frame.draw(&tonemap_pipeline, &blit)?;
```

The blit pipeline's format must be `canvas.format()`, which may differ from
the offscreen image's format - that is fine, they are different pipelines.

### 25.9 Transparency ordering

Opaque first with `Blend::Replace` (depth writes on), then blended geometry
sorted back to front with `Blend::Alpha` or `Additive` (depth writes off by
default, depth test still on). Override with `depth_write(true)` only if the
blended geometry should occlude later draws.

### 25.10 Stencil outline

Stamp the object into stencil with `Write`, then draw an inflated silhouette
with `Test` against the inverted value, or draw the sky only where stencil
stayed clear (`stencil_ref(0)`).

### 25.11 Array and cube textures

```rust
let array = gpu.create_image(&ImageSpec::build()
    .width(64).height(64).kind(ImageKind::Layers(4)).mip_levels(0).finish().unwrap())?;
// write all layers at once, or per layer with Region::z(i).layers(1)
```

```wgsl
@group(0) @binding(0) var tex: texture_2d_array<f32>;
let c = textureSample(tex, samp, uv, layer_index);
```

### 25.12 Volume sampling in compute

```wgsl
@group(0) @binding(0) var vol: texture_3d<f32>;
let v = textureLoad(vol, vec3<i32>(x, y, z), 0);
```

### 25.13 Occlusion-driven culling

Draw a cheap bounding box with an `OcclusionMark`, read the result **next**
frame, and skip the expensive draw when it was zero. One frame of latency is
usually invisible; a readback in the same frame is not.

### 25.14 Rebuild after surface loss

Keep the `CanvasSpec` and a `build_pipes(gpu, format, samples)` function.
On `SurfaceLost`, recreate the canvas with `spec.with_size(canvas.size())`,
compare format and samples, rebuild pipelines only if they changed, recreate
depth images.

### 25.15 Headless thumbnail

```rust
let target = gpu.create_image(&ImageSpec::build().width(256).height(256).finish().unwrap())?;
target.draw(&pipeline, &draw)?;
std::fs::write("thumb.rgba", target.read_blocking()?)?;
```

## 26. Common mistakes

Each entry is one failure you can actually hit, with what you see, why it
happens and what to change. Grouped roughly by area: buffers and data
(26.1-26.6), bindings (26.7-26.9), draw validation (26.10-26.19), images
(26.20-26.25), canvas (26.26-26.29), queries (26.30-26.33), indirect and
indexed draws (26.34-26.37), copies and batches (26.38-26.40), runtime and
platform (26.41-26.45).

### 26.1 A buffer write fails with `Misaligned`

#### Symptom

`write` or `write_slice` returns `ErrorKind::Misaligned`, although the data
clearly fits into the buffer.

#### Cause

Either the offset is not a multiple of 4, or the byte length is not a
multiple of 4 and the write does not end exactly at `buffer.len()`.

#### Fix

Round the offset down to a multiple of 4 and widen the write, or pad the
data. A short tail is legal only at the very end of the buffer.

```rust
b.write(12, &[9, 8, 7])?;   // ok if b.len() == 15
b.write(8, &[9, 8, 7])?;    // Misaligned: tail is not at the end
b.write(8, &[9, 8, 7, 0])?; // ok: padded to 4
```

### 26.2 An image write fails with `OutOfBounds`

#### Symptom

`Image::write` or `write_region` reports "expected exactly N bytes, got M".

#### Cause

The byte count ignores layers, volume slices or block sizes. The exact
count is `row_bytes(width) * block_rows(height) * layers`, where compressed
formats count 4x4 blocks, not pixels.

#### Fix

Compute the size from the region and the format:
`width.div_ceil(block_w) * block_bytes * height.div_ceil(block_h) * layers`.
For a whole image, `write` covers every slice and layer of level 0.

### 26.3 Struct data looks scrambled on the GPU

#### Symptom

Fields are shifted, velocities contain positions, colors are garbage -
but the byte count is right.

#### Cause

The Rust layout does not match WGSL's. `vec3` has alignment 16 and size 12,
so two `vec3` in a row sit at offsets 0 and 16, while `[f32; 3]` twice sits
at 0 and 12.

#### Fix

Add explicit padding fields until every member sits where WGSL puts it
(section 8.2). `#[derive(Pod)]` guarantees no *implicit* padding, but it
cannot know your shader's layout.

### 26.4 A uniform block looks shifted

#### Symptom

A `var<uniform>` struct reads wrong values, while the same bytes work as
`var<storage, read>`.

#### Cause

Uniform layout is stricter: members are rounded up to 16 bytes and array
strides must be 16. A `vec3` in a uniform consumes 16 bytes.

#### Fix

Pad uniform members to 16 and keep the buffer length a multiple of 16
(gpux only pads to 4). Or use a storage buffer, whose rules are laxer.

### 26.5 `#[derive(Pod)]` rejects the struct

#### Symptom

A compile error about padding, `repr`, generics or a field type.

#### Cause

The derive checks the soundness rules at compile time: struct without
generics, `#[repr(C)]` or `#[repr(transparent)]`, every field `Pod`, and
size equal to the sum of field sizes.

#### Fix

Add explicit padding fields, drop the generics, add the `repr`, or replace
non-`Pod` fields (`bool`, `char`, enums, `usize`) with integer equivalents.

### 26.6 Reading or writing a depth image is `Unsupported`

#### Symptom

`depth.write(..)`, `depth.read_blocking()`, `generate_mips()` or a copy
involving a depth image returns `ErrorKind::Unsupported`.

#### Cause

Depth formats are render targets only. They can be drawn into and sampled,
nothing else.

#### Fix

Keep a CPU copy if you need the values, or render the quantity you want to
inspect into a color image (`R32Float` is a good scratch format).

### 26.7 Bind group creation fails validation

#### Symptom

A draw or dispatch fails with `Validation` mentioning a binding that is
"not present in the pipeline layout".

#### Cause

The layout is derived from the shader. You supplied an entry for a slot
the shader does not declare, or skipped a slot the shader does declare.

#### Fix

Use `Binding::none()` to reserve a number without binding anything, and
keep the list in exact `@binding(i)` order.

```rust
// shader declares bindings 0 and 2
kernel.dispatch_bindings(
    &[Binding::buffer(&a), Binding::none(), Binding::buffer(&out)],
    [1, 1, 1],
)?;
```

### 26.8 The shader reads the wrong resource

#### Symptom

Textures appear where vertices should be, or a sampler binding contains a
buffer.

#### Cause

In `DrawSpec`, group 0 is `buffers` first and `bindings` after them.
Counting only `bindings` shifts every number.

#### Fix

Number group 0 as `buffers.len() + bindings` index. Put shared resources
in `shared` (group 1, numbered from 0) so per-draw lists stay short.

### 26.9 `ForeignResource`

#### Symptom

An operation fails with `ErrorKind::ForeignResource` although every
resource was created successfully.

#### Cause

Two `Gpu` values are in play. `Gpu::open` twice, or a `reopen` after device
loss, produces a different connection; clones of one `Gpu` are fine.

#### Fix

Create everything from one handle and pass clones of it around. After
`reopen`, recreate every buffer, image, sampler, kernel, pipeline, query
set and canvas.

### 26.10 A draw fails: format mismatch

#### Symptom

`Validation`: "pipeline renders to Rgba8 but the target is Bgra8Srgb".

#### Cause

The pipeline's `format` differs from the target's. The canvas chooses its
own format; it is often BGRA and often sRGB.

#### Fix

Build pipelines with `.format(canvas.format())` or
`.format(image.format())`, never with a hardcoded guess. Rebuild them if a
recreated canvas reports a different format.

### 26.11 A draw fails: sample count mismatch

#### Symptom

`Validation`: "pipeline has 4 samples but the target has 1".

#### Cause

`PipelineSpec::samples` differs from the image or canvas sample count.

#### Fix

Pass the same value to the canvas (or image), the pipeline and the depth
image: `.samples(canvas.samples())`.

### 26.12 A draw fails: "needs a depth image"

#### Symptom

`Validation` about a pipeline with depth or stencil testing needing a
depth image.

#### Cause

The pipeline was built with `depth(true)` or a stencil mode, but the draw
has no `depth(...)`.

#### Fix

Give every draw of that pipeline a depth image of the target's size and
sample count, with the format the pipeline needs: `Depth32Float` for depth
alone, `Depth24PlusStencil8` when stencil is on.

### 26.13 A draw fails: "must not get one"

#### Symptom

The same validation, phrased the other way: a pipeline without depth or
stencil must not get a depth image.

#### Cause

The draw passes `depth(...)` but the pipeline was built without depth and
with `StencilMode::Off`.

#### Fix

Drop `depth(...)` from that draw, or enable depth on the pipeline. HUD and
fullscreen passes usually want no depth at all.

### 26.14 Nothing renders after the first frame

#### Symptom

Frame 1 looks right, later frames are empty or show only fragments.

#### Cause

The depth image was cleared once and keeps the old values, so everything
new fails the `Less` test.

#### Fix

Pass `depth_clear(1.0)` on the first draw of every frame, not only at
startup. The same applies to `stencil_clear`.

### 26.15 A stencil test matches nothing

#### Symptom

The masked draw renders nothing, or everything.

#### Cause

The stencil was never cleared (its contents are undefined), or the tested
reference differs from the written one. `stencil_ref` defaults to 1.

#### Fix

Clear with `stencil_clear(v)` on the first draw of the frame, write with
`stencil_ref(v)` and test with the same `v`, and use a
`Depth24PlusStencil8` image.

### 26.16 Half the scene is missing

#### Symptom

Geometry near the camera or beyond a certain distance disappears; the
depth test behaves oddly.

#### Cause

The projection maps depth to OpenGL's [-1, 1]. gpux, like wgpu, uses [0, 1].

#### Fix

Use a projection with `z' = far / (near - far) * z + near * far / (near - far)`
and `w' = -z` (the `proj_matrix` helper in `examples/walker.rs`), or remap
`z` in the vertex shader: `pos.z = (pos.z + pos.w) * 0.5`.

### 26.17 Winding order seems to do nothing

#### Symptom

Inside-out meshes render exactly like correct ones; reversing the index
order changes nothing.

#### Cause

There is no back-face culling in gpux: `PrimitiveState` is the default,
triangle lists, `cull_mode: None`.

#### Fix

Nothing to fix. If you need culling semantics, discard in the fragment
shader using `@builtin(front_facing)`, or accept two-sided rendering.

### 26.18 Blended objects hide later geometry

#### Symptom

Particles or translucent surfaces occlude things drawn after them.

#### Cause

The pipeline was built with `depth_write(true)` while blending. By default
`Alpha` and `Additive` do not write depth, precisely to avoid this.

#### Fix

Leave `depth_write` unset for blended pipelines. Draw opaque geometry
first, then blended geometry sorted back to front.

### 26.19 Sampling a float or integer image fails validation

#### Symptom

A draw or dispatch using a `Rgba32Float` texture fails with `Validation`
about filtering; integer textures fail regardless of the sampler.

#### Cause

32-bit float formats are only filterable with `Feature::Float32Filterable`.
Integer formats are never filterable.

#### Fix

Request the feature and check `gpu.supports(..)`, or use
`Filter::Nearest` with `textureLoad`. For integer formats declare
`texture_2d<u32>` / `<i32>` and use `textureLoad` only.

### 26.20 `generate_mips` returns `Unsupported`

#### Symptom

Mip generation refuses an image that was created successfully.

#### Cause

The format is compressed or integer, or it is a depth format. Mip
generation needs a renderable, filterable color format.

#### Fix

Use a format such as `Rgba8` or `Rgba8Srgb`. For 32-bit float formats also
request `Feature::Float32Filterable`. For compressed data, supply every
level yourself with `write_region(.level(k))`.

### 26.21 Mip levels look stale

#### Symptom

Level 0 shows the new texture, minified rendering shows the old one.

#### Cause

`write` and `write_region` only touch the level you name. The chain above
it is not refreshed automatically.

#### Fix

Call `generate_mips()` again after changing level 0, or write the higher
levels yourself.

### 26.22 A cube map is rejected

#### Symptom

`Validation` at `create_image` for `ImageKind::Cube`.

#### Cause

Faces are not square, or `storage(true)` was requested. Cube maps cannot
be storage images.

#### Fix

Use equal width and height and drop `storage`. Six layers are implied;
address them with `Region::z(face)` or `draw_at(level, face, ..)`.

### 26.23 A multisampled image is rejected

#### Symptom

`Validation` or `OutOfBounds` when creating an image with `samples(4)`.

#### Cause

Only flat images can be multisampled, they cannot have mip levels, and
the sample count must be at least 1.

#### Fix

Use `ImageKind::Flat` with `mip_levels(1)`. Remember that reads, bindings
and copies always see the resolved pixels.

### 26.24 Drawing into one layer of a multisampled image fails

#### Symptom

`Validation`: "multisampled images can only be drawn into as a whole".

#### Cause

`draw_at(level, layer, ..)` was called with a non-zero level or layer on a
multisampled image, which has only one of each.

#### Fix

Use `draw(..)` (level 0, layer 0). For per-layer rendering use a
non-multisampled `ImageKind::Layers(n)`.

### 26.25 A region is `OutOfBounds` although it looks inside

#### Symptom

`write_region` or `read_region` rejects a rectangle that fits the image.

#### Cause

Coordinates and sizes are in the pixels of the named mip level, not of
level 0; or `z + layers` exceeds the slice/layer count; or a compressed
region is not block aligned.

#### Fix

Halve the coordinates per level, check `image.layers()` / `image.depth()`,
and keep compressed regions multiples of 4x4.

### 26.26 The window stays black

#### Symptom

No error, but nothing appears.

#### Cause

Either `next_frame()` keeps returning `Ok(None)` (minimized, occluded or
zero size), or nothing was drawn, or the clear color equals the geometry
color.

#### Fix

Log the `Option` from `next_frame`, make sure a draw actually runs, and
pass an obvious `clear([...])` while debugging. Check `canvas.size()`
after a resize to zero.

### 26.27 Compile error: cannot resize while drawing

#### Symptom

The borrow checker rejects `canvas.resize(..)` or a second `next_frame()`.

#### Cause

A `Frame` borrows the canvas mutably for its whole lifetime. This is
deliberate: a surface texture must not be alive during reconfiguration.

#### Fix

Present or drop the frame first. Structure the loop as
`if let Some(mut frame) = canvas.next_frame()? { ...; frame.present()?; }`.

### 26.28 Drawn contents never appear on screen

#### Symptom

Draws succeed, the window shows the previous frame or nothing.

#### Cause

The frame was dropped without `present()`, which discards it.

#### Fix

Call `frame.present()?` at the end of every frame you drew into.

### 26.29 `Frame::read` is `Unsupported`

#### Symptom

A screenshot attempt fails at canvas creation or at read time.

#### Cause

The canvas was not created with `readable(true)`, or the window system
does not allow copying from its images.

#### Fix

Set `readable(true)` in the `CanvasSpec` and read before `present()`. If
the platform refuses it, render into an `Image` and read that instead.

### 26.30 Timestamps are `Unsupported`

#### Symptom

`create_timestamps` fails with `ErrorKind::Unsupported`.

#### Cause

`Feature::Timestamps` was not requested, or the adapter does not offer it.

#### Fix

Request it in `GpuOptions::features` and branch on
`gpu.supports(Feature::Timestamps)`; fall back to CPU timing around
`wait_idle()` when it is missing.

### 26.31 A timestamp delta is nonsense

#### Symptom

Durations are millions of times too large, negative, or random.

#### Cause

The values are raw ticks, not nanoseconds, and slots nobody wrote contain
undefined data. `read` resolves the whole set.

#### Fix

Multiply by `gpu.timestamp_period()`, write both marks in the same pass,
and only interpret slots you actually wrote.

```rust
let ns = (ticks[1].saturating_sub(ticks[0])) as f32 * gpu.timestamp_period();
```

### 26.32 "different slots of one set"

#### Symptom

`Validation` when recording a draw or dispatch with timestamps.

#### Cause

Start and end marks are the same slot, or belong to two different sets.

#### Fix

Use two distinct slots of one `Timestamps` set. A single mark (start only
or end only) is allowed.

### 26.33 An occlusion count is four times too big

#### Symptom

A fully visible 100-pixel quad reports 400.

#### Cause

Occlusion counts *samples* that passed the tests, and the target has 4x
MSAA.

#### Fix

Divide by the sample count, or only compare against zero, which is the
robust "fully hidden" signal.

### 26.34 An indirect draw does nothing

#### Symptom

No error, no pixels; the same draw with explicit `vertices` works.

#### Cause

The argument record is zero (or was never written). Instance count 0 draws
nothing, and a compute kernel that resets it may not have run yet.

#### Fix

Write the record before the draw, in queue order:
`args.write_slice(0, &[6u32, 0, 0, 0])?;` then the kernel that increments
the instance count, then the draw.

### 26.35 An indirect buffer is `OutOfBounds`

#### Symptom

`Validation`/`OutOfBounds`: "the indirect buffer is too small for the draw".

#### Cause

The stride is 16 bytes for plain draws and 20 for indexed ones, times the
number of records (`max_draws` when `indirect_count` is set), plus the
offset.

#### Fix

Size the buffer as `offset + stride * draws`, keep the offset a multiple
of 4, and set `max_draws` to the real upper bound.

### 26.36 `indirect_count` is `Unsupported`

#### Symptom

A multi-draw fails with `ErrorKind::Unsupported` or `Validation`.

#### Cause

`Feature::IndirectCount` was not granted, or `max_draws` is 0, or there is
no `indirect` buffer, or the count buffer has no 4 bytes at its offset.

#### Fix

Request the feature, keep `max_draws > 0`, pass both buffers, and give the
count buffer at least `offset + 4` bytes.

### 26.37 An indexed draw draws too much or too little

#### Symptom

Extra triangles, missing geometry, or `OutOfBounds` about reading more
indices than the buffer holds.

#### Cause

With `indices`, `vertices` is the number of *indices*, not of vertices,
and indices are always `u32`.

#### Fix

Pass the index count, build the index buffer with
`create_buffer_from(&indices_u32)`, and remember that
`@builtin(vertex_index)` is then the index value.

### 26.38 A copy fails with `Misaligned`

#### Symptom

`copy_buffer_to_image` or `copy_image_to_buffer` rejects a valid region.

#### Cause

The row size is neither a multiple of 256 (the fast path) nor a multiple
of `max(block_bytes, 4)` (the row-by-row path), or the buffer offset is
not a multiple of that same alignment.

#### Fix

Choose a region width whose row size is a multiple of 4 (or pad the
buffer rows to 256 and copy row by row yourself), and align the offset.

### 26.39 A batch did nothing

#### Symptom

All calls returned `Ok`, but no work happened.

#### Cause

`Batch` only records. Nothing runs until `submit`, and dropping it
discards everything.

#### Fix

Call `batch.submit()?`. Note that a failed record leaves earlier
operations in place, so a partially built batch can still be submitted.

### 26.40 A draw inside a batch has no clear

#### Symptom

The first draw of a batch shows garbage where a `Frame` draw would have
shown black.

#### Cause

Only `Frame::draw` supplies a fallback clear for a fresh surface. Image
and batch draws load the existing contents.

#### Fix

Pass `clear([...])` explicitly on the first draw into an image, and
`depth_clear(1.0)` / `stencil_clear(v)` when those channels are used.

### 26.41 The frame loop is slow

#### Symptom

Low frame rate with modest geometry; the GPU looks idle.

#### Cause

Usually one submission per call, a readback per frame, or pipelines and
images created inside the loop.

#### Fix

Batch operations, cache pipelines/samplers/images, keep counts on the GPU
with indirect draws, and read back at most once per frame (preferably last
frame's data). Verify with `gpu.metrics()`: unexpected `submits` or
`bytes_read` show up immediately.

### 26.42 A blocking call stalls an async task

#### Symptom

An async application freezes during a readback, or a future spins at 100%
CPU.

#### Cause

On native targets the async read futures drive the device by re-waking
themselves; the blocking variants park the thread instead. Mixing them
with a runtime's worker threads is a bad fit.

#### Fix

Use `*_blocking` outside an async runtime, `await` inside one, and never
call the blocking forms on wasm (they do not exist there).

### 26.43 Every failure is `ErrorKind::Backend`

#### Symptom

Errors say "backend panicked: ..." instead of a precise kind.

#### Cause

The build uses `panic = "abort"`, so gpux's `catch_unwind` shield cannot
convert backend panics into errors, or the backend really did panic.

#### Fix

Keep unwinding panics in profiles that run gpux, at least in tests. Read
`error.detail()` for the underlying message.

### 26.44 GLES on Linux cannot present

#### Symptom

Canvas creation or presentation fails on Linux with the GL backend.

#### Cause

The instance was created without a display connection, which the
GL/GLES backend needs there.

#### Fix

Use `Canvas::open`, which supplies the window's display automatically, or
pass `GpuOptions::display(DisplaySource::new(event_loop.owned_display_handle()))`
when opening the GPU first.

### 26.45 `Unsupported` when creating a canvas

#### Symptom

`gpu.create_canvas(&spec)` fails with "the selected GPU cannot present to
this window".

#### Cause

The adapter was chosen without knowing about the window, which happens on
machines with several GPUs.

#### Fix

Open the GPU and the canvas together with `Canvas::open`, which requests
an adapter compatible with the surface. Recreate the canvas the same way
after surface loss.

## 27. Performance checklist

* **Batch.** Ten dispatches in one `Batch` is one submission. Copies, draws
  and dispatches can share it.
* **Cache pipelines, samplers and images.** Creating them per frame is the
  most common cause of a slow loop.
* **Keep counts on the GPU.** Indirect draws plus an atomic counter beat a
  readback every frame.
* **Read back rarely.** Every `read*` submits and waits. If you must, read
  last frame's data.
* **Write small ranges.** `write_slice(offset, &[one_item])` is much cheaper
  than rewriting a whole buffer.
* **Use mips and anisotropy** for anything minified; it is cheaper than the
  cache misses it avoids.
* **MSAA costs memory and bandwidth.** 4x is usually the sweet spot; depth
  images must match.
* **Prefer storage buffers over uniforms for arrays**, and keep uniform
  blocks small and 16-byte aligned.
* **Measure with timestamps**, not with a CPU timer around a dispatch: work
  is queued.
* **Check `metrics()`** after a frame: unexpected submit or read counts show
  up immediately.

## 28. Cheat sheet

```text
open        Gpu::open_blocking(GpuOptions::build().finish())
window      Canvas::open_blocking(options, &CanvasSpec::build()
                .window_of(arc_window).size((w, h)).finish()?)
memory      gpu.create_buffer(len) / create_buffer_with(&[u8]) / create_buffer_from(&[T])
upload      buf.write_slice(offset, &[T])            offset % 4 == 0
read        buf.read_as_blocking::<T>() / read_range_blocking(off, len)
pixels      gpu.create_image(&ImageSpec::build().width(w).height(h).finish()?)
upload      img.write(&bytes) / write_region(&region, &bytes)
read        img.read_blocking() / read_region_blocking(&region)
mips        img.generate_mips()
compute     gpu.create_kernel(&KernelSpec::build().code(wgsl).finish()?)
            kernel.dispatch(&[&buf], [gx, gy, gz])
            kernel.run(&DispatchSpec::build().groups([gx,1,1]).bindings(..).finish())
render      gpu.create_pipeline(&PipelineSpec::build().code(wgsl)
                .format(target_format).samples(n).depth(true).finish()?)
draw        DrawSpec::build().vertices(n).clear([r,g,b,a])
                .buffers(vec![..]).bindings(vec![..]).depth(d).depth_clear(1.0).finish()
            img.draw(&pipe, &spec) / frame.draw(&pipe, &spec)
frame       canvas.next_frame()? -> Some(frame) -> draw -> present()
batch       let mut b = gpu.batch()?; b.copy_*(..)?; b.dispatch(..)?; b.submit()?
timing      Timestamps + TimestampMark, ticks * gpu.timestamp_period()
health      gpu.check() / wait_idle() / is_lost() / metrics()
recover     SurfaceLost -> new Canvas ; DeviceLost -> reopen + recreate all
```

Rules worth memorizing:

* writes: offset % 4, length % 4 unless it ends the buffer;
* reads: any range inside the resource;
* group 0 = `buffers` then `bindings`; group 1 = `shared`;
* pipeline format and samples must equal the target's;
* depth image present exactly when the pipeline needs one, same size and
  samples;
* clear depth (and stencil) on the first draw of every frame;
* depth range is 0..1;
* `finish()` is a `Result` only for specs with required fields;
* one `Gpu` per resource graph;
* nothing runs until it is submitted, and a `Batch` submits once.

## 29. Stencil operations, multiple targets, scissoring

### 29.1 Arbitrary stencil operations

`StencilMode` is the shorthand; `StencilSpec` is the full state. Each face
names a comparison and three operations: `fail` (stencil test failed),
`depth_fail` (stencil passed, depth failed) and `pass` (both passed).

```rust
use gpux::{Compare, StencilFace, StencilOp, StencilSpec};

// Count coverage: every drawn fragment adds one, wrapping at 255.
let counting = StencilSpec::build()
    .front(StencilFace::build()
        .compare(Compare::Always)
        .pass(StencilOp::IncrementWrap)
        .finish())
    .finish();
```

Give it to `PipelineSpec::stencil_ops`; the pipeline then needs a
`Depth24PlusStencil8` image. `stencil_ref`, `stencil_clear` and the 0..255
range stay exactly as in section 16.2. `read_mask`/`write_mask` let several
masks share one byte.

### 29.2 Alpha-only and depth-only rendering

`Writes` is the channel mask of a target:

```rust
use gpux::Writes;

let coverage = PipelineSpec::build()
    .code(SHADER.to_owned())
    .format(target.format())
    .writes(Writes::alpha())     // color channels untouched
    .finish().unwrap();

let depth_only = PipelineSpec::build()
    .code(SHADER.to_owned())
    .format(target.format())
    .writes(Writes::none())      // depth and stencil only
    .depth(true)
    .finish().unwrap();
```

With `samples(4)`, `alpha_to_coverage(true)` turns the fragment alpha into
sample coverage: cut-out foliage gets antialiased edges without blending or
sorting.

### 29.3 Multiple render targets

The first target is described by `format`/`blend`/`writes`; the rest by
`extra_targets`, in `@location(1..)` order:

```rust
let pipeline = gpu.create_pipeline(&PipelineSpec::build()
    .code(DEFERRED.to_owned())
    .format(PixelFormat::Rgba16Float)
    .extra_targets(vec![
        TargetSpec::build().format(PixelFormat::Rgba16Float).finish(), // normals
        TargetSpec::build().format(PixelFormat::Rgba8).finish(),       // material
    ])
    .depth(true)
    .finish().unwrap())?;

let draw = DrawSpec::build()
    .vertices(n)
    .clear([0.0, 0.0, 0.0, 1.0])
    .depth_clear(1.0)
    .depth(depth.clone())
    .extra_targets(vec![normals.clone(), material.clone()])
    .finish();
albedo.draw(&pipeline, &draw)?;
```

```wgsl
struct Out {
    @location(0) albedo: vec4<f32>,
    @location(1) normal: vec4<f32>,
    @location(2) material: vec4<f32>,
};
```

Every target must have the size and sample count of the first one; extras
are drawn at their level 0, layer 0. `clear` clears all of them. Check
`pipeline.formats()` when you build the draw. Devices limit both the number
of targets and their total bytes per sample; exceeding either is
`Unsupported`.

### 29.4 Scissoring

```rust
use gpux::Scissor;

let panel = Scissor::build().x(16).y(h - 72).width(320).height(56).finish().unwrap();
let draw = DrawSpec::build().vertices(3).scissor(panel).finish();
```

The rectangle is in target pixels and must fit inside it (`OutOfBounds`
otherwise). Clears ignore the scissor; only fragments are clipped. A zero
width or height draws nothing, which is a cheap way to skip a panel.

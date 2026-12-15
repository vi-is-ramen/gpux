<div align="center"><img width="128" src="docs/gpux-logo.svg" alt="GPUX Logo"><h1>GPUX</h1><p>The GPU abstraction library</p><p><a href="https://crates.io/crates/gpux"><img alt="crates.io" src="https://img.shields.io/crates/v/gpux.svg"></a><a href="https://docs.rs/gpux"><img alt="docs.rs" src="https://img.shields.io/docsrs/gpux.svg"></a><a href="https://github.com/vi-is-ramen/gpux/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/vi-is-ramen/gpux/ci.yml?branch=main&amp;label=ci"></a><a href="https://github.com/vi-is-ramen/gpux/blob/main/Cargo.toml"><img alt="MSRV 1.88" src="https://img.shields.io/badge/msrv-1.88-blue.svg"></a><a href="#"><img alt="wgpu 31.0.1" src="https://img.shields.io/badge/wgpu-31.0.1-blueviolet.svg"></a><a href="LICENSE-MIT"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue.svg"></a></p></div>

![A path-traced room rendered by gpux](docs/example-room-screenshot.png)

*`cargo run -p gpux --example room`: a progressive path tracer in one file: a
WGSL compute kernel, HDR accumulation, tonemapping and a HUD. No engine, no
wgpu, no build script.*

## The idea

wgpu is excellent and it moves fast. Every release renames something you already
shipped. gpux is a layer with one job: **own the churn so you do not have to.**

You describe intent: a buffer of N bytes, an image of this format, a draw of
these vertices, and gpux picks the portable backend answer. No wgpu type appears
in the public API.

```rust
use gpux::{Gpu, GpuOptions, KernelSpec};

let gpu = Gpu::open_blocking(GpuOptions::build().finish())?;
let data = gpu.create_buffer_from(&[1u32, 2, 3, 4])?;
let kernel = gpu.create_kernel(
    &KernelSpec::build().code(DOUBLE.to_owned()).finish().unwrap(),
)?;
kernel.dispatch(&[&data], [4, 1, 1])?;
assert_eq!(data.read_as_blocking::<u32>()?, [2, 4, 6, 8]);
```

## What you get

* **Compute**: WGSL kernels, typed buffers via `#[derive(Pod)]`, indirect
  dispatch, batching many operations into one submit.
* **Rendering**: blending, depth, stencil, multisampling, indexed and instanced
  draws, indirect and GPU-driven draws, multiple render targets, scissoring.
* **Textures**: 2D, volumes, arrays and cube maps; regions, mip chains generated
  for you, storage images, anisotropic and comparison samplers.
* **Windows**: a canvas that picks an adapter compatible with your window and
  presents to anything with `raw-window-handle` handles.
* **Measurement**: GPU timestamps, occlusion queries, work counters.
* **Errors as values**: device loss and surface loss are explicit, recoverable
  conditions. gpux never panics on behalf of the backend.

## What you never write

Usage flags. Bind group layouts. Pipeline layouts. Vertex buffer layouts. Render
pass objects. `..Default::default()`.

Buffers can do everything, layouts come from your shader, geometry is pulled
from storage buffers, and multisampling resolves itself. Options are builders,
so new ones never break your call sites.

## Examples

```sh
cargo run -p gpux --example room      # path tracer, accumulation, bloom, HUD
cargo run -p gpux --example arena     # shadows, GPU particles, stencil, MSAA
cargo run -p gpux --example walker    # textured meshes, generated mip chains
cargo run -p gpux --example breakout  # 2D sprites, one pipeline
```

Each is a single file you can read top to bottom.

## Install

```toml
[dependencies]
gpux = "0.1"
```

Defaults enable the desktop backends and WGSL. Trim them if you like:

```toml
gpux = { version = "0.1", default-features = false, features = ["std", "vulkan", "wgsl"] }
```

## Stability

gpux versions are SemVer on the gpux API. The wgpu version rides in build
metadata: `0.1.0+wgpu31.0.1`. A new wgpu release becomes a gpux minor release,
not a rewrite of your renderer.

Need the raw handles anyway? The opt-in `unsafe-raw` feature exposes them,
clearly marked as outside the promise.

## Documentation

* [Guide](docs/GUIDE.md): the whole API, patterns and common mistakes.
* [Strategy](docs/STRATEGY.md): the rules that keep the API stable.
* [Contributing](.github/CONTRIBUTING.md): how to contribute.

## Status

gpux is at 0.1: compute, rendering and presentation are in place and tested on
real GPUs and on lavapipe. The API is still growing, but is already in
pre-stabilisation stage.

## License

MIT, see `LICENSE-MIT`.

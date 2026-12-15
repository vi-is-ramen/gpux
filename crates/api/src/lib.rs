//! gpux: a stable vocabulary for GPU work.
//!
//! gpux wraps `wgpu` behind an API that does not change when `wgpu` does.
//! No `wgpu` type appears in the public API. Errors never panic: they are
//! returned as [`Error`].
//!
//! ```no_run
//! # fn main() -> gpux::Result<()> {
//! use gpux::{Gpu, GpuOptions, Kernel, KernelSpec};
//!
//! let gpu = Gpu::open_blocking(GpuOptions::build().finish())?;
//!
//! let numbers: Vec<u8> = [1u32, 2, 3, 4].iter().flat_map(|n| n.to_le_bytes()).collect();
//! let data = gpu.create_buffer_with(&numbers)?;
//!
//! let spec = KernelSpec::build()
//!     .code(
//!         r#"
//!         @group(0) @binding(0) var<storage, read_write> data: array<u32>;
//!         @compute @workgroup_size(1)
//!         fn main(@builtin(global_invocation_id) id: vec3<u32>) {
//!             data[id.x] = data[id.x] * 2u;
//!         }
//!         "#
//!         .to_owned(),
//!     )
//!     .finish()
//!     .expect("code was provided");
//!
//! let kernel = Kernel::new(&gpu, &spec)?;
//! kernel.dispatch(&[&data], [4, 1, 1])?;
//! let doubled = data.read_blocking()?;
//! assert_eq!(doubled.len(), 16);
//! # Ok(())
//! # }
//! ```

#![cfg_attr(not(feature = "unsafe-raw"), deny(unsafe_code))]

pub use imp::*;

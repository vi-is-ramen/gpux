//! Compute programs.

use mac::struc;

use crate::{
    Error, ErrorKind,
    binding::{self, Binding},
    buffer::Buffer,
    error::Result,
    gpu::Gpu,
    query::{self, TimestampMark},
    util::shield,
};

/// Source and settings of a compute program. Construct with
/// `KernelSpec::build()`; `code` is required.
#[struc(build)]
#[derive(Clone, Debug)]
pub struct KernelSpec {
    /// WGSL source code.
    #[get]
    code: String,
    /// Name of the entry point function.
    #[get]
    #[default = String::from("main")]
    entry: String,
    /// Optional debug label.
    #[get]
    label: Option<String>,
}

/// One dispatch of a [`Kernel`]. Construct with `DispatchSpec::build()`;
/// either `groups` or `indirect` is required. Bindings are numbered in the
/// order given: the i-th one is `@group(0) @binding(i)`.
#[struc(build)]
#[derive(Clone, Debug)]
pub struct DispatchSpec {
    /// Workgroup counts along `[x, y, z]`. Either this or `indirect` is
    /// required.
    #[get]
    groups: Option<[u32; 3]>,
    /// Buffer of three `u32` workgroup counts, typically filled by a
    /// kernel. Overrides `groups`.
    #[get]
    indirect: Option<Buffer>,
    /// Byte offset of the counts within `indirect`.
    #[get]
    #[default]
    indirect_offset: u64,
    /// Writes a timestamp before the dispatch.
    #[get]
    timestamp_start: Option<TimestampMark>,
    /// Writes a timestamp after the dispatch.
    #[get]
    timestamp_end: Option<TimestampMark>,
    /// Resources bound to group 0.
    #[get]
    #[default]
    bindings: Vec<Binding>,
    /// Resources bound to group 1, numbered from 0. Use it for resources
    /// shared by many dispatches, so `bindings` can stay per-dispatch.
    #[get]
    #[default]
    shared: Vec<Binding>,
}

/// A compiled compute program bound to one [`Gpu`].
///
/// Buffers are bound to bind group 0, binding `i` being the `i`-th buffer
/// passed to [`Kernel::dispatch`].
#[derive(Clone, Debug)]
pub struct Kernel {
    /// Owning GPU connection.
    gpu: Gpu,
    /// Compiled shader module.
    #[cfg_attr(not(feature = "unsafe-raw"), allow(dead_code))]
    module: wgpu::ShaderModule,
    /// Compute pipeline with automatically derived layout.
    pipeline: wgpu::ComputePipeline,
}

impl Kernel {
    /// Compiles `spec` for `gpu`.
    pub(crate) fn create(gpu: &Gpu, spec: &KernelSpec) -> Result<Kernel> {
        let kernel = Self::compile(gpu, spec)?;
        gpu.check()?;
        Ok(kernel)
    }

    /// Compiles with WGSL support enabled.
    #[cfg(feature = "wgsl")]
    fn compile(gpu: &Gpu, spec: &KernelSpec) -> Result<Kernel> {
        shield(|| {
            let device = gpu.device();
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: spec.label.as_deref(),
                source: wgpu::ShaderSource::Wgsl(spec.code.as_str().into()),
            });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: spec.label.as_deref(),
                layout: None,
                module: &module,
                entry_point: Some(spec.entry.as_str()),
                compilation_options: Default::default(),
                cache: None,
            });
            Ok(Kernel {
                gpu: gpu.clone(),
                module,
                pipeline,
            })
        })
    }

    /// Without the `wgsl` feature no source language is available.
    #[cfg(not(feature = "wgsl"))]
    fn compile(_gpu: &Gpu, _spec: &KernelSpec) -> Result<Kernel> {
        Err(Error::new(
            ErrorKind::Unsupported,
            "gpux was built without the `wgsl` feature",
        ))
    }

    /// Runs the kernel with `groups` workgroups on `[x, y, z]`, binding
    /// `buffers` to group 0, bindings `0..buffers.len()`.
    ///
    /// Work is queued; observe its results with [`Buffer::read`].
    pub fn dispatch(&self, buffers: &[&Buffer], groups: [u32; 3]) -> Result<()> {
        let bindings: Vec<Binding> = buffers.iter().map(|b| Binding::buffer(b)).collect();
        self.dispatch_bindings(&bindings, groups)
    }

    /// Raw backend objects: `(shader module, compute pipeline)`.
    ///
    /// # Safety
    ///
    /// Do not destroy the objects; the pipeline layout is derived from the
    /// shader, and gpux assumes bind group 0 holds only buffers.
    #[cfg(feature = "unsafe-raw")]
    pub unsafe fn as_raw(&self) -> (&wgpu::ShaderModule, &wgpu::ComputePipeline) {
        (&self.module, &self.pipeline)
    }

    /// Like [`Kernel::dispatch`], but binds any mix of buffers, images and
    /// samplers: the i-th binding is `@group(0) @binding(i)`.
    pub fn dispatch_bindings(&self, bindings: &[Binding], groups: [u32; 3]) -> Result<()> {
        let spec = DispatchSpec::build()
            .groups(groups)
            .bindings(bindings.to_vec())
            .finish();
        self.run(&spec)
    }

    /// Runs the kernel once, as described by `spec`.
    pub fn run(&self, spec: &DispatchSpec) -> Result<()> {
        let mut encoder = shield(|| {
            Ok(self
                .gpu
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default()))
        })?;
        self.record(&mut encoder, spec)?;
        self.gpu.submit_encoder(encoder)
    }

    /// Records one dispatch into `encoder` without submitting it; see
    /// [`Batch::dispatch`](crate::Batch::dispatch).
    ///
    /// Everything [`Kernel::run`] checks is checked here, before anything is
    /// recorded. Submission (and the error check that follows it) is left to
    /// the owner of the encoder.
    pub(crate) fn record(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        spec: &DispatchSpec,
    ) -> Result<()> {
        binding::ensure_same_gpu(&self.gpu, &spec.bindings)?;
        let indirect = match &spec.indirect {
            Some(buffer) => {
                if !self.gpu.same(buffer.gpu()) {
                    return Err(Error::new(
                        ErrorKind::ForeignResource,
                        "the indirect buffer belongs to a different Gpu",
                    ));
                }
                if spec.indirect_offset & 3 != 0 {
                    return Err(Error::new(
                        ErrorKind::Misaligned,
                        "the indirect offset must be a multiple of 4",
                    ));
                }
                if spec.indirect_offset.saturating_add(12) > buffer.len() {
                    return Err(Error::new(
                        ErrorKind::OutOfBounds,
                        "the indirect buffer is too small for a dispatch",
                    ));
                }
                Some(buffer)
            }
            None => None,
        };
        if indirect.is_none() && spec.groups.is_none() {
            return Err(Error::new(
                ErrorKind::Validation,
                "a dispatch needs `groups` or an `indirect` buffer",
            ));
        }
        let timestamps = query::timestamp_writes(
            &self.gpu,
            &spec.timestamp_start,
            &spec.timestamp_end,
            "dispatch",
        )?;
        shield(|| {
            let groups = binding::make_groups(
                &self.gpu,
                &|index| self.pipeline.get_bind_group_layout(index),
                &spec.bindings,
                &[],
            )?;
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gpux-dispatch"),
                timestamp_writes: timestamps.as_ref().map(|(set, begin, end)| {
                    wgpu::ComputePassTimestampWrites {
                        query_set: set.set(),
                        beginning_of_pass_write_index: *begin,
                        end_of_pass_write_index: *end,
                    }
                }),
            });
            pass.set_pipeline(&self.pipeline);
            for (index, group) in groups.iter().enumerate() {
                pass.set_bind_group(index as u32, group, &[]);
            }
            match (&spec.groups, indirect) {
                (_, Some(buffer)) => {
                    pass.dispatch_workgroups_indirect(buffer.raw(), spec.indirect_offset);
                }
                (Some(counts), None) => {
                    pass.dispatch_workgroups(counts[0], counts[1], counts[2]);
                }
                (None, None) => {
                    return Err(Error::new(
                        ErrorKind::Internal,
                        "a dispatch without counts was not rejected",
                    ));
                }
            }
            Ok(())
        })?;
        self.gpu.note_dispatch();
        Ok(())
    }
}

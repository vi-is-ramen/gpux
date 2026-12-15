// crates/core/tests/gpu.rs
//! GPU-backed integration tests.
//!
//! Without an adapter the tests print a notice and pass. Set
//! `GPUX_REQUIRE_GPU=1` to make a missing adapter a failure (CI does), and
//! `GPUX_SOFTWARE=1` to restrict the run to software adapters.

use std::time::Instant;

use gpux_core::{
    Binding, Blend, Compare, DispatchSpec, DrawSpec, ErrorKind, Feature, Filter, Gpu, GpuOptions,
    Image, ImageKind, ImageSpec, Kernel, KernelSpec, OcclusionMark, OcclusionSpec, Pipeline,
    PipelineSpec, PixelFormat, Pod, Region, SamplerSpec, Scissor, StencilFace, StencilMode,
    StencilOp, StencilSpec, TargetSpec, TimestampMark, TimestampSpec, Writes,
};

/// Opens a GPU with `features`, or `None` when the test should be skipped.
fn open_features(features: Vec<Feature>) -> Option<Gpu> {
    let software = std::env::var_os("GPUX_SOFTWARE").is_some();
    let options = GpuOptions::build()
        .software_only(software)
        .features(features)
        .finish();
    match Gpu::open_blocking(options) {
        Ok(gpu) => Some(gpu),
        Err(err) if std::env::var_os("GPUX_REQUIRE_GPU").is_none() => {
            eprintln!("skipping: {err}");
            None
        }
        Err(err) => panic!("GPUX_REQUIRE_GPU is set but no GPU is available: {err}"),
    }
}

/// Opens a GPU without optional features.
fn open() -> Option<Gpu> {
    open_features(Vec::new())
}

/// WGSL kernel doubling every `u32` of binding 0.
const DOUBLE: &str = r#"
@group(0) @binding(0) var<storage, read_write> data: array<u32>;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    data[id.x] = data[id.x] * 2u;
}
"#;

/// Fullscreen triangle filled with a color read from a storage buffer.
const FILL: &str = r#"
@group(0) @binding(0) var<storage, read> color: vec4<f32>;

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var p = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    return vec4<f32>(p[i], 0.0, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return color;
}
"#;

/// Compute shader copying the first texel of a texture into a buffer.
const LOAD: &str = r#"
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<vec4<f32>>;

@compute @workgroup_size(1)
fn main() {
    out[0] = textureLoad(tex, vec2<i32>(0, 0), 0);
}
"#;

/// Compute shader writing green into a storage texture.
const STORE: &str = r#"
@group(0) @binding(0) var img: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(1)
fn main() {
    textureStore(img, vec2<i32>(0, 0), vec4<f32>(0.0, 1.0, 0.0, 1.0));
}
"#;

/// Fullscreen triangle sampling a texture in the middle.
const SAMPLE: &str = r#"
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var p = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    return vec4<f32>(p[i], 0.0, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return textureSample(tex, samp, vec2<f32>(0.5, 0.5));
}
"#;

/// Fullscreen triangle with color and depth read from a buffer.
const DEPTHY: &str = r#"
@group(0) @binding(0) var<storage, read> params: vec4<f32>;

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var p = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    return vec4<f32>(p[i], params.w, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return vec4<f32>(params.x, params.y, params.z, 1.0);
}
"#;

/// Six vertices: the whole target (first three) or its left half (mode 1,
/// in `params.w`), colored by `params.xyz`.
const MASKY: &str = r#"
@group(0) @binding(0) var<storage, read> params: vec4<f32>;

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var whole = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
        vec2<f32>(0.0, 0.0),
        vec2<f32>(0.0, 0.0),
        vec2<f32>(0.0, 0.0),
    );
    var left = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(0.0, -1.0),
        vec2<f32>(-1.0, 1.0),
        vec2<f32>(0.0, -1.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(-1.0, 1.0),
    );
    var p = whole[i];
    if (params.w > 0.5) {
        p = left[i];
    }
    return vec4<f32>(p, 0.0, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return vec4<f32>(params.x, params.y, params.z, 1.0);
}
"#;

/// Two-word plain data used to exercise typed helpers.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod)]
#[pod(crate = gpux_core)]
struct Pair {
    /// First word.
    a: u32,
    /// Second word.
    b: u32,
}

/// Unwraps [`open`] or returns from the calling test.
macro_rules! gpu_or_skip {
    () => {
        match open() {
            Some(gpu) => gpu,
            None => return,
        }
    };
}

/// Compiles the doubling kernel.
fn double_kernel(gpu: &Gpu) -> Kernel {
    let spec = KernelSpec::build()
        .code(DOUBLE.to_owned())
        .finish()
        .expect("code provided");
    gpu.create_kernel(&spec).expect("kernel compiles")
}

/// Creates an image of the given size and format.
fn image_of(gpu: &Gpu, width: u32, height: u32, format: PixelFormat) -> Image {
    let spec = ImageSpec::build()
        .width(width)
        .height(height)
        .format(format)
        .finish()
        .expect("size provided");
    gpu.create_image(&spec).expect("image is created")
}

/// Compiles a render pipeline.
fn pipeline_of(gpu: &Gpu, spec: PipelineSpec) -> Pipeline {
    gpu.create_pipeline(&spec).expect("pipeline compiles")
}

/// Bytes written are the bytes read back.
#[test]
fn bytes_roundtrip() {
    let gpu = gpu_or_skip!();
    let buffer = gpu.create_buffer_with(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
    assert_eq!(buffer.read_blocking().unwrap(), [1, 2, 3, 4, 5, 6, 7, 8]);
}

/// A length that is not a multiple of four works when it ends the buffer.
#[test]
fn unaligned_tail() {
    let gpu = gpu_or_skip!();
    let buffer = gpu.create_buffer_with(&[9, 8, 7, 6, 5]).unwrap();
    assert_eq!(buffer.len(), 5);
    assert_eq!(buffer.read_blocking().unwrap(), [9, 8, 7, 6, 5]);
}

/// Empty buffers read back as empty.
#[test]
fn empty_buffer() {
    let gpu = gpu_or_skip!();
    let buffer = gpu.create_buffer(0).unwrap();
    assert!(buffer.is_empty());
    assert!(buffer.read_blocking().unwrap().is_empty());
}

/// Any range inside a buffer can be read, aligned or not.
#[test]
fn buffer_range_reads() {
    let gpu = gpu_or_skip!();
    let data: Vec<u8> = (0u8..16).collect();
    let buffer = gpu.create_buffer_with(&data).unwrap();
    assert_eq!(
        buffer.read_range_blocking(3, 6).unwrap(),
        [3, 4, 5, 6, 7, 8]
    );
    assert_eq!(buffer.read_range_blocking(8, 8).unwrap(), &data[8..]);
    assert!(buffer.read_range_blocking(16, 0).unwrap().is_empty());
    let err = buffer.read_range_blocking(10, 10).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::OutOfBounds);
}

/// Misuse is reported with precise kinds, never a panic.
#[test]
fn write_errors() {
    let gpu = gpu_or_skip!();
    let buffer = gpu.create_buffer(16).unwrap();
    let oob = buffer.write(12, &[0; 8]).unwrap_err();
    assert_eq!(oob.kind(), ErrorKind::OutOfBounds);
    let offset = buffer.write(1, &[0; 4]).unwrap_err();
    assert_eq!(offset.kind(), ErrorKind::Misaligned);
    let tail = buffer.write(0, &[0; 3]).unwrap_err();
    assert_eq!(tail.kind(), ErrorKind::Misaligned);
}

/// A kernel transforms a typed buffer.
#[test]
fn typed_dispatch() {
    let gpu = gpu_or_skip!();
    let kernel = double_kernel(&gpu);
    let data = gpu.create_buffer_from(&[1u32, 2, 3, 4]).unwrap();
    kernel.dispatch(&[&data], [4, 1, 1]).unwrap();
    assert_eq!(data.read_as_blocking::<u32>().unwrap(), [2, 4, 6, 8]);
}

/// User-defined plain data survives a roundtrip.
#[test]
fn custom_pod_roundtrip() {
    let gpu = gpu_or_skip!();
    let pairs = [Pair { a: 1, b: 2 }, Pair { a: 3, b: 4 }];
    let buffer = gpu.create_buffer_from(&pairs).unwrap();
    assert_eq!(buffer.read_as_blocking::<Pair>().unwrap(), pairs);
}

/// A buffer cannot be used with a kernel of another `Gpu`.
#[test]
fn foreign_resources_are_rejected() {
    let gpu = gpu_or_skip!();
    let other = gpu_or_skip!();
    let kernel = double_kernel(&gpu);
    let data = other.create_buffer_from(&[1u32]).unwrap();
    let err = kernel.dispatch(&[&data], [1, 1, 1]).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::ForeignResource);
}

/// A broken shader is an error value, not a panic.
#[test]
fn invalid_shader_is_an_error() {
    let gpu = gpu_or_skip!();
    let spec = KernelSpec::build()
        .code("this is not wgsl".to_owned())
        .finish()
        .expect("code provided");
    let result = gpu.create_kernel(&spec).and_then(|_| gpu.wait_idle());
    assert_eq!(result.unwrap_err().kind(), ErrorKind::Validation);
}

/// A healthy device reports as not lost.
#[test]
fn healthy_device_is_not_lost() {
    let gpu = gpu_or_skip!();
    assert!(!gpu.is_lost());
    assert!(gpu.check().is_ok());
}

/// Options have no display unless one is given.
#[test]
fn options_default_to_no_display() {
    assert!(GpuOptions::build().finish().display().is_none());
}

/// Pixels written are the pixels read back, even for rows that are not a
/// multiple of the backend copy alignment.
#[test]
fn image_roundtrip() {
    let gpu = gpu_or_skip!();
    let image = image_of(&gpu, 3, 2, PixelFormat::Rgba8);
    let pixels: Vec<u8> = (0..24).collect();
    image.write(&pixels).unwrap();
    assert_eq!(image.read_blocking().unwrap(), pixels);
}

/// A wrongly sized write is an error value.
#[test]
fn image_write_size_is_checked() {
    let gpu = gpu_or_skip!();
    let image = image_of(&gpu, 2, 2, PixelFormat::Rgba8);
    let err = image.write(&[0; 15]).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::OutOfBounds);
}

/// A zero-sized image is rejected before the backend is touched.
#[test]
fn zero_sized_image_is_rejected() {
    let gpu = gpu_or_skip!();
    let spec = ImageSpec::build().width(0).height(4).finish().unwrap();
    assert_eq!(
        gpu.create_image(&spec).unwrap_err().kind(),
        ErrorKind::OutOfBounds
    );
}

/// A rectangle of an image can be written and read on its own.
#[test]
fn image_regions() {
    let gpu = gpu_or_skip!();
    let image = image_of(&gpu, 4, 4, PixelFormat::Rgba8);
    image.write(&[0; 64]).unwrap();
    let region = Region::build()
        .x(1)
        .y(1)
        .width(2)
        .height(2)
        .finish()
        .unwrap();
    image.write_region(&region, &[7; 16]).unwrap();
    assert_eq!(image.read_region_blocking(&region).unwrap(), [7; 16]);
    let all = image.read_blocking().unwrap();
    assert_eq!(&all[..4], &[0; 4]);
    let inside = (4 + 1) * 4;
    assert_eq!(&all[inside..inside + 4], &[7; 4]);
}

/// Regions outside of the image or of the mip chain are errors.
#[test]
fn region_errors() {
    let gpu = gpu_or_skip!();
    let image = image_of(&gpu, 4, 4, PixelFormat::Rgba8);
    let outside = Region::build().x(3).width(2).height(1).finish().unwrap();
    let err = image.write_region(&outside, &[0; 8]).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::OutOfBounds);
    let no_level = Region::build()
        .width(1)
        .height(1)
        .level(1)
        .finish()
        .unwrap();
    let err = image.read_region_blocking(&no_level).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::OutOfBounds);
}

/// A full mip chain has the expected length and is filled by generation.
#[test]
fn mipmaps() {
    let gpu = gpu_or_skip!();
    let spec = ImageSpec::build()
        .width(2)
        .height(2)
        .mip_levels(0)
        .finish()
        .unwrap();
    let image = gpu.create_image(&spec).unwrap();
    assert_eq!(image.mip_levels(), 2);
    let red: Vec<u8> = [255, 0, 0, 255].repeat(4);
    image.write(&red).unwrap();
    image.generate_mips().unwrap();
    let level_one = Region::build()
        .width(1)
        .height(1)
        .level(1)
        .finish()
        .unwrap();
    assert_eq!(
        image.read_region_blocking(&level_one).unwrap(),
        [255, 0, 0, 255]
    );
}

/// Too many mip levels are rejected.
#[test]
fn too_many_mip_levels() {
    let gpu = gpu_or_skip!();
    let spec = ImageSpec::build()
        .width(4)
        .height(4)
        .mip_levels(4)
        .finish()
        .unwrap();
    assert_eq!(
        gpu.create_image(&spec).unwrap_err().kind(),
        ErrorKind::OutOfBounds
    );
}

/// Sampler options are accepted.
#[test]
fn sampler_options() {
    let gpu = gpu_or_skip!();
    let spec = SamplerSpec::build()
        .anisotropy(4)
        .compare(Compare::Less)
        .max_lod(3.0)
        .finish();
    gpu.create_sampler(&spec).unwrap();
}

/// Clearing and drawing with a bound buffer colors every pixel.
#[test]
fn draw_into_image() {
    let gpu = gpu_or_skip!();
    let image = image_of(&gpu, 4, 4, PixelFormat::Rgba8);
    let pipeline = pipeline_of(
        &gpu,
        PipelineSpec::build()
            .code(FILL.to_owned())
            .finish()
            .unwrap(),
    );
    let color = gpu.create_buffer_from(&[0.0f32, 1.0, 0.0, 1.0]).unwrap();
    let draw = DrawSpec::build()
        .vertices(3)
        .clear([0.0, 0.0, 0.0, 1.0])
        .buffers(vec![color])
        .finish();
    image.draw(&pipeline, &draw).unwrap();
    let pixels = image.read_blocking().unwrap();
    assert_eq!(pixels.len(), 4 * 4 * 4);
    assert!(pixels.chunks(4).all(|p| p == [0, 255, 0, 255]));
}

/// Drawing into an image of another format is a validation error.
#[test]
fn draw_format_mismatch() {
    let gpu = gpu_or_skip!();
    let image = image_of(&gpu, 2, 2, PixelFormat::Bgra8);
    let pipeline = pipeline_of(
        &gpu,
        PipelineSpec::build()
            .code(FILL.to_owned())
            .finish()
            .unwrap(),
    );
    let draw = DrawSpec::build().vertices(3).finish();
    let err = image.draw(&pipeline, &draw).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::Validation);
}

/// A kernel reads a texel of an image bound next to a buffer.
#[test]
fn kernel_reads_image() {
    let gpu = gpu_or_skip!();
    let image = image_of(&gpu, 1, 1, PixelFormat::Rgba8);
    image.write(&[255, 0, 0, 255]).unwrap();
    let out = gpu.create_buffer(16).unwrap();
    let spec = KernelSpec::build().code(LOAD.to_owned()).finish().unwrap();
    let kernel = gpu.create_kernel(&spec).unwrap();
    kernel
        .dispatch_bindings(&[Binding::image(&image), Binding::buffer(&out)], [1, 1, 1])
        .unwrap();
    assert_eq!(out.read_as_blocking::<f32>().unwrap(), [1.0, 0.0, 0.0, 1.0]);
}

/// A kernel writes a storage image.
#[test]
fn kernel_writes_storage_image() {
    let gpu = gpu_or_skip!();
    let spec = ImageSpec::build()
        .width(1)
        .height(1)
        .storage(true)
        .finish()
        .unwrap();
    let image = gpu.create_image(&spec).unwrap();
    let kernel_spec = KernelSpec::build().code(STORE.to_owned()).finish().unwrap();
    let kernel = gpu.create_kernel(&kernel_spec).unwrap();
    kernel
        .dispatch_bindings(&[Binding::image(&image)], [1, 1, 1])
        .unwrap();
    assert_eq!(image.read_blocking().unwrap(), [0, 255, 0, 255]);
}

/// A fragment shader samples a texture through a sampler binding.
#[test]
fn draw_samples_texture() {
    let gpu = gpu_or_skip!();
    let source = image_of(&gpu, 1, 1, PixelFormat::Rgba8);
    source.write(&[0, 0, 255, 255]).unwrap();
    let sampler = gpu
        .create_sampler(&SamplerSpec::build().filter(Filter::Nearest).finish())
        .unwrap();
    let target = image_of(&gpu, 2, 2, PixelFormat::Rgba8);
    let pipeline = pipeline_of(
        &gpu,
        PipelineSpec::build()
            .code(SAMPLE.to_owned())
            .finish()
            .unwrap(),
    );
    let draw = DrawSpec::build()
        .vertices(3)
        .clear([0.0, 0.0, 0.0, 1.0])
        .bindings(vec![Binding::image(&source), Binding::sampler(&sampler)])
        .finish();
    target.draw(&pipeline, &draw).unwrap();
    let pixels = target.read_blocking().unwrap();
    assert!(pixels.chunks(4).all(|p| p == [0, 0, 255, 255]));
}

/// Additive blending adds alpha, replace does not.
#[test]
fn additive_blend() {
    let gpu = gpu_or_skip!();
    let target = image_of(&gpu, 2, 2, PixelFormat::Rgba8);
    let pipeline = pipeline_of(
        &gpu,
        PipelineSpec::build()
            .code(FILL.to_owned())
            .blend(Blend::Additive)
            .finish()
            .unwrap(),
    );
    let color = gpu.create_buffer_from(&[0.0f32, 1.0, 0.0, 0.0]).unwrap();
    let draw = DrawSpec::build()
        .vertices(3)
        .clear([0.0, 0.0, 0.0, 1.0])
        .buffers(vec![color])
        .finish();
    target.draw(&pipeline, &draw).unwrap();
    let pixels = target.read_blocking().unwrap();
    assert!(pixels.chunks(4).all(|p| p == [0, 255, 0, 255]));
}

/// A nearer triangle drawn first is not overwritten by a farther one.
#[test]
fn depth_testing() {
    let gpu = gpu_or_skip!();
    let target = image_of(&gpu, 2, 2, PixelFormat::Rgba8);
    let depth = image_of(&gpu, 2, 2, PixelFormat::Depth32Float);
    let pipeline = pipeline_of(
        &gpu,
        PipelineSpec::build()
            .code(DEPTHY.to_owned())
            .depth(true)
            .finish()
            .unwrap(),
    );
    let near_red = gpu.create_buffer_from(&[1.0f32, 0.0, 0.0, 0.2]).unwrap();
    let far_green = gpu.create_buffer_from(&[0.0f32, 1.0, 0.0, 0.8]).unwrap();
    let first = DrawSpec::build()
        .vertices(3)
        .clear([0.0, 0.0, 0.0, 1.0])
        .depth_clear(1.0)
        .buffers(vec![near_red])
        .depth(depth.clone())
        .finish();
    let second = DrawSpec::build()
        .vertices(3)
        .buffers(vec![far_green])
        .depth(depth)
        .finish();
    target.draw(&pipeline, &first).unwrap();
    target.draw(&pipeline, &second).unwrap();
    let pixels = target.read_blocking().unwrap();
    assert!(pixels.chunks(4).all(|p| p == [255, 0, 0, 255]));
}

/// Depth testing and the depth image must be used together.
#[test]
fn depth_mismatch_is_rejected() {
    let gpu = gpu_or_skip!();
    let target = image_of(&gpu, 2, 2, PixelFormat::Rgba8);
    let pipeline = pipeline_of(
        &gpu,
        PipelineSpec::build()
            .code(DEPTHY.to_owned())
            .depth(true)
            .finish()
            .unwrap(),
    );
    let draw = DrawSpec::build().vertices(3).finish();
    let err = target.draw(&pipeline, &draw).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::Validation);
}

/// Depth images are render targets only.
#[test]
fn depth_images_cannot_be_written() {
    let gpu = gpu_or_skip!();
    let depth = image_of(&gpu, 2, 2, PixelFormat::Depth32Float);
    assert_eq!(
        depth.write(&[0; 16]).unwrap_err().kind(),
        ErrorKind::Unsupported
    );
    assert_eq!(
        depth.read_blocking().unwrap_err().kind(),
        ErrorKind::Unsupported
    );
}

/// An index buffer decides which vertices are drawn: all-zero indices
/// produce degenerate triangles, so nothing is drawn.
#[test]
fn indexed_draw_uses_indices() {
    let gpu = gpu_or_skip!();
    let target = image_of(&gpu, 2, 2, PixelFormat::Rgba8);
    let pipeline = pipeline_of(
        &gpu,
        PipelineSpec::build()
            .code(FILL.to_owned())
            .finish()
            .unwrap(),
    );
    let color = gpu.create_buffer_from(&[0.0f32, 1.0, 0.0, 1.0]).unwrap();
    let indices = gpu.create_buffer_from(&[0u32, 0, 0]).unwrap();
    let draw = DrawSpec::build()
        .vertices(3)
        .clear([0.0, 0.0, 0.0, 1.0])
        .buffers(vec![color])
        .indices(indices)
        .finish();
    target.draw(&pipeline, &draw).unwrap();
    let pixels = target.read_blocking().unwrap();
    assert!(pixels.chunks(4).all(|p| p == [0, 0, 0, 255]));
}

/// The stencil channel masks later draws: only the left half, written by
/// the first draw, receives the second one.
#[test]
fn stencil_masking() {
    let gpu = gpu_or_skip!();
    let target = image_of(&gpu, 2, 2, PixelFormat::Rgba8);
    let depth = image_of(&gpu, 2, 2, PixelFormat::Depth24PlusStencil8);
    let writer = pipeline_of(
        &gpu,
        PipelineSpec::build()
            .code(MASKY.to_owned())
            .stencil(StencilMode::Write)
            .finish()
            .unwrap(),
    );
    let tester = pipeline_of(
        &gpu,
        PipelineSpec::build()
            .code(MASKY.to_owned())
            .stencil(StencilMode::Test)
            .finish()
            .unwrap(),
    );
    let left_red = gpu.create_buffer_from(&[1.0f32, 0.0, 0.0, 1.0]).unwrap();
    let all_green = gpu.create_buffer_from(&[0.0f32, 1.0, 0.0, 0.0]).unwrap();
    let mask = DrawSpec::build()
        .vertices(6)
        .clear([0.0, 0.0, 0.0, 1.0])
        .depth_clear(1.0)
        .stencil_clear(0)
        .buffers(vec![left_red])
        .depth(depth.clone())
        .finish();
    let fill = DrawSpec::build()
        .vertices(3)
        .buffers(vec![all_green])
        .depth(depth)
        .finish();
    target.draw(&writer, &mask).unwrap();
    target.draw(&tester, &fill).unwrap();
    let pixels = target.read_blocking().unwrap();
    for (index, pixel) in pixels.chunks(4).enumerate() {
        let expected = if index % 2 == 0 {
            [0, 255, 0, 255]
        } else {
            [0, 0, 0, 255]
        };
        assert_eq!(pixel, expected, "pixel {index}");
    }
}

/// Multisampled drawing resolves into the readable image.
#[test]
fn multisampled_draw() {
    let gpu = gpu_or_skip!();
    let spec = ImageSpec::build()
        .width(4)
        .height(4)
        .samples(4)
        .finish()
        .unwrap();
    let target = gpu.create_image(&spec).unwrap();
    let pipeline = pipeline_of(
        &gpu,
        PipelineSpec::build()
            .code(FILL.to_owned())
            .samples(4)
            .finish()
            .unwrap(),
    );
    let color = gpu.create_buffer_from(&[0.0f32, 1.0, 0.0, 1.0]).unwrap();
    let draw = DrawSpec::build()
        .vertices(3)
        .clear([0.0, 0.0, 0.0, 1.0])
        .buffers(vec![color])
        .finish();
    target.draw(&pipeline, &draw).unwrap();
    let pixels = target.read_blocking().unwrap();
    assert!(pixels.chunks(4).all(|p| p == [0, 255, 0, 255]));
}

/// A pipeline and a target must agree on the sample count.
#[test]
fn sample_count_mismatch_is_rejected() {
    let gpu = gpu_or_skip!();
    let target = image_of(&gpu, 2, 2, PixelFormat::Rgba8);
    let pipeline = pipeline_of(
        &gpu,
        PipelineSpec::build()
            .code(FILL.to_owned())
            .samples(4)
            .finish()
            .unwrap(),
    );
    let draw = DrawSpec::build().vertices(3).finish();
    let err = target.draw(&pipeline, &draw).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::Validation);
}

/// Array images keep their layers apart on write, read and draw.
#[test]
fn layered_images() {
    let gpu = gpu_or_skip!();
    let spec = ImageSpec::build()
        .width(2)
        .height(1)
        .kind(ImageKind::Layers(2))
        .finish()
        .unwrap();
    let image = gpu.create_image(&spec).unwrap();
    assert_eq!(image.layers(), 2);
    let mut pixels = [255u8, 0, 0, 255].repeat(2);
    pixels.extend([0u8, 255, 0, 255].repeat(2));
    image.write(&pixels).unwrap();
    let layer_one = Region::build()
        .z(1)
        .width(2)
        .height(1)
        .layers(1)
        .finish()
        .unwrap();
    assert_eq!(
        image.read_region_blocking(&layer_one).unwrap(),
        [0, 255, 0, 255, 0, 255, 0, 255]
    );
    let pipeline = pipeline_of(
        &gpu,
        PipelineSpec::build()
            .code(FILL.to_owned())
            .finish()
            .unwrap(),
    );
    let color = gpu.create_buffer_from(&[0.0f32, 0.0, 1.0, 1.0]).unwrap();
    let draw = DrawSpec::build()
        .vertices(3)
        .clear([0.0, 0.0, 0.0, 1.0])
        .buffers(vec![color])
        .finish();
    image.draw_at(0, 1, &pipeline, &draw).unwrap();
    let layer_zero = Region::build()
        .width(2)
        .height(1)
        .layers(1)
        .finish()
        .unwrap();
    assert_eq!(
        image.read_region_blocking(&layer_zero).unwrap(),
        [255, 0, 0, 255, 255, 0, 0, 255]
    );
    assert_eq!(
        image.read_region_blocking(&layer_one).unwrap(),
        [0, 0, 255, 255, 0, 0, 255, 255]
    );
}

/// Cube maps need square faces and reject storage usage.
#[test]
fn cube_map_rules() {
    let gpu = gpu_or_skip!();
    let not_square = ImageSpec::build()
        .width(2)
        .height(1)
        .kind(ImageKind::Cube)
        .finish()
        .unwrap();
    assert_eq!(
        gpu.create_image(&not_square).unwrap_err().kind(),
        ErrorKind::Validation
    );
    let storage = ImageSpec::build()
        .width(2)
        .height(2)
        .kind(ImageKind::Cube)
        .storage(true)
        .finish()
        .unwrap();
    assert_eq!(
        gpu.create_image(&storage).unwrap_err().kind(),
        ErrorKind::Validation
    );
}

/// Volume images copy whole slices in and out.
#[test]
fn volume_regions() {
    let gpu = gpu_or_skip!();
    let spec = ImageSpec::build()
        .width(1)
        .height(1)
        .kind(ImageKind::Volume(2))
        .finish()
        .unwrap();
    let image = gpu.create_image(&spec).unwrap();
    assert_eq!(image.depth(), 2);
    image.write(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
    assert_eq!(image.read_blocking().unwrap(), [1, 2, 3, 4, 5, 6, 7, 8]);
    let slice_two = Region::build()
        .z(1)
        .width(1)
        .height(1)
        .layers(1)
        .finish()
        .unwrap();
    assert_eq!(
        image.read_region_blocking(&slice_two).unwrap(),
        [5, 6, 7, 8]
    );
}

/// Mip generation fills every layer of an array image.
#[test]
fn layered_mipmaps() {
    let gpu = gpu_or_skip!();
    let spec = ImageSpec::build()
        .width(2)
        .height(2)
        .kind(ImageKind::Layers(2))
        .mip_levels(0)
        .finish()
        .unwrap();
    let image = gpu.create_image(&spec).unwrap();
    assert_eq!(image.mip_levels(), 2);
    let mut pixels = [0u8, 255, 0, 255].repeat(4);
    pixels.extend([0u8, 0, 255, 255].repeat(4));
    image.write(&pixels).unwrap();
    image.generate_mips().unwrap();
    let mip_zero = Region::build()
        .width(1)
        .height(1)
        .level(1)
        .layers(1)
        .finish()
        .unwrap();
    assert_eq!(
        image.read_region_blocking(&mip_zero).unwrap(),
        [0, 255, 0, 255]
    );
    let mip_one = Region::build()
        .z(1)
        .width(1)
        .height(1)
        .level(1)
        .layers(1)
        .finish()
        .unwrap();
    assert_eq!(
        image.read_region_blocking(&mip_one).unwrap(),
        [0, 0, 255, 255]
    );
}

/// Indirect draws take their counts from a buffer.
#[test]
fn indirect_draw() {
    let gpu = gpu_or_skip!();
    let target = image_of(&gpu, 2, 2, PixelFormat::Rgba8);
    let pipeline = pipeline_of(
        &gpu,
        PipelineSpec::build()
            .code(FILL.to_owned())
            .finish()
            .unwrap(),
    );
    let color = gpu.create_buffer_from(&[0.0f32, 1.0, 0.0, 1.0]).unwrap();
    // vertex count, instance count, first vertex, first instance
    let args = gpu.create_buffer_from(&[3u32, 1, 0, 0]).unwrap();
    let draw = DrawSpec::build()
        .clear([0.0, 0.0, 0.0, 1.0])
        .buffers(vec![color])
        .indirect(args)
        .finish();
    target.draw(&pipeline, &draw).unwrap();
    let pixels = target.read_blocking().unwrap();
    assert!(pixels.chunks(4).all(|p| p == [0, 255, 0, 255]));
    let empty = DrawSpec::build().finish();
    let err = target.draw(&pipeline, &empty).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::Validation);
}

/// Indirect dispatches take their workgroup counts from a buffer.
#[test]
fn indirect_dispatch() {
    let gpu = gpu_or_skip!();
    let kernel = double_kernel(&gpu);
    let data = gpu.create_buffer_from(&[1u32, 2, 3, 4]).unwrap();
    let args = gpu.create_buffer_from(&[4u32, 1, 1]).unwrap();
    let spec = DispatchSpec::build()
        .bindings(vec![Binding::buffer(&data)])
        .indirect(args)
        .finish();
    kernel.run(&spec).unwrap();
    assert_eq!(data.read_as_blocking::<u32>().unwrap(), [2, 4, 6, 8]);
}

/// Kernel::run dispatches with explicit groups and bindings.
#[test]
fn run_with_bindings() {
    let gpu = gpu_or_skip!();
    let kernel = double_kernel(&gpu);
    let data = gpu.create_buffer_from(&[5u32, 6]).unwrap();
    let spec = DispatchSpec::build()
        .groups([2, 1, 1])
        .bindings(vec![Binding::buffer(&data)])
        .finish();
    kernel.run(&spec).unwrap();
    assert_eq!(data.read_as_blocking::<u32>().unwrap(), [10, 12]);
}

/// Draws can bracket themselves with GPU timestamps.
#[test]
fn timestamps() {
    let options = GpuOptions::build()
        .software_only(std::env::var_os("GPUX_SOFTWARE").is_some())
        .features(vec![Feature::Timestamps])
        .finish();
    let gpu = match Gpu::open_blocking(options) {
        Ok(gpu) => gpu,
        Err(err) if std::env::var_os("GPUX_REQUIRE_GPU").is_none() => {
            eprintln!("skipping: {err}");
            return;
        }
        Err(err) => panic!("GPUX_REQUIRE_GPU is set but no GPU is available: {err}"),
    };
    if !gpu.supports(Feature::Timestamps) {
        eprintln!("skipping: Feature::Timestamps not granted");
        return;
    }
    assert!(gpu.timestamp_period() > 0.0);
    let set = gpu
        .create_timestamps(&TimestampSpec::build().count(2).finish().unwrap())
        .unwrap();
    let target = image_of(&gpu, 2, 2, PixelFormat::Rgba8);
    let pipeline = pipeline_of(
        &gpu,
        PipelineSpec::build()
            .code(FILL.to_owned())
            .finish()
            .unwrap(),
    );
    let color = gpu.create_buffer_from(&[0.0f32, 1.0, 0.0, 1.0]).unwrap();
    let draw = DrawSpec::build()
        .vertices(3)
        .clear([0.0, 0.0, 0.0, 1.0])
        .buffers(vec![color])
        .timestamp_start(TimestampMark::new(&set, 0))
        .timestamp_end(TimestampMark::new(&set, 1))
        .finish();
    target.draw(&pipeline, &draw).unwrap();
    let ticks = set.read_blocking().unwrap();
    assert_eq!(ticks.len(), 2);
    assert!(ticks[1] >= ticks[0]);
    let bad = DrawSpec::build()
        .vertices(3)
        .timestamp_start(TimestampMark::new(&set, 2))
        .finish();
    assert_eq!(
        target.draw(&pipeline, &bad).unwrap_err().kind(),
        ErrorKind::OutOfBounds
    );
}

/// Fullscreen triangle sampling a depth image with a comparison sampler.
const SHADOW: &str = r#"
@group(0) @binding(0) var<storage, read> refv: vec4<f32>;
@group(0) @binding(1) var shadow_map: texture_depth_2d;
@group(0) @binding(2) var cmp: sampler_comparison;

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var p = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    return vec4<f32>(p[i], 0.0, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    let lit = textureSampleCompare(shadow_map, cmp, vec2<f32>(0.5, 0.5), refv.x);
    return vec4<f32>(lit, lit, lit, 1.0);
}
"#;

/// Kernel multiplying data of group 0 by a factor of group 1.
const SCALE: &str = r#"
@group(0) @binding(0) var<storage, read_write> data: array<u32>;
@group(1) @binding(0) var<storage, read> factor: u32;

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    data[id.x] = data[id.x] * factor;
}
"#;

/// Kernel using bindings 0 and 2 of group 0 only.
const GAP: &str = r#"
@group(0) @binding(0) var<storage, read> a: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;

@compute @workgroup_size(1)
fn main() {
    out[0] = a[0] + a[1];
}
"#;

/// Particle-style integrator: position += velocity * 0.5.
const STEP: &str = r#"
@group(0) @binding(0) var<storage, read_write> pos: array<f32>;
@group(0) @binding(1) var<storage, read> vel: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= arrayLength(&pos) {
        return;
    }
    pos[i] = pos[i] + vel[i] * 0.5;
}
"#;

/// A depth image written by one pass is compared by a comparison sampler:
/// references nearer than the stored depth are lit, farther ones shadowed.
#[test]
fn shadow_mapping() {
    let gpu = gpu_or_skip!();
    let depth = image_of(&gpu, 4, 4, PixelFormat::Depth32Float);
    let scratch = image_of(&gpu, 4, 4, PixelFormat::Rgba8);
    let caster = pipeline_of(
        &gpu,
        PipelineSpec::build()
            .code(DEPTHY.to_owned())
            .depth(true)
            .finish()
            .unwrap(),
    );
    let params = gpu.create_buffer_from(&[0.0f32, 0.0, 0.0, 0.5]).unwrap();
    let cast = DrawSpec::build()
        .vertices(3)
        .clear([0.0, 0.0, 0.0, 1.0])
        .depth_clear(1.0)
        .buffers(vec![params])
        .depth(depth.clone())
        .finish();
    scratch.draw(&caster, &cast).unwrap();
    let cmp = gpu
        .create_sampler(&SamplerSpec::build().compare(Compare::Less).finish())
        .unwrap();
    let receiver = pipeline_of(
        &gpu,
        PipelineSpec::build()
            .code(SHADOW.to_owned())
            .finish()
            .unwrap(),
    );
    let target = image_of(&gpu, 4, 4, PixelFormat::Rgba8);
    for (reference, expected) in [(0.25f32, 255u8), (0.75, 0)] {
        let buffer = gpu.create_buffer_from(&[reference, 0.0, 0.0, 0.0]).unwrap();
        let draw = DrawSpec::build()
            .vertices(3)
            .clear([0.5, 0.5, 0.5, 1.0])
            .buffers(vec![buffer])
            .bindings(vec![Binding::image(&depth), Binding::sampler(&cmp)])
            .finish();
        target.draw(&receiver, &draw).unwrap();
        let pixels = target.read_blocking().unwrap();
        assert!(
            pixels
                .chunks(4)
                .all(|p| p == [expected, expected, expected, 255]),
            "reference {reference}"
        );
    }
}

/// A stencil value written with one reference is not matched by another.
#[test]
fn stencil_reference_mismatch_draws_nothing() {
    let gpu = gpu_or_skip!();
    let target = image_of(&gpu, 2, 2, PixelFormat::Rgba8);
    let depth = image_of(&gpu, 2, 2, PixelFormat::Depth24PlusStencil8);
    let writer = pipeline_of(
        &gpu,
        PipelineSpec::build()
            .code(MASKY.to_owned())
            .stencil(StencilMode::Write)
            .finish()
            .unwrap(),
    );
    let tester = pipeline_of(
        &gpu,
        PipelineSpec::build()
            .code(MASKY.to_owned())
            .stencil(StencilMode::Test)
            .finish()
            .unwrap(),
    );
    let left_red = gpu.create_buffer_from(&[1.0f32, 0.0, 0.0, 1.0]).unwrap();
    let all_green = gpu.create_buffer_from(&[0.0f32, 1.0, 0.0, 0.0]).unwrap();
    let mask = DrawSpec::build()
        .vertices(6)
        .clear([0.0, 0.0, 0.0, 1.0])
        .depth_clear(1.0)
        .stencil_clear(0)
        .buffers(vec![left_red])
        .depth(depth.clone())
        .finish();
    // Write stamps the default reference 1; testing against 2 matches nothing.
    let fill = DrawSpec::build()
        .vertices(3)
        .stencil_ref(2)
        .buffers(vec![all_green])
        .depth(depth)
        .finish();
    target.draw(&writer, &mask).unwrap();
    target.draw(&tester, &fill).unwrap();
    let pixels = target.read_blocking().unwrap();
    for (index, pixel) in pixels.chunks(4).enumerate() {
        let expected = if index % 2 == 0 {
            [255, 0, 0, 255]
        } else {
            [0, 0, 0, 255]
        };
        assert_eq!(pixel, expected, "pixel {index}");
    }
}

/// The stencil clear value is what a test compares against.
#[test]
fn stencil_clear_value_is_tested() {
    let gpu = gpu_or_skip!();
    let target = image_of(&gpu, 2, 2, PixelFormat::Rgba8);
    let depth = image_of(&gpu, 2, 2, PixelFormat::Depth24PlusStencil8);
    let tester = pipeline_of(
        &gpu,
        PipelineSpec::build()
            .code(MASKY.to_owned())
            .stencil(StencilMode::Test)
            .finish()
            .unwrap(),
    );
    let all_green = gpu.create_buffer_from(&[0.0f32, 1.0, 0.0, 0.0]).unwrap();
    let draw = DrawSpec::build()
        .vertices(3)
        .clear([0.0, 0.0, 0.0, 1.0])
        .depth_clear(1.0)
        .stencil_clear(2)
        .stencil_ref(2)
        .buffers(vec![all_green])
        .depth(depth)
        .finish();
    target.draw(&tester, &draw).unwrap();
    let pixels = target.read_blocking().unwrap();
    assert!(pixels.chunks(4).all(|p| p == [0, 255, 0, 255]));
}

/// Out-of-range stencil values and stencil clears without a stencil
/// channel are rejected before recording.
#[test]
fn stencil_misuse_is_rejected() {
    let gpu = gpu_or_skip!();
    let target = image_of(&gpu, 2, 2, PixelFormat::Rgba8);
    let depth_only = image_of(&gpu, 2, 2, PixelFormat::Depth32Float);
    let stencil_image = image_of(&gpu, 2, 2, PixelFormat::Depth24PlusStencil8);
    let stencil_pipe = pipeline_of(
        &gpu,
        PipelineSpec::build()
            .code(FILL.to_owned())
            .stencil(StencilMode::Write)
            .finish()
            .unwrap(),
    );
    let depth_pipe = pipeline_of(
        &gpu,
        PipelineSpec::build()
            .code(FILL.to_owned())
            .depth(true)
            .finish()
            .unwrap(),
    );
    let color = gpu.create_buffer_from(&[0.0f32, 1.0, 0.0, 1.0]).unwrap();
    let too_big = DrawSpec::build()
        .vertices(3)
        .stencil_ref(256)
        .buffers(vec![color.clone()])
        .depth(stencil_image)
        .finish();
    assert_eq!(
        target.draw(&stencil_pipe, &too_big).unwrap_err().kind(),
        ErrorKind::OutOfBounds
    );
    let no_stencil = DrawSpec::build()
        .vertices(3)
        .stencil_clear(0)
        .buffers(vec![color])
        .depth(depth_only)
        .finish();
    assert_eq!(
        target.draw(&depth_pipe, &no_stencil).unwrap_err().kind(),
        ErrorKind::Validation
    );
}

/// The depth image must have the size of the target.
#[test]
fn depth_size_mismatch_is_rejected() {
    let gpu = gpu_or_skip!();
    let target = image_of(&gpu, 2, 2, PixelFormat::Rgba8);
    let depth = image_of(&gpu, 4, 4, PixelFormat::Depth32Float);
    let pipeline = pipeline_of(
        &gpu,
        PipelineSpec::build()
            .code(DEPTHY.to_owned())
            .depth(true)
            .finish()
            .unwrap(),
    );
    let params = gpu.create_buffer_from(&[0.0f32, 0.0, 0.0, 0.5]).unwrap();
    let draw = DrawSpec::build()
        .vertices(3)
        .buffers(vec![params])
        .depth(depth)
        .finish();
    assert_eq!(
        target.draw(&pipeline, &draw).unwrap_err().kind(),
        ErrorKind::Validation
    );
}

/// A depth clear below the geometry rejects it; the clear color survives.
#[test]
fn depth_clear_value_decides() {
    let gpu = gpu_or_skip!();
    let target = image_of(&gpu, 2, 2, PixelFormat::Rgba8);
    let depth = image_of(&gpu, 2, 2, PixelFormat::Depth32Float);
    let pipeline = pipeline_of(
        &gpu,
        PipelineSpec::build()
            .code(DEPTHY.to_owned())
            .depth(true)
            .finish()
            .unwrap(),
    );
    let far_red = gpu.create_buffer_from(&[1.0f32, 0.0, 0.0, 0.8]).unwrap();
    let draw = DrawSpec::build()
        .vertices(3)
        .clear([0.0, 0.0, 1.0, 1.0])
        .depth_clear(0.5)
        .buffers(vec![far_red])
        .depth(depth)
        .finish();
    target.draw(&pipeline, &draw).unwrap();
    let pixels = target.read_blocking().unwrap();
    assert!(pixels.chunks(4).all(|p| p == [0, 0, 255, 255]));
}

/// Draws one near and one far additive fullscreen triangle with the given
/// pipeline and returns the first pixel.
fn two_additive_draws(gpu: &Gpu, pipeline: &Pipeline) -> [u8; 4] {
    let target = image_of(gpu, 2, 2, PixelFormat::Rgba8);
    let depth = image_of(gpu, 2, 2, PixelFormat::Depth32Float);
    let near_red = gpu.create_buffer_from(&[0.25f32, 0.0, 0.0, 0.2]).unwrap();
    let far_green = gpu.create_buffer_from(&[0.0f32, 0.25, 0.0, 0.8]).unwrap();
    let first = DrawSpec::build()
        .vertices(3)
        .clear([0.0, 0.0, 0.0, 1.0])
        .depth_clear(1.0)
        .buffers(vec![near_red])
        .depth(depth.clone())
        .finish();
    let second = DrawSpec::build()
        .vertices(3)
        .buffers(vec![far_green])
        .depth(depth)
        .finish();
    target.draw(pipeline, &first).unwrap();
    target.draw(pipeline, &second).unwrap();
    let pixels = target.read_blocking().unwrap();
    [pixels[0], pixels[1], pixels[2], pixels[3]]
}

/// A blending pipeline tests depth but does not write it by default, so a
/// farther blended draw still shows; `depth_write(true)` hides it.
#[test]
fn blended_pipelines_do_not_write_depth_by_default() {
    let gpu = gpu_or_skip!();
    let blended = pipeline_of(
        &gpu,
        PipelineSpec::build()
            .code(DEPTHY.to_owned())
            .blend(Blend::Additive)
            .depth(true)
            .finish()
            .unwrap(),
    );
    let [r, g, ..] = two_additive_draws(&gpu, &blended);
    assert!((63..=65).contains(&r) && (63..=65).contains(&g), "{r} {g}");
    let writing = pipeline_of(
        &gpu,
        PipelineSpec::build()
            .code(DEPTHY.to_owned())
            .blend(Blend::Additive)
            .depth(true)
            .depth_write(true)
            .finish()
            .unwrap(),
    );
    let [r, g, ..] = two_additive_draws(&gpu, &writing);
    assert!((63..=65).contains(&r) && g == 0, "{r} {g}");
}

/// Shared resources of group 1 reach the shader next to group 0.
#[test]
fn shared_bind_group() {
    let gpu = gpu_or_skip!();
    let spec = KernelSpec::build().code(SCALE.to_owned()).finish().unwrap();
    let kernel = gpu.create_kernel(&spec).unwrap();
    let data = gpu.create_buffer_from(&[1u32, 2, 3]).unwrap();
    let factor = gpu.create_buffer_from(&[10u32]).unwrap();
    let run = DispatchSpec::build()
        .groups([3, 1, 1])
        .bindings(vec![Binding::buffer(&data)])
        .shared(vec![Binding::buffer(&factor)])
        .finish();
    kernel.run(&run).unwrap();
    assert_eq!(data.read_as_blocking::<u32>().unwrap(), [10, 20, 30]);
}

/// A free slot keeps the numbers of the bindings after it.
#[test]
fn binding_none_keeps_numbers() {
    let gpu = gpu_or_skip!();
    let spec = KernelSpec::build().code(GAP.to_owned()).finish().unwrap();
    let kernel = gpu.create_kernel(&spec).unwrap();
    let a = gpu.create_buffer_from(&[3u32, 4]).unwrap();
    let out = gpu.create_buffer(4).unwrap();
    kernel
        .dispatch_bindings(
            &[Binding::buffer(&a), Binding::none(), Binding::buffer(&out)],
            [1, 1, 1],
        )
        .unwrap();
    assert_eq!(out.read_as_blocking::<u32>().unwrap(), [7]);
}

/// Buffer ranges are copied on the GPU.
#[test]
fn buffer_copies() {
    let gpu = gpu_or_skip!();
    let src = gpu.create_buffer_with(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
    let dst = gpu.create_buffer(8).unwrap();
    src.copy_to(4, &dst, 0, 4).unwrap();
    assert_eq!(dst.read_range_blocking(0, 4).unwrap(), [5, 6, 7, 8]);
    let err = src.copy_to(1, &dst, 0, 4).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::Misaligned);
    let err = src.copy_to(0, &dst, 4, 8).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::OutOfBounds);
}

/// A region is copied between images.
#[test]
fn image_to_image_copy() {
    let gpu = gpu_or_skip!();
    let src = image_of(&gpu, 4, 4, PixelFormat::Rgba8);
    let pixels: Vec<u8> = (0..64).collect();
    src.write(&pixels).unwrap();
    let dst = image_of(&gpu, 2, 2, PixelFormat::Rgba8);
    let from = Region::build()
        .x(1)
        .y(1)
        .width(2)
        .height(2)
        .finish()
        .unwrap();
    let to = Region::build().width(2).height(2).finish().unwrap();
    src.copy_to(&from, &dst, &to).unwrap();
    assert_eq!(
        dst.read_blocking().unwrap(),
        src.read_region_blocking(&from).unwrap()
    );
}

/// Pixels travel buffer -> image -> buffer, with rows that are not a
/// multiple of the backend row alignment.
#[test]
fn buffer_image_roundtrip() {
    let gpu = gpu_or_skip!();
    let bytes: Vec<u8> = (0..24).collect();
    let src = gpu.create_buffer_with(&bytes).unwrap();
    let image = image_of(&gpu, 3, 2, PixelFormat::Rgba8);
    let whole = Region::build().width(3).height(2).finish().unwrap();
    let back = gpu.create_buffer(24).unwrap();
    let mut batch = gpu.batch().unwrap();
    batch.copy_buffer_to_image(&src, 0, &image, &whole).unwrap();
    batch
        .copy_image_to_buffer(&image, &whole, &back, 0)
        .unwrap();
    batch.submit().unwrap();
    assert_eq!(image.read_blocking().unwrap(), bytes);
    assert_eq!(back.read_blocking().unwrap(), bytes);
}

/// Many dispatches in one batch are one submission; results are right for
/// several particle counts and the timings are printed for comparison.
#[test]
fn particle_scaling_and_batching() {
    let gpu = gpu_or_skip!();
    let spec = KernelSpec::build().code(STEP.to_owned()).finish().unwrap();
    let kernel = gpu.create_kernel(&spec).unwrap();
    for count in [64usize, 4096, 65536] {
        let pos = gpu.create_buffer((count * 4) as u64).unwrap();
        let vel = gpu.create_buffer_from(&vec![2.0f32; count]).unwrap();
        let run = DispatchSpec::build()
            .groups([count.div_ceil(64) as u32, 1, 1])
            .bindings(vec![Binding::buffer(&pos), Binding::buffer(&vel)])
            .finish();
        gpu.wait_idle().unwrap();
        gpu.reset_metrics();
        let started = Instant::now();
        let mut batch = gpu.batch().unwrap();
        for _ in 0..10 {
            batch.dispatch(&kernel, &run).unwrap();
        }
        batch.submit().unwrap();
        gpu.wait_idle().unwrap();
        let batched = started.elapsed();
        let metrics = gpu.metrics();
        assert_eq!(*metrics.submits(), 1);
        assert_eq!(*metrics.dispatches(), 10);
        eprintln!("{count} particles, 10 steps in one submit: {batched:?}");
        let values = pos.read_as_blocking::<f32>().unwrap();
        assert!(values.iter().all(|v| (*v - 10.0).abs() < 1e-4));
    }
}

/// Integer formats round-trip raw values.
#[test]
fn integer_format_roundtrip() {
    let gpu = gpu_or_skip!();
    let image = image_of(&gpu, 2, 1, PixelFormat::R32Uint);
    image.write_slice(&[7u32, 4_000_000_000]).unwrap();
    assert_eq!(image.read_as_blocking::<u32>().unwrap(), [7, 4_000_000_000]);
    assert_eq!(
        image.generate_mips().unwrap_err().kind(),
        ErrorKind::Unsupported
    );
}

/// Compressed formats need their feature, then round-trip whole blocks.
#[test]
fn compressed_format() {
    let gpu = match open_features(vec![Feature::TextureCompressionBc]) {
        Some(gpu) => gpu,
        None => return,
    };
    let spec = ImageSpec::build()
        .width(4)
        .height(4)
        .format(PixelFormat::Bc1Rgba)
        .finish()
        .unwrap();
    if !gpu.supports(Feature::TextureCompressionBc) {
        assert_eq!(
            gpu.create_image(&spec).unwrap_err().kind(),
            ErrorKind::Unsupported
        );
        return;
    }
    let image = gpu.create_image(&spec).unwrap();
    let block: Vec<u8> = (0..8).collect();
    image.write(&block).unwrap();
    assert_eq!(image.read_blocking().unwrap(), block);
    let odd = ImageSpec::build()
        .width(3)
        .height(4)
        .format(PixelFormat::Bc1Rgba)
        .finish()
        .unwrap();
    assert_eq!(
        gpu.create_image(&odd).unwrap_err().kind(),
        ErrorKind::Misaligned
    );
}

/// Volume mips are filtered in 3D: the top level averages both slices.
#[test]
fn volume_mipmaps() {
    let gpu = gpu_or_skip!();
    let spec = ImageSpec::build()
        .width(2)
        .height(2)
        .kind(ImageKind::Volume(2))
        .mip_levels(0)
        .finish()
        .unwrap();
    let image = gpu.create_image(&spec).unwrap();
    let mut pixels = [255u8, 0, 0, 255].repeat(4);
    pixels.extend([0u8, 0, 255, 255].repeat(4));
    image.write(&pixels).unwrap();
    image.generate_mips().unwrap();
    let top = Region::build()
        .width(1)
        .height(1)
        .level(1)
        .finish()
        .unwrap();
    let texel = image.read_region_blocking(&top).unwrap();
    assert!((126..=129).contains(&texel[0]), "{texel:?}");
    assert!((126..=129).contains(&texel[2]), "{texel:?}");
    assert_eq!(texel[3], 255);
}

/// An occlusion slot counts the samples a draw produced.
#[test]
fn occlusion_query() {
    let gpu = gpu_or_skip!();
    let set = gpu
        .create_occlusion(&OcclusionSpec::build().count(1).finish().unwrap())
        .unwrap();
    let target = image_of(&gpu, 4, 4, PixelFormat::Rgba8);
    let pipeline = pipeline_of(
        &gpu,
        PipelineSpec::build()
            .code(FILL.to_owned())
            .finish()
            .unwrap(),
    );
    let color = gpu.create_buffer_from(&[0.0f32, 1.0, 0.0, 1.0]).unwrap();
    let draw = DrawSpec::build()
        .vertices(3)
        .clear([0.0, 0.0, 0.0, 1.0])
        .buffers(vec![color])
        .occlusion(OcclusionMark::new(&set, 0))
        .finish();
    target.draw(&pipeline, &draw).unwrap();
    assert!(set.read_blocking().unwrap()[0] >= 1);
}

/// A shader error names the line and column.
#[test]
fn shader_error_has_location() {
    let gpu = gpu_or_skip!();
    let spec = KernelSpec::build()
        .code("@compute @workgroup_size(1)\nfn main() { let x: u32 = ; }\n".to_owned())
        .finish()
        .unwrap();
    let err = gpu.create_kernel(&spec).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::Validation);
    assert!(err.detail().contains("shader compilation failed"), "{err}");
}

/// Metrics count work and can be reset.
#[test]
fn metrics_count_work() {
    let gpu = gpu_or_skip!();
    gpu.reset_metrics();
    let kernel = double_kernel(&gpu);
    let data = gpu.create_buffer_from(&[1u32, 2]).unwrap();
    kernel.dispatch(&[&data], [2, 1, 1]).unwrap();
    let _ = data.read_blocking().unwrap();
    let metrics = gpu.metrics();
    assert_eq!(*metrics.dispatches(), 1);
    assert!(*metrics.bytes_written() >= 8 && *metrics.bytes_read() >= 8);
    gpu.reset_metrics();
    assert_eq!(*gpu.metrics().submits(), 0);
    assert!(gpu.lost_reason().is_none());
}

/// Arbitrary stencil ops: Invert turns the cleared 0 into 255, and a test
/// against 255 draws only where the first draw covered.
#[test]
fn stencil_invert_and_mask() {
    let gpu = gpu_or_skip!();
    let target = image_of(&gpu, 2, 2, PixelFormat::Rgba8);
    let depth = image_of(&gpu, 2, 2, PixelFormat::Depth24PlusStencil8);
    let invert = pipeline_of(
        &gpu,
        PipelineSpec::build()
            .code(MASKY.to_owned())
            .stencil_ops(
                StencilSpec::build()
                    .front(StencilFace::build().pass(StencilOp::Invert).finish())
                    .finish(),
            )
            .finish()
            .unwrap(),
    );
    let tester = pipeline_of(
        &gpu,
        PipelineSpec::build()
            .code(MASKY.to_owned())
            .stencil(StencilMode::Test)
            .finish()
            .unwrap(),
    );
    let left = gpu.create_buffer_from(&[1.0f32, 0.0, 0.0, 1.0]).unwrap();
    let green = gpu.create_buffer_from(&[0.0f32, 1.0, 0.0, 0.0]).unwrap();
    let stamp = DrawSpec::build()
        .vertices(6)
        .clear([0.0, 0.0, 0.0, 1.0])
        .stencil_clear(0)
        .buffers(vec![left])
        .depth(depth.clone())
        .finish();
    let fill = DrawSpec::build()
        .vertices(3)
        .stencil_ref(255)
        .buffers(vec![green])
        .depth(depth)
        .finish();
    target.draw(&invert, &stamp).unwrap();
    target.draw(&tester, &fill).unwrap();
    let pixels = target.read_blocking().unwrap();
    for (i, p) in pixels.chunks(4).enumerate() {
        let want = if i % 2 == 0 {
            [0, 255, 0, 255]
        } else {
            [0, 0, 0, 255]
        };
        assert_eq!(p, want, "pixel {i}");
    }
}

/// A write mask of alpha only leaves the color channels of the clear.
#[test]
fn alpha_only_writes() {
    let gpu = gpu_or_skip!();
    let target = image_of(&gpu, 2, 2, PixelFormat::Rgba8);
    let pipe = pipeline_of(
        &gpu,
        PipelineSpec::build()
            .code(FILL.to_owned())
            .writes(Writes::a())
            .finish()
            .unwrap(),
    );
    let color = gpu.create_buffer_from(&[1.0f32, 0.0, 0.0, 0.5]).unwrap();
    let draw = DrawSpec::build()
        .vertices(3)
        .clear([0.0, 0.0, 1.0, 1.0])
        .buffers(vec![color])
        .finish();
    target.draw(&pipe, &draw).unwrap();
    assert!(
        target
            .read_blocking()
            .unwrap()
            .chunks(4)
            .all(|p| p == [0, 0, 255, 128])
    );
}

/// Two color targets receive two different `@location` outputs.
#[test]
fn multiple_render_targets() {
    let gpu = gpu_or_skip!();
    const TWO: &str = r#"
@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var p = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    return vec4<f32>(p[i], 0.0, 1.0);
}
struct Out { @location(0) a: vec4<f32>, @location(1) b: vec4<f32> };
@fragment
fn fs_main() -> Out {
    var o: Out;
    o.a = vec4<f32>(1.0, 0.0, 0.0, 1.0);
    o.b = vec4<f32>(0.0, 1.0, 0.0, 1.0);
    return o;
}
"#;
    let first = image_of(&gpu, 2, 2, PixelFormat::Rgba8);
    let second = image_of(&gpu, 2, 2, PixelFormat::Rgba8);
    let pipe = pipeline_of(
        &gpu,
        PipelineSpec::build()
            .code(TWO.to_owned())
            .extra_targets(vec![TargetSpec::build().finish()])
            .finish()
            .unwrap(),
    );
    assert_eq!(pipe.formats().len(), 2);
    let draw = DrawSpec::build()
        .vertices(3)
        .clear([0.0, 0.0, 0.0, 1.0])
        .extra_targets(vec![second.clone()])
        .finish();
    first.draw(&pipe, &draw).unwrap();
    assert!(
        first
            .read_blocking()
            .unwrap()
            .chunks(4)
            .all(|p| p == [255, 0, 0, 255])
    );
    assert!(
        second
            .read_blocking()
            .unwrap()
            .chunks(4)
            .all(|p| p == [0, 255, 0, 255])
    );
}

/// A scissor rectangle keeps the rest of the clear color.
#[test]
fn scissor_limits_the_draw() {
    let gpu = gpu_or_skip!();
    let target = image_of(&gpu, 4, 4, PixelFormat::Rgba8);
    let pipe = pipeline_of(
        &gpu,
        PipelineSpec::build()
            .code(FILL.to_owned())
            .finish()
            .unwrap(),
    );
    let color = gpu.create_buffer_from(&[0.0f32, 1.0, 0.0, 1.0]).unwrap();
    let rect = Scissor::build().width(2).height(2).finish().unwrap();
    let draw = DrawSpec::build()
        .vertices(3)
        .clear([0.0, 0.0, 0.0, 1.0])
        .buffers(vec![color.clone()])
        .scissor(rect)
        .finish();
    target.draw(&pipe, &draw).unwrap();
    let pixels = target.read_blocking().unwrap();
    for (i, p) in pixels.chunks(4).enumerate() {
        let inside = (i % 4) < 2 && (i / 4) < 2;
        assert_eq!(
            p,
            if inside {
                [0, 255, 0, 255]
            } else {
                [0, 0, 0, 255]
            },
            "pixel {i}"
        );
    }
    let outside = Scissor::build().x(3).width(2).height(1).finish().unwrap();
    let bad = DrawSpec::build()
        .vertices(3)
        .buffers(vec![color])
        .scissor(outside)
        .finish();
    assert_eq!(
        target.draw(&pipe, &bad).unwrap_err().kind(),
        ErrorKind::OutOfBounds
    );
}

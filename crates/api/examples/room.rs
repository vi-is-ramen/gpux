//! Quiet room: a photorealistic gpux showcase in one file.
//!
//! A progressive path tracer in a compute kernel accumulates radiance into a
//! storage buffer. A multiple-render-target pass splits it into HDR and a
//! bright pass, and a composite pass tonemaps, blooms and vignettes it onto
//! the canvas. The HUD is stamped into stencil with `Writes::none()` and
//! `StencilOp::Replace`, then painted through `StencilMode::Test` inside a
//! `Scissor` rectangle.
//!
//! Controls: Space toggles the camera flight, R restarts convergence,
//! Esc quits. Standing still converges to a clean image; moving restarts it.

use std::sync::Arc;
use std::time::Instant;

use gpux::{
    Binding, Buffer, Canvas, CanvasSpec, Compare, DrawSpec, ErrorKind, Filter, Gpu, GpuOptions,
    Image, ImageSpec, Kernel, KernelSpec, Pipeline, PipelineSpec, PixelFormat, Sampler,
    SamplerSpec, Scissor, StencilFace, StencilMode, StencilOp, StencilSpec, TargetSpec, Writes,
};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{ElementState, KeyEvent, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window as WinitWindow, WindowAttributes, WindowId};

/// Paths traced per pixel per frame.
const SPP: u32 = 2;

/// Path tracer. Params: 0 eye+aperture, 1 target+focus, 2 res+frame+spp,
/// 3 light center+intensity, 4 light u+exposure, 5 light v+reset,
/// 6 srgb+time+samples+motion.
const TRACE: &str = r#"
@group(0) @binding(0) var<storage, read> p: array<vec4<f32>, 7>;
@group(0) @binding(1) var<storage, read_write> accum: array<vec4<f32>>;

const PI: f32 = 3.14159265359;
var<private> seed: u32 = 0u;

fn hash(x: u32) -> u32 {
    var h = x;
    h = h ^ (h >> 16u); h = h * 0x7feb352du;
    h = h ^ (h >> 15u); h = h * 0x846ca68bu;
    return h ^ (h >> 16u);
}
fn rnd() -> f32 { seed = hash(seed); return f32(seed & 0x00ffffffu) / 16777216.0; }
fn rnd2() -> vec2<f32> { return vec2<f32>(rnd(), rnd()); }
fn unit() -> vec3<f32> {
    let z = rnd() * 2.0 - 1.0;
    let a = rnd() * 2.0 * PI;
    let r = sqrt(max(0.0, 1.0 - z * z));
    return vec3<f32>(r * cos(a), r * sin(a), z);
}
fn cosine(n: vec3<f32>) -> vec3<f32> { return normalize(n + unit() * 0.999); }

struct Hit { t: f32, id: i32, n: vec3<f32> };

fn sphere(ro: vec3<f32>, rd: vec3<f32>, c: vec3<f32>, r: f32) -> f32 {
    let oc = ro - c;
    let b = dot(oc, rd);
    let h = b * b - (dot(oc, oc) - r * r);
    if (h < 0.0) { return -1.0; }
    let s = sqrt(h);
    if (-b - s > 1e-3) { return -b - s; }
    if (-b + s > 1e-3) { return -b + s; }
    return -1.0;
}

fn room(ro: vec3<f32>, rd: vec3<f32>) -> f32 {
    let safe = select(rd, vec3<f32>(1e-6), abs(rd) < vec3<f32>(1e-6));
    let inv = 1.0 / safe;
    let a = (vec3<f32>(-3.0, 0.0, -3.0) - ro) * inv;
    let b = (vec3<f32>(3.0, 5.0, 3.0) - ro) * inv;
    let far = max(a, b);
    return min(min(far.x, far.y), far.z);
}

fn lamp(ro: vec3<f32>, rd: vec3<f32>) -> f32 {
    let u = p[4].xyz;
    let v = p[5].xyz;
    let n = normalize(cross(u, v));
    let d = dot(rd, n);
    if (abs(d) < 1e-6) { return -1.0; }
    let t = dot(p[3].xyz - ro, n) / d;
    if (t < 1e-3) { return -1.0; }
    let q = ro + rd * t - p[3].xyz;
    if (abs(dot(q, normalize(u))) > length(u)) { return -1.0; }
    if (abs(dot(q, normalize(v))) > length(v)) { return -1.0; }
    return t;
}

fn scene(ro: vec3<f32>, rd: vec3<f32>) -> Hit {
    var h: Hit;
    h.t = 1e30; h.id = -1; h.n = vec3<f32>(0.0);
    let tr = room(ro, rd);
    if (tr > 1e-3) {
        h.t = tr; h.id = 0;
        let q = ro + rd * tr;
        if (q.y < 1e-3) { h.n = vec3<f32>(0.0, 1.0, 0.0); }
        else if (q.y > 4.999) { h.n = vec3<f32>(0.0, -1.0, 0.0); }
        else if (q.x < -2.999) { h.n = vec3<f32>(1.0, 0.0, 0.0); }
        else if (q.x > 2.999) { h.n = vec3<f32>(-1.0, 0.0, 0.0); }
        else if (q.z < -2.999) { h.n = vec3<f32>(0.0, 0.0, 1.0); }
        else { h.n = vec3<f32>(0.0, 0.0, -1.0); }
    }
    var c = array<vec3<f32>, 3>(
        vec3<f32>(-1.15, 1.0, -0.6),
        vec3<f32>(1.20, 0.9, 0.7),
        vec3<f32>(0.10, 0.55, -1.9));
    var r = array<f32, 3>(1.0, 0.9, 0.55);
    for (var i = 0; i < 3; i = i + 1) {
        let t = sphere(ro, rd, c[i], r[i]);
        if (t > 0.0 && t < h.t) {
            h.t = t; h.id = i + 1; h.n = normalize(ro + rd * t - c[i]);
        }
    }
    let tl = lamp(ro, rd);
    if (tl > 0.0 && tl < h.t) {
        h.t = tl; h.id = 4; h.n = normalize(cross(p[4].xyz, p[5].xyz));
    }
    return h;
}

fn albedo(h: Hit, q: vec3<f32>) -> vec3<f32> {
    if (h.id == 0) {
        if (h.n.y > 0.5) {
            let k = i32(floor(q.x * 1.5)) + i32(floor(q.z * 1.5));
            let v = select(0.30, 0.62, k % 2 == 0);
            return vec3<f32>(v, v * 0.98, v * 0.95);
        }
        if (h.n.x > 0.5) { return vec3<f32>(0.60, 0.19, 0.17); }
        if (h.n.x < -0.5) { return vec3<f32>(0.19, 0.52, 0.23); }
        return vec3<f32>(0.72, 0.71, 0.69);
    }
    if (h.id == 3) { return vec3<f32>(0.78, 0.42, 0.32); }
    return vec3<f32>(0.95, 0.86, 0.66);
}

fn radiance(eye: vec3<f32>, dir: vec3<f32>) -> vec3<f32> {
    var ro = eye;
    var rd = dir;
    var acc = vec3<f32>(0.0);
    var tp = vec3<f32>(1.0);
    var specular = true;
    let emission = p[3].w * vec3<f32>(1.0, 0.95, 0.88);
    for (var b = 0; b < 6; b = b + 1) {
        let h = scene(ro, rd);
        if (h.id < 0) { break; }
        let q = ro + rd * h.t;
        if (h.id == 4) {
            if (specular) { acc = acc + tp * emission; }
            break;
        }
        if (h.id == 1) {
            // Dielectric glass with Schlick fresnel.
            let inside = dot(rd, h.n) > 0.0;
            let n = select(h.n, -h.n, inside);
            let eta = select(1.0 / 1.5, 1.5, inside);
            let ci = clamp(-dot(rd, n), 0.0, 1.0);
            let fres = 0.04 + 0.96 * pow(1.0 - ci, 5.0);
            if (eta * eta * (1.0 - ci * ci) > 1.0 || rnd() < fres) {
                rd = reflect(rd, n);
            } else {
                rd = refract(rd, n, eta);
            }
            ro = q + rd * 2e-3;
            specular = true;
            continue;
        }
        if (h.id == 2) {
            // Polished metal with a touch of roughness.
            rd = normalize(reflect(rd, h.n) + unit() * 0.05);
            if (dot(rd, h.n) <= 0.0) { break; }
            ro = q + h.n * 2e-3;
            tp = tp * albedo(h, q);
            specular = true;
            continue;
        }
        let alb = albedo(h, q);
        // Next-event estimation on the area light.
        let lp = p[3].xyz + p[4].xyz * (rnd() * 2.0 - 1.0) + p[5].xyz * (rnd() * 2.0 - 1.0);
        let ld = lp - q;
        let d2 = max(dot(ld, ld), 1e-4);
        let ldir = ld / sqrt(d2);
        let cs = dot(h.n, ldir);
        let cl = dot(-ldir, normalize(cross(p[4].xyz, p[5].xyz)));
        if (cs > 0.0 && cl > 0.0) {
            let sh = scene(q + h.n * 2e-3, ldir);
            var vis = 0.0;
            if (sh.id == 4) { vis = 1.0; }
            if (sh.id == 1) { vis = 0.55; } // glass leaks a little light
            if (vis > 0.0) {
                let area = 4.0 * length(p[4].xyz) * length(p[5].xyz);
                acc = acc + tp * alb / PI * emission * (vis * cs * cl * area / d2);
            }
        }
        tp = tp * alb;
        rd = cosine(h.n);
        ro = q + h.n * 2e-3;
        specular = false;
        if (b >= 3) {
            let survive = clamp(max(tp.x, max(tp.y, tp.z)), 0.05, 0.95);
            if (rnd() > survive) { break; }
            tp = tp / survive;
        }
    }
    return acc;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = vec2<u32>(p[2].xy);
    if (gid.x >= res.x || gid.y >= res.y) { return; }
    let idx = gid.y * res.x + gid.x;
    seed = hash(idx * 1973u + u32(p[2].z) * 9277u + 26699u);
    let eye = p[0].xyz;
    let f = normalize(p[1].xyz - eye);
    let r = normalize(cross(f, vec3<f32>(0.0, 1.0, 0.0)));
    let u = cross(r, f);
    let aspect = f32(res.x) / f32(res.y);
    let spp = u32(p[2].w);
    var sum = vec3<f32>(0.0);
    for (var s = 0u; s < spp; s = s + 1u) {
        let j = rnd2();
        let x = (f32(gid.x) + j.x) / f32(res.x) * 2.0 - 1.0;
        let y = 1.0 - (f32(gid.y) + j.y) / f32(res.y) * 2.0;
        var dir = normalize(f + r * (x * aspect * 0.42) + u * (y * 0.42));
        var o = eye;
        if (p[0].w > 0.0) {
            let focus = eye + dir * p[1].w;
            let a = rnd() * 2.0 * PI;
            let rad = sqrt(rnd()) * p[0].w;
            o = eye + (r * cos(a) + u * sin(a)) * rad;
            dir = normalize(focus - o);
        }
        sum = sum + radiance(o, dir);
    }
    var old = accum[idx];
    if (p[5].w > 0.5) { old = vec4<f32>(0.0); }
    let total = old.w + f32(spp);
    accum[idx] = vec4<f32>((old.xyz * old.w + sum) / total, total);
}
"#;

/// Multiple render targets: HDR to location 0, bright pass to location 1.
const SPLIT: &str = r#"
@group(0) @binding(0) var<storage, read> p: array<vec4<f32>, 7>;
@group(0) @binding(1) var<storage, read> accum: array<vec4<f32>>;
struct VsOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };
struct FsOut { @location(0) hdr: vec4<f32>, @location(1) bright: vec4<f32> };
@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> VsOut {
    var q = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    var o: VsOut;
    o.pos = vec4<f32>(q[i], 0.0, 1.0);
    o.uv = vec2<f32>(q[i].x * 0.5 + 0.5, 0.5 - q[i].y * 0.5);
    return o;
}
@fragment
fn fs_main(in: VsOut) -> FsOut {
    let res = vec2<u32>(p[2].xy);
    let px = min(vec2<u32>(in.uv * vec2<f32>(res)), res - vec2<u32>(1u));
    let c = accum[px.y * res.x + px.x].xyz;
    var o: FsOut;
    o.hdr = vec4<f32>(c, 1.0);
    o.bright = vec4<f32>(max(c - vec3<f32>(1.8), vec3<f32>(0.0)), 1.0);
    return o;
}
"#;

/// Composite: bloom, exposure, ACES, vignette, grain, optional gamma.
const COMPOSITE: &str = r#"
@group(0) @binding(0) var<storage, read> p: array<vec4<f32>, 7>;
@group(0) @binding(1) var hdr: texture_2d<f32>;
@group(0) @binding(2) var bloom: texture_2d<f32>;
@group(0) @binding(3) var samp: sampler;
struct VsOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> VsOut {
    var q = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    var o: VsOut;
    o.pos = vec4<f32>(q[i], 0.0, 1.0);
    o.uv = vec2<f32>(q[i].x * 0.5 + 0.5, 0.5 - q[i].y * 0.5);
    return o;
}
fn aces(x: vec3<f32>) -> vec3<f32> {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
}
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    var c = textureSample(hdr, samp, in.uv).rgb;
    let t = 1.6 / p[2].x;
    var b = vec3<f32>(0.0);
    for (var i = -2; i <= 2; i = i + 1) {
        for (var j = -2; j <= 2; j = j + 1) {
            let off = vec2<f32>(f32(i), f32(j)) * t * 3.0;
            b = b + textureSample(bloom, samp, in.uv + off).rgb;
        }
    }
    c = c + b / 25.0 * 0.35;
    c = aces(c * p[4].w);
    let d = in.uv - vec2<f32>(0.5);
    c = c * (1.0 - 0.55 * dot(d, d));
    let g = fract(sin(dot(in.uv * p[2].xy, vec2<f32>(12.9898, 78.233)) + p[6].y) * 43758.5453);
    c = c + (g - 0.5) * 0.006;
    if (p[6].x < 0.5) { c = pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2)); }
    return vec4<f32>(c, 1.0);
}
"#;

/// Fullscreen triangle whose color is discarded (`Writes::none()`).
const STAMP: &str = r#"
@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var q = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    return vec4<f32>(q[i], 0.0, 1.0);
}
@fragment
fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(0.0); }
"#;

/// HUD: convergence bar and a motion indicator, painted only where the
/// stencil stamp left its reference value.
const HUD: &str = r#"
@group(0) @binding(0) var<storage, read> p: array<vec4<f32>, 7>;
@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var q = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    return vec4<f32>(q[i], 0.0, 1.0);
}
fn rect(p: vec2<f32>, c: vec2<f32>, half: vec2<f32>) -> f32 {
    let d = abs(p - c) - half;
    let sd = length(max(d, vec2<f32>(0.0))) + min(max(d.x, d.y), 0.0);
    return 1.0 - smoothstep(0.0, 1.5, sd);
}
@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let origin = vec2<f32>(16.0, p[2].y - 72.0);
    let q = frag.xy - origin;
    var col = vec3<f32>(0.0);
    var a = 0.0;
    let panel = rect(q, vec2<f32>(160.0, 28.0), vec2<f32>(160.0, 28.0));
    col = mix(col, vec3<f32>(0.03, 0.03, 0.04), panel);
    a = max(a, panel * 0.72);
    let done = clamp(p[6].z / 2048.0, 0.0, 1.0);
    let track = rect(q, vec2<f32>(160.0, 34.0), vec2<f32>(140.0, 4.0));
    col = mix(col, vec3<f32>(0.16), track);
    a = max(a, track * 0.9);
    let bar = rect(q, vec2<f32>(20.0 + 140.0 * done, 34.0), vec2<f32>(140.0 * done, 3.0));
    col = mix(col, vec3<f32>(0.55, 0.80, 0.62), bar);
    a = max(a, bar);
    let moving = select(vec3<f32>(0.55, 0.80, 0.62), vec3<f32>(0.95, 0.65, 0.25), p[6].w > 0.5);
    let dot = rect(q, vec2<f32>(24.0, 16.0), vec2<f32>(4.0));
    col = mix(col, moving, dot);
    a = max(a, dot);
    return vec4<f32>(col, a);
}
"#;

/// Everything the demo owns.
struct Demo {
    /// GPU connection.
    gpu: Gpu,
    /// The window.
    window: Arc<WinitWindow>,
    /// Window canvas.
    canvas: Canvas,
    /// Spec kept for surface-loss recovery.
    spec: CanvasSpec,
    /// Path tracer.
    trace: Kernel,
    /// HDR + bright split (two color targets).
    split: Pipeline,
    /// Tonemap and bloom to the canvas.
    composite: Pipeline,
    /// Stencil stamp, no color writes.
    stamp: Pipeline,
    /// HUD, stencil-tested.
    hud: Pipeline,
    /// Linear sampler of the composite.
    sampler: Sampler,
    /// Frame parameters (7 vec4).
    params: Buffer,
    /// Running mean of radiance, one vec4 per pixel.
    accum: Buffer,
    /// HDR target.
    hdr: Image,
    /// Bright-pass target.
    bright: Image,
    /// Depth/stencil attachment of the HUD passes.
    depth: Image,
    /// Window size.
    w: u32,
    h: u32,
    /// Frame counter (seeds the tracer).
    frame: u32,
    /// Samples accumulated per pixel.
    samples: f32,
    /// Whether the camera flies.
    motion: bool,
    /// Start and previous frame times.
    start: Instant,
    last: Instant,
}

impl Demo {
    /// Opens a GPU compatible with the window and builds the scene.
    fn new(window: Arc<WinitWindow>) -> gpux::Result<Demo> {
        let size = window.inner_size();
        let (w, h) = (size.width.max(1), size.height.max(1));
        let spec = CanvasSpec::build()
            .window_of(window.clone())
            .size((w, h))
            .finish()
            .expect("window and size provided");
        let (gpu, canvas) = Canvas::open_blocking(GpuOptions::build().finish(), &spec)?;
        println!("tracing on {}", gpu.info().name());

        let trace = gpu.create_kernel(
            &KernelSpec::build()
                .code(TRACE.to_owned())
                .label("quiet-room-trace".to_owned())
                .finish()
                .expect("code provided"),
        )?;
        let split = gpu.create_pipeline(
            &PipelineSpec::build()
                .code(SPLIT.to_owned())
                .format(PixelFormat::Rgba16Float)
                .extra_targets(vec![
                    TargetSpec::build()
                        .format(PixelFormat::Rgba16Float)
                        .finish(),
                ])
                .finish()
                .expect("code provided"),
        )?;
        let composite = gpu.create_pipeline(
            &PipelineSpec::build()
                .code(COMPOSITE.to_owned())
                .format(canvas.format())
                .samples(canvas.samples())
                .finish()
                .expect("code provided"),
        )?;
        let stamp = gpu.create_pipeline(
            &PipelineSpec::build()
                .code(STAMP.to_owned())
                .format(canvas.format())
                .samples(canvas.samples())
                .writes(Writes::none())
                .stencil_ops(
                    StencilSpec::build()
                        .front(
                            StencilFace::build()
                                .compare(Compare::Always)
                                .pass(StencilOp::Replace)
                                .finish(),
                        )
                        .finish(),
                )
                .finish()
                .expect("code provided"),
        )?;
        let hud = gpu.create_pipeline(
            &PipelineSpec::build()
                .code(HUD.to_owned())
                .format(canvas.format())
                .samples(canvas.samples())
                .blend(gpux::Blend::Alpha)
                .stencil(StencilMode::Test)
                .finish()
                .expect("code provided"),
        )?;
        let sampler = gpu.create_sampler(&SamplerSpec::build().filter(Filter::Linear).finish())?;
        let params = gpu.create_buffer_from(&[0.0f32; 28])?;
        let (accum, hdr, bright, depth) = Self::targets(&gpu, w, h)?;
        Ok(Demo {
            gpu,
            window,
            canvas,
            spec,
            trace,
            split,
            composite,
            stamp,
            hud,
            sampler,
            params,
            accum,
            hdr,
            bright,
            depth,
            w,
            h,
            frame: 0,
            samples: 0.0,
            motion: true,
            start: Instant::now(),
            last: Instant::now(),
        })
    }

    /// Per-resolution resources.
    fn targets(gpu: &Gpu, w: u32, h: u32) -> gpux::Result<(Buffer, Image, Image, Image)> {
        let accum = gpu.create_buffer(u64::from(w) * u64::from(h) * 16)?;
        let make = |format: PixelFormat| {
            gpu.create_image(
                &ImageSpec::build()
                    .width(w)
                    .height(h)
                    .format(format)
                    .finish()
                    .expect("size provided"),
            )
        };
        Ok((
            accum,
            make(PixelFormat::Rgba16Float)?,
            make(PixelFormat::Rgba16Float)?,
            make(PixelFormat::Depth24PlusStencil8)?,
        ))
    }

    /// Resizes and restarts convergence.
    fn resize(&mut self, w: u32, h: u32) -> gpux::Result<()> {
        self.canvas.resize(w, h)?;
        if w > 0 && h > 0 && (w, h) != (self.w, self.h) {
            self.w = w;
            self.h = h;
            let (accum, hdr, bright, depth) = Self::targets(&self.gpu, w, h)?;
            self.accum = accum;
            self.hdr = hdr;
            self.bright = bright;
            self.depth = depth;
            self.samples = 0.0;
        }
        Ok(())
    }

    /// One traced and presented frame.
    fn frame(&mut self) -> gpux::Result<()> {
        let now = Instant::now();
        let dt = now.duration_since(self.last).as_secs_f32().min(0.1);
        self.last = now;
        let time = self.start.elapsed().as_secs_f32();
        let angle = if self.motion { time * 0.12 } else { 0.9 };
        let eye = [angle.sin() * 2.75, 2.25, angle.cos() * 2.75];
        let target = [0.0, 1.05, -0.2];
        let focus = 3.3;
        let reset = self.motion || self.samples == 0.0;
        self.samples = if reset {
            SPP as f32
        } else {
            self.samples + SPP as f32
        };
        self.frame = self.frame.wrapping_add(1);
        let _ = dt;

        let mut p = [0.0f32; 28];
        p[0..4].copy_from_slice(&[eye[0], eye[1], eye[2], 0.022]);
        p[4..8].copy_from_slice(&[target[0], target[1], target[2], focus]);
        p[8..12].copy_from_slice(&[self.w as f32, self.h as f32, self.frame as f32, SPP as f32]);
        p[12..16].copy_from_slice(&[0.0, 4.97, -0.2, 22.0]);
        p[16..20].copy_from_slice(&[1.1, 0.0, 0.0, 1.05]);
        p[20..24].copy_from_slice(&[0.0, 0.0, 0.7, f32::from(reset)]);
        p[24..28].copy_from_slice(&[
            f32::from(self.canvas.format().is_srgb()),
            time,
            self.samples,
            f32::from(self.motion),
        ]);
        self.params.write_slice(0, &p)?;

        self.trace.dispatch_bindings(
            &[Binding::buffer(&self.params), Binding::buffer(&self.accum)],
            [self.w.div_ceil(8), self.h.div_ceil(8), 1],
        )?;

        // Two color targets in one pass.
        let split = DrawSpec::build()
            .vertices(3)
            .clear([0.0, 0.0, 0.0, 1.0])
            .buffers(vec![self.params.clone(), self.accum.clone()])
            .extra_targets(vec![self.bright.clone()])
            .finish();
        self.hdr.draw(&self.split, &split)?;

        let Some(mut frame) = self.canvas.next_frame()? else {
            return Ok(());
        };
        let composite = DrawSpec::build()
            .vertices(3)
            .clear([0.0, 0.0, 0.0, 1.0])
            .buffers(vec![self.params.clone()])
            .bindings(vec![
                Binding::image(&self.hdr),
                Binding::image(&self.bright),
                Binding::sampler(&self.sampler),
            ])
            .finish();
        frame.draw(&self.composite, &composite)?;

        if self.h > 96 && self.w > 352 {
            let panel = Scissor::build()
                .x(16)
                .y(self.h - 72)
                .width(320)
                .height(56)
                .finish()
                .expect("size provided");
            let stamp = DrawSpec::build()
                .vertices(3)
                .stencil_ref(1)
                .stencil_clear(0)
                .depth_clear(1.0)
                .depth(self.depth.clone())
                .scissor(panel)
                .finish();
            frame.draw(&self.stamp, &stamp)?;
            let hud = DrawSpec::build()
                .vertices(3)
                .stencil_ref(1)
                .buffers(vec![self.params.clone()])
                .depth(self.depth.clone())
                .scissor(panel)
                .finish();
            frame.draw(&self.hud, &hud)?;
        }
        frame.present()
    }

    /// Rebuilds the canvas after surface loss.
    fn recreate(&mut self) -> gpux::Result<()> {
        let (w, h) = self.canvas.size();
        let canvas = self.gpu.create_canvas(&self.spec.with_size((w, h)))?;
        if canvas.format() != self.canvas.format() {
            self.composite = self.gpu.create_pipeline(
                &PipelineSpec::build()
                    .code(COMPOSITE.to_owned())
                    .format(canvas.format())
                    .samples(canvas.samples())
                    .finish()
                    .expect("code provided"),
            )?;
        }
        self.canvas = canvas;
        self.resize(w, h)
    }
}

/// Winit glue.
struct App {
    /// The demo once the window exists.
    demo: Option<Demo>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.demo.is_some() {
            return;
        }
        let attrs = WindowAttributes::default()
            .with_title("gpux :: quiet room")
            .with_inner_size(PhysicalSize::new(960u32, 600u32));
        let Ok(window) = el.create_window(attrs) else {
            el.exit();
            return;
        };
        let window = Arc::new(window);
        match Demo::new(window.clone()) {
            Ok(demo) => {
                self.demo = Some(demo);
                window.request_redraw();
            }
            Err(e) => {
                eprintln!("cannot start: {e}");
                el.exit();
            }
        }
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _: WindowId, ev: WindowEvent) {
        let Some(d) = self.demo.as_mut() else { return };
        match ev {
            WindowEvent::CloseRequested => el.exit(),
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        state: ElementState::Pressed,
                        physical_key,
                        ..
                    },
                ..
            } => match physical_key {
                PhysicalKey::Code(KeyCode::Escape) => el.exit(),
                PhysicalKey::Code(KeyCode::Space) => {
                    d.motion = !d.motion;
                    d.samples = 0.0;
                }
                PhysicalKey::Code(KeyCode::KeyR) => d.samples = 0.0,
                _ => {}
            },
            WindowEvent::Resized(s) => {
                let _ = d.resize(s.width, s.height);
            }
            WindowEvent::RedrawRequested => {
                if let Err(e) = d.frame() {
                    match e.kind() {
                        ErrorKind::SurfaceLost => {
                            if let Err(e) = d.recreate() {
                                eprintln!("{e}");
                                el.exit();
                            }
                        }
                        ErrorKind::DeviceLost => {
                            eprintln!("device lost: {e}");
                            el.exit();
                        }
                        _ => eprintln!("{e}"),
                    }
                }
                d.window.request_redraw();
            }
            _ => {}
        }
    }
}

fn main() {
    let mut app = App { demo: None };
    EventLoop::new()
        .expect("event loop")
        .run_app(&mut app)
        .expect("run_app");
}

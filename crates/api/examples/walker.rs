//! Tiny first-person 3D walker: gpux + winit, single file.
//!
//! Triangle version: the ground, walls and pillars are real meshes drawn
//! with a depth buffer. The material textures are generated algorithmically
//! on the CPU, uploaded with full mip chains and sampled with a repeating
//! anisotropic sampler.
//!
//! Controls: WASD move (Shift = run), Left/Right turn, Up/Down look.

use std::collections::HashSet;
use std::sync::Arc;
use std::time::Instant;

use gpux::{
    Binding, Buffer, Canvas, CanvasSpec, DrawSpec, ErrorKind, Filter, Gpu, GpuOptions, Image,
    ImageSpec, Pipeline, PipelineSpec, PixelFormat, Pod, Sampler, SamplerSpec, Wrap,
};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{ElementState, KeyEvent, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window as WinitWindow, WindowAttributes, WindowId};

const ARENA: f32 = 22.0; // half-size of the play area
const WALL_H: f32 = 4.0;
const EYE: f32 = 1.7;
const FOV: f32 = 72.0f32.to_radians();
const SKY: [f64; 4] = [0.55, 0.68, 0.85, 1.0];
const TEX: u32 = 128; // size of every generated texture

/// One mesh vertex. The three padding words mirror the WGSL storage layout
/// of `Vertex` (vec3 has alignment 16), so the buffers match byte for byte.
#[repr(C)]
#[derive(Clone, Copy, Pod)]
struct Vertex {
    /// World position.
    pos: [f32; 3],
    /// Padding after `pos`.
    _p0: f32,
    /// Unit normal.
    nrm: [f32; 3],
    /// Padding after `nrm`.
    _p1: f32,
    /// Texture coordinates.
    uv: [f32; 2],
    /// Material id (selects the texture).
    mid: f32,
    /// Trailing padding.
    _p2: f32,
}

/// Mesh + camera shader. Bindings: 0 camera, 1 vertices, 2..6 the five
/// material textures, 7 the sampler.
const SHADER: &str = r#"
struct Vertex {
    pos: vec3<f32>,
    nrm: vec3<f32>,
    uv: vec2<f32>,
    mid: f32
};

// cam[0..4] = view-projection columns, cam[4].xyz = eye position.
@group(0) @binding(0) var<storage, read> cam: array<vec4<f32>, 5>;
@group(0) @binding(1) var<storage, read> verts: array<Vertex>;
@group(0) @binding(2) var tex_grass: texture_2d<f32>;
@group(0) @binding(3) var tex_brick: texture_2d<f32>;
@group(0) @binding(4) var tex_checker: texture_2d<f32>;
@group(0) @binding(5) var tex_stone: texture_2d<f32>;
@group(0) @binding(6) var tex_energy: texture_2d<f32>;
@group(0) @binding(7) var samp: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) nrm: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) mid: f32
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
    let vp: mat4x4<f32> = mat4x4<f32>(cam[0], cam[1], cam[2], cam[3]);
    let v: Vertex = verts[vi];
    var out: VsOut;
    out.pos = vp * vec4<f32>(v.pos, 1.0);
    out.world = v.pos;
    out.nrm = v.nrm;
    out.uv = v.uv;
    out.mid = v.mid;
    return out;
}

@fragment
fn fs_main(fin: VsOut) -> @location(0) vec4<f32> {
    let mid: i32 = i32(fin.mid + 0.5);
    var col: vec3<f32> = vec3<f32>(1.0, 0.0, 1.0);
    if mid == 0 {
        col = textureSample(tex_grass, samp, fin.uv).rgb;
    }
    if mid == 1 {
        col = textureSample(tex_brick, samp, fin.uv).rgb;
    }
    if mid == 2 {
        col = textureSample(tex_checker, samp, fin.uv).rgb;
    }
    if mid == 3 {
        col = textureSample(tex_stone, samp, fin.uv).rgb;
    }
    if mid == 4 {
        col = textureSample(tex_energy, samp, fin.uv).rgb;
    }
    let sun: vec3<f32> = normalize(vec3<f32>(-0.5, 0.9, 0.35));
    let diff: f32 = max(dot(fin.nrm, sun), 0.0);
    var light: f32 = 0.35 + 0.75 * diff;
    if mid == 4 {
        light = max(light, 0.9);
    }
    col = col * light;
    let dist: f32 = length(fin.world - cam[4].xyz);
    let fog: f32 = smoothstep(30.0, 90.0, dist);
    let sky: vec3<f32> = vec3<f32>(0.55, 0.68, 0.85);
    return vec4<f32>(mix(col, sky, fog), 1.0);
}
"#;

/// Integer lattice hash in [0, 1]; coordinates wrap with the given periods,
/// which makes every texture built from it tile seamlessly.
fn hash2(ix: i32, iy: i32, px: i32, py: i32) -> f32 {
    let x = ix.rem_euclid(px) as u32;
    let y = iy.rem_euclid(py) as u32;
    let mut h = x.wrapping_mul(374_761_393) ^ y.wrapping_mul(668_265_263);
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^= h >> 16;
    (h & 0x00FF_FFFF) as f32 / 16_777_215.0
}

/// Tileable value noise: `cells` lattice cells across one texture repeat.
fn vnoise(u: f32, v: f32, cells: i32) -> f32 {
    let x = u * cells as f32;
    let y = v * cells as f32;
    let xi = x.floor() as i32;
    let yi = y.floor() as i32;
    let fx = x - x.floor();
    let fy = y - y.floor();
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let a = hash2(xi, yi, cells, cells);
    let b = hash2(xi + 1, yi, cells, cells);
    let c = hash2(xi, yi + 1, cells, cells);
    let d = hash2(xi + 1, yi + 1, cells, cells);
    let ab = a + (b - a) * ux;
    let cd = c + (d - c) * ux;
    ab + (cd - ab) * uy
}

/// Hermite smoothstep (works with e0 > e1 as an inverted ramp).
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Appends one clamped opaque RGBA pixel.
fn push_rgba(px: &mut Vec<u8>, r: f32, g: f32, b: f32) {
    px.push((r.clamp(0.0, 1.0) * 255.0) as u8);
    px.push((g.clamp(0.0, 1.0) * 255.0) as u8);
    px.push((b.clamp(0.0, 1.0) * 255.0) as u8);
    px.push(255);
}

/// Material 0: grass with dirt patches.
fn tex_grass() -> Vec<u8> {
    let mut px = Vec::with_capacity((TEX * TEX * 4) as usize);
    for y in 0..TEX {
        for x in 0..TEX {
            let u = x as f32 / TEX as f32;
            let v = y as f32 / TEX as f32;
            let n = vnoise(u, v, 4) * 0.5 + vnoise(u, v, 16) * 0.3 + vnoise(u, v, 64) * 0.2;
            let mut r = 0.16 + 0.18 * n;
            let mut g = 0.34 + 0.21 * n;
            let mut b = 0.10 + 0.08 * n;
            let patch = vnoise(u + 0.37, v + 0.71, 3);
            if patch > 0.68 {
                let t = ((patch - 0.68) * 2.5).min(1.0);
                r += (0.42 - r) * t;
                g += (0.34 - g) * t;
                b += (0.20 - b) * t;
            }
            push_rgba(&mut px, r, g, b);
        }
    }
    px
}

/// Material 1: running-bond bricks with mortar.
fn tex_brick() -> Vec<u8> {
    let mut px = Vec::with_capacity((TEX * TEX * 4) as usize);
    for y in 0..TEX {
        for x in 0..TEX {
            let u = x as f32 / TEX as f32;
            let v = y as f32 / TEX as f32;
            let row = (v * 8.0).floor() as i32;
            let shift = if row % 2 == 1 { 0.5 } else { 0.0 };
            let bx = u * 4.0 + shift;
            let col = bx.floor() as i32;
            let fx = bx - bx.floor();
            let fy = v * 8.0 - (v * 8.0).floor();
            if fx < 0.07 || fx > 0.93 || fy < 0.12 || fy > 0.88 {
                let g = 0.45 + 0.15 * vnoise(u, v, 32);
                push_rgba(&mut px, g * 0.98, g * 0.95, g * 0.90);
            } else {
                let tint = 0.70 + 0.50 * hash2(col, row, 4, 8);
                let grain = 0.90 + 0.20 * vnoise(u, v, 48);
                push_rgba(
                    &mut px,
                    0.62 * tint * grain,
                    0.30 * tint * grain,
                    0.24 * tint * grain,
                );
            }
        }
    }
    px
}

/// Material 2: checkerboard with a grain of noise.
fn tex_checker() -> Vec<u8> {
    let mut px = Vec::with_capacity((TEX * TEX * 4) as usize);
    for y in 0..TEX {
        for x in 0..TEX {
            let u = x as f32 / TEX as f32;
            let v = y as f32 / TEX as f32;
            let cx = (u * 8.0).floor() as i32;
            let cy = (v * 8.0).floor() as i32;
            let light = (cx + cy).rem_euclid(2) == 0;
            let base = if light { 0.82 } else { 0.15 };
            let c = base * (0.92 + 0.16 * vnoise(u, v, 32));
            push_rgba(&mut px, c, c, c * 1.04);
        }
    }
    px
}

/// Material 3: banded sandstone.
fn tex_stone() -> Vec<u8> {
    let mut px = Vec::with_capacity((TEX * TEX * 4) as usize);
    for y in 0..TEX {
        for x in 0..TEX {
            let u = x as f32 / TEX as f32;
            let v = y as f32 / TEX as f32;
            let warp = vnoise(u, v, 8);
            let band = (std::f32::consts::TAU * (v * 3.0 + warp * 0.20)).sin() * 0.5 + 0.5;
            let grain = 0.85 + 0.30 * vnoise(u, v, 32);
            let r = (0.48 + (0.72 - 0.48) * band) * grain;
            let g = (0.38 + (0.60 - 0.38) * band) * grain;
            let b = (0.27 + (0.42 - 0.27) * band) * grain;
            push_rgba(&mut px, r, g, b);
        }
    }
    px
}

/// Material 4: glowing energy stripes.
fn tex_energy() -> Vec<u8> {
    let mut px = Vec::with_capacity((TEX * TEX * 4) as usize);
    for y in 0..TEX {
        for x in 0..TEX {
            let u = x as f32 / TEX as f32;
            let v = y as f32 / TEX as f32;
            let stripe = v * 6.0 - (v * 6.0).floor();
            let glow = smoothstep(0.42, 0.10, (stripe - 0.5).abs());
            let shimmer = 0.75 + 0.25 * vnoise(u, v, 8);
            let e = glow * shimmer;
            push_rgba(&mut px, 0.03 + 0.10 * e, 0.10 + 0.85 * e, 0.13 + 0.95 * e);
        }
    }
    px
}

/// Small deterministic RNG for the scene layout.
struct Rng(u32);

impl Rng {
    /// Next pseudo-random value in [0, 1).
    fn f(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 9) as f32 / 8_388_608.0
    }
}

/// Pushes one quad (two triangles, counter-clockwise) into the mesh.
fn push_quad(
    v: &mut Vec<Vertex>,
    corners: [[f32; 3]; 4],
    uvs: [[f32; 2]; 4],
    nrm: [f32; 3],
    mid: f32,
) {
    for i in [0usize, 1, 2, 0, 2, 3] {
        v.push(Vertex {
            pos: corners[i],
            _p0: 0.0,
            nrm,
            _p1: 0.0,
            uv: uvs[i],
            mid,
            _p2: 0.0,
        });
    }
}

/// Pushes a box without its bottom face; `uv` scales world units to
/// texture repeats.
fn push_box(v: &mut Vec<Vertex>, min: [f32; 3], max: [f32; 3], mid: f32, uv: f32) {
    let (x0, y0, z0) = (min[0], min[1], min[2]);
    let (x1, y1, z1) = (max[0], max[1], max[2]);
    let s = |c: f32| c * uv;
    // +X
    push_quad(
        v,
        [[x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1]],
        [
            [s(z1), s(y0)],
            [s(z0), s(y0)],
            [s(z0), s(y1)],
            [s(z1), s(y1)],
        ],
        [1.0, 0.0, 0.0],
        mid,
    );
    // -X
    push_quad(
        v,
        [[x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]],
        [
            [s(z0), s(y0)],
            [s(z1), s(y0)],
            [s(z1), s(y1)],
            [s(z0), s(y1)],
        ],
        [-1.0, 0.0, 0.0],
        mid,
    );
    // +Y (top)
    push_quad(
        v,
        [[x0, y1, z0], [x0, y1, z1], [x1, y1, z1], [x1, y1, z0]],
        [
            [s(x0), s(z0)],
            [s(x0), s(z1)],
            [s(x1), s(z1)],
            [s(x1), s(z0)],
        ],
        [0.0, 1.0, 0.0],
        mid,
    );
    // +Z
    push_quad(
        v,
        [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]],
        [
            [s(x0), s(y0)],
            [s(x1), s(y0)],
            [s(x1), s(y1)],
            [s(x0), s(y1)],
        ],
        [0.0, 0.0, 1.0],
        mid,
    );
    // -Z
    push_quad(
        v,
        [[x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0]],
        [
            [s(x1), s(y0)],
            [s(x0), s(y0)],
            [s(x0), s(y1)],
            [s(x1), s(y1)],
        ],
        [0.0, 0.0, -1.0],
        mid,
    );
}

/// The whole static scene: ground, walls, an obelisk and pseudo-random pillars.
fn scene_mesh() -> Vec<Vertex> {
    let a = ARENA;
    let t = 0.6;
    let mut v = Vec::new();
    // Ground (material 0): one quad, grass tile every 4 meters.
    let g = 0.25;
    push_quad(
        &mut v,
        [[-a, 0.0, -a], [-a, 0.0, a], [a, 0.0, a], [a, 0.0, -a]],
        [
            [-a * g, -a * g],
            [-a * g, a * g],
            [a * g, a * g],
            [a * g, -a * g],
        ],
        [0.0, 1.0, 0.0],
        0.0,
    );
    // Perimeter walls (material 1, brick).
    push_box(&mut v, [-a, 0.0, a], [a, WALL_H, a + t], 1.0, 0.5);
    push_box(&mut v, [-a, 0.0, -a - t], [a, WALL_H, -a], 1.0, 0.5);
    push_box(&mut v, [a, 0.0, -a - t], [a + t, WALL_H, a + t], 1.0, 0.5);
    push_box(&mut v, [-a - t, 0.0, -a - t], [-a, WALL_H, a + t], 1.0, 0.5);
    // Landmark obelisk ahead of the spawn point (material 4, energy).
    push_box(&mut v, [-0.7, 0.0, -13.7], [0.7, 6.5, -12.3], 4.0, 0.5);
    // Pillars, alternating checker (2) and sandstone (3).
    let mut rng = Rng(0x9E37_79B9);
    for i in 0..16 {
        let mut x = (rng.f() * 2.0 - 1.0) * (a - 4.0);
        let mut z = (rng.f() * 2.0 - 1.0) * (a - 4.0);
        if x * x + z * z < 25.0 {
            x += 8.0;
            z -= 6.0; // keep the spawn point clear
        }
        let w = 0.7 + rng.f() * 1.5;
        let d = 0.7 + rng.f() * 1.5;
        let h = 1.4 + rng.f() * 4.2;
        let mid = if i % 2 == 0 { 2.0 } else { 3.0 };
        push_box(
            &mut v,
            [x - w / 2.0, 0.0, z - d / 2.0],
            [x + w / 2.0, h, z + d / 2.0],
            mid,
            0.5,
        );
    }
    v
}

/// Camera basis from yaw/pitch. Forward, right, up (all unit, orthogonal).
fn basis(yaw: f32, pitch: f32) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let (sy, cy) = yaw.sin_cos();
    let (sp, cp) = pitch.sin_cos();
    let f = [sy * cp, sp, cy * cp];
    let r = [-cy, 0.0, sy];
    let u = [-sy * sp, cp, -cy * sp];
    (f, r, u)
}

/// Column-major 4x4 multiply: out = a * b.
fn mat4_mul(a: &[f32; 16], b: &[f32; 16]) -> [f32; 16] {
    let mut out = [0.0f32; 16];
    for c in 0..4 {
        for r in 0..4 {
            let mut s = 0.0;
            for k in 0..4 {
                s += a[k * 4 + r] * b[c * 4 + k];
            }
            out[c * 4 + r] = s;
        }
    }
    out
}

/// View matrix for the given eye and camera basis (column-major).
fn view_matrix(eye: [f32; 3], r: [f32; 3], u: [f32; 3], f: [f32; 3]) -> [f32; 16] {
    let dot = |v: [f32; 3]| v[0] * eye[0] + v[1] * eye[1] + v[2] * eye[2];
    [
        r[0],
        u[0],
        -f[0],
        0.0,
        r[1],
        u[1],
        -f[1],
        0.0,
        r[2],
        u[2],
        -f[2],
        0.0,
        -dot(r),
        -dot(u),
        dot(f),
        1.0,
    ]
}

/// Perspective projection, depth in [0, 1] (column-major).
fn proj_matrix(fovy: f32, aspect: f32, near: f32, far: f32) -> [f32; 16] {
    let f = 1.0 / (fovy * 0.5).tan();
    [
        f / aspect,
        0.0,
        0.0,
        0.0,
        0.0,
        f,
        0.0,
        0.0,
        0.0,
        0.0,
        far / (near - far),
        -1.0,
        0.0,
        0.0,
        near * far / (near - far),
        0.0,
    ]
}

/// Creates a depth image matching the given size.
fn make_depth(gpu: &Gpu, w: u32, h: u32) -> gpux::Result<Image> {
    let spec = ImageSpec::build()
        .width(w)
        .height(h)
        .format(PixelFormat::Depth32Float)
        .finish()
        .expect("size provided");
    gpu.create_image(&spec)
}

struct World {
    /// GPU connection.
    gpu: Gpu,
    /// The window being drawn to.
    window: Arc<WinitWindow>,
    /// Window canvas.
    canvas: Canvas,
    /// Textured, depth-tested render pipeline.
    pipeline: Pipeline,
    /// Sampler shared by all material textures.
    sampler: Sampler,
    /// Material textures: grass, brick, checker, stone, energy.
    images: Vec<Image>,
    /// Per-frame camera buffer (view-projection + eye).
    cam_buf: Buffer,
    /// Static mesh of the scene.
    vert_buf: Buffer,
    /// Number of vertices in the mesh.
    nverts: u32,
    /// Depth attachment, recreated on resize.
    depth: Image,
    /// Player position (x, z).
    pos: (f32, f32),
    /// View angles.
    yaw: f32,
    pitch: f32,
    /// Currently held keys.
    keys: HashSet<KeyCode>,
    /// Window size in pixels.
    w: u32,
    h: u32,
    /// Last frame time.
    last: Instant,
}

impl World {
    /// Opens a GPU compatible with the window and sets the world up.
    fn new(window: Arc<WinitWindow>) -> gpux::Result<World> {
        let size = window.inner_size();
        let (w, h) = (size.width.max(1), size.height.max(1));
        let canvas_spec = CanvasSpec::build()
            .window_of(window.clone())
            .size((w, h))
            .finish()
            .expect("window and size provided");
        let (gpu, canvas) = Canvas::open_blocking(GpuOptions::build().finish(), &canvas_spec)?;
        println!("running on {}", gpu.info().name());
        let pspec = PipelineSpec::build()
            .code(SHADER.to_owned())
            .format(canvas.format())
            .samples(canvas.samples())
            .depth(true)
            .label("walker".to_owned())
            .finish()
            .expect("code provided");
        let pipeline = gpu.create_pipeline(&pspec)?;
        let sampler = gpu.create_sampler(
            &SamplerSpec::build()
                .filter(Filter::Linear)
                .mipmap(Filter::Linear)
                .wrap(Wrap::Repeat)
                .anisotropy(4)
                .finish(),
        )?;
        // Algorithmic textures: generate on the CPU, then build mip chains.
        let pixels = [
            tex_grass(),
            tex_brick(),
            tex_checker(),
            tex_stone(),
            tex_energy(),
        ];
        let mut images = Vec::new();
        for data in &pixels {
            let spec = ImageSpec::build()
                .width(TEX)
                .height(TEX)
                .format(PixelFormat::Rgba8)
                .mip_levels(0) // full chain down to one pixel
                .finish()
                .expect("size provided");
            let image = gpu.create_image(&spec)?;
            image.write(data)?;
            image.generate_mips()?;
            images.push(image);
        }
        let mesh = scene_mesh();
        let nverts = mesh.len() as u32;
        let vert_buf = gpu.create_buffer_from(&mesh)?;
        let cam_buf = gpu.create_buffer_from(&[0.0f32; 20])?;
        let depth = make_depth(&gpu, w, h)?;
        Ok(World {
            gpu,
            window,
            canvas,
            pipeline,
            sampler,
            images,
            cam_buf,
            vert_buf,
            nverts,
            depth,
            pos: (0.0, 0.0),
            yaw: 0.0,
            pitch: 0.0,
            keys: HashSet::new(),
            w,
            h,
            last: Instant::now(),
        })
    }

    /// Resizes the canvas and recreates the depth attachment.
    fn resize(&mut self, width: u32, height: u32) -> gpux::Result<()> {
        self.canvas.resize(width, height)?;
        if width > 0 && height > 0 {
            self.w = width;
            self.h = height;
            self.depth = make_depth(&self.gpu, width, height)?;
        }
        Ok(())
    }

    /// Tracks held keys.
    fn key(&mut self, ev: &KeyEvent) {
        let PhysicalKey::Code(code) = ev.physical_key else {
            return;
        };
        if ev.state == ElementState::Pressed {
            self.keys.insert(code);
        } else {
            self.keys.remove(&code);
        }
    }

    /// Turns and moves the camera.
    fn update(&mut self, dt: f32) {
        use KeyCode as K;
        if self.keys.contains(&K::ArrowLeft) {
            self.yaw += 2.2 * dt;
        }
        if self.keys.contains(&K::ArrowRight) {
            self.yaw -= 2.2 * dt;
        }
        if self.keys.contains(&K::ArrowUp) {
            self.pitch = (self.pitch + 1.6 * dt).min(1.25);
        }
        if self.keys.contains(&K::ArrowDown) {
            self.pitch = (self.pitch - 1.6 * dt).max(-1.25);
        }
        let (sy, cy) = self.yaw.sin_cos();
        let (mut mx, mut mz) = (0.0f32, 0.0f32);
        if self.keys.contains(&K::KeyW) {
            mx += sy;
            mz += cy;
        }
        if self.keys.contains(&K::KeyS) {
            mx -= sy;
            mz -= cy;
        }
        if self.keys.contains(&K::KeyD) {
            mx -= cy; // right = (-cos(yaw), sin(yaw))
            mz += sy;
        }
        if self.keys.contains(&K::KeyA) {
            mx += cy;
            mz -= sy;
        }
        let len = (mx * mx + mz * mz).sqrt();
        if len > 0.0 {
            let run = self.keys.contains(&K::ShiftLeft) || self.keys.contains(&K::ShiftRight);
            let speed = if run { 12.0 } else { 6.0 };
            self.pos.0 += mx / len * speed * dt;
            self.pos.1 += mz / len * speed * dt;
            let lim = ARENA - 1.0;
            self.pos.0 = self.pos.0.clamp(-lim, lim);
            self.pos.1 = self.pos.1.clamp(-lim, lim);
        }
    }

    /// One movement tick + one presented frame.
    fn frame(&mut self) -> gpux::Result<()> {
        let now = Instant::now();
        let dt = now.duration_since(self.last).as_secs_f32().min(1.0 / 30.0);
        self.last = now;
        self.update(dt);
        let Some(mut frame) = self.canvas.next_frame()? else {
            return Ok(()); // minimized or occluded: skip
        };
        let (f, r, u) = basis(self.yaw, self.pitch);
        let eye = [self.pos.0, EYE, self.pos.1];
        let aspect = self.w as f32 / self.h.max(1) as f32;
        let view = view_matrix(eye, r, u, f);
        let proj = proj_matrix(FOV, aspect, 0.1, 200.0);
        let vp = mat4_mul(&proj, &view);
        let mut cam = [0.0f32; 20];
        cam[..16].copy_from_slice(&vp);
        cam[16..].copy_from_slice(&[eye[0], eye[1], eye[2], 1.0]);
        self.cam_buf.write_slice(0, &cam)?;
        let draw = DrawSpec::build()
            .vertices(self.nverts)
            .clear(SKY)
            .depth_clear(1.0)
            .buffers(vec![self.cam_buf.clone(), self.vert_buf.clone()])
            .bindings(vec![
                Binding::image(&self.images[0]),
                Binding::image(&self.images[1]),
                Binding::image(&self.images[2]),
                Binding::image(&self.images[3]),
                Binding::image(&self.images[4]),
                Binding::sampler(&self.sampler),
            ])
            .depth(self.depth.clone())
            .finish();
        // .expect("vertices provided");
        frame.draw(&self.pipeline, &draw)?;
        frame.present()
    }
}

struct App {
    world: Option<World>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.world.is_some() {
            return;
        }
        let attrs = WindowAttributes::default()
            .with_title("gpux walker")
            .with_inner_size(PhysicalSize::new(960u32, 600u32));
        let Ok(window) = el.create_window(attrs) else {
            el.exit();
            return;
        };
        let window = Arc::new(window);
        match World::new(window.clone()) {
            Ok(world) => {
                self.world = Some(world);
                window.request_redraw();
            }
            Err(e) => {
                eprintln!("cannot init gpux: {e}");
                el.exit();
            }
        }
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _id: WindowId, ev: WindowEvent) {
        match ev {
            WindowEvent::CloseRequested => el.exit(),
            WindowEvent::Focused(false) => {
                if let Some(w) = &mut self.world {
                    w.keys.clear();
                }
            }
            WindowEvent::KeyboardInput { ref event, .. } => {
                if let Some(w) = &mut self.world {
                    w.key(event);
                }
            }
            WindowEvent::Resized(size) => {
                if let Some(w) = &mut self.world
                    && let Err(e) = w.resize(size.width, size.height)
                {
                    eprintln!("gpux resize: {e}");
                }
            }
            WindowEvent::RedrawRequested => {
                if let Some(w) = &mut self.world {
                    if let Err(e) = w.frame() {
                        match e.kind() {
                            ErrorKind::SurfaceLost => {
                                let (cw, ch) = w.canvas.size();
                                let spec = CanvasSpec::build()
                                    .window_of(w.window.clone())
                                    .size((cw, ch))
                                    .finish()
                                    .expect("window and size provided");
                                match w.gpu.create_canvas(&spec) {
                                    Ok(c) => {
                                        w.canvas = c;
                                        if cw > 0 && ch > 0 {
                                            match make_depth(&w.gpu, cw, ch) {
                                                Ok(d) => w.depth = d,
                                                Err(e) => {
                                                    eprintln!("depth recreation failed: {e}");
                                                    el.exit();
                                                    return;
                                                }
                                            }
                                        }
                                    }
                                    Err(e) => {
                                        eprintln!("surface recreation failed: {e}");
                                        el.exit();
                                        return;
                                    }
                                }
                            }
                            ErrorKind::DeviceLost => {
                                eprintln!("device lost: {e}");
                                el.exit();
                                return;
                            }
                            _ => eprintln!("gpux: {e}"),
                        }
                    }
                    w.window.request_redraw();
                }
            }
            _ => {}
        }
    }
}

fn main() {
    env_logger::init();
    let mut app = App { world: None };
    EventLoop::new()
        .expect("event loop")
        .run_app(&mut app)
        .expect("run_app");
}

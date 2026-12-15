//! Light arena: a gpux showcase game in one file.
//!
//! What it exercises:
//! * shadow mapping: a depth-only pass into an image, sampled back through a
//!   comparison sampler (`Compare::Less`);
//! * a compute kernel that integrates a GPU particle system every frame;
//! * stencil testing: the scene stamps the stencil channel, and the sky is
//!   drawn only where the stencil stayed clear;
//! * a multisampled canvas (`samples(4)`) with matching pipelines and depth;
//! * an atlas texture assembled with `write_region` and filled with
//!   `generate_mips`, sampled with anisotropy;
//! * index buffers, instancing, additive blending and a depth-tested
//!   selection outline.
//!
//! Controls: right mouse toggles the mouse grab; while grabbed, move the
//! mouse to look, WASD to move (Shift = run), left click fires a particle
//! burst at the crosshair. Esc releases the mouse.

use std::sync::Arc;
use std::time::Instant;

use gpux::{
    Binding, Blend, Buffer, Canvas, CanvasSpec, Compare, DrawSpec, ErrorKind, Filter, Gpu,
    GpuOptions, Image, ImageSpec, Kernel, KernelSpec, Pipeline, PipelineSpec, PixelFormat, Pod,
    Region, Sampler, SamplerSpec, StencilMode, Wrap,
};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{DeviceEvent, DeviceId, ElementState, KeyEvent, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window as WinitWindow, WindowAttributes, WindowId};

const ARENA: f32 = 22.0;
const WALL_H: f32 = 4.0;
const EYE: f32 = 1.7;
const FOV: f32 = 72.0f32.to_radians();
const SHADOW_SIZE: u32 = 1024;
const PARTICLES: usize = 4096;
const SUN: [f32; 3] = [-0.458, 0.814, 0.356];
const HORIZON: [f64; 4] = [0.60, 0.72, 0.88, 1.0];

/// One axis-aligned box: a.xyz = min, a.w = material, b.xyz = max.
#[repr(C)]
#[derive(Clone, Copy, Pod)]
struct Cuboid {
    /// Minimum corner and material id.
    a: [f32; 4],
    /// Maximum corner.
    b: [f32; 4],
}

/// One mesh vertex of the unit cube (local coords in 0..1).
/// Padding mirrors the WGSL layout (vec3 has alignment 16).
#[repr(C)]
#[derive(Clone, Copy, Pod)]
struct Vertex {
    /// Position in unit-cube space.
    pos: [f32; 3],
    /// Padding.
    _p0: f32,
    /// Face normal.
    nrm: [f32; 3],
    /// Padding.
    _p1: f32,
    /// Local face coordinates.
    uv: [f32; 2],
    /// Padding.
    _p2: f32,
    /// Padding.
    _p3: f32,
}

/// One particle, mirrored by the WGSL `Particle` struct (48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Pod)]
struct Particle {
    /// World position.
    pos: [f32; 3],
    /// Padding.
    _p0: f32,
    /// Velocity.
    vel: [f32; 3],
    /// Remaining life in seconds; non-positive means dead.
    life: f32,
    /// Billboard radius.
    size: f32,
    /// Padding.
    _p1: f32,
    /// Padding.
    _p2: f32,
    /// Padding.
    _p3: f32,
}

/// Scene shader: shadow pass (mode 2), selection outline (mode 1) and the
/// lit, shadowed scene (mode 0). Bindings: 0 camera, 1 boxes, 2 vertices,
/// 3 mode flag, 4 atlas, 5 linear sampler, 6 shadow map, 7 comparison
/// sampler.
const MAIN: &str = r#"
struct Cuboid {
    a: vec4<f32>,
    b: vec4<f32>
};

struct VIn {
    pos: vec3<f32>,
    nrm: vec3<f32>,
    uv: vec2<f32>
};

@group(0) @binding(0) var<storage, read> cam: array<vec4<f32>, 15>;
@group(0) @binding(1) var<storage, read> boxes: array<Cuboid>;
@group(0) @binding(2) var<storage, read> verts: array<VIn>;
@group(0) @binding(3) var<storage, read> mode: vec4<f32>;
@group(0) @binding(4) var atlas: texture_2d<f32>;
@group(0) @binding(5) var lin_samp: sampler;
@group(0) @binding(6) var shadow_map: texture_depth_2d;
@group(0) @binding(7) var cmp_samp: sampler_comparison;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) nrm: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) mid: f32,
    @location(4) lpos: vec4<f32>
};

fn tile_origin(mid: i32) -> vec2<f32> {
    if mid == 1 {
        return vec2<f32>(0.5, 0.5);
    }
    if mid == 2 {
        return vec2<f32>(0.0, 0.5);
    }
    if mid == 3 {
        return vec2<f32>(0.5, 0.0);
    }
    return vec2<f32>(0.0, 0.0);
}

fn planar(p: vec3<f32>, n: vec3<f32>) -> vec2<f32> {
    let a: vec3<f32> = abs(n);
    if a.x >= a.y && a.x >= a.z {
        return p.zy;
    }
    if a.z >= a.y {
        return p.xy;
    }
    return p.xz;
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32,
           @builtin(instance_index) ii: u32) -> VsOut {
    let bx: Cuboid = boxes[ii];
    let size: vec3<f32> = bx.b.xyz - bx.a.xyz;
    let v: VIn = verts[vi];
    var local: vec3<f32> = v.pos;
    if mode.x > 0.5 && mode.x < 1.5 {
        // Selection outline: inflate around the box center.
        local = (local - vec3<f32>(0.5, 0.5, 0.5)) * 1.06 + vec3<f32>(0.5, 0.5, 0.5);
    }
    let world: vec3<f32> = bx.a.xyz + local * size;
    let lvp: mat4x4<f32> = mat4x4<f32>(cam[4], cam[5], cam[6], cam[7]);
    var out: VsOut;
    if mode.x > 1.5 {
        out.pos = lvp * vec4<f32>(world, 1.0);
    } else {
        let vp: mat4x4<f32> = mat4x4<f32>(cam[0], cam[1], cam[2], cam[3]);
        out.pos = vp * vec4<f32>(world, 1.0);
    }
    out.world = world;
    out.nrm = v.nrm;
    let mid: i32 = i32(bx.a.w + 0.5);
    let tuv: vec2<f32> = fract(planar(world, v.nrm) * 0.35);
    out.uv = tile_origin(mid) + tuv * 0.5;
    out.mid = bx.a.w;
    out.lpos = lvp * vec4<f32>(world, 1.0);
    return out;
}

@fragment
fn fs_main(fin: VsOut) -> @location(0) vec4<f32> {
    if mode.x > 0.5 && mode.x < 1.5 {
        return vec4<f32>(1.0, 0.75, 0.25, 1.0);
    }
    if mode.x > 1.5 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let base: vec3<f32> = textureSample(atlas, lin_samp, fin.uv).rgb;
    let sun: vec3<f32> = cam[9].xyz;
    let n: vec3<f32> = normalize(fin.nrm);
    // Shadow lookup with 4-tap PCF.
    let suv: vec2<f32> = vec2<f32>(
        fin.lpos.x / fin.lpos.w * 0.5 + 0.5,
        0.5 - fin.lpos.y / fin.lpos.w * 0.5,
    );
    let sdepth: f32 = fin.lpos.z / fin.lpos.w;
    var lit: f32 = 1.0;
    if suv.x >= 0.0 && suv.x <= 1.0 && suv.y >= 0.0 && suv.y <= 1.0 && sdepth <= 1.0 {
        let texel: f32 = 1.0 / 1024.0;
        var acc: f32 = 0.0;
        acc = acc + textureSampleCompare(shadow_map, cmp_samp, suv + vec2<f32>(-texel, -texel), sdepth - 0.002);
        acc = acc + textureSampleCompare(shadow_map, cmp_samp, suv + vec2<f32>(texel, -texel), sdepth - 0.002);
        acc = acc + textureSampleCompare(shadow_map, cmp_samp, suv + vec2<f32>(-texel, texel), sdepth - 0.002);
        acc = acc + textureSampleCompare(shadow_map, cmp_samp, suv + vec2<f32>(texel, texel), sdepth - 0.002);
        lit = acc * 0.25;
    }
    // Sun + Blinn specular.
    let eye: vec3<f32> = cam[8].xyz;
    let vdir: vec3<f32> = normalize(eye - fin.world);
    let half_v: vec3<f32> = normalize(sun + vdir);
    let ndl: f32 = max(dot(n, sun), 0.0);
    let spec: f32 = pow(max(dot(n, half_v), 0.0), 48.0);
    var light: f32 = 0.22 + 0.85 * ndl * lit;
    // Flashlight at the crosshair hit point.
    let pl: vec3<f32> = cam[10].xyz;
    let pi: f32 = cam[10].w;
    let pd: vec3<f32> = pl - fin.world;
    let pdist: f32 = max(length(pd), 0.001);
    let plight: f32 = pi / (1.0 + 0.15 * pdist * pdist);
    light = light + plight * max(dot(n, pd / pdist), 0.0);
    var col: vec3<f32> = base * light + vec3<f32>(1.0, 0.95, 0.8) * spec * lit * 0.35;
    let mid: i32 = i32(fin.mid + 0.5);
    if mid == 3 {
        let pulse: f32 = 0.6 + 0.4 * sin(cam[8].w * 2.5 + fin.world.y * 1.5);
        col = col + base * pulse * 1.2;
    }
    let dist: f32 = length(fin.world - eye);
    let fog: f32 = smoothstep(30.0, 95.0, dist);
    col = mix(col, vec3<f32>(0.60, 0.72, 0.88), fog);
    return vec4<f32>(col, 1.0);
}
"#;

/// Fullscreen shaders: procedural sky (mode 0, drawn only where the stencil
/// stayed clear) and crosshair HUD (mode 1). Bindings: 0 camera, 1 params.
const SKYHUD: &str = r#"
@group(0) @binding(0) var<storage, read> cam: array<vec4<f32>, 15>;
@group(0) @binding(1) var<storage, read> hud: vec4<f32>;

fn hash2(p: vec2<f32>) -> f32 {
    return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453);
}

fn noise2(p: vec2<f32>) -> f32 {
    let i: vec2<f32> = floor(p);
    let f: vec2<f32> = fract(p);
    let u: vec2<f32> = f * f * (3.0 - 2.0 * f);
    let a: f32 = hash2(i);
    let b: f32 = hash2(i + vec2<f32>(1.0, 0.0));
    let c: f32 = hash2(i + vec2<f32>(0.0, 1.0));
    let d: f32 = hash2(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var p: array<vec2<f32>, 3>;
    p[0] = vec2<f32>(-1.0, -1.0);
    p[1] = vec2<f32>(3.0, -1.0);
    p[2] = vec2<f32>(-1.0, 3.0);
    return vec4<f32>(p[i], 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let res: vec2<f32> = cam[14].xy;
    if hud.x > 0.5 {
        // Crosshair HUD.
        let c: vec2<f32> = res * 0.5;
        let d: vec2<f32> = frag.xy - c;
        let r: f32 = length(d);
        let ax: f32 = abs(d.x);
        let ay: f32 = abs(d.y);
        var cross_v: f32 = 0.0;
        if ax < 1.0 && ay > 5.0 && ay < 14.0 {
            cross_v = 1.0;
        }
        if ay < 1.0 && ax > 5.0 && ax < 14.0 {
            cross_v = 1.0;
        }
        let ring: f32 = 1.0 - smoothstep(0.75, 1.75, abs(r - 9.0));
        let dotc: f32 = 1.0 - smoothstep(0.0, 1.5, r);
        let alpha: f32 = max(max(cross_v, ring * 0.8), dotc);
        var color: vec3<f32> = vec3<f32>(0.9, 0.95, 1.0);
        if hud.y > 0.5 {
            color = vec3<f32>(1.0, 0.8, 0.3);
        }
        color = color + vec3<f32>(1.0, 0.9, 0.6) * hud.z;
        return vec4<f32>(color * alpha * 0.9, 1.0);
    }
    // Procedural sky.
    let ndc: vec2<f32> = vec2<f32>(
        2.0 * frag.x / res.x - 1.0,
        1.0 - 2.0 * frag.y / res.y,
    );
    let rd: vec3<f32> = normalize(
        cam[13].xyz + (ndc.x * cam[11].xyz + ndc.y * cam[12].xyz) * cam[9].w,
    );
    let sun: vec3<f32> = cam[9].xyz;
    var col: vec3<f32>;
    if rd.y < 0.0 {
        col = vec3<f32>(0.60, 0.72, 0.88);
    } else {
        let t: f32 = clamp(rd.y, 0.0, 1.0);
        col = mix(vec3<f32>(0.60, 0.72, 0.88), vec3<f32>(0.16, 0.38, 0.80), pow(t, 0.55));
        let s: f32 = max(dot(rd, sun), 0.0);
        col = col + vec3<f32>(1.0, 0.85, 0.60) * pow(s, 120.0) * 1.2;
        col = col + vec3<f32>(1.0, 0.90, 0.70) * pow(s, 6.0) * 0.15;
        if rd.y > 0.03 {
            let cuv: vec2<f32> = rd.xz / max(rd.y, 0.05) * 0.35
                + vec2<f32>(cam[8].w * 0.008, cam[8].w * 0.003);
            let cn: f32 = noise2(cuv * 3.0) * 0.6 + noise2(cuv * 7.0) * 0.4;
            let cloud: f32 = smoothstep(0.52, 0.78, cn) * smoothstep(0.03, 0.2, rd.y);
            col = mix(col, vec3<f32>(1.0, 1.0, 1.0), cloud * 0.55);
        }
    }
    return vec4<f32>(col, 1.0);
}
"#;

/// Particle billboards of the alive particles only. Bindings: 0 camera,
/// 1 particle buffer, 2 list of alive particle indices.
const PDRAW: &str = r#"
struct Particle {
    pos: vec3<f32>,
    vel: vec3<f32>,
    life: f32,
    size: f32
};

@group(0) @binding(0) var<storage, read> cam: array<vec4<f32>, 15>;
@group(0) @binding(1) var<storage, read> parts: array<Particle>;
@group(0) @binding(2) var<storage, read> alive: array<u32>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) corner: vec2<f32>,
    @location(1) life: f32
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32,
           @builtin(instance_index) ii: u32) -> VsOut {
    var c: array<vec2<f32>, 6>;
    c[0] = vec2<f32>(-1.0, -1.0);
    c[1] = vec2<f32>(1.0, -1.0);
    c[2] = vec2<f32>(-1.0, 1.0);
    c[3] = vec2<f32>(1.0, -1.0);
    c[4] = vec2<f32>(1.0, 1.0);
    c[5] = vec2<f32>(-1.0, 1.0);
    let p: Particle = parts[alive[ii]];
    let corner: vec2<f32> = c[vi];
    let wp: vec3<f32> = p.pos
        + (cam[11].xyz * corner.x + cam[12].xyz * corner.y) * p.size;
    let vp: mat4x4<f32> = mat4x4<f32>(cam[0], cam[1], cam[2], cam[3]);
    var out: VsOut;
    out.pos = vp * vec4<f32>(wp, 1.0);
    out.corner = corner;
    out.life = p.life;
    return out;
}

@fragment
fn fs_main(fin: VsOut) -> @location(0) vec4<f32> {
    let d: f32 = length(fin.corner);
    let fall: f32 = 1.0 - smoothstep(0.35, 1.0, d);
    let heat: f32 = clamp(fin.life * 0.8, 0.0, 1.0);
    var col: vec3<f32> = mix(vec3<f32>(0.9, 0.25, 0.08), vec3<f32>(1.0, 0.85, 0.45), heat);
    col = col * fall * (0.35 + 0.65 * heat);
    return vec4<f32>(col, 1.0);
}
"#;

/// Particle integrator: gravity, drag, floor bounce. It also compacts the
/// living particles: `args` is an indirect draw record (6 vertices, the
/// instance count is incremented here) and `alive` lists their indices, so
/// the draw covers only live particles.
const KERNEL: &str = r#"
struct Particle {
    pos: vec3<f32>,
    vel: vec3<f32>,
    life: f32,
    size: f32
};

struct Args {
    vertices: u32,
    instances: atomic<u32>,
    first_vertex: u32,
    first_instance: u32
};

@group(0) @binding(0) var<storage, read_write> parts: array<Particle>;
@group(0) @binding(1) var<storage, read> sim: vec4<f32>;
@group(0) @binding(2) var<storage, read_write> args: Args;
@group(0) @binding(3) var<storage, read_write> alive: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i: u32 = id.x;
    if i >= arrayLength(&parts) {
        return;
    }
    var p: Particle = parts[i];
    if p.life > 0.0 {
        let dt: f32 = sim.x;
        p.life = p.life - dt;
        p.vel.y = p.vel.y - 6.0 * dt;
        p.vel = p.vel * (1.0 - 0.6 * dt);
        p.pos = p.pos + p.vel * dt;
        if p.pos.y < 0.03 {
            p.pos.y = 0.03;
            p.vel.y = -p.vel.y * 0.35;
            p.vel.x = p.vel.x * 0.8;
            p.vel.z = p.vel.z * 0.8;
        }
        if p.life > 0.0 {
            let slot: u32 = atomicAdd(&args.instances, 1u);
            alive[slot] = i;
        }
    }
    parts[i] = p;
}
"#;

/// The six pipelines of the arena; rebuilt when the canvas format changes.
struct Pipes {
    /// Lit scene pipeline.
    scene: Pipeline,
    /// Shadow-map pipeline (depth only).
    shadow: Pipeline,
    /// Inflated selection-silhouette pipeline.
    outline: Pipeline,
    /// Additive particle pipeline (depth-tested, no depth writes).
    particle: Pipeline,
    /// Sky pipeline (stencil-tested).
    sky: Pipeline,
    /// Crosshair HUD pipeline.
    hud: Pipeline,
}

/// Builds every pipeline for a canvas of `fmt` and `smp` samples.
fn build_pipes(gpu: &Gpu, fmt: PixelFormat, smp: u32) -> gpux::Result<Pipes> {
    let make = |spec: PipelineSpec| gpu.create_pipeline(&spec);
    Ok(Pipes {
        scene: make(
            PipelineSpec::build()
                .code(MAIN.to_owned())
                .format(fmt)
                .samples(smp)
                .depth(true)
                .stencil(StencilMode::Write)
                .label("arena-scene".to_owned())
                .finish()
                .expect("code provided"),
        )?,
        shadow: make(
            PipelineSpec::build()
                .code(MAIN.to_owned())
                .format(PixelFormat::R8)
                .samples(1)
                .depth(true)
                .label("arena-shadow".to_owned())
                .finish()
                .expect("code provided"),
        )?,
        outline: make(
            PipelineSpec::build()
                .code(MAIN.to_owned())
                .format(fmt)
                .samples(smp)
                .depth(true)
                .stencil(StencilMode::Write)
                .label("arena-outline".to_owned())
                .finish()
                .expect("code provided"),
        )?,
        particle: make(
            PipelineSpec::build()
                .code(PDRAW.to_owned())
                .format(fmt)
                .samples(smp)
                .blend(Blend::Additive)
                .depth(true)
                .stencil(StencilMode::Write)
                .label("arena-particles".to_owned())
                .finish()
                .expect("code provided"),
        )?,
        sky: make(
            PipelineSpec::build()
                .code(SKYHUD.to_owned())
                .format(fmt)
                .samples(smp)
                .stencil(StencilMode::Test)
                .label("arena-sky".to_owned())
                .finish()
                .expect("code provided"),
        )?,
        hud: make(
            PipelineSpec::build()
                .code(SKYHUD.to_owned())
                .format(fmt)
                .samples(smp)
                .blend(Blend::Additive)
                .label("arena-hud".to_owned())
                .finish()
                .expect("code provided"),
        )?,
    })
}

/// Integer lattice hash in [0, 1] for tileable CPU textures.
fn hash2(ix: i32, iy: i32, px: i32, py: i32) -> f32 {
    let x = ix.rem_euclid(px) as u32;
    let y = iy.rem_euclid(py) as u32;
    let mut h = x.wrapping_mul(374_761_393) ^ y.wrapping_mul(668_265_263);
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^= h >> 16;
    (h & 0x00FF_FFFF) as f32 / 16_777_215.0
}

/// Tileable value noise.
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

/// Pushes one clamped opaque RGBA pixel.
fn push_rgba(px: &mut Vec<u8>, r: f32, g: f32, b: f32) {
    px.push((r.clamp(0.0, 1.0) * 255.0) as u8);
    px.push((g.clamp(0.0, 1.0) * 255.0) as u8);
    px.push((b.clamp(0.0, 1.0) * 255.0) as u8);
    px.push(255);
}

/// Tile size of the atlas.
const TILE: u32 = 128;

/// Atlas tile 0: grass with dirt patches.
fn tex_grass() -> Vec<u8> {
    let mut px = Vec::with_capacity((TILE * TILE * 4) as usize);
    for y in 0..TILE {
        for x in 0..TILE {
            let u = x as f32 / TILE as f32;
            let v = y as f32 / TILE as f32;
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

/// Atlas tile 1: running-bond bricks.
fn tex_brick() -> Vec<u8> {
    let mut px = Vec::with_capacity((TILE * TILE * 4) as usize);
    for y in 0..TILE {
        for x in 0..TILE {
            let u = x as f32 / TILE as f32;
            let v = y as f32 / TILE as f32;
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
                push_rgba(&mut px, 0.62 * tint, 0.30 * tint, 0.24 * tint);
            }
        }
    }
    px
}

/// Atlas tile 2: a wooden crate.
fn tex_crate() -> Vec<u8> {
    let mut px = Vec::with_capacity((TILE * TILE * 4) as usize);
    for y in 0..TILE {
        for x in 0..TILE {
            let u = x as f32 / TILE as f32;
            let v = y as f32 / TILE as f32;
            let grain = 0.85 + 0.3 * vnoise(u * 2.0, v * 16.0, 8);
            let mut r = 0.55 * grain;
            let mut g = 0.40 * grain;
            let mut b = 0.24 * grain;
            let edge = u < 0.07 || u > 0.93 || v < 0.07 || v > 0.93;
            let diag = (u - v).abs() < 0.05 || (u + v - 1.0).abs() < 0.05;
            if edge || diag {
                r *= 0.55;
                g *= 0.55;
                b *= 0.55;
            }
            push_rgba(&mut px, r, g, b);
        }
    }
    px
}

/// Atlas tile 3: glowing energy stripes.
fn tex_energy() -> Vec<u8> {
    let mut px = Vec::with_capacity((TILE * TILE * 4) as usize);
    for y in 0..TILE {
        for x in 0..TILE {
            let u = x as f32 / TILE as f32;
            let v = y as f32 / TILE as f32;
            let stripe = v * 6.0 - (v * 6.0).floor();
            let t = ((stripe - 0.5).abs() - 0.42) / (0.10 - 0.42);
            let glow = (t.clamp(0.0, 1.0)).powi(2) * (3.0 - 2.0 * t.clamp(0.0, 1.0));
            let shimmer = 0.75 + 0.25 * vnoise(u, v, 8);
            let e = glow * shimmer;
            push_rgba(&mut px, 0.03 + 0.10 * e, 0.10 + 0.85 * e, 0.13 + 0.95 * e);
        }
    }
    px
}

/// Small deterministic RNG.
struct Rng(u32);

impl Rng {
    /// Next pseudo-random value in [0, 1).
    fn f(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 9) as f32 / 8_388_608.0
    }
}

/// The unit cube mesh: 20 vertices, 30 indices, no bottom face.
fn unit_cube() -> (Vec<Vertex>, Vec<u32>) {
    let mut v = Vec::new();
    let mut idx = Vec::new();
    let uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let mut face = |corners: [[f32; 3]; 4], n: [f32; 3]| {
        let base = v.len() as u32;
        for (i, c) in corners.iter().enumerate() {
            v.push(Vertex {
                pos: *c,
                _p0: 0.0,
                nrm: n,
                _p1: 0.0,
                uv: uvs[i],
                _p2: 0.0,
                _p3: 0.0,
            });
        }
        idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    };
    // Counter-clockwise when seen from outside.
    face(
        [
            [1.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0],
        ],
        [1.0, 0.0, 0.0],
    );
    face(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [0.0, 1.0, 0.0],
        ],
        [-1.0, 0.0, 0.0],
    );
    face(
        [
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 0.0],
        ],
        [0.0, 1.0, 0.0],
    );
    face(
        [
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ],
        [0.0, 0.0, 1.0],
    );
    face(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
        ],
        [0.0, 0.0, -1.0],
    );
    (v, idx)
}

/// The scene: ground (0), walls (1), obelisk (3), pillars (2).
#[allow(clippy::vec_init_then_push)]
fn scene_boxes() -> Vec<Cuboid> {
    let a = ARENA;
    let t = 0.6;
    let mut v = Vec::new();
    v.push(Cuboid {
        a: [-a - 2.0, -0.5, -a - 2.0, 0.0],
        b: [a + 2.0, 0.0, a + 2.0, 0.0],
    });
    v.push(Cuboid {
        a: [-a, 0.0, a, 1.0],
        b: [a, WALL_H, a + t, 0.0],
    });
    v.push(Cuboid {
        a: [-a, 0.0, -a - t, 1.0],
        b: [a, WALL_H, -a, 0.0],
    });
    v.push(Cuboid {
        a: [a, 0.0, -a - t, 1.0],
        b: [a + t, WALL_H, a + t, 0.0],
    });
    v.push(Cuboid {
        a: [-a - t, 0.0, -a - t, 1.0],
        b: [-a, WALL_H, a + t, 0.0],
    });
    v.push(Cuboid {
        a: [-0.7, 0.0, -13.7, 3.0],
        b: [0.7, 6.5, -12.3, 0.0],
    });
    let mut rng = Rng(0x5EED_BEEF);
    for _ in 0..14 {
        let mut x = (rng.f() * 2.0 - 1.0) * (a - 5.0);
        let mut z = (rng.f() * 2.0 - 1.0) * (a - 5.0);
        if x * x + (z + 13.0) * (z + 13.0) < 30.0 {
            x += 7.0;
            z -= 5.0;
        }
        let w = 0.8 + rng.f() * 1.6;
        let d = 0.8 + rng.f() * 1.6;
        let h = 1.2 + rng.f() * 3.8;
        v.push(Cuboid {
            a: [x - w / 2.0, 0.0, z - d / 2.0, 2.0],
            b: [x + w / 2.0, h, z + d / 2.0, 0.0],
        });
    }
    v
}

/// Camera basis from yaw/pitch.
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

/// View matrix for the given eye and basis (column-major).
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

/// Orthographic projection centered on the origin (column-major).
fn ortho_matrix(w: f32, h: f32, near: f32, far: f32) -> [f32; 16] {
    [
        2.0 / w,
        0.0,
        0.0,
        0.0,
        0.0,
        2.0 / h,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0 / (near - far),
        0.0,
        0.0,
        0.0,
        near / (near - far),
        1.0,
    ]
}

/// Look-at view matrix (column-major).
fn look_at(eye: [f32; 3], target: [f32; 3], up: [f32; 3]) -> [f32; 16] {
    let f = norm3([target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]]);
    let r = norm3(cross3(f, up));
    let u = cross3(r, f);
    view_matrix(eye, r, u, f)
}

fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm3(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-6);
    [v[0] / l, v[1] / l, v[2] / l]
}

/// Ray vs AABB; returns the entry distance.
fn ray_box(ro: [f32; 3], rd: [f32; 3], min: [f32; 3], max: [f32; 3]) -> Option<f32> {
    let mut tn = f32::MIN;
    let mut tf = f32::MAX;
    for i in 0..3 {
        if rd[i].abs() < 1e-8 {
            if ro[i] < min[i] || ro[i] > max[i] {
                return None;
            }
        } else {
            let inv = 1.0 / rd[i];
            let t1 = (min[i] - ro[i]) * inv;
            let t2 = (max[i] - ro[i]) * inv;
            tn = tn.max(t1.min(t2));
            tf = tf.min(t1.max(t2));
        }
    }
    if tf >= tn.max(0.0) {
        Some(tn.max(0.0))
    } else {
        None
    }
}

/// The whole game state.
struct World {
    /// GPU connection.
    gpu: Gpu,
    /// The window.
    window: Arc<WinitWindow>,
    /// Window canvas (multisampled).
    canvas: Canvas,
    /// All pipelines.
    pipes: Pipes,
    /// Indirect draw record of the particle pass (written by the kernel).
    args_buf: Buffer,
    /// Indices of the living particles (written by the kernel).
    alive_buf: Buffer,
    /// Whether the (static) shadow map was already rendered.
    shadow_ready: bool,
    /// Particle simulation kernel.
    kernel: Kernel,
    /// Anisotropic sampler for the atlas.
    samp_lin: Sampler,
    /// Comparison sampler for the shadow map.
    samp_cmp: Sampler,
    /// Material atlas (4 tiles + mips).
    atlas: Image,
    /// Shadow map depth image.
    shadow_depth: Image,
    /// Dummy color target of the shadow pass.
    shadow_dummy: Image,
    /// Depth/stencil attachment of the main pass.
    depth_main: Image,
    /// Camera and light matrices (15 vec4s).
    cam_buf: Buffer,
    /// Draw mode flag of the main shader.
    mode_buf: Buffer,
    /// HUD parameters.
    hud_buf: Buffer,
    /// Simulation parameters for the kernel.
    sim_buf: Buffer,
    /// All scene boxes.
    boxes_buf: Buffer,
    /// The hovered box alone.
    hover_buf: Buffer,
    /// Unit cube vertices.
    vert_buf: Buffer,
    /// Unit cube indices.
    index_buf: Buffer,
    /// Particle state on the GPU.
    parts_buf: Buffer,
    /// Scene boxes on the CPU (for picking).
    boxes: Vec<Cuboid>,
    /// Number of boxes.
    nboxes: u32,
    /// Ring cursor for particle spawning.
    cursor: usize,
    /// Player position (x, z).
    pos: (f32, f32),
    /// View angles.
    yaw: f32,
    pitch: f32,
    /// Held keys.
    keys: std::collections::HashSet<KeyCode>,
    /// Whether the mouse is grabbed.
    grabbed: bool,
    /// Hovered box index, if any.
    hover: Option<usize>,
    /// Flashlight position.
    light_pos: [f32; 3],
    /// Flashlight flash after a click.
    flash: f32,
    /// Pseudo-random source.
    rng: Rng,
    /// Window size.
    w: u32,
    h: u32,
    /// Start time.
    start: Instant,
    /// Last frame time.
    last: Instant,
    /// Placeholder depth texture bound during the shadow pass: the shadow
    /// map itself cannot be sampled while it is being drawn into.
    dummy_depth: Image,
}

impl World {
    /// Opens a GPU compatible with the window and builds the world.
    fn new(window: Arc<WinitWindow>) -> gpux::Result<World> {
        let size = window.inner_size();
        let (w, h) = (size.width.max(1), size.height.max(1));
        let canvas_spec = CanvasSpec::build()
            .window_of(window.clone())
            .size((w, h))
            .samples(4)
            .finish()
            .expect("window and size provided");
        let (gpu, canvas) = Canvas::open_blocking(GpuOptions::build().finish(), &canvas_spec)?;
        println!("running on {}", gpu.info().name());
        let smp = canvas.samples();
        let pipes = build_pipes(&gpu, canvas.format(), smp)?;
        let kernel = gpu.create_kernel(
            &KernelSpec::build()
                .code(KERNEL.to_owned())
                .label("arena-kernel".to_owned())
                .finish()
                .expect("code provided"),
        )?;
        let samp_lin = gpu.create_sampler(
            &SamplerSpec::build()
                .filter(Filter::Linear)
                .mipmap(Filter::Linear)
                .wrap(Wrap::Repeat)
                .anisotropy(8)
                .finish(),
        )?;
        let samp_cmp = gpu.create_sampler(
            &SamplerSpec::build()
                .filter(Filter::Linear)
                .mipmap(Filter::Nearest)
                .wrap(Wrap::Clamp)
                .compare(Compare::Less)
                .finish(),
        )?;
        // Atlas: four tiles written as regions, then a full mip chain.
        let atlas = gpu.create_image(
            &ImageSpec::build()
                .width(TILE * 2)
                .height(TILE * 2)
                .mip_levels(0)
                .finish()
                .expect("size provided"),
        )?;
        let tiles = [tex_grass(), tex_crate(), tex_energy(), tex_brick()];
        let spots = [(0u32, 0u32), (0, TILE), (TILE, 0), (TILE, TILE)];
        for (tile, (tx, ty)) in tiles.iter().zip(spots.iter()) {
            let region = Region::build()
                .x(*tx)
                .y(*ty)
                .width(TILE)
                .height(TILE)
                .finish()
                .expect("size provided");
            atlas.write_region(&region, tile)?;
        }
        atlas.generate_mips()?;
        let shadow_depth = gpu.create_image(
            &ImageSpec::build()
                .width(SHADOW_SIZE)
                .height(SHADOW_SIZE)
                .format(PixelFormat::Depth32Float)
                .finish()
                .expect("size provided"),
        )?;
        let shadow_dummy = gpu.create_image(
            &ImageSpec::build()
                .width(SHADOW_SIZE)
                .height(SHADOW_SIZE)
                .format(PixelFormat::R8)
                .finish()
                .expect("size provided"),
        )?;
        let depth_main = gpu.create_image(
            &ImageSpec::build()
                .width(w)
                .height(h)
                .format(PixelFormat::Depth24PlusStencil8)
                .samples(smp)
                .finish()
                .expect("size provided"),
        )?;
        let boxes = scene_boxes();
        let nboxes = boxes.len() as u32;
        let (verts, indices) = unit_cube();
        let cam_buf = gpu.create_buffer_from(&[0.0f32; 60])?;
        let mode_buf = gpu.create_buffer_from(&[0.0f32; 4])?;
        let hud_buf = gpu.create_buffer_from(&[0.0f32; 4])?;
        let sim_buf = gpu.create_buffer_from(&[0.0f32; 4])?;
        let boxes_buf = gpu.create_buffer_from(&boxes)?;
        let hover_buf = gpu.create_buffer_from(&[Cuboid {
            a: [0.0; 4],
            b: [0.0; 4],
        }])?;
        let vert_buf = gpu.create_buffer_from(&verts)?;
        let index_buf = gpu.create_buffer_from(&indices)?;
        let parts_buf = gpu.create_buffer((PARTICLES * std::mem::size_of::<Particle>()) as u64)?;
        let args_buf = gpu.create_buffer(16)?;
        let alive_buf = gpu.create_buffer((PARTICLES * 4) as u64)?;
        let dummy_depth = gpu.create_image(
            &ImageSpec::build()
                .width(4)
                .height(4)
                .format(PixelFormat::Depth32Float)
                .finish()
                .expect("size provided"),
        )?;
        Ok(World {
            gpu,
            window,
            canvas,
            pipes,
            args_buf,
            alive_buf,
            shadow_ready: false,
            kernel,
            samp_lin,
            samp_cmp,
            atlas,
            shadow_depth,
            shadow_dummy,
            depth_main,
            cam_buf,
            mode_buf,
            hud_buf,
            sim_buf,
            boxes_buf,
            hover_buf,
            vert_buf,
            index_buf,
            parts_buf,
            boxes,
            nboxes,
            cursor: 0,
            pos: (0.0, 14.0),
            yaw: std::f32::consts::PI,
            pitch: 0.0,
            keys: std::collections::HashSet::new(),
            grabbed: false,
            hover: None,
            light_pos: [0.0, 0.5, 0.0],
            flash: 0.0,
            rng: Rng(0x9E37_79B9),
            w,
            h,
            start: Instant::now(),
            last: Instant::now(),
            dummy_depth,
        })
    }

    /// Resizes the canvas and the main depth/stencil image.
    fn resize(&mut self, width: u32, height: u32) -> gpux::Result<()> {
        self.canvas.resize(width, height)?;
        if width > 0 && height > 0 {
            self.w = width;
            self.h = height;
            self.depth_main = self.gpu.create_image(
                &ImageSpec::build()
                    .width(width)
                    .height(height)
                    .format(PixelFormat::Depth24PlusStencil8)
                    .samples(self.canvas.samples())
                    .finish()
                    .expect("size provided"),
            )?;
        }
        Ok(())
    }

    /// Toggles the mouse grab.
    fn set_grab(&mut self, grab: bool) {
        self.grabbed = grab;
        if grab {
            let _ = self
                .window
                .set_cursor_grab(CursorGrabMode::Locked)
                .or_else(|_| self.window.set_cursor_grab(CursorGrabMode::Confined));
            self.window.set_cursor_visible(false);
        } else {
            let _ = self.window.set_cursor_grab(CursorGrabMode::None);
            self.window.set_cursor_visible(true);
        }
    }

    /// Tracks keys.
    fn key(&mut self, ev: &KeyEvent) {
        let PhysicalKey::Code(code) = ev.physical_key else {
            return;
        };
        if ev.state == ElementState::Pressed {
            self.keys.insert(code);
            if code == KeyCode::Escape && self.grabbed {
                self.set_grab(false);
            }
        } else {
            self.keys.remove(&code);
        }
    }

    /// Applies relative mouse motion while grabbed.
    fn look(&mut self, dx: f64, dy: f64) {
        if !self.grabbed {
            return;
        }
        self.yaw += dx as f32 * 0.0025;
        self.pitch = (self.pitch - dy as f32 * 0.0025).clamp(-1.25, 1.25);
    }

    /// Spawns particles at `origin`, writing them into the ring buffer.
    fn spawn(&mut self, origin: [f32; 3], count: usize, speed: f32) {
        let mut fresh = Vec::with_capacity(count);
        for _ in 0..count {
            let ang = self.rng.f() * std::f32::consts::TAU;
            let r = self.rng.f().sqrt() * 0.55;
            let up = 0.75 + self.rng.f() * 0.9;
            fresh.push(Particle {
                pos: [
                    origin[0] + (self.rng.f() - 0.5) * 0.25,
                    origin[1],
                    origin[2] + (self.rng.f() - 0.5) * 0.25,
                ],
                _p0: 0.0,
                vel: [ang.cos() * r * speed, up * speed, ang.sin() * r * speed],
                life: 1.0 + self.rng.f() * 1.4,
                size: 0.06 + self.rng.f() * 0.10,
                _p1: 0.0,
                _p2: 0.0,
                _p3: 0.0,
            });
        }
        let mut written = 0usize;
        while written < count {
            let start = self.cursor;
            let n = (count - written).min(PARTICLES - start);
            let offset = (start * std::mem::size_of::<Particle>()) as u64;
            let _ = self
                .parts_buf
                .write_slice(offset, &fresh[written..written + n]);
            self.cursor = (start + n) % PARTICLES;
            written += n;
        }
    }

    /// Fires a burst at the crosshair hit point.
    fn fire(&mut self) {
        self.spawn(self.light_pos, 220, 5.5);
        self.flash = 5.0;
    }

    /// Picks boxes with a ray through the crosshair and moves the flashlight.
    fn pick(&mut self, eye: [f32; 3], rd: [f32; 3], dt: f32) {
        let mut best: Option<(f32, usize)> = None;
        for (i, b) in self.boxes.iter().enumerate() {
            if let Some(t) = ray_box(eye, rd, [b.a[0], b.a[1], b.a[2]], [b.b[0], b.b[1], b.b[2]])
                && best.is_none_or(|(bt, _)| t < bt)
            {
                best = Some((t, i));
            }
        }
        let hover = best.filter(|(_, i)| *i > 0).map(|(_, i)| i);
        if hover != self.hover {
            self.hover = hover;
            if let Some(i) = hover {
                let _ = self.hover_buf.write_slice(0, &self.boxes[i..i + 1]);
            }
        }
        let target = match best {
            Some((t, _)) => [eye[0] + rd[0] * t, eye[1] + rd[1] * t, eye[2] + rd[2] * t],
            None => [
                eye[0] + rd[0] * 30.0,
                eye[1] + rd[1] * 30.0,
                eye[2] + rd[2] * 30.0,
            ],
        };
        let k = (10.0 * dt).min(1.0);
        for i in 0..3 {
            self.light_pos[i] += (target[i] - self.light_pos[i]) * k;
        }
    }

    /// Moves the player.
    fn update(&mut self, dt: f32) {
        use KeyCode as K;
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
            mx -= cy;
            mz += sy;
        }
        if self.keys.contains(&K::KeyA) {
            mx += cy;
            mz -= sy;
        }
        let len = (mx * mx + mz * mz).sqrt();
        if len > 0.0 {
            let run = self.keys.contains(&K::ShiftLeft) || self.keys.contains(&K::ShiftRight);
            let speed = if run { 12.0 } else { 6.5 };
            self.pos.0 += mx / len * speed * dt;
            self.pos.1 += mz / len * speed * dt;
            let lim = ARENA - 1.0;
            self.pos.0 = self.pos.0.clamp(-lim, lim);
            self.pos.1 = self.pos.1.clamp(-lim, lim);
        }
        self.flash *= (-6.0 * dt).exp();
    }

    /// Fills the camera buffer for this frame.
    fn write_cam(&self, eye: [f32; 3], f: [f32; 3], r: [f32; 3], u: [f32; 3]) -> gpux::Result<()> {
        let aspect = self.w as f32 / self.h.max(1) as f32;
        let vp = mat4_mul(
            &proj_matrix(FOV, aspect, 0.1, 200.0),
            &view_matrix(eye, r, u, f),
        );
        let light_eye = [SUN[0] * 50.0, SUN[1] * 50.0, SUN[2] * 50.0];
        let lvp = mat4_mul(
            &ortho_matrix(70.0, 70.0, 10.0, 100.0),
            &look_at(light_eye, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        );
        let time = self.start.elapsed().as_secs_f32();
        let intensity = 1.4 + self.flash;
        let mut cam = [0.0f32; 60];
        cam[..16].copy_from_slice(&vp);
        cam[16..32].copy_from_slice(&lvp);
        cam[32..36].copy_from_slice(&[eye[0], eye[1], eye[2], time]);
        cam[36..40].copy_from_slice(&[SUN[0], SUN[1], SUN[2], (FOV * 0.5).tan()]);
        cam[40..44].copy_from_slice(&[
            self.light_pos[0],
            self.light_pos[1],
            self.light_pos[2],
            intensity,
        ]);
        cam[44..48].copy_from_slice(&[r[0], r[1], r[2], 0.0]);
        cam[48..52].copy_from_slice(&[u[0], u[1], u[2], 0.0]);
        cam[52..56].copy_from_slice(&[f[0], f[1], f[2], 0.0]);
        cam[56..60].copy_from_slice(&[self.w as f32, self.h as f32, 0.0, 0.0]);
        self.cam_buf.write_slice(0, &cam)
    }

    /// One frame: simulate, shadow pass (once), then five draws into the
    /// canvas.
    fn frame(&mut self) -> gpux::Result<()> {
        let now = Instant::now();
        let dt = now.duration_since(self.last).as_secs_f32().min(1.0 / 30.0);
        self.last = now;
        self.update(dt);
        let (f, r, u) = basis(self.yaw, self.pitch);
        let eye = [self.pos.0, EYE, self.pos.1];
        self.pick(eye, f, dt);
        // Continuous fountain on the obelisk.
        self.spawn([0.0, 6.7, -13.0], 6, 2.6);
        self.sim_buf.write_slice(0, &[dt, 0.0, 0.0, 0.0])?;
        // Reset the indirect record: 6 vertices, 0 instances; the kernel
        // counts the living particles into it.
        self.args_buf.write_slice(0, &[6u32, 0, 0, 0])?;
        self.kernel.dispatch_bindings(
            &[
                Binding::buffer(&self.parts_buf),
                Binding::buffer(&self.sim_buf),
                Binding::buffer(&self.args_buf),
                Binding::buffer(&self.alive_buf),
            ],
            [(PARTICLES / 64) as u32, 1, 1],
        )?;
        self.write_cam(eye, f, r, u)?;
        // Bindings shared by the lit passes of the main shader.
        let main_tex = vec![
            Binding::image(&self.atlas),
            Binding::sampler(&self.samp_lin),
            Binding::image(&self.shadow_depth),
            Binding::sampler(&self.samp_cmp),
        ];
        // The scene and the sun never change, so the shadow map is rendered
        // once. The pass must not bind the map it writes; a placeholder
        // depth texture occupies the slot instead.
        if !self.shadow_ready {
            let shadow_tex = vec![
                Binding::image(&self.atlas),
                Binding::sampler(&self.samp_lin),
                Binding::image(&self.dummy_depth),
                Binding::sampler(&self.samp_cmp),
            ];
            self.mode_buf.write_slice(0, &[2.0f32, 0.0, 0.0, 0.0])?;
            let shadow_draw = DrawSpec::build()
                .vertices(20)
                .instances(self.nboxes)
                .clear([0.0, 0.0, 0.0, 1.0])
                .depth_clear(1.0)
                .buffers(vec![
                    self.cam_buf.clone(),
                    self.boxes_buf.clone(),
                    self.vert_buf.clone(),
                    self.mode_buf.clone(),
                ])
                .bindings(shadow_tex)
                .indices(self.index_buf.clone())
                .depth(self.shadow_depth.clone())
                .finish();
            self.shadow_dummy.draw(&self.pipes.shadow, &shadow_draw)?;
            self.shadow_ready = true;
        }
        let Some(mut frame) = self.canvas.next_frame()? else {
            return Ok(());
        };
        self.mode_buf.write_slice(0, &[0.0f32, 0.0, 0.0, 0.0])?;
        let scene_draw = DrawSpec::build()
            .vertices(20)
            .instances(self.nboxes)
            .clear(HORIZON)
            .depth_clear(1.0)
            .stencil_clear(0)
            .buffers(vec![
                self.cam_buf.clone(),
                self.boxes_buf.clone(),
                self.vert_buf.clone(),
                self.mode_buf.clone(),
            ])
            .bindings(main_tex.clone())
            .indices(self.index_buf.clone())
            .depth(self.depth_main.clone())
            .finish();
        frame.draw(&self.pipes.scene, &scene_draw)?;
        // Only the living particles are drawn: the count comes from the
        // kernel through the indirect record.
        let particle_draw = DrawSpec::build()
            .indirect(self.args_buf.clone())
            .buffers(vec![
                self.cam_buf.clone(),
                self.parts_buf.clone(),
                self.alive_buf.clone(),
            ])
            .depth(self.depth_main.clone())
            .finish();
        frame.draw(&self.pipes.particle, &particle_draw)?;
        if self.hover.is_some() {
            self.mode_buf.write_slice(0, &[1.0f32, 0.0, 0.0, 0.0])?;
            let outline_draw = DrawSpec::build()
                .vertices(20)
                .instances(1)
                .buffers(vec![
                    self.cam_buf.clone(),
                    self.hover_buf.clone(),
                    self.vert_buf.clone(),
                    self.mode_buf.clone(),
                ])
                .bindings(main_tex)
                .indices(self.index_buf.clone())
                .depth(self.depth_main.clone())
                .finish();
            frame.draw(&self.pipes.outline, &outline_draw)?;
        }
        self.hud_buf.write_slice(0, &[0.0f32, 0.0, 0.0, 0.0])?;
        let sky_draw = DrawSpec::build()
            .vertices(3)
            .stencil_ref(0)
            .buffers(vec![self.cam_buf.clone(), self.hud_buf.clone()])
            .depth(self.depth_main.clone())
            .finish();
        frame.draw(&self.pipes.sky, &sky_draw)?;
        let hover_flag = if self.hover.is_some() { 1.0 } else { 0.0 };
        self.hud_buf
            .write_slice(0, &[1.0f32, hover_flag, self.flash.min(1.0), 0.0])?;
        let hud_draw = DrawSpec::build()
            .vertices(3)
            .buffers(vec![self.cam_buf.clone(), self.hud_buf.clone()])
            .finish();
        frame.draw(&self.pipes.hud, &hud_draw)?;
        frame.present()
    }
}

/// Winit glue.
struct App {
    /// The game once the window exists.
    world: Option<World>,
}

impl ApplicationHandler for App {
    fn device_event(&mut self, _el: &ActiveEventLoop, _id: DeviceId, ev: DeviceEvent) {
        let DeviceEvent::MouseMotion { delta } = ev else {
            return;
        };
        if let Some(w) = &mut self.world {
            w.look(-delta.0, delta.1);
        }
    }
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.world.is_some() {
            return;
        }
        let attrs = WindowAttributes::default()
            .with_title("gpux light arena")
            .with_inner_size(PhysicalSize::new(1100u32, 700u32));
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
                    w.set_grab(false);
                }
            }
            WindowEvent::KeyboardInput { ref event, .. } => {
                if let Some(w) = &mut self.world {
                    w.key(event);
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                if let Some(w) = &mut self.world
                    && state == ElementState::Pressed
                {
                    match button {
                        MouseButton::Right => w.set_grab(!w.grabbed),
                        MouseButton::Left => {
                            if !w.grabbed {
                                w.set_grab(true);
                            } else {
                                w.fire();
                            }
                        }
                        _ => {}
                    }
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
                                    .samples(4)
                                    .finish()
                                    .expect("window and size provided");
                                match w.gpu.create_canvas(&spec) {
                                    Ok(c) => {
                                        w.canvas = c;
                                        if let Err(e) = w.resize(cw, ch) {
                                            eprintln!("depth recreation failed: {e}");
                                            el.exit();
                                            return;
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

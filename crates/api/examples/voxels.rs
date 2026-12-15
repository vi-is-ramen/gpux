//! Tiny voxel sandbox on gpux + winit.

use std::collections::HashSet;
use std::sync::Arc;
use std::time::Instant;

use gpux::{
    Blend, Buffer, Canvas, CanvasSpec, DrawSpec, ErrorKind, Gpu, GpuOptions, Pipeline,
    PipelineSpec, PixelFormat,
};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{DeviceEvent, DeviceId, ElementState, KeyEvent, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window as WinitWindow, WindowAttributes, WindowId};

/// World dimensions, in blocks.
const W: i32 = 32;
const H: i32 = 16;
const D: i32 = 32;
/// How far the player can dig or place.
const REACH: f32 = 64.0;
/// Vertical field of view.
const FOV: f32 = 70.0f32.to_radians();

/// Ray-marched world. cam: 0 eye+time, 1 forward+tan(fov/2), 2 right+aspect,
/// 3 up, 4 dimensions+reach, 5 selected cell+valid, 6 resolution.
const WORLD: &str = r#"
@group(0) @binding(0) var<storage, read> cam: array<vec4<f32>, 7>;
@group(0) @binding(1) var<storage, read> world: array<u32>;

fn at(p: vec3<i32>, dim: vec3<i32>) -> u32 {
    if (p.x < 0 || p.y < 0 || p.z < 0 ||
        p.x >= dim.x || p.y >= dim.y || p.z >= dim.z) { return 0u; }
    return world[u32(p.x) + u32(dim.x) * (u32(p.z) + u32(dim.z) * u32(p.y))];
}

fn palette(m: u32) -> vec3<f32> {
    if (m == 1u) { return vec3<f32>(0.30, 0.62, 0.28); }
    if (m == 2u) { return vec3<f32>(0.52, 0.50, 0.47); }
    if (m == 3u) { return vec3<f32>(0.62, 0.34, 0.26); }
    return vec3<f32>(0.22, 0.70, 0.85);
}

struct Hit { t: f32, mat: u32, axis: i32, cell: vec3<i32> };

// Amanatides-Woo grid traversal, bounded so it always terminates.
fn trace(ro: vec3<f32>, rd: vec3<f32>, dim: vec3<i32>, reach: f32) -> Hit {
    var h: Hit;
    h.t = reach; h.mat = 0u; h.axis = 0; h.cell = vec3<i32>(0);
    var ip = vec3<i32>(floor(ro));
    let ard = max(abs(rd), vec3<f32>(1e-6));
    let delta = 1.0 / ard;
    let step = vec3<i32>(sign(rd));
    let f = ro - floor(ro);
    var tmax = select(f, vec3<f32>(1.0) - f, rd > vec3<f32>(0.0)) * delta;
    var t = 0.0;
    for (var i = 0; i < 256; i = i + 1) {
        let m = at(ip, dim);
        if (m != 0u) { h.t = t; h.mat = m; h.cell = ip; return h; }
        if (tmax.x <= tmax.y && tmax.x <= tmax.z) {
            t = tmax.x; ip.x = ip.x + step.x; tmax.x = tmax.x + delta.x; h.axis = 0;
        } else if (tmax.y <= tmax.z) {
            t = tmax.y; ip.y = ip.y + step.y; tmax.y = tmax.y + delta.y; h.axis = 1;
        } else {
            t = tmax.z; ip.z = ip.z + step.z; tmax.z = tmax.z + delta.z; h.axis = 2;
        }
        if (t > reach) { break; }
    }
    return h;
}

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var p = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    return vec4<f32>(p[i], 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let res = cam[6].xy;
    let ndc = vec2<f32>(2.0 * frag.x / res.x - 1.0, 1.0 - 2.0 * frag.y / res.y);
    let ro = cam[0].xyz;
    let rd = normalize(cam[1].xyz
        + cam[2].xyz * (ndc.x * cam[2].w * cam[1].w)
        + cam[3].xyz * (ndc.y * cam[1].w));
    let dim = vec3<i32>(cam[4].xyz);
    let h = trace(ro, rd, dim, cam[4].w);

    let sky = mix(vec3<f32>(0.64, 0.76, 0.92), vec3<f32>(0.26, 0.44, 0.78),
                  clamp(rd.y, 0.0, 1.0));
    if (h.mat == 0u) { return vec4<f32>(sky, 1.0); }

    var n = vec3<f32>(0.0, 0.0, -sign(rd.z));
    if (h.axis == 0) { n = vec3<f32>(-sign(rd.x), 0.0, 0.0); }
    if (h.axis == 1) { n = vec3<f32>(0.0, -sign(rd.y), 0.0); }
    let sun = normalize(vec3<f32>(0.5, 0.9, 0.3));
    var col = palette(h.mat) * (0.35 + 0.75 * max(dot(n, sun), 0.0));

    // Outline the block under the crosshair.
    if (cam[5].w > 0.5 && all(h.cell == vec3<i32>(cam[5].xyz))) {
        let hp = ro + rd * h.t;
        let l = hp - floor(hp);
        var uv = vec2<f32>(l.y, l.z);
        if (h.axis == 1) { uv = vec2<f32>(l.x, l.z); }
        if (h.axis == 2) { uv = vec2<f32>(l.x, l.y); }
        let e = min(min(uv.x, uv.y), min(1.0 - uv.x, 1.0 - uv.y));
        col = mix(vec3<f32>(1.0), col, smoothstep(0.02, 0.05, e));
    }
    return vec4<f32>(mix(col, sky, smoothstep(18.0, 42.0, h.t)), 1.0);
}
"#;

/// HUD: crosshair, hotbar and a remaining-blocks bar. ui[0] = resolution,
/// selected material, fraction left; ui[1] = dug, placed.
const HUD: &str = r#"
@group(0) @binding(0) var<storage, read> ui: array<vec4<f32>, 2>;

fn swatch(m: i32) -> vec3<f32> {
    if (m == 1) { return vec3<f32>(0.30, 0.62, 0.28); }
    if (m == 2) { return vec3<f32>(0.52, 0.50, 0.47); }
    if (m == 3) { return vec3<f32>(0.62, 0.34, 0.26); }
    return vec3<f32>(0.22, 0.70, 0.85);
}

// Signed-box coverage, antialiased over `soft` pixels.
fn rect(p: vec2<f32>, c: vec2<f32>, half: vec2<f32>, soft: f32) -> f32 {
    let d = abs(p - c) - half;
    let sd = length(max(d, vec2<f32>(0.0))) + min(max(d.x, d.y), 0.0);
    return 1.0 - smoothstep(0.0, soft, sd);
}

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var p = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    return vec4<f32>(p[i], 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let res = ui[0].xy;
    let p = frag.xy;
    let c = res * 0.5;
    var col = vec3<f32>(0.0);
    var a = 0.0;

    // Crosshair.
    let d = abs(p - c);
    let cross = select(0.0, 1.0,
        (d.x < 1.0 && d.y > 4.0 && d.y < 11.0) ||
        (d.y < 1.0 && d.x > 4.0 && d.x < 11.0));
    col = mix(col, vec3<f32>(1.0), cross);
    a = max(a, cross * 0.85);

    // Hotbar.
    let sel = i32(ui[0].z);
    for (var i = 0; i < 4; i = i + 1) {
        let center = vec2<f32>(c.x + (f32(i) - 1.5) * 44.0, res.y - 40.0);
        let fill = rect(p, center, vec2<f32>(16.0), 1.5);
        let frame = clamp(rect(p, center, vec2<f32>(20.0), 1.5) - fill, 0.0, 1.0);
        col = mix(col, swatch(i + 1), fill);
        a = max(a, fill * 0.9);
        let on = select(0.25, 1.0, i + 1 == sel);
        col = mix(col, vec3<f32>(1.0), frame * on);
        a = max(a, frame * on);
    }

    // Blocks left.
    let frac = clamp(ui[0].w, 0.0, 1.0);
    let bg = rect(p, vec2<f32>(84.0, 24.0), vec2<f32>(60.0, 5.0), 1.5);
    col = mix(col, vec3<f32>(0.0), bg);
    a = max(a, bg * 0.45);
    let fg = rect(p, vec2<f32>(24.0 + 60.0 * frac, 24.0), vec2<f32>(60.0 * frac, 3.0), 1.5);
    col = mix(col, vec3<f32>(0.45, 0.85, 0.55), fg);
    a = max(a, fg);

    return vec4<f32>(col, a);
}
"#;

/// Flat index of a cell, matching the shader.
fn index(x: i32, y: i32, z: i32) -> usize {
    (x + W * (z + D * y)) as usize
}

/// Cell containing a world position.
fn cell(p: [f32; 3]) -> [i32; 3] {
    [
        p[0].floor() as i32,
        p[1].floor() as i32,
        p[2].floor() as i32,
    ]
}

/// Camera basis from yaw and pitch: forward, right, up.
fn basis(yaw: f32, pitch: f32) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let (sy, cy) = yaw.sin_cos();
    let (sp, cp) = pitch.sin_cos();
    (
        [sy * cp, sp, cy * cp],
        [-cy, 0.0, sy],
        [-sy * sp, cp, -cy * sp],
    )
}

/// Rolling hills with a grass cap, stone below and occasional crystal.
fn generate() -> Vec<u32> {
    let mut v = vec![0u32; (W * H * D) as usize];
    for x in 0..W {
        for z in 0..D {
            let h = (5.0 + 2.0 * (x as f32 * 0.4).sin() + 2.0 * (z as f32 * 0.33).cos())
                .clamp(1.0, (H - 2) as f32) as i32;
            for y in 0..h {
                let hash = (x.wrapping_mul(73856093)
                    ^ y.wrapping_mul(19349663)
                    ^ z.wrapping_mul(83492791)) as u32;
                v[index(x, y, z)] = if y == h - 1 {
                    1
                } else if hash.is_multiple_of(23) {
                    4
                } else if y > h - 4 {
                    2
                } else {
                    3
                };
            }
        }
    }
    v
}

/// Both pipelines for a canvas of this format and sample count.
fn pipes(gpu: &Gpu, fmt: PixelFormat, smp: u32) -> gpux::Result<(Pipeline, Pipeline)> {
    let make = |code: &str, blend: gpux::Blend| {
        gpu.create_pipeline(
            &PipelineSpec::build()
                .code(code.to_owned())
                .format(fmt)
                .samples(smp)
                .blend(blend)
                .finish()
                .expect("code provided"),
        )
    };
    Ok((make(WORLD, Blend::Replace)?, make(HUD, Blend::Alpha)?))
}

struct Game {
    gpu: Gpu,
    window: Arc<WinitWindow>,
    canvas: Canvas,
    canvas_spec: CanvasSpec,
    world_pipe: Pipeline,
    hud_pipe: Pipeline,
    voxels: Vec<u32>,
    world_buf: Buffer,
    cam_buf: Buffer,
    ui_buf: Buffer,
    pos: [f32; 3],
    yaw: f32,
    pitch: f32,
    keys: HashSet<KeyCode>,
    grabbed: bool,
    selected: u32,
    left: u32,
    total: u32,
    w: u32,
    h: u32,
    start: Instant,
    last: Instant,
}

impl Game {
    fn new(window: Arc<WinitWindow>) -> gpux::Result<Game> {
        let size = window.inner_size();
        let (w, h) = (size.width.max(1), size.height.max(1));
        let canvas_spec = CanvasSpec::build()
            .window_of(window.clone())
            .size((w, h))
            .finish()
            .expect("window and size provided");
        let (gpu, canvas) = Canvas::open_blocking(GpuOptions::build().finish(), &canvas_spec)?;
        let (world_pipe, hud_pipe) = pipes(&gpu, canvas.format(), canvas.samples())?;

        let voxels = generate();
        let total = voxels.iter().filter(|m| **m != 0).count() as u32;
        let world_buf = gpu.create_buffer_from(&voxels)?;
        let cam_buf = gpu.create_buffer_from(&[0.0f32; 28])?;
        let ui_buf = gpu.create_buffer_from(&[0.0f32; 8])?;

        Ok(Game {
            gpu,
            window,
            canvas,
            canvas_spec,
            world_pipe,
            hud_pipe,
            voxels,
            world_buf,
            cam_buf,
            ui_buf,
            pos: [16.0, 10.0, 26.0],
            yaw: std::f32::consts::PI,
            pitch: -0.25,
            keys: HashSet::new(),
            grabbed: false,
            selected: 1,
            left: total,
            total,
            w,
            h,
            start: Instant::now(),
            last: Instant::now(),
        })
    }

    fn resize(&mut self, w: u32, h: u32) -> gpux::Result<()> {
        self.canvas.resize(w, h)?;
        if w > 0 && h > 0 {
            self.w = w;
            self.h = h;
        }
        Ok(())
    }

    fn grab(&mut self, on: bool) {
        self.grabbed = on;
        if on {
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

    fn key(&mut self, ev: &KeyEvent) {
        let PhysicalKey::Code(code) = ev.physical_key else {
            return;
        };
        if ev.state == ElementState::Pressed {
            self.keys.insert(code);
            match code {
                KeyCode::Escape => self.grab(false),
                KeyCode::Digit1 => self.selected = 1,
                KeyCode::Digit2 => self.selected = 2,
                KeyCode::Digit3 => self.selected = 3,
                KeyCode::Digit4 => self.selected = 4,
                _ => {}
            }
        } else {
            self.keys.remove(&code);
        }
    }

    fn look(&mut self, dx: f64, dy: f64) {
        if !self.grabbed {
            return;
        }
        self.yaw += dx as f32 * 0.0025;
        self.pitch = (self.pitch - dy as f32 * 0.0025).clamp(-1.5, 1.5);
    }

    fn get(&self, c: [i32; 3]) -> u32 {
        let [x, y, z] = c;
        if x < 0 || y < 0 || z < 0 || x >= W || y >= H || z >= D {
            return 0;
        }
        self.voxels[index(x, y, z)]
    }

    fn set(&mut self, c: [i32; 3], m: u32) -> gpux::Result<()> {
        let [x, y, z] = c;
        if x < 0 || y < 0 || z < 0 || x >= W || y >= H || z >= D {
            return Ok(());
        }
        let i = index(x, y, z);
        let old = self.voxels[i];
        if old == m {
            return Ok(());
        }
        self.voxels[i] = m;
        self.left = (self.left as i32 + if m == 0 { -1 } else { 1 }) as u32;
        // One u32: offset is a multiple of 4, length is 4.
        self.world_buf.write_slice((i * 4) as u64, &[m])
    }

    /// Cheap ray march on the CPU: (hit cell, the empty cell before it).
    fn pick(&self) -> Option<([i32; 3], [i32; 3])> {
        let (f, _, _) = basis(self.yaw, self.pitch);
        let mut prev = cell(self.pos);
        let mut t = 0.0;
        while t < REACH {
            t += 0.02;
            let p = [
                self.pos[0] + f[0] * t,
                self.pos[1] + f[1] * t,
                self.pos[2] + f[2] * t,
            ];
            let c = cell(p);
            if c == prev {
                continue;
            }
            if self.get(c) != 0 {
                return Some((c, prev));
            }
            prev = c;
        }
        None
    }

    fn dig(&mut self) -> gpux::Result<()> {
        match self.pick() {
            Some((hit, _)) => self.set(hit, 0),
            None => Ok(()),
        }
    }

    fn place(&mut self) -> gpux::Result<()> {
        match self.pick() {
            // Never wall yourself in.
            Some((_, prev)) if prev != cell(self.pos) => self.set(prev, self.selected),
            _ => Ok(()),
        }
    }

    fn update(&mut self, dt: f32) {
        use KeyCode as K;
        let (f, r, _) = basis(self.yaw, self.pitch);
        let mut m = [0.0f32; 3];
        let mut add = |v: [f32; 3], k: f32| {
            for i in 0..3 {
                m[i] += v[i] * k;
            }
        };
        if self.keys.contains(&K::KeyW) {
            add(f, 1.0);
        }
        if self.keys.contains(&K::KeyS) {
            add(f, -1.0);
        }
        if self.keys.contains(&K::KeyD) {
            add(r, 1.0);
        }
        if self.keys.contains(&K::KeyA) {
            add(r, -1.0);
        }
        if self.keys.contains(&K::Space) {
            m[1] += 1.0;
        }
        if self.keys.contains(&K::KeyC) {
            m[1] -= 1.0;
        }
        let len = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt();
        if len > 0.0 {
            let speed = if self.keys.contains(&K::ShiftLeft) {
                16.0
            } else {
                7.0
            };
            for i in 0..3 {
                self.pos[i] += m[i] / len * speed * dt;
            }
            self.pos[0] = self.pos[0].clamp(-6.0, W as f32 + 6.0);
            self.pos[1] = self.pos[1].clamp(0.5, H as f32 + 10.0);
            self.pos[2] = self.pos[2].clamp(-6.0, D as f32 + 6.0);
        }
    }

    fn frame(&mut self) -> gpux::Result<()> {
        let now = Instant::now();
        let dt = now.duration_since(self.last).as_secs_f32().min(1.0 / 30.0);
        self.last = now;
        self.update(dt);

        let (f, r, u) = basis(self.yaw, self.pitch);
        let target = self.pick().map(|(hit, _)| hit);
        let mut cam = [0.0f32; 28];
        cam[0..4].copy_from_slice(&[
            self.pos[0],
            self.pos[1],
            self.pos[2],
            self.start.elapsed().as_secs_f32(),
        ]);
        cam[4..8].copy_from_slice(&[f[0], f[1], f[2], (FOV * 0.5).tan()]);
        cam[8..12].copy_from_slice(&[r[0], r[1], r[2], self.w as f32 / self.h.max(1) as f32]);
        cam[12..16].copy_from_slice(&[u[0], u[1], u[2], 0.0]);
        cam[16..20].copy_from_slice(&[W as f32, H as f32, D as f32, REACH]);
        match target {
            Some(c) => cam[20..24].copy_from_slice(&[c[0] as f32, c[1] as f32, c[2] as f32, 1.0]),
            None => cam[20..24].copy_from_slice(&[0.0, 0.0, 0.0, 0.0]),
        }
        cam[24..28].copy_from_slice(&[self.w as f32, self.h as f32, 0.0, 0.0]);
        self.cam_buf.write_slice(0, &cam)?;
        self.ui_buf.write_slice(
            0,
            &[
                self.w as f32,
                self.h as f32,
                self.selected as f32,
                self.left as f32 / self.total.max(1) as f32,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
        )?;

        let Some(mut frame) = self.canvas.next_frame()? else {
            return Ok(());
        };
        let world = DrawSpec::build()
            .vertices(3)
            .buffers(vec![self.cam_buf.clone(), self.world_buf.clone()])
            .finish();
        frame.draw(&self.world_pipe, &world)?;
        let hud = DrawSpec::build()
            .vertices(3)
            .buffers(vec![self.ui_buf.clone()])
            .finish();
        frame.draw(&self.hud_pipe, &hud)?;
        frame.present()
    }

    fn recreate_canvas(&mut self) -> gpux::Result<()> {
        let (w, h) = self.canvas.size();
        let canvas = self
            .gpu
            .create_canvas(&self.canvas_spec.with_size((w, h)))?;
        if canvas.format() != self.canvas.format() || canvas.samples() != self.canvas.samples() {
            let (a, b) = pipes(&self.gpu, canvas.format(), canvas.samples())?;
            self.world_pipe = a;
            self.hud_pipe = b;
        }
        self.canvas = canvas;
        self.resize(w, h)
    }
}

struct App {
    game: Option<Game>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.game.is_some() {
            return;
        }
        let attrs = WindowAttributes::default()
            .with_title("gpux voxels")
            .with_inner_size(PhysicalSize::new(960u32, 600u32));
        let Ok(window) = el.create_window(attrs) else {
            el.exit();
            return;
        };
        let window = Arc::new(window);
        match Game::new(window.clone()) {
            Ok(g) => {
                self.game = Some(g);
                window.request_redraw();
            }
            Err(e) => {
                eprintln!("cannot start: {e}");
                el.exit();
            }
        }
    }

    fn device_event(&mut self, _: &ActiveEventLoop, _: DeviceId, ev: DeviceEvent) {
        if let (DeviceEvent::MouseMotion { delta }, Some(g)) = (ev, self.game.as_mut()) {
            g.look(-delta.0, delta.1);
        }
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _: WindowId, ev: WindowEvent) {
        let Some(g) = self.game.as_mut() else { return };
        match ev {
            WindowEvent::CloseRequested => el.exit(),
            WindowEvent::Focused(false) => {
                g.keys.clear();
                g.grab(false);
            }
            WindowEvent::KeyboardInput { ref event, .. } => g.key(event),
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button,
                ..
            } => {
                if !g.grabbed {
                    g.grab(true);
                } else {
                    let r = match button {
                        MouseButton::Left => g.dig(),
                        MouseButton::Right => g.place(),
                        _ => Ok(()),
                    };
                    if let Err(e) = r {
                        eprintln!("edit: {e}");
                    }
                }
            }
            WindowEvent::Resized(s) => {
                let _ = g.resize(s.width, s.height);
            }
            WindowEvent::RedrawRequested => {
                if let Err(e) = g.frame() {
                    match e.kind() {
                        ErrorKind::SurfaceLost => {
                            if let Err(e) = g.recreate_canvas() {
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
                g.window.request_redraw();
            }
            _ => {}
        }
    }
}

fn main() {
    let mut app = App { game: None };
    EventLoop::new()
        .expect("event loop")
        .run_app(&mut app)
        .expect("run_app");
}

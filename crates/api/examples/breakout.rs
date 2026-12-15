//! Tiny breakout-style game on gpux + winit, single file.
//!
//! Controls: Left/Right or A/D to move, Space/Enter to restart.

use std::sync::Arc;
use std::time::Instant;

use gpux::{
    Buffer, Canvas, CanvasSpec, DrawSpec, ErrorKind, Gpu, GpuOptions, Pipeline, PipelineSpec, Pod,
};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{ElementState, KeyEvent, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window as WinitWindow, WindowAttributes, WindowId};

const PADDLE_W: f32 = 110.0;
const PADDLE_H: f32 = 14.0;
const PADDLE_SPEED: f32 = 540.0;
const BALL_R: f32 = 8.0;
const BALL_SPEED: f32 = 380.0;
const MAX_BALL_SPEED: f32 = 720.0;
const MAX_BOUNCE: f32 = std::f32::consts::FRAC_PI_3;
const COLS: usize = 9;
const ROWS: usize = 5;
const MAX_SPRITES: usize = 3 + 2 + COLS * ROWS; // lives + paddle + ball + bricks

const ROW_COLORS: [[f32; 4]; ROWS] = [
    [0.95, 0.35, 0.35, 1.0],
    [0.95, 0.65, 0.30, 1.0],
    [0.95, 0.90, 0.35, 1.0],
    [0.45, 0.85, 0.45, 1.0],
    [0.45, 0.65, 0.95, 1.0],
];

/// One instanced quad: pixel rect (x, y, w, h) + RGBA color.
#[repr(C)]
#[derive(Clone, Copy, Pod)]
struct Sprite {
    rect: [f32; 4],
    color: [f32; 4],
}

/// One sprite per instance; the vertex stage expands instance_index into a quad.
const SHADER: &str = r#"
struct Sprite {
    rect: vec4<f32>,
    color: vec4<f32>,
};

@group(0) @binding(0) var<storage, read> screen: vec2<f32>;
@group(0) @binding(1) var<storage, read> sprites: array<Sprite>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32,
           @builtin(instance_index) ii: u32) -> VsOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 1.0),
    );
    let s = sprites[ii];
    let px = s.rect.xy + corners[vi] * s.rect.zw;
    let ndc = vec2<f32>(
        px.x / screen.x * 2.0 - 1.0,
        1.0 - px.y / screen.y * 2.0,
    );
    var out: VsOut;
    out.pos = vec4<f32>(ndc, 0.0, 1.0);
    out.color = s.color;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return in.color;
}
"#;

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Playing,
    Over,
    Won,
}

struct Block {
    rect: [f32; 4],
    alive: bool,
    color: [f32; 4],
}

struct Game {
    gpu: Gpu,
    window: Arc<WinitWindow>,
    canvas: Canvas,
    pipeline: Pipeline,
    screen_buf: Buffer,
    sprite_buf: Buffer,
    w: f32,
    h: f32,
    paddle_x: f32,
    ball: (f32, f32),
    vel: (f32, f32),
    speed: f32,
    serve_dir: f32,
    lives: u32,
    left: bool,
    right: bool,
    mode: Mode,
    blocks: Vec<Block>,
    last: Instant,
}

impl Game {
    /// Opens a GPU compatible with the window and sets the game up.
    fn new(window: Arc<WinitWindow>) -> gpux::Result<Game> {
        let size = window.inner_size();
        let (w, h) = (size.width.max(1), size.height.max(1));
        let canvas_spec = gpux::build! {
            CanvasSpec;
            window_of = window.clone(),
            size = (w, h),
        }
        .expect("window and size provided");
        let (gpu, canvas) = Canvas::open_blocking(GpuOptions::build().finish(), &canvas_spec)?;
        println!("running on {}", gpu.info().name());
        let pspec = gpux::build! {
            PipelineSpec;
            code = SHADER.to_owned(),
            format = canvas.format(),
            samples = canvas.samples(),
        }
        .expect("code provided");
        let pipeline = gpu.create_pipeline(&pspec)?;
        let screen_buf = gpu.create_buffer_from(&[w as f32, h as f32])?;
        let sprite_buf = gpu.create_buffer((MAX_SPRITES * std::mem::size_of::<Sprite>()) as u64)?;
        let mut g = Game {
            gpu,
            window,
            canvas,
            pipeline,
            screen_buf,
            sprite_buf,
            w: w as f32,
            h: h as f32,
            paddle_x: 0.0,
            ball: (0.0, 0.0),
            vel: (0.0, 0.0),
            speed: BALL_SPEED,
            serve_dir: 1.0,
            lives: 3,
            left: false,
            right: false,
            mode: Mode::Playing,
            blocks: Vec::new(),
            last: Instant::now(),
        };
        g.layout();
        g.reset();
        Ok(g)
    }

    /// Places bricks for the current window size (keeps alive flags).
    fn layout(&mut self) {
        let (margin, top, gap, bh) = (24.0, 56.0, 6.0, 20.0);
        let bw = ((self.w - margin * 2.0 - gap * (COLS as f32 - 1.0)) / COLS as f32).max(4.0);
        if self.blocks.is_empty() {
            for row in 0..ROWS {
                for _ in 0..COLS {
                    self.blocks.push(Block {
                        rect: [0.0; 4],
                        alive: true,
                        color: ROW_COLORS[row % ROW_COLORS.len()],
                    });
                }
            }
        }
        for (i, b) in self.blocks.iter_mut().enumerate() {
            b.rect = [
                margin + (i % COLS) as f32 * (bw + gap),
                top + (i / COLS) as f32 * (bh + gap),
                bw,
                bh,
            ];
        }
    }

    fn reset(&mut self) {
        self.lives = 3;
        self.speed = BALL_SPEED;
        self.paddle_x = (self.w - PADDLE_W) / 2.0;
        self.serve_dir = 1.0;
        for b in &mut self.blocks {
            b.alive = true;
        }
        self.mode = Mode::Playing;
        self.reset_ball();
    }

    fn reset_ball(&mut self) {
        self.ball = (self.w / 2.0, self.h - 78.0);
        let ang = 60f32.to_radians();
        self.vel = (
            self.serve_dir * ang.sin() * self.speed,
            -ang.cos() * self.speed,
        );
        self.serve_dir = -self.serve_dir;
    }

    fn resize(&mut self, width: u32, height: u32) -> gpux::Result<()> {
        self.canvas.resize(width, height)?;
        if width > 0 && height > 0 {
            self.w = width as f32;
            self.h = height as f32;
            self.screen_buf.write_slice(0, &[self.w, self.h])?;
            self.layout();
            self.paddle_x = self.paddle_x.clamp(0.0, (self.w - PADDLE_W).max(0.0));
        }
        Ok(())
    }

    fn key(&mut self, ev: &KeyEvent) {
        let pressed = ev.state == ElementState::Pressed;
        let PhysicalKey::Code(code) = ev.physical_key else {
            return;
        };
        match code {
            KeyCode::ArrowLeft | KeyCode::KeyA => self.left = pressed,
            KeyCode::ArrowRight | KeyCode::KeyD => self.right = pressed,
            KeyCode::Space | KeyCode::Enter if pressed && self.mode != Mode::Playing => {
                self.reset();
            }
            _ => {}
        }
    }

    fn update(&mut self, dt: f32) {
        if self.mode != Mode::Playing {
            return;
        }
        let dir = i32::from(self.right) - i32::from(self.left);
        self.paddle_x = (self.paddle_x + dir as f32 * PADDLE_SPEED * dt)
            .clamp(0.0, (self.w - PADDLE_W).max(0.0));
        self.ball.0 += self.vel.0 * dt;
        self.ball.1 += self.vel.1 * dt;
        // Walls.
        if self.ball.0 < BALL_R {
            self.ball.0 = BALL_R;
            self.vel.0 = self.vel.0.abs();
        }
        if self.ball.0 > self.w - BALL_R {
            self.ball.0 = self.w - BALL_R;
            self.vel.0 = -self.vel.0.abs();
        }
        if self.ball.1 < BALL_R {
            self.ball.1 = BALL_R;
            self.vel.1 = self.vel.1.abs();
        }
        // Paddle: bounce angle depends on where the ball hits.
        let paddle = [self.paddle_x, self.h - 48.0, PADDLE_W, PADDLE_H];
        if self.vel.1 > 0.0 && hit(self.ball, BALL_R, &paddle) {
            let off =
                ((self.ball.0 - (paddle[0] + PADDLE_W / 2.0)) / (PADDLE_W / 2.0)).clamp(-1.0, 1.0);
            let ang = off * MAX_BOUNCE;
            self.vel = (ang.sin() * self.speed, -ang.cos() * self.speed);
            self.ball.1 = paddle[1] - BALL_R;
        }
        // Bricks: at most one hit per frame.
        for b in self.blocks.iter_mut() {
            if b.alive && hit(self.ball, BALL_R, &b.rect) {
                let (bx, by, d) = (self.ball.0 - BALL_R, self.ball.1 - BALL_R, BALL_R * 2.0);
                let ox = (bx + d - b.rect[0]).min(b.rect[0] + b.rect[2] - bx);
                let oy = (by + d - b.rect[1]).min(b.rect[1] + b.rect[3] - by);
                if ox < oy {
                    self.vel.0 = -self.vel.0;
                } else {
                    self.vel.1 = -self.vel.1;
                }
                b.alive = false;
                self.speed = (self.speed * 1.02).min(MAX_BALL_SPEED);
                break;
            }
        }
        // Fell below the screen.
        if self.ball.1 - BALL_R > self.h {
            self.lives -= 1;
            if self.lives == 0 {
                self.mode = Mode::Over;
            } else {
                self.reset_ball();
            }
        }
        if self.blocks.iter().all(|b| !b.alive) {
            self.mode = Mode::Won;
        }
    }

    fn sprites(&self) -> Vec<Sprite> {
        let mut s = Vec::with_capacity(MAX_SPRITES);
        for i in 0..self.lives {
            s.push(Sprite {
                rect: [8.0 + i as f32 * 16.0, 8.0, 10.0, 10.0],
                color: [0.80, 0.85, 1.0, 1.0],
            });
        }
        s.push(Sprite {
            rect: [self.paddle_x, self.h - 48.0, PADDLE_W, PADDLE_H],
            color: [0.85, 0.90, 1.0, 1.0],
        });
        s.push(Sprite {
            rect: [
                self.ball.0 - BALL_R,
                self.ball.1 - BALL_R,
                BALL_R * 2.0,
                BALL_R * 2.0,
            ],
            color: [1.0, 0.85, 0.35, 1.0],
        });
        for b in &self.blocks {
            if b.alive {
                s.push(Sprite {
                    rect: b.rect,
                    color: b.color,
                });
            }
        }
        s
    }

    fn clear_color(&self) -> [f64; 4] {
        match self.mode {
            Mode::Playing => [0.02, 0.03, 0.09, 1.0],
            Mode::Over => [0.22, 0.02, 0.05, 1.0],
            Mode::Won => [0.02, 0.14, 0.07, 1.0],
        }
    }

    /// One game tick + one presented frame.
    fn frame(&mut self) -> gpux::Result<()> {
        let now = Instant::now();
        let dt = now.duration_since(self.last).as_secs_f32().min(1.0 / 30.0);
        self.last = now;
        self.update(dt);
        let sprites = self.sprites();
        self.sprite_buf.write_slice(0, &sprites)?;
        let draw = gpux::build! {
            DrawSpec;
            vertices = 6,
            instances = sprites.len() as u32,
            clear = self.clear_color(),
            buffers = vec![self.screen_buf.clone(), self.sprite_buf.clone()],
        };
        // .expect("vertices provided");
        let Some(mut frame) = self.canvas.next_frame()? else {
            return Ok(()); // minimized or occluded: skip
        };
        frame.draw(&self.pipeline, &draw)?;
        frame.present()
    }
}

/// Ball bounding box vs rect.
fn hit(ball: (f32, f32), r: f32, rect: &[f32; 4]) -> bool {
    let (bx, by, d) = (ball.0 - r, ball.1 - r, r * 2.0);
    bx < rect[0] + rect[2] && bx + d > rect[0] && by < rect[1] + rect[3] && by + d > rect[1]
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
            .with_title("gpux breakout")
            .with_inner_size(PhysicalSize::new(800u32, 600u32));
        let Ok(window) = el.create_window(attrs) else {
            el.exit();
            return;
        };
        let window = Arc::new(window);
        match Game::new(window.clone()) {
            Ok(game) => {
                self.game = Some(game);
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
                if let Some(g) = &mut self.game {
                    g.left = false;
                    g.right = false;
                }
            }
            WindowEvent::KeyboardInput { ref event, .. } => {
                if let Some(g) = &mut self.game {
                    g.key(event);
                }
            }
            WindowEvent::Resized(size) => {
                if let Some(g) = &mut self.game
                    && let Err(e) = g.resize(size.width, size.height)
                {
                    eprintln!("gpux resize: {e}");
                }
            }
            WindowEvent::RedrawRequested => {
                if let Some(g) = &mut self.game {
                    if let Err(e) = g.frame() {
                        match e.kind() {
                            ErrorKind::SurfaceLost => {
                                let (w, h) = g.canvas.size();
                                let spec = CanvasSpec::build()
                                    .window_of(g.window.clone())
                                    .size((w, h))
                                    .finish()
                                    .expect("window and size provided");
                                match g.gpu.create_canvas(&spec) {
                                    Ok(c) => g.canvas = c,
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
                    g.window.request_redraw();
                }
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

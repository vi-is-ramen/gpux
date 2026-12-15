//! Presentation to windows.

use std::{fmt, marker::PhantomData, sync::Arc};

use mac::struc;
use raw_window_handle::{
    DisplayHandle, HandleError, HasDisplayHandle, HasWindowHandle, WindowHandle,
};

use crate::{
    error::{Error, ErrorKind, Result},
    format::PixelFormat,
    gpu::{self, DisplaySource, Early, Gpu, GpuOptions},
    pipeline::{self, DrawSpec, Pipeline, Target},
    util::shield,
};

/// Anything a [`Canvas`] can be created on: a window or a similar native
/// surface owner. Implemented automatically for every type providing
/// `raw-window-handle` window and display handles (for example
/// `winit::window::Window`).
#[cfg(not(target_arch = "wasm32"))]
pub trait Window: HasWindowHandle + HasDisplayHandle + Send + Sync + 'static {}

#[cfg(not(target_arch = "wasm32"))]
impl<T> Window for T where T: HasWindowHandle + HasDisplayHandle + Send + Sync + 'static {}

/// Anything a [`Canvas`] can be created on: a window or a similar native
/// surface owner. Implemented automatically for every type providing
/// `raw-window-handle` window and display handles.
#[cfg(target_arch = "wasm32")]
pub trait Window: HasWindowHandle + HasDisplayHandle + 'static {}

#[cfg(target_arch = "wasm32")]
impl<T> Window for T where T: HasWindowHandle + HasDisplayHandle + 'static {}

/// A shared, type-erased window. Cloning shares the window.
#[derive(Clone)]
pub struct WindowRef {
    /// The shared window.
    inner: Arc<dyn Window>,
}

impl WindowRef {
    /// Wraps a shared window.
    pub fn new<W: Window>(window: Arc<W>) -> WindowRef {
        WindowRef { inner: window }
    }
}

impl fmt::Debug for WindowRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WindowRef").finish_non_exhaustive()
    }
}

impl HasWindowHandle for WindowRef {
    fn window_handle(&self) -> core::result::Result<WindowHandle<'_>, HandleError> {
        self.inner.window_handle()
    }
}

impl HasDisplayHandle for WindowRef {
    fn display_handle(&self) -> core::result::Result<DisplayHandle<'_>, HandleError> {
        self.inner.display_handle()
    }
}

/// How frames are paced. gpux falls back to `Vsync`, which every system
/// supports, when the preference is unavailable.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PresentMode {
    /// Frames wait for the display refresh (no tearing).
    #[default]
    Vsync,
    /// Like `Vsync`, but the newest frame replaces a waiting one, which
    /// lowers latency (no tearing), where supported.
    LowLatency,
    /// Frames are shown at once, possibly tearing, where supported.
    Immediate,
}

/// How the window contents combine with what is behind the window.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum AlphaMode {
    /// The window is opaque.
    #[default]
    Opaque,
    /// The alpha channel of the frame makes the window translucent, where
    /// the system supports it; otherwise the window stays opaque.
    Transparent,
}

/// Settings of a [`Canvas`]. Construct with `CanvasSpec::build()`; `window`,
/// `width` and `height` are required. The builder also offers
/// `window_of(Arc<W>)` and `size(width, height)`.
#[struc(build)]
#[derive(Clone, Debug)]
pub struct CanvasSpec {
    /// The window to present to.
    #[get]
    window: WindowRef,
    /// Width in pixels.
    #[get]
    width: u32,
    /// Height in pixels.
    #[get]
    height: u32,
    /// Frame pacing preference.
    #[get]
    #[default]
    present: PresentMode,
    /// Translucency preference.
    #[get]
    #[default]
    alpha: AlphaMode,
    /// Samples per pixel for multisampled drawing (1 for none). Pipelines
    /// drawing to the canvas need the same `samples`.
    #[get]
    #[default = 1]
    samples: u32,

    /// Allow reading frames back with [`Frame::read`] (screenshots). The
    /// window system must support copying from its images; otherwise
    /// creation fails with [`ErrorKind::Unsupported`].
    #[get]
    #[default]
    readable: bool,
}

impl CanvasSpec {
    /// Placement size modification of [CanvasSpec].
    pub fn with_size(&self, (width, height): (u32, u32)) -> Self {
        Self {
            width,
            height,
            ..self.clone()
        }
    }
}

impl NewCanvasSpec {
    /// Sets the window from any shared window.
    pub fn window_of<W: Window>(self, window: Arc<W>) -> Self {
        self.window(WindowRef::new(window))
    }

    /// Sets the width and the height.
    pub fn size(self, (width, height): (u32, u32)) -> Self {
        self.width(width).height(height)
    }
}

/// A window surface that frames can be drawn to and presented.
///
/// The canvas owns the surface configuration: it picks a pixel format
/// (see [`Canvas::format`]), reconfigures itself when the window changes,
/// and treats zero sizes (minimized windows) as "nothing to draw".
#[derive(Debug)]
pub struct Canvas {
    /// Owning GPU connection.
    gpu: Gpu,
    /// Backend surface; it keeps the window alive.
    surface: wgpu::Surface<'static>,
    /// Current backend configuration.
    config: wgpu::SurfaceConfiguration,
    /// Pixel format of the frames.
    format: PixelFormat,
    /// Samples per pixel.
    samples: u32,
    /// Hidden multisampled texture, resolved to the surface on every draw.
    msaa: Option<wgpu::Texture>,
    /// Whether the surface is configured (size is non-zero).
    configured: bool,
    /// Whether the surface should be reconfigured before the next frame.
    dirty: bool,
}

impl Canvas {
    /// Opens a GPU that can present to the window of `spec`, and a canvas
    /// for it. This is the recommended way to start: the adapter is chosen
    /// to be compatible with the window, and the window's display is passed
    /// to the backend (which the GL/GLES backend on Linux needs).
    pub async fn open(options: GpuOptions, spec: &CanvasSpec) -> Result<(Gpu, Canvas)> {
        #[cfg(not(target_arch = "wasm32"))]
        let display = Some(DisplaySource::new(spec.window.clone()));
        #[cfg(target_arch = "wasm32")]
        let display: Option<DisplaySource> = None;
        let window = spec.window.clone();
        let early = Early {
            display,
            make_surface: Box::new(move |instance: &wgpu::Instance| {
                shield(|| {
                    instance
                        .create_surface(window)
                        .map_err(|e| Error::new(ErrorKind::Unsupported, e.to_string()))
                })
            }),
        };
        let (gpu, surface) = gpu::open_with(options, Some(early)).await?;
        let surface = surface
            .ok_or_else(|| Error::new(ErrorKind::Internal, "the window surface was not created"))?;
        let canvas = Canvas::from_surface(&gpu, surface, spec)?;
        Ok((gpu, canvas))
    }

    /// Blocking variant of [`Canvas::open`]. Not available on wasm.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open_blocking(options: GpuOptions, spec: &CanvasSpec) -> Result<(Gpu, Canvas)> {
        crate::wait::block_on(Self::open(options, spec))
    }

    /// Creates a canvas on an already opened GPU; see
    /// [`Gpu::create_canvas`].
    ///
    /// Fails with [`ErrorKind::Unsupported`] if the window cannot be used
    /// with the GPU that `gpu` selected (possible on systems with several
    /// GPUs; use [`Canvas::open`] to avoid it) or exposes no pixel format
    /// gpux knows.
    pub(crate) fn create(gpu: &Gpu, spec: &CanvasSpec) -> Result<Canvas> {
        let window = spec.window.clone();
        let surface: wgpu::Surface<'static> = shield(|| {
            gpu.instance()
                .create_surface(window)
                .map_err(|e| Error::new(ErrorKind::Unsupported, e.to_string()))
        })?;
        Self::from_surface(gpu, surface, spec)
    }

    /// Configures a freshly created surface.
    fn from_surface(
        gpu: &Gpu,
        surface: wgpu::Surface<'static>,
        spec: &CanvasSpec,
    ) -> Result<Canvas> {
        if spec.samples == 0 {
            return Err(Error::new(
                ErrorKind::OutOfBounds,
                "the sample count must be at least 1",
            ));
        }
        let mut config = surface
            .get_default_config(gpu.adapter(), spec.width.max(1), spec.height.max(1))
            .ok_or_else(|| {
                Error::new(
                    ErrorKind::Unsupported,
                    "the selected GPU cannot present to this window",
                )
            })?;
        let capabilities = surface.get_capabilities(gpu.adapter());
        let (raw_format, format) = capabilities
            .formats
            .iter()
            .filter_map(|raw| PixelFormat::from_wgpu(*raw).map(|known| (*raw, known)))
            .min_by_key(|(_, known)| !known.is_srgb())
            .ok_or_else(|| {
                Error::new(
                    ErrorKind::Unsupported,
                    "the window supports none of the pixel formats known to gpux",
                )
            })?;
        let pick_alpha = |wanted: &[wgpu::CompositeAlphaMode]| {
            wanted
                .iter()
                .copied()
                .find(|mode| capabilities.alpha_modes.contains(mode))
        };
        if spec.readable {
            if !capabilities.usages.contains(wgpu::TextureUsages::COPY_SRC) {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    "the window cannot be read back (no copy-source usage)",
                ));
            }
            config.usage |= wgpu::TextureUsages::COPY_SRC;
        }
        config.format = raw_format;
        config.width = spec.width;
        config.height = spec.height;
        config.present_mode = match spec.present {
            PresentMode::Vsync => wgpu::PresentMode::Fifo,
            PresentMode::LowLatency => {
                if capabilities
                    .present_modes
                    .contains(&wgpu::PresentMode::Mailbox)
                {
                    wgpu::PresentMode::Mailbox
                } else {
                    wgpu::PresentMode::Fifo
                }
            }
            PresentMode::Immediate => wgpu::PresentMode::AutoNoVsync,
        };
        config.alpha_mode = match spec.alpha {
            AlphaMode::Opaque => pick_alpha(&[wgpu::CompositeAlphaMode::Opaque])
                .unwrap_or(wgpu::CompositeAlphaMode::Auto),
            AlphaMode::Transparent => pick_alpha(&[
                wgpu::CompositeAlphaMode::PreMultiplied,
                wgpu::CompositeAlphaMode::PostMultiplied,
            ])
            .unwrap_or(wgpu::CompositeAlphaMode::Auto),
        };
        let mut canvas = Canvas {
            gpu: gpu.clone(),
            surface,
            config,
            format,
            samples: spec.samples,
            msaa: None,
            configured: false,
            dirty: false,
        };
        if spec.width > 0 && spec.height > 0 {
            canvas.configure()?;
            canvas.configured = true;
        }
        Ok(canvas)
    }

    /// Pixel format of the frames. Create pipelines drawing to a canvas
    /// with this format.
    pub fn format(&self) -> PixelFormat {
        self.format
    }

    /// Samples per pixel of the frames.
    pub fn samples(&self) -> u32 {
        self.samples
    }

    /// Current size in pixels.
    pub fn size(&self) -> (u32, u32) {
        (self.config.width, self.config.height)
    }

    /// Changes the size. Call it when the window is resized; a zero size
    /// (minimized window) is allowed and pauses drawing.
    pub fn resize(&mut self, width: u32, height: u32) -> Result<()> {
        self.config.width = width;
        self.config.height = height;
        self.configured = width > 0 && height > 0;
        if self.configured {
            self.configure()?;
        } else {
            self.msaa = None;
        }
        Ok(())
    }

    /// Applies the configuration to the surface and recreates the
    /// multisampled texture.
    fn configure(&mut self) -> Result<()> {
        shield(|| {
            self.surface.configure(self.gpu.device(), &self.config);
            Ok(())
        })?;
        self.dirty = false;
        self.gpu.check()?;
        self.msaa = if self.samples > 1 {
            let texture = shield(|| {
                Ok(self.gpu.device().create_texture(&wgpu::TextureDescriptor {
                    label: Some("gpux-canvas-msaa"),
                    size: wgpu::Extent3d {
                        width: self.config.width,
                        height: self.config.height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: self.samples,
                    dimension: wgpu::TextureDimension::D2,
                    format: self.config.format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                }))
            })?;
            self.gpu.check()?;
            Some(texture)
        } else {
            None
        };
        Ok(())
    }

    /// Acquires the next frame to draw into.
    ///
    /// Returns `Ok(None)` when there is nothing to draw right now (window
    /// minimized, occluded, or the system is late); skip the frame and try
    /// again later. Returns [`ErrorKind::SurfaceLost`] when the canvas must
    /// be recreated.
    pub fn next_frame(&mut self) -> Result<Option<Frame<'_>>> {
        if !self.configured {
            return Ok(None);
        }
        if self.dirty {
            self.configure()?;
        }
        for attempt in 0..2 {
            let acquired = shield(|| Ok(self.surface.get_current_texture()))?;
            match acquired {
                wgpu::CurrentSurfaceTexture::Success(texture) => {
                    return self.make_frame(texture).map(Some);
                }
                wgpu::CurrentSurfaceTexture::Suboptimal(texture) => {
                    self.dirty = true;
                    return self.make_frame(texture).map(Some);
                }
                wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                    return Ok(None);
                }
                wgpu::CurrentSurfaceTexture::Outdated => {
                    if attempt == 0 {
                        self.configure()?;
                    }
                }
                wgpu::CurrentSurfaceTexture::Lost => {
                    return Err(Error::new(
                        ErrorKind::SurfaceLost,
                        "the surface was lost; create a new Canvas",
                    ));
                }
                wgpu::CurrentSurfaceTexture::Validation => {
                    self.gpu.check()?;
                    return Err(Error::new(
                        ErrorKind::Validation,
                        "acquiring the surface texture failed validation",
                    ));
                }
            }
        }
        Ok(None)
    }

    /// Wraps an acquired backend texture. The returned frame does not borrow
    /// the canvas; the caller ties the lifetime.
    fn make_frame<'a>(&self, texture: wgpu::SurfaceTexture) -> Result<Frame<'a>> {
        let (view, msaa_view) = shield(|| {
            let view = texture
                .texture
                .create_view(&wgpu::TextureViewDescriptor::default());
            let msaa_view = self
                .msaa
                .as_ref()
                .map(|msaa| msaa.create_view(&wgpu::TextureViewDescriptor::default()));
            Ok((view, msaa_view))
        })?;
        Ok(Frame {
            gpu: self.gpu.clone(),
            texture,
            view,
            msaa_view,
            format: self.format,
            samples: self.samples,
            size: self.size(),
            fresh: true,
            _canvas: PhantomData,
        })
    }

    /// Raw backend surface.
    ///
    /// # Safety
    ///
    /// Do not reconfigure or drop the surface behind the canvas's back, and
    /// do not hold a surface texture while calling canvas methods.
    #[cfg(feature = "unsafe-raw")]
    pub unsafe fn as_raw(&self) -> (&wgpu::Surface<'static>,) {
        (&self.surface,)
    }
}

/// One frame of a [`Canvas`]: draw into it, then [`Frame::present`] it.
///
/// A frame borrows its canvas mutably, so the canvas cannot be resized or
/// asked for another frame while one is alive. Dropping a frame without
/// presenting discards it.
#[derive(Debug)]
pub struct Frame<'canvas> {
    /// Owning GPU connection.
    gpu: Gpu,
    /// Backend surface texture.
    texture: wgpu::SurfaceTexture,
    /// View of the surface texture.
    view: wgpu::TextureView,
    /// View of the multisampled texture, if the canvas is multisampled.
    msaa_view: Option<wgpu::TextureView>,
    /// Pixel format of the texture.
    format: PixelFormat,
    /// Samples per pixel.
    samples: u32,
    /// Size in pixels.
    size: (u32, u32),
    /// Whether nothing was drawn yet (contents are undefined until then).
    fresh: bool,
    /// Ties the frame to its canvas.
    _canvas: PhantomData<&'canvas mut Canvas>,
}

impl Frame<'_> {
    /// Width in pixels.
    pub fn width(&self) -> u32 {
        self.size.0
    }

    /// Height in pixels.
    pub fn height(&self) -> u32 {
        self.size.1
    }

    /// Pixel format; equals [`Canvas::format`].
    pub fn format(&self) -> PixelFormat {
        self.format
    }

    /// Draws into the frame; see [`DrawSpec`]. The first draw of a frame
    /// clears to opaque black unless the spec names a clear color.
    pub fn draw(&mut self, pipeline: &Pipeline, spec: &DrawSpec) -> Result<()> {
        let fallback = self.fresh.then_some([0.0, 0.0, 0.0, 1.0]);
        let size = self.size;
        let target = match &self.msaa_view {
            Some(msaa) => Target {
                view: msaa,
                resolve: Some(&self.view),
                format: self.format,
                samples: self.samples,
                size,
                slice: None,
            },
            None => Target {
                view: &self.view,
                resolve: None,
                format: self.format,
                samples: 1,
                size,
                slice: None,
            },
        };
        pipeline::draw_to_view(&self.gpu, pipeline, &target, spec, fallback)?;
        self.fresh = false;
        Ok(())
    }

    /// Copies the pixels drawn so far back to the CPU, tightly packed, in
    /// [`Frame::format`] (usually BGRA). Needs `readable(true)` in the
    /// [`CanvasSpec`]; call it before [`Frame::present`].
    pub async fn read(&self) -> Result<Vec<u8>> {
        let region = self.readback_region();
        crate::image::read_texture(&self.gpu, &self.texture.texture, self.format, &region).await
    }

    /// Blocking variant of [`Frame::read`]. Not available on wasm.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_blocking(&self) -> Result<Vec<u8>> {
        let region = self.readback_region();
        crate::image::read_texture_blocking(&self.gpu, &self.texture.texture, self.format, &region)
    }

    /// The whole frame as a region.
    fn readback_region(&self) -> crate::image::Region {
        crate::image::Region::full(self.size.0, self.size.1, 1)
    }

    /// Shows the frame on screen.
    pub fn present(self) -> Result<()> {
        let Frame {
            gpu,
            texture,
            view,
            msaa_view,
            ..
        } = self;
        drop(view);
        drop(msaa_view);
        shield(|| {
            gpu.queue().present(texture);
            Ok(())
        })?;
        gpu.check()
    }

    /// Raw backend surface texture.
    ///
    /// # Safety
    ///
    /// Do not present or discard the texture yourself.
    #[cfg(feature = "unsafe-raw")]
    pub unsafe fn as_raw(&self) -> (&wgpu::SurfaceTexture,) {
        (&self.texture,)
    }
}

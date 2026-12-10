//! Canvases on the GPU, where GPUI hands out its device (Metal, on macOS):
//! a drawing is replayed into vello scenes ([`SceneTarget`]), rendered with
//! wgpu into textures GPUI samples where it paints them ([`Texture`]). The
//! whole drawing is rendered again each time it changes: about a
//! millisecond for a drawing that fills the screen, where the CPU takes
//! tens, and nothing is uploaded. What a scene cannot draw is rasterized
//! on the CPU instead ([`SceneTarget::fill`]).

use std::{f64::consts::TAU, rc::Rc, sync::Arc};

use nsh_core::{
    Color,
    canvas::{CanvasGradient, Composite, GradientShape},
    geometry::{Point, Points},
};
use tiny_skia as sk;
use vello::{
    Scene, kurbo,
    peniko::{self, BlendMode, Brush, Compose, Fill, Mix},
};

use super::{Affine, Clip, destructive};

/// A transform of pixmap coordinates as vello's.
pub(super) fn affine(m: Affine) -> kurbo::Affine {
    kurbo::Affine::new([m.a, m.b, m.c, m.d, m.e, m.f])
}

/// A path (pixmap coordinates) as vello's.
fn path(p: &sk::Path) -> kurbo::BezPath {
    let at = |p: sk::Point| kurbo::Point::new(p.x as f64, p.y as f64);
    let mut out = kurbo::BezPath::new();
    for segment in p.segments() {
        match segment {
            sk::PathSegment::MoveTo(p) => out.move_to(at(p)),
            sk::PathSegment::LineTo(p) => out.line_to(at(p)),
            sk::PathSegment::QuadTo(a, p) => out.quad_to(at(a), at(p)),
            sk::PathSegment::CubicTo(a, b, p) => out.curve_to(at(a), at(b), at(p)),
            sk::PathSegment::Close => out.close_path(),
        }
    }
    out
}

fn fill_rule(rule: sk::FillRule) -> Fill {
    match rule {
        sk::FillRule::Winding => Fill::NonZero,
        sk::FillRule::EvenOdd => Fill::EvenOdd,
    }
}

fn color(c: Color, alpha: f32) -> peniko::Color {
    let (r, g, b, a) = c.to_f64();
    peniko::Color::new([r as f32, g as f32, b as f32, a as f32 * alpha])
}

/// `c` at `alpha`; `None` when it paints nothing.
pub(super) fn solid(c: Color, alpha: f32) -> Option<Brush> {
    let c = color(c, alpha);
    (c.components[3] > 0.0).then_some(Brush::Solid(c))
}

/// `g` at `alpha`, and the transform from its coordinates to user space;
/// `None` when it paints nothing (as on the CPU: no stops, or no length).
pub(super) fn gradient(g: &CanvasGradient, alpha: f32) -> Option<(Brush, kurbo::Affine)> {
    if g.stops.is_empty() {
        return None;
    }
    let at = |p: Point<Points>| kurbo::Point::new(p.x.0 as f64, p.y.0 as f64);
    let (shape, to_user) = match g.shape {
        GradientShape::Linear { start, end } if start == end => return None,
        GradientShape::Linear { start, end } => (
            peniko::Gradient::new_linear(at(start), at(end)),
            kurbo::Affine::IDENTITY,
        ),
        GradientShape::Radial {
            start,
            start_radius,
            end,
            end_radius,
        } if start == end && start_radius == end_radius => return None,
        GradientShape::Radial {
            start,
            start_radius,
            end,
            end_radius,
        } => (
            peniko::Gradient::new_two_point_radial(
                at(start),
                start_radius.0,
                at(end),
                end_radius.0,
            ),
            kurbo::Affine::IDENTITY,
        ),
        // A sweep past its angles is padded, and canvas' goes round from
        // its start: a whole turn from 0, turned to the start.
        GradientShape::Conic {
            start_angle,
            center,
        } => (
            peniko::Gradient::new_sweep(kurbo::Point::ZERO, 0.0, TAU as f32),
            kurbo::Affine::translate(at(center).to_vec2())
                * kurbo::Affine::rotate(start_angle.0 as f64),
        ),
    };
    let stops: Vec<peniko::ColorStop> = g
        .stops
        .iter()
        .map(|&(offset, c)| peniko::ColorStop::from((offset.0, color(c, 1.0))))
        .collect();
    let shape = shape.with_stops(stops.as_slice()).multiply_alpha(alpha);
    Some((Brush::Gradient(shape), to_user))
}

/// An image's premultiplied pixels as vello's, made once per image: vello
/// uploads an image once and finds it again by its identity.
pub(super) fn image_data(pixmap: &Arc<sk::Pixmap>) -> peniko::ImageData {
    struct Pixels(Arc<sk::Pixmap>);
    impl AsRef<[u8]> for Pixels {
        fn as_ref(&self) -> &[u8] {
            self.0.data()
        }
    }
    peniko::ImageData {
        data: peniko::Blob::new(Arc::new(Pixels(pixmap.clone()))),
        format: peniko::ImageFormat::Rgba8,
        alpha_type: peniko::ImageAlphaType::AlphaPremultiplied,
        width: pixmap.width(),
        height: pixmap.height(),
    }
}

/// `image` at `alpha`, sampled bicubic (drawn much smaller than its
/// pixels) or bilinear, as on the CPU.
pub(super) fn image(image: &peniko::ImageData, alpha: f32, bicubic: bool) -> Brush {
    let quality = if bicubic {
        peniko::ImageQuality::High
    } else {
        peniko::ImageQuality::Medium
    };
    Brush::Image(
        peniko::ImageBrush::new(image.clone())
            .with_quality(quality)
            .with_alpha(alpha),
    )
}

/// Canvas' composite operations as vello's blend modes.
fn blend_mode(c: Composite) -> BlendMode {
    use Composite::*;
    let compose = |c| BlendMode::new(Mix::Normal, c);
    let mix = |m| BlendMode::new(m, Compose::SrcOver);
    match c {
        SourceOver => compose(Compose::SrcOver),
        SourceIn => compose(Compose::SrcIn),
        SourceOut => compose(Compose::SrcOut),
        SourceAtop => compose(Compose::SrcAtop),
        DestinationOver => compose(Compose::DestOver),
        DestinationIn => compose(Compose::DestIn),
        DestinationOut => compose(Compose::DestOut),
        DestinationAtop => compose(Compose::DestAtop),
        Lighter => compose(Compose::Plus),
        Copy => compose(Compose::Copy),
        Xor => compose(Compose::Xor),
        Multiply => mix(Mix::Multiply),
        Screen => mix(Mix::Screen),
        Overlay => mix(Mix::Overlay),
        Darken => mix(Mix::Darken),
        Lighten => mix(Mix::Lighten),
        ColorDodge => mix(Mix::ColorDodge),
        ColorBurn => mix(Mix::ColorBurn),
        HardLight => mix(Mix::HardLight),
        SoftLight => mix(Mix::SoftLight),
        Difference => mix(Mix::Difference),
        Exclusion => mix(Mix::Exclusion),
        Hue => mix(Mix::Hue),
        Saturation => mix(Mix::Saturation),
        Color => mix(Mix::Color),
        Luminosity => mix(Mix::Luminosity),
    }
}

/// The clips `clip` is made of, outermost first.
fn chain(clip: Option<&Rc<Clip>>) -> Vec<Rc<Clip>> {
    let mut chain = Vec::new();
    let mut at = clip;
    while let Some(c) = at {
        chain.push(c.clone());
        at = c.outer.as_ref();
    }
    chain.reverse();
    chain
}

/// What a replay paints into on the GPU: a scene.
pub(super) struct SceneTarget {
    scene: Scene,
    /// The clips the scene has a layer open for, outermost first: what is
    /// drawn source over goes in them, left open across draws.
    open: Vec<Rc<Clip>>,
    /// Its size, in pixmap pixels.
    size: (u32, u32),
}

impl SceneTarget {
    pub(super) fn new(size: (u32, u32)) -> Self {
        SceneTarget {
            scene: Scene::new(),
            open: Vec::new(),
            size,
        }
    }

    /// Fills `area` (pixmap coordinates) with `brush`, whose coordinates
    /// `brush_transform` takes to pixmap coordinates, combined with what is
    /// there by `composite`, inside `clip`. False when the scene cannot
    /// draw it: an operation that changes the canvas outside the shape
    /// (`destructive`) inside a clip, as a layer's clip bounds the pixels
    /// it changes but is not a coverage of them.
    pub(super) fn fill(
        &mut self,
        area: &sk::Path,
        rule: sk::FillRule,
        brush: &Brush,
        brush_transform: Option<kurbo::Affine>,
        composite: Composite,
        clip: Option<&Rc<Clip>>,
    ) -> bool {
        let chain = chain(clip);
        // An empty clip: nothing changes.
        if chain.iter().any(|c| c.path.is_none()) {
            return true;
        }
        let area = path(area);
        let style = fill_rule(rule);
        let identity = kurbo::Affine::IDENTITY;
        if composite == Composite::SourceOver {
            self.open(&chain);
            self.scene
                .fill(style, identity, brush, brush_transform, &area);
            return true;
        }
        if destructive(composite) && !chain.is_empty() {
            return false;
        }
        // The other operations combine the shape with the whole canvas: in
        // a layer of their own over it, not in the open clips' layers,
        // whose backdrop is only what was drawn in them. Its blend is
        // linear in what is drawn, so the innermost clip bounding the layer
        // is its coverage; the others clip what is drawn in it.
        self.open(&[]);
        let blend = blend_mode(composite);
        match chain.split_last() {
            None => {
                let (w, h) = self.size;
                let whole = kurbo::Rect::new(0.0, 0.0, w as f64, h as f64);
                self.scene
                    .push_layer(Fill::NonZero, blend, 1.0, identity, &whole);
            }
            Some((inner, outer)) => {
                let (p, r) = inner.path.as_ref().expect("an empty clip draws nothing");
                self.scene
                    .push_layer(fill_rule(*r), blend, 1.0, identity, &path(p));
                for c in outer {
                    let (p, r) = c.path.as_ref().expect("an empty clip draws nothing");
                    self.scene
                        .push_clip_layer(fill_rule(*r), identity, &path(p));
                }
            }
        }
        self.scene
            .fill(style, identity, brush, brush_transform, &area);
        for _ in 0..chain.len().max(1) {
            self.scene.pop_layer();
        }
        true
    }

    /// `clearRect`: `area` (pixmap coordinates, inside `clip`) becomes
    /// transparent.
    pub(super) fn clear(&mut self, area: &sk::Path, clip: Option<&Rc<Clip>>) {
        let opaque = Brush::Solid(peniko::Color::BLACK);
        let drawn = self.fill(
            area,
            sk::FillRule::Winding,
            &opaque,
            None,
            Composite::DestinationOut,
            clip,
        );
        debug_assert!(drawn, "destination-out is not destructive");
    }

    /// The scene, its clips closed.
    pub(super) fn finish(mut self) -> Scene {
        self.open(&[]);
        self.scene
    }

    /// Leaves a layer open for each clip of `chain`: closes those for
    /// clips not in it, opens those for the clips not open.
    fn open(&mut self, chain: &[Rc<Clip>]) {
        let keep = self
            .open
            .iter()
            .zip(chain)
            .take_while(|(a, b)| Rc::ptr_eq(a, b))
            .count();
        for _ in keep..self.open.len() {
            self.scene.pop_layer();
        }
        self.open.truncate(keep);
        for c in &chain[keep..] {
            let (p, r) = c.path.as_ref().expect("an empty clip draws nothing");
            self.scene
                .push_clip_layer(fill_rule(*r), kurbo::Affine::IDENTITY, &path(p));
            self.open.push(c.clone());
        }
    }
}

#[cfg(target_os = "macos")]
pub(super) use metal::{Texture, gpu};

#[cfg(all(test, target_os = "macos"))]
pub(super) use metal::render_for_test;

#[cfg(not(target_os = "macos"))]
pub(super) use none::{Texture, gpu};

/// GPUI draws with Metal here: its device and queue, as wgpu's.
#[cfg(target_os = "macos")]
mod metal {
    use std::sync::{
        Mutex, OnceLock,
        atomic::{AtomicBool, Ordering},
    };

    use anyhow::Context as _;
    use futures_util::FutureExt as _;
    use objc2_metal::MTLDevice as _;
    use vello::{kurbo, peniko};
    use wgpu::hal;

    /// GPUI's device and the queue its frames are committed on, as wgpu's,
    /// and the renderer of scenes on them.
    pub(in crate::canvas) struct Gpu {
        device: wgpu::Device,
        queue: wgpu::Queue,
        renderer: Mutex<vello::Renderer>,
        /// Rendering failed: canvases are rasterized on the CPU from then.
        failed: AtomicBool,
    }

    /// The process' one, as GPUI's Metal device and queue are: made once,
    /// never dropped.
    static GPU: OnceLock<Option<Gpu>> = OnceLock::new();

    /// The GPU canvases are rendered on, made when one is first drawn;
    /// `None` before GPUI's renderer is up, without a GPU, or after
    /// rendering failed.
    pub(in crate::canvas) fn gpu() -> Option<&'static Gpu> {
        let gpu = match GPU.get() {
            Some(gpu) => gpu,
            None => {
                let (device, queue) = gpui_apple::metal_context()?;
                GPU.get_or_init(|| match Gpu::new(device, queue) {
                    Ok(gpu) => Some(gpu),
                    Err(e) => {
                        log::warn!("canvas: rasterized on the CPU: {e:#}");
                        None
                    }
                })
            }
        };
        gpu.as_ref()
            .filter(|gpu| !gpu.failed.load(Ordering::Relaxed))
    }

    impl Gpu {
        fn new(
            device: objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLDevice>>,
            queue: objc2::rc::Retained<
                objc2::runtime::ProtocolObject<dyn objc2_metal::MTLCommandQueue>,
            >,
        ) -> anyhow::Result<Gpu> {
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
                backends: wgpu::Backends::METAL,
                ..wgpu::InstanceDescriptor::new_without_display_handle()
            });
            let registry = device.registryID();
            let adapter = instance
                .enumerate_adapters(wgpu::Backends::METAL)
                .now_or_never()
                .context("wgpu's adapters are not ready")?
                .into_iter()
                // SAFETY: the adapter's device is only read.
                .find(|a| {
                    unsafe { a.as_hal::<hal::api::Metal>() }
                        .is_some_and(|a| a.raw_device().registryID() == registry)
                })
                .context("wgpu has no adapter for GPUI's Metal device")?;
            let features = wgpu::Features::empty();
            let limits = adapter.limits();
            let open = hal::OpenDevice::<hal::api::Metal> {
                // SAFETY: GPUI's live device is the adapter's (the same
                // registry id), with the adapter's own features and limits.
                device: unsafe { hal::metal::Device::device_from_raw(device, features, &limits) },
                // SAFETY: GPUI's live queue, on that device. Command buffers
                // wgpu commits on it run before the frames GPUI commits
                // after, which sample what they wrote.
                queue: unsafe { hal::metal::Queue::queue_from_raw(queue, 1.0) },
            };
            // SAFETY: the device was made from this adapter's device, and
            // asks for no more than it has.
            let (device, queue) = unsafe {
                adapter.create_device_from_hal(
                    open,
                    &wgpu::DeviceDescriptor {
                        label: Some("nsh canvas"),
                        required_features: features,
                        required_limits: limits,
                        ..Default::default()
                    },
                )
            }?;
            let renderer = vello::Renderer::new(
                &device,
                vello::RendererOptions {
                    use_cpu: false,
                    antialiasing_support: vello::AaSupport::area_only(),
                    num_init_threads: None,
                    pipeline_cache: None,
                },
            )
            .map_err(|e| anyhow::anyhow!("vello: {e}"))?;
            Ok(Gpu {
                device,
                queue,
                renderer: Mutex::new(renderer),
                failed: AtomicBool::new(false),
            })
        }

        /// A `width` × `height` texture for scenes.
        pub(in crate::canvas) fn texture(
            &self,
            (width, height): (u32, u32),
        ) -> anyhow::Result<Texture> {
            let size = gpui::size(
                gpui::DevicePixels(width as i32),
                gpui::DevicePixels(height as i32),
            );
            let metal = gpui_apple::MetalDynamicTexture::new(size)?;
            let extent = wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            };
            // SAFETY: GPUI's 2D RGBA8 texture of this size, one level and
            // one layer, on the device's own Metal device.
            let raw = unsafe {
                hal::metal::Device::texture_from_raw(
                    metal.metal_texture().clone(),
                    wgpu::TextureFormat::Rgba8Unorm,
                    objc2_metal::MTLTextureType::Type2D,
                    1,
                    1,
                    hal::CopyExtent {
                        width,
                        height,
                        depth: 1,
                    },
                    None,
                )
            };
            // SAFETY: the descriptor is the texture's (GPUI made it for
            // shader reads and writes), and its contents are undefined.
            let texture = unsafe {
                self.device.create_texture_from_hal::<hal::api::Metal>(
                    raw,
                    &wgpu::TextureDescriptor {
                        label: Some("nsh canvas"),
                        size: extent,
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        usage: wgpu::TextureUsages::STORAGE_BINDING
                            | wgpu::TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                    },
                    wgpu::TextureUses::UNINITIALIZED,
                )
            };
            Ok(Texture {
                view: texture.create_view(&Default::default()),
                _texture: texture,
                metal,
                size: (width, height),
            })
        }

        /// Renders `scene` at `opacity` into `texture`, for the frame being
        /// painted in `window`. A failure leaves the GPU to the CPU.
        pub(in crate::canvas) fn render(
            &self,
            window: &mut gpui::Window,
            texture: &Texture,
            scene: &vello::Scene,
            opacity: f32,
        ) -> anyhow::Result<()> {
            let (width, height) = texture.size;
            let faded;
            let scene = if opacity < 1.0 {
                let mut s = vello::Scene::new();
                let whole = kurbo::Rect::new(0.0, 0.0, width as f64, height as f64);
                s.push_layer(
                    peniko::Fill::NonZero,
                    peniko::Mix::Normal,
                    opacity,
                    kurbo::Affine::IDENTITY,
                    &whole,
                );
                s.append(scene, None);
                s.pop_layer();
                faded = s;
                &faded
            } else {
                scene
            };
            let params = vello::RenderParams {
                base_color: peniko::Color::TRANSPARENT,
                width,
                height,
                antialiasing_method: vello::AaConfig::Area,
            };
            let rendered = texture.metal.render(window, |_| {
                self.renderer
                    .lock()
                    .map_err(|_| anyhow::anyhow!("a render panicked"))?
                    .render_to_texture(&self.device, &self.queue, scene, &texture.view, &params)
                    .map_err(|e| anyhow::anyhow!("vello: {e}"))
            });
            if rendered.is_err() {
                self.failed.store(true, Ordering::Relaxed);
            }
            rendered
        }
    }

    /// `scene` rendered on a wgpu device of the system's (as GPUI's would
    /// render it), read back as premultiplied RGBA rows; `None` without a
    /// GPU.
    #[cfg(test)]
    pub(in crate::canvas) fn render_for_test(
        scene: &vello::Scene,
        (width, height): (u32, u32),
    ) -> Option<Vec<u8>> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::METAL,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions::default())
            .now_or_never()?
            .ok()?;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor::default())
            .now_or_never()?
            .ok()?;
        let mut renderer = vello::Renderer::new(
            &device,
            vello::RendererOptions {
                use_cpu: false,
                antialiasing_support: vello::AaSupport::area_only(),
                num_init_threads: None,
                pipeline_cache: None,
            },
        )
        .ok()?;
        let extent = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let params = vello::RenderParams {
            base_color: peniko::Color::TRANSPARENT,
            width,
            height,
            antialiasing_method: vello::AaConfig::Area,
        };
        let view = texture.create_view(&Default::default());
        renderer
            .render_to_texture(&device, &queue, scene, &view, &params)
            .ok()?;
        let row = (width * 4).div_ceil(256) * 256;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (row * height) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: None,
                },
            },
            extent,
        );
        queue.submit([encoder.finish()]);
        buffer.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::PollType::wait_indefinitely()).ok()?;
        let data = buffer.slice(..).get_mapped_range().ok()?;
        let mut out = Vec::with_capacity((width * height * 4) as usize);
        for y in 0..height {
            let start = (y * row) as usize;
            for px in data[start..start + width as usize * 4].chunks_exact(4) {
                let a = px[3] as u32;
                let premultiply = |v: u8| ((v as u32 * a + 127) / 255) as u8;
                out.extend([
                    premultiply(px[0]),
                    premultiply(px[1]),
                    premultiply(px[2]),
                    px[3],
                ]);
            }
        }
        Some(out)
    }

    /// A texture scenes are rendered into, which GPUI samples where it is
    /// painted.
    pub(in crate::canvas) struct Texture {
        view: wgpu::TextureView,
        _texture: wgpu::Texture,
        metal: gpui_apple::MetalDynamicTexture,
        size: (u32, u32),
    }

    impl Texture {
        pub(in crate::canvas) fn size(&self) -> (u32, u32) {
            self.size
        }

        /// Paints it over `bounds` (during paint).
        pub(in crate::canvas) fn paint(
            &self,
            window: &mut gpui::Window,
            bounds: gpui::Bounds<gpui::Pixels>,
        ) -> anyhow::Result<()> {
            self.metal.paint(window, bounds)
        }

        /// Paints it over `bounds` seen through `transformation` (window
        /// device pixels `p` show at `R·p + t`; during paint).
        pub(in crate::canvas) fn paint_transformed(
            &self,
            window: &mut gpui::Window,
            bounds: gpui::Bounds<gpui::Pixels>,
            transformation: gpui::TransformationMatrix,
        ) -> anyhow::Result<()> {
            self.metal.paint_transformed(window, bounds, transformation)
        }
    }
}

/// No GPU for canvases here: they are rasterized on the CPU.
#[cfg(not(target_os = "macos"))]
mod none {
    pub(in crate::canvas) enum Gpu {}

    pub(in crate::canvas) enum Texture {}

    pub(in crate::canvas) fn gpu() -> Option<&'static Gpu> {
        None
    }

    impl Gpu {
        pub(in crate::canvas) fn texture(&self, _: (u32, u32)) -> anyhow::Result<Texture> {
            match *self {}
        }

        pub(in crate::canvas) fn render(
            &self,
            _: &mut gpui::Window,
            _: &Texture,
            _: &vello::Scene,
            _: f32,
        ) -> anyhow::Result<()> {
            match *self {}
        }
    }

    impl Texture {
        pub(in crate::canvas) fn size(&self) -> (u32, u32) {
            match *self {}
        }

        pub(in crate::canvas) fn paint(
            &self,
            _: &mut gpui::Window,
            _: gpui::Bounds<gpui::Pixels>,
        ) -> anyhow::Result<()> {
            match *self {}
        }

        pub(in crate::canvas) fn paint_transformed(
            &self,
            _: &mut gpui::Window,
            _: gpui::Bounds<gpui::Pixels>,
            _: gpui::TransformationMatrix,
        ) -> anyhow::Result<()> {
            match *self {}
        }
    }
}

// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026 49form
//! The view cube drawn by the renderer the part is drawn by: its surface written as a field, in
//! chrome, under the horizon a chrome part mirrors, so that what it reflects is what a part of its
//! shape would.

use super::*;
use eframe::egui_wgpu::RenderState;
use fieldform_gpu::{Camera, EnvironmentChoice, Look, RenderError, Renderer, ShadingResources};
use fieldform_scene::{Document, Graph, Material, Node, ParamRef, Written, WrittenClaim, WrittenDivisor};
use nalgebra::Point3;
use std::sync::mpsc::{Receiver, TryRecvError};

/// Millimetres of the field to one cube unit.
const UNIT_MM: f64 = 100.0;
/// Texels a side of the picture for every pixel of the screen it covers: two, which the screen's
/// own linear read averages to four samples a pixel, so the outline is smooth.
const TEXELS_PER_PIXEL: f32 = 2.0;
/// The march's step budget. Only a ray that grazes the cube takes many.
const STEPS: u32 = 256;

/// The cube's renderer and the lighting it is drawn with.
pub(crate) struct Solid {
    renderer: Renderer,
    shading: ShadingResources,
}

impl Solid {
    /// Compiles the cube's field and bakes the room it mirrors. Slow, as any shader's compile is.
    pub(crate) fn build(device: wgpu::Device, queue: wgpu::Queue) -> Result<Self, RenderError> {
        let refused = |why: String| RenderError::Shader(why);
        // `shape.rs`'s surface, so that what is drawn is what is hit.
        let (flat, reach) = (f64::from(FLAT) * UNIT_MM, f64::from(REACH) * UNIT_MM);
        let past = |c: &str| format!("max(abs({c}) - {flat:.4}, 0)^3");
        let text = format!("({} + {} + {})^(1/3) - {reach:.4}", past("x"), past("y"), past("z"));
        let region = ParamRef::Literal(2.0 * f64::from(ORTHO_HALF) * UNIT_MM);
        let mut graph = Graph::empty();
        graph.add(Node::Expression {
            text: Written::parse(&text, &|_| None).map_err(|e| refused(format!("{e:?}")))?,
            frame: fieldform_scene::Frame::default(),
            size: [region, region, region],
            divisor: WrittenDivisor::Typed(ParamRef::Literal(1.0)),
            claim: WrittenClaim::LowerBound,
        });
        let program = fieldform_gpu::generate(&Document::new(), &graph).map_err(|e| refused(e.to_string()))?;
        let renderer = Renderer::with_device(device, queue, &program, &[], &[], &[])?;
        let values: Vec<f32> = program
            .params
            .iter()
            .map(|p| if let ParamRef::Literal(v) = p { *v as f32 } else { 0.0 })
            .collect();
        renderer.set_params(&values);
        let room = EnvironmentChoice::Horizon.bake();
        let shading = ShadingResources::new(renderer.device(), renderer.queue(), &room)?;
        Ok(Self { renderer, shading })
    }

    /// Traces the cube as `view` sees it into a square of `side` texels, over nothing.
    pub(crate) fn draw(&mut self, view: &CubeView, side: u32) -> Result<(), RenderError> {
        let eye = Point3::from(view.toward.cast::<f64>() * (f64::from(eye_distance()) * UNIT_MM));
        let radius = f64::from(ORTHO_HALF) * UNIT_MM;
        let camera = Camera::looking_at(
            eye,
            Point3::origin(),
            view.up.cast(),
            (Point3::origin(), radius),
            f64::from(FOV_DEG),
            1.0,
        );
        let chrome = Material::preset("Chrome").unwrap_or_default();
        let mut look =
            Look::for_environment(EnvironmentChoice::Horizon, chrome, camera.forward, camera.right, camera.up);
        look.transparent = true;
        self.renderer.present(&mut self.shading, &camera, side, side, STEPS, &look, 0)?;
        Ok(())
    }
}

/// The renderer's picture of the cube: not begun, compiling on a thread of its own, drawn, or
/// refused by the card. Until it is drawn, and if it never is, the painter shades the cube itself.
#[derive(Default)]
pub(crate) enum CubePicture {
    #[default]
    Unbegun,
    Compiling(Receiver<Result<Solid, RenderError>>),
    Drawn(Box<Drawn>),
    Refused,
}

pub(crate) struct Drawn {
    solid: Solid,
    /// What is in the picture: the cube's three axes and its side in texels.
    shown: Option<([u32; 9], u32)>,
    /// The interface's handle on the picture, and the set of targets it is of.
    handle: Option<(u64, egui::TextureId)>,
}

impl CubePicture {
    /// The picture of the cube as `view` sees it, traced again only when the cube has turned or
    /// changed size.
    pub(crate) fn picture(
        &mut self,
        ctx: &egui::Context,
        state: &RenderState,
        view: &CubeView,
    ) -> Option<egui::TextureId> {
        if matches!(self, Self::Unbegun) {
            // A test's application compiles no shader it did not ask for.
            if cfg!(test) {
                return None;
            }
            let (device, queue) = (state.device.clone(), state.queue.clone());
            let (send, receive) = std::sync::mpsc::channel();
            let wake = ctx.clone();
            crate::traced::keep_shader_worker(std::thread::spawn(move || {
                let _ = send.send(Solid::build(device, queue));
                wake.request_repaint();
            }));
            *self = Self::Compiling(receive);
        }
        if let Self::Compiling(receive) = self {
            match receive.try_recv() {
                Ok(Ok(solid)) => *self = Self::Drawn(Box::new(Drawn { solid, shown: None, handle: None })),
                Ok(Err(why)) => {
                    log::warn!("the view cube is drawn without the renderer: {why}");
                    *self = Self::Refused;
                }
                Err(TryRecvError::Disconnected) => *self = Self::Refused,
                Err(TryRecvError::Empty) => {}
            }
        }
        let Self::Drawn(drawn) = self else { return None };

        let points = 2.0 * ORTHO_HALF * view.scale;
        let side = (points * ctx.pixels_per_point() * TEXELS_PER_PIXEL).round().clamp(64.0, 1024.0) as u32;
        let axes = [view.right, view.up, view.toward];
        let key = (std::array::from_fn(|i| axes[i / 3][i % 3].to_bits()), side);
        if drawn.shown != Some(key) {
            if let Err(why) = drawn.solid.draw(view, side) {
                log::warn!("the view cube could not be drawn: {why}");
                *self = Self::Refused;
                return None;
            }
            drawn.shown = Some(key);
        }

        let generation = drawn.solid.shading.generation();
        if drawn.handle.is_none_or(|(of, _)| of != generation) {
            let texture = drawn.solid.shading.display_view()?;
            let mut renderer = state.renderer.write();
            if let Some((_, old)) = drawn.handle.take() {
                renderer.free_texture(&old);
            }
            let id = renderer.register_native_texture(&state.device, texture, wgpu::FilterMode::Linear);
            drawn.handle = Some((generation, id));
        }
        drawn.handle.map(|(_, id)| id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// How far a point is from the outline.
    fn from_outline(p: egui::Pos2, outline: &[egui::Pos2]) -> f32 {
        (0..outline.len())
            .map(|i| {
                let (a, b) = (outline[i], outline[(i + 1) % outline.len()]);
                let along = ((p - a).dot(b - a) / (b - a).length_sq().max(1e-9)).clamp(0.0, 1.0);
                (p - (a + (b - a) * along)).length()
            })
            .fold(f32::INFINITY, f32::min)
    }

    /// **The renderer's cube is the one that is clicked.** Its picture is opaque where a click
    /// lands on the cube and clear where one misses, in a corner view and a face view, so the
    /// renderer's lens and the hit test's are one.
    #[test]
    fn the_cube_is_drawn_where_it_is_clicked() {
        let Some(app) = crate::app_tests::headless_app() else { return };
        let state = &app.wgpu_render_state;
        let mut solid = Solid::build(state.device.clone(), state.queue.clone()).expect("the cube compiles");
        let (size, side) = (110.0_f32, 220_u32);
        let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(size, size));
        for toward in [Vector3::new(1.0, -1.0, 0.8).normalize(), -Vector3::x(), Vector3::new(0.2, 0.3, -1.0).normalize()]
        {
            let view = CubeView::looking(toward, Vector3::z(), rect);
            solid.draw(&view, side).expect("the cube draws");
            let image = solid.renderer.read_display(&solid.shading).expect("the picture reads back");
            assert_eq!(image.rgba[..4], [0, 0, 0, 0], "a miss adds nothing");
            let outline = silhouette(&view);
            let (mut covered, mut wrong) = (0, 0);
            for y in 0..side {
                for x in 0..side {
                    let at = egui::pos2(x as f32 + 0.5, y as f32 + 0.5);
                    let at = egui::pos2(at.x * size / side as f32, at.y * size / side as f32);
                    // A point either side of the outline is the outline's own.
                    if from_outline(at, &outline) < 1.0 {
                        continue;
                    }
                    let drawn = image.rgba[((y * side + x) * 4 + 3) as usize] == 255;
                    covered += usize::from(drawn);
                    wrong += usize::from(drawn != region_at(&view, at).is_some());
                }
            }
            assert!(covered > 5000, "the cube fills a fair part of its square, {covered} texels");
            assert_eq!(wrong, 0, "seen from {toward:?}");
        }
    }
}

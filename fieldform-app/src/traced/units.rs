// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026 49form
//! A part drawn from its units while its one program is with the driver.
//!
//! The driver's time for a shader grows faster than what is written into it, and one pipeline
//! is compiled on one thread: sixteen lofts as one program are half a minute on one core, and
//! as sixteen programs a second or so each on as many cores as there are. So a part the
//! generator cuts (`fieldform_gpu::units_of`) has a program a unit sent to the driver first,
//! several at a time, and is drawn from the ones that have come back -- each into the one set
//! of targets, a pixel keeping the nearest hit (`fieldform_gpu::present_units`) -- until its
//! one program lands and draws it as it always has.
//!
//! **Units are for the wait and not for the frame.** A unit is a dispatch, and the card runs
//! one at a time, so many units spread over the frame draw slower than the one program does;
//! and a still's occlusion, shadow and reflections read the whole part off the ray, which no
//! one unit holds. So the one program is still compiled, behind the units, and takes the
//! picture when it lands.
//!
//! **What is on screen meanwhile.** A part with nothing drawn yet -- a document being opened --
//! is drawn a body at a time as its units land, the ones still with the driver shown as the box
//! each lies in and counted on the notice (the owner's ruling: a placeholder that says how big
//! the body is, and a status line). A part being edited keeps the shape from before the change,
//! as it always has, until every unit of the new one has landed; a part half made of the new
//! shape and half of nothing would be neither.

use super::*;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, TryRecvError};
use std::sync::{Arc, Mutex};

type Built = Result<Renderer, fieldform_gpu::RenderError>;
/// What a unit's program reads besides its slots: its bakes and its curves, in its own order.
type Uploads =
    (Vec<Arc<fieldform_gpu::BakedField>>, Vec<(Vec<Point3<f64>>, Option<fieldform_field::BakedProfile>)>);

/// The longest edge a frame drawn from units is given once the view has come to rest. Under a
/// still's, because the frame goes up as one submission and a unit is a dispatch each.
const RESTED_PIXELS: u32 = 1080;

/// How many units' programs are with the driver at once.
///
/// A program is three pipelines made side by side, so a quarter of the threads is three
/// quarters of them busy: what is left is the interface's and the bake's fields. More than
/// this and each compile is slower than the one it displaced, since the processor runs every
/// core slower the more of them are busy.
fn unit_workers() -> usize {
    (std::thread::available_parallelism().map_or(1, |n| n.get()) / 4).max(1)
}

/// One unit of a part being drawn from its units.
struct Waiting {
    /// Its program: its slots are read by position, so it stays with its renderer.
    program: ShaderProgram,
    /// Where its bodies sit among the part's, and how many they are.
    first_body: u32,
    bodies: u32,
    /// The box its bodies lie in, or `None` for a unit with no box.
    bounds: Option<(Point3<f64>, Point3<f64>)>,
    /// Its renderer, once the driver has finished with it.
    renderer: Option<Renderer>,
    /// Where that arrives, until it has.
    done: Option<Receiver<Built>>,
    /// The uploads a later rebuild of the same shape brought while the worker was out, for the
    /// finished renderer's buffers to be made from: see `Compiling::uploads`.
    uploads: Option<Uploads>,
}

/// A part's units while its one program is with the driver.
pub(super) struct Opening {
    units: Vec<Waiting>,
    scene_bounded: bool,
    step_budget: u32,
    /// Told to the workers when this is let go, so the programs not yet begun never are.
    abandoned: Arc<AtomicBool>,
    /// What the frame on screen was drawn from: how many units had landed, and whether at the
    /// size a rested view is given. `None` until one has been drawn.
    shown: Option<(usize, bool)>,
    /// The view or a number has changed since the frame on screen was sent.
    moved: bool,
}

impl Drop for Opening {
    fn drop(&mut self) {
        self.abandoned.store(true, Ordering::Release);
    }
}

/// What the notice over the picture says of a part being drawn from its units.
pub struct UnitsWaiting {
    /// How many of the part's bodies are drawn, and how many it has.
    pub drawn: u32,
    pub bodies: u32,
    /// The boxes of the bodies not drawn yet, where the picture is the units' own. Empty while
    /// the shape from before a change is still what is shown.
    pub boxes: Vec<(Point3<f64>, Point3<f64>)>,
}

/// One unit as a rebuild cuts it: its program, its bodies and box, and what it reads.
struct Cut {
    program: ShaderProgram,
    bodies: u32,
    bounds: Option<(Point3<f64>, Point3<f64>)>,
    uploads: Uploads,
}

/// The part cut into units, each with the bakes and curves of the part's one program that it
/// reads -- or `None` where the part is one unit, or a unit reads something this cannot hand
/// it, which leaves the part to its one program as before.
///
/// A unit's program names its bakes and curves as the part's does, by leaf and by use, so what
/// the rebuild made ready for the one program is found by asking for the same thing. A unit
/// that follows a surface is not cut for: its cells are packed for the part.
fn units_cut(
    scene: &Scene<'_>,
    program: &ShaderProgram,
    bakes: &[Arc<fieldform_gpu::BakedField>],
    spines: &[(Vec<Point3<f64>>, Option<fieldform_field::BakedProfile>)],
) -> Option<Vec<Cut>> {
    let units = fieldform_gpu::generate_units(scene.document, scene.graph, scene.morph_divisors).ok()?;
    if units.len() < 2 {
        return None;
    }
    units
        .into_iter()
        .map(|unit| {
            if !unit.program.surfaces.is_empty() {
                return None;
            }
            let unit_bakes = unit
                .program
                .baked
                .iter()
                .map(|leaf| program.baked.iter().position(|l| l == leaf).map(|i| bakes[i].clone()))
                .collect::<Option<Vec<_>>>()?;
            let unit_spines = unit
                .program
                .curves
                .iter()
                .map(|use_of| program.curves.iter().position(|c| c == use_of).map(|i| spines[i].clone()))
                .collect::<Option<Vec<_>>>()?;
            let graph = fieldform_gpu::unit_graph(scene.graph, &unit.unit);
            Some(Cut {
                bodies: unit.unit.bodies.len() as u32,
                bounds: fieldform_field::part_extent(scene.document, &graph).as_box(),
                program: unit.program,
                uploads: (unit_bakes, unit_spines),
            })
        })
        .collect()
}

impl TracedView {
    /// Cuts the part being rebuilt into units and sends each one's program to the driver, and
    /// hands back what the part's one program's worker waits behind: a channel that closes when
    /// the last of the units' workers is done. `None` for a part that is not cut, whose one
    /// program goes to the driver at once as it always has.
    ///
    /// **The one program waits, because it is the units the picture is waiting for.** Its three
    /// pipelines beside the units' would slow every one of them, and it lands a long way after
    /// them either way.
    pub(super) fn begin_units(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene<'_>,
        program: &ShaderProgram,
        bakes: &[Arc<fieldform_gpu::BakedField>],
        spines: &[(Vec<Point3<f64>>, Option<fieldform_field::BakedProfile>)],
        marching: &Marching,
    ) -> Option<Receiver<()>> {
        self.opening = None;
        // The control arm: the part's one program and nothing else, as it was.
        if std::env::var_os("FIELDFORM_ONE_PROGRAM").is_some() {
            return None;
        }
        let cut = units_cut(scene, program, bakes, spines)?;

        struct Job {
            program: ShaderProgram,
            uploads: Uploads,
            tx: Sender<Built>,
        }
        let mut jobs = VecDeque::with_capacity(cut.len());
        let mut units = Vec::with_capacity(cut.len());
        let mut first_body = 0;
        for unit in cut {
            let (tx, done) = std::sync::mpsc::channel();
            jobs.push_back(Job { program: unit.program.clone(), uploads: unit.uploads, tx });
            units.push(Waiting {
                program: unit.program,
                first_body,
                bodies: unit.bodies,
                bounds: unit.bounds,
                renderer: None,
                done: Some(done),
                uploads: None,
            });
            first_body += unit.bodies;
        }
        let jobs = Arc::new(Mutex::new(jobs));
        let abandoned = Arc::new(AtomicBool::new(false));
        let (gate_tx, gate) = std::sync::mpsc::channel::<()>();
        for _ in 0..unit_workers().min(units.len()) {
            let (jobs, abandoned, gate_tx) = (jobs.clone(), abandoned.clone(), gate_tx.clone());
            let (device, queue, shelf) = (device.clone(), queue.clone(), self.shelf.clone());
            let spawned = std::thread::Builder::new().name("unit compile".to_string()).spawn(move || {
                // Held to the worker's end: when the last one lets go, the one program begins.
                let _gate = gate_tx;
                loop {
                    if abandoned.load(Ordering::Acquire) {
                        break;
                    }
                    let job = jobs.lock().unwrap_or_else(std::sync::PoisonError::into_inner).pop_front();
                    let Some(job) = job else { break };
                    let built = Renderer::with_shelf(
                        device.clone(),
                        queue.clone(),
                        &job.program,
                        &job.uploads.0,
                        &job.uploads.1,
                        &[],
                        &shelf,
                    );
                    let _ = job.tx.send(built);
                }
            });
            if let Ok(worker) = spawned {
                keep_shader_worker(worker);
            }
        }
        self.opening = Some(Opening {
            units,
            scene_bounded: marching.scene_bounded,
            step_budget: marching.step_budget.unwrap_or(STEP_BUDGET),
            abandoned,
            shown: None,
            moved: false,
        });
        Some(gate)
    }

    /// Brings the units up to a rebuild of the same shape made while they were out: its slots'
    /// numbers, its curves and its boxes. A rebuild that cuts the part differently lets them go,
    /// and the part waits for its one program as before.
    pub(super) fn refresh_units(
        &mut self,
        scene: &Scene<'_>,
        program: &ShaderProgram,
        bakes: &[Arc<fieldform_gpu::BakedField>],
        spines: &[(Vec<Point3<f64>>, Option<fieldform_field::BakedProfile>)],
    ) {
        let Some(mut opening) = self.opening.take() else { return };
        let Some(cut) = units_cut(scene, program, bakes, spines) else { return };
        let same = cut.len() == opening.units.len()
            && cut.iter().zip(&opening.units).all(|(new, had)| new.program.source == had.program.source);
        if !same {
            return;
        }
        for (unit, new) in opening.units.iter_mut().zip(cut) {
            unit.bounds = new.bounds;
            unit.program = new.program;
            match &unit.renderer {
                Some(renderer) => {
                    match Renderer::rebuilt_from(renderer, &unit.program, &new.uploads.0, &new.uploads.1, &[]) {
                        Ok(renderer) => unit.renderer = Some(renderer),
                        Err(_) => return,
                    }
                }
                None => unit.uploads = Some(new.uploads),
            }
        }
        opening.moved = true;
        self.opening = Some(opening);
    }

    /// Takes in the units the driver has finished with. `true` when the picture has changed by
    /// it, which is when the caller wants another frame.
    ///
    /// A unit the driver refused lets them all go: the part's one program is then the picture,
    /// and says what was wrong when it lands.
    pub fn collect_units(&mut self) -> bool {
        let Some(opening) = self.opening.as_mut() else { return false };
        let (mut landed, mut failed) = (false, false);
        for unit in &mut opening.units {
            let Some(done) = &unit.done else { continue };
            match done.try_recv() {
                Ok(Ok(renderer)) => {
                    unit.done = None;
                    let renderer = match unit.uploads.take() {
                        Some((bakes, spines)) => {
                            Renderer::rebuilt_from(&renderer, &unit.program, &bakes, &spines, &[])
                        }
                        None => Ok(renderer),
                    };
                    match renderer {
                        Ok(renderer) => {
                            unit.renderer = Some(renderer);
                            landed = true;
                        }
                        Err(_) => failed = true,
                    }
                }
                Ok(Err(_)) | Err(TryRecvError::Disconnected) => failed = true,
                Err(TryRecvError::Empty) => {}
            }
        }
        if failed {
            self.opening = None;
            return true;
        }
        landed
    }

    /// What to say of a part being drawn from its units, while it is.
    pub fn units_waiting(&self) -> Option<UnitsWaiting> {
        let opening = self.opening.as_ref()?;
        self.compiling.as_ref()?;
        let landed = |unit: &&Waiting| unit.renderer.is_some();
        Some(UnitsWaiting {
            drawn: opening.units.iter().filter(landed).map(|unit| unit.bodies).sum(),
            bodies: opening.units.iter().map(|unit| unit.bodies).sum(),
            boxes: if self.renderer.is_none() {
                opening.units.iter().filter(|unit| unit.renderer.is_none()).filter_map(|unit| unit.bounds).collect()
            } else {
                Vec::new()
            },
        })
    }

    /// Whether this frame is drawn from the part's units: its one program is still with the
    /// driver, and either nothing else is on screen and a unit has landed, or every unit has.
    pub(super) fn draws_from_units(&self) -> bool {
        let Some(opening) = &self.opening else { return false };
        if self.compiling.is_none() {
            return false;
        }
        let landed = opening.units.iter().filter(|unit| unit.renderer.is_some()).count();
        landed == opening.units.len() || (landed > 0 && self.renderer.is_none())
    }

    /// Draws the part from the units that have landed: one frame, the march and the lighting,
    /// whenever the view or the units have changed, and what is there otherwise.
    pub(super) fn draw_units(
        &mut self,
        ui: &egui::Ui,
        rect: egui::Rect,
        view: &View<'_>,
        render_state: &egui_wgpu::RenderState,
    ) {
        let device = &render_state.device;
        let queue = &render_state.queue;
        let _ = device.poll(wgpu::PollType::Poll);
        let Some(opening) = self.opening.as_mut() else { return };

        // Every unit's slots, each from its own program, and all of them the frame's key: a
        // number dragged while the part opens moves the picture as it does any other.
        let mut every = std::mem::take(&mut self.spare_values);
        every.clear();
        for unit in &opening.units {
            let Some(renderer) = &unit.renderer else { continue };
            let from = every.len();
            every.extend(unit.program.params.iter().map(|p| p.resolve(view.lookup).unwrap_or(0.0) as f32));
            renderer.set_params(&every[from..]);
        }
        let landed = opening.units.iter().filter(|unit| unit.renderer.is_some()).count();

        let scale = ui.ctx().pixels_per_point();
        let wide = (rect.width() * scale).max(1.0);
        let high = (rect.height() * scale).max(1.0);
        let key = ViewKey::of(view, every, wide as u32, high as u32);
        if note_view(&mut self.last_view, &mut self.spare_values, key) {
            self.view_changed_at = Some(Instant::now());
            // Held until a frame of this view is sent, which may not be this one: the card
            // takes one at a time.
            opening.moved = true;
        }
        let since_change = self.view_changed_at.map_or(SETTLE_AFTER, |t| t.elapsed());
        let rested = since_change >= SETTLE_AFTER;
        let wanted = (landed, rested);

        let maps = self.environments.entry(view.environment).or_insert_with(|| view.environment.bake());
        let shading = match &mut self.shading {
            Some(s) => s,
            None => match ShadingResources::new(device, queue, maps) {
                Ok(s) => {
                    self.environment = Some(view.environment);
                    self.built_on = Some(device.clone());
                    self.shading.insert(s)
                }
                Err(e) => {
                    self.error = Some(format!("could not build the lighting pass: {e}"));
                    return;
                }
            },
        };
        if self.environment != Some(view.environment) {
            shading.set_environment(device, queue, maps);
            self.environment = Some(view.environment);
        }

        if (opening.moved || opening.shown != Some(wanted)) && !shading.busy() {
            let draft = view.interactive_pixels.clamp(1, INTERACTIVE_PIXELS).min(still_cap(view.max_pixels));
            let cap = if rested { still_cap(view.max_pixels).min(RESTED_PIXELS) } else { draft };
            let shrink = (cap as f32 / wide.max(high)).min(1.0);
            let (width, height) = frame_size(wide, high, shrink);
            let snapshot = view.snapshot();
            // No per-tile cull, as wherever a shader is in flight; and no field shown across a
            // section, since a unit would paint its own reading there and not the part's.
            let mut camera = offscreen::frame_camera(&snapshot, width, height, opening.scene_bounded, false, 1.0);
            camera.field_planes = 0;
            let mut look = offscreen::frame_look(&snapshot, &camera);
            look.selected = view.selected;
            look.backdrop = view.backdrop;
            look.grid = view.grid;
            look.outline_radius = (2.0 * shrink).round().clamp(1.0, 3.0) as u32;
            look.line_width = fieldform_gpu::Paint::SCREEN_WIDTH * shrink;
            let drawn: Vec<fieldform_gpu::DrawnUnit<'_>> = opening
                .units
                .iter()
                .filter_map(|unit| {
                    Some(fieldform_gpu::DrawnUnit {
                        renderer: unit.renderer.as_ref()?,
                        first_body: unit.first_body,
                        bodies: unit.bodies,
                        bounds: unit.bounds,
                    })
                })
                .collect();
            match fieldform_gpu::present_units(
                shading,
                &drawn,
                &camera,
                width,
                height,
                opening.step_budget,
                &look,
                0,
                0..height,
            ) {
                // A measurement of nothing, as a warming march's is: what a frame of units costs
                // says nothing of what the one program's will.
                Ok(ticket) => self.submitted.push(Submitted {
                    ticket,
                    frame: self.frame,
                    still: false,
                    width,
                    height,
                    rows: height,
                    band: None,
                    still_frame: None,
                    skipped: 0,
                    warm: true,
                    reflections: false,
                }),
                Err(e) => {
                    self.error = Some(format!("field render failed: {e}"));
                    return;
                }
            }
            // `FIELDFORM_UNITS_SNAP=<stem>` writes each frame drawn from units beside the stem, by
            // how many had landed: the one way to look at a part while it opens without a hand
            // on the application, since a saved image waits for the picture to settle.
            if let (Some(stem), Some(unit)) = (std::env::var_os("FIELDFORM_UNITS_SNAP"), drawn.first())
                && let Ok(image) = unit.renderer.read_display(shading)
            {
                let path = format!(
                    "{}-{landed:02}-{}.png",
                    stem.to_string_lossy(),
                    if rested { "rested" } else { "moving" }
                );
                let _ = image::save_buffer(path, &image.rgba, image.width, image.height, image::ColorType::Rgba8);
            }
            self.last_gpu_work = Some(Instant::now());
            self.draft_generation = Some(shading.generation());
            opening.shown = Some(wanted);
            opening.moved = false;
        }

        let live: Vec<u64> = shading.live_generations().collect();
        let current = shading.generation();
        let Some(texture) = shading.display_view() else { return };
        let id = {
            let mut egui_renderer = render_state.renderer.write();
            self.display.retain(|(g, id)| {
                let keep = live.contains(g);
                if !keep {
                    egui_renderer.free_texture(id);
                }
                keep
            });
            match self.display.iter().find(|(g, _)| *g == current) {
                Some((_, id)) => *id,
                None => {
                    let id = egui_renderer.register_native_texture(device, texture, wgpu::FilterMode::Linear);
                    self.display.push((current, id));
                    id
                }
            }
        };
        if opening.shown.is_some() {
            ui.painter().image(
                id,
                rect,
                egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                egui::Color32::WHITE,
            );
        }
        // The next frame is the one a landing or the view coming to rest asks for.
        ui.ctx().request_repaint();
    }
}

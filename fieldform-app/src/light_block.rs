// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026 49form
//! The light-and-shadow block in the application (backlog item 164): its row and panel, its
//! console verbs, and the lights it hands the view each frame.
//!
//! **Making it changes nothing in the picture.** It starts holding the view's three studio lights
//! as the view lights the part, turned with the view as they always were; a light fixed in the
//! world is added beside them, and each of those is what the shadow plane catches (ruled by the
//! owner 2026-11-28). Its eye and deleting it both give the lighting back to the view.

use crate::*;
use fieldform_gpu::{PointLight, StudioLamp};
use fieldform_ops::Command;
use fieldform_scene::{Frame, LightId, LightKind, LightRig, ParamRef, Place, RigLight};
use std::time::Instant;

/// The block being edited from its panel and since when, with the lighting as it was when the
/// edit began, so a scrub on a number is one entry on the history -- the read's rule.
#[derive(Default)]
pub(crate) struct LightGesture {
    pub(crate) began: Option<(Instant, Option<LightRig>)>,
}

/// The node id the block's place and frame editors are drawn under. It names no node: the block
/// is the document's and not a part's, so nothing in a graph consumes it, and every point and
/// plane a light or the shadow plane could sit on is offered.
fn editors_stand_in() -> NodeId {
    static ID: std::sync::OnceLock<NodeId> = std::sync::OnceLock::new();
    *ID.get_or_init(NodeId::new)
}

/// How much of the part's size a plane laid under it takes for its falloff: of the half diagonal
/// of the box the bodies lie in. Five millimetres under a ball of 10 mm radius, which is what the
/// block was drawn at -- and fifty under one of 100 mm, where five left a shadow too faint to find.
const FALLOFF_OF_THE_PART: f64 = 0.29;

impl App {
    /// The shadow plane as it lies under the part as the part stands: flat on the world, at the
    /// lowest the bodies reach and under their middle, with the falloff that suits their size.
    /// `None` where the part shows no body to lay it under.
    ///
    /// **A plane at the origin is a plane through the middle of whatever was made there**, which
    /// is where every primitive is made: the part hid all but a sliver of its own shadow, and the
    /// block looked as though it cast none. And the falloff is a length, so one fixed at five
    /// millimetres faded the shadow of a part a metre across before it left the part. Typed
    /// numbers, as a new light's place is: the plane stays where it is laid when the part
    /// changes, and `shadowplane -under` lays it again.
    pub(crate) fn plane_under_the_part(&self) -> Option<(Frame, f64)> {
        let (lo, hi) = self.bodies_box()?;
        let radius = (hi - lo).norm() * 0.5;
        if !(radius.is_finite() && radius > 0.0) {
            return None;
        }
        let lit = ParamRef::Literal;
        let frame = Frame::At {
            origin: [lit((lo.x + hi.x) * 0.5), lit((lo.y + hi.y) * 0.5), lit(lo.z)],
            axis: [lit(0.0), lit(0.0), lit(1.0)],
        };
        Some((frame, crate::number_fields::tidy_mm(FALLOFF_OF_THE_PART * radius)))
    }

    /// Lays `rig`'s plane under the part, and answers whether there was a part to lay it under.
    fn lay_plane_under_the_part(&self, rig: &mut LightRig) -> bool {
        let Some((frame, falloff)) = self.plane_under_the_part() else { return false };
        rig.plane.frame = frame;
        rig.plane.falloff = ParamRef::Literal(falloff);
        true
    }

    /// The block as it is made: the view's three lights as they are, and the plane under the
    /// part. Making it still changes nothing in the picture, since nothing casts on the plane yet.
    fn new_rig(&self) -> LightRig {
        let mut rig = LightRig::studio();
        self.lay_plane_under_the_part(&mut rig);
        rig
    }

    /// Called as `rig` takes its first light fixed in the world, which is when its plane first
    /// has something to catch: a plane nobody has touched since a block made with no part to lay
    /// it under -- or by a version that left every plane at the origin -- is laid under the part
    /// now. One that was laid already, or set by hand, is left where it is.
    fn lay_an_untouched_plane(&self, rig: &mut LightRig) {
        if !rig.lights.iter().any(RigLight::is_point) && rig.plane == LightRig::studio().plane {
            self.lay_plane_under_the_part(rig);
        }
    }

    /// The block's lights resolved for this frame, or `None` for the view's own: there is no
    /// block, or its eye is shut.
    pub(crate) fn view_lights(&self) -> Option<fieldform_gpu::Rig> {
        let rig = self.doc.lighting.as_ref().filter(|r| !r.hidden)?;
        let n = |r: &ParamRef| self.resolve(*r);
        let mut out = fieldform_gpu::Rig::default();
        for light in &rig.lights {
            let color = light.colour.map(|c| n(&c).max(0.0) as f32);
            let intensity = n(&light.intensity).max(0.0) as f32;
            match &light.kind {
                LightKind::Studio { toward } => out.studio.push(StudioLamp { toward: toward.map(|t| n(&t)), color, intensity }),
                LightKind::Point { at, reach } => {
                    let p = self.resolve_place(at);
                    out.points.push(PointLight {
                        position: [p.x as f32, p.y as f32, p.z as f32],
                        color,
                        intensity,
                        reach: n(reach).max(0.0) as f32,
                    });
                }
            }
        }
        // The plane, through the one frame resolver every block's frame goes through; a frame
        // taken from a block that has gone away casts nothing rather than falling at the origin.
        let numbers = |r: &ParamRef| Some(self.resolve(*r));
        if let Ok((origin, rotation)) = fieldform_field::resolve_frame(&self.doc, self.part_graph(), &rig.plane.frame, &numbers) {
            let normal = rotation * nalgebra::Vector3::z();
            out.plane = Some(fieldform_gpu::RigPlane {
                origin: origin.into(),
                normal: normal.into(),
                darkness: n(&rig.plane.darkness).clamp(0.0, 1.0),
                falloff: n(&rig.plane.falloff).max(0.0),
            });
        }
        Some(out)
    }

    /// Sets the document's lighting as one undo step, or as part of the one a gesture on the
    /// block's panel already began.
    pub(crate) fn set_lighting(&mut self, after: Option<LightRig>, gesture: bool) {
        let now = self.doc.lighting.clone();
        if now == after {
            return;
        }
        let continues = gesture
            && self.stack.peek_undo() == Some("lighting.set")
            && self.light_gesture.began.as_ref().is_some_and(|(at, _)| at.elapsed() < crate::gestures::GESTURE_WINDOW);
        let before = match (&self.light_gesture.began, continues) {
            (Some((_, before)), true) => before.clone(),
            _ => now,
        };
        self.light_gesture.began = gesture.then(|| (Instant::now(), before.clone()));
        self.gesture = None;
        let cmd: Box<dyn Command> = Box::new(fieldform_ops::SetLighting::new(before, after));
        let done = if continues {
            self.stack.replace_top(&mut self.doc, cmd)
        } else {
            self.stack.execute(&mut self.doc, cmd)
        };
        match done {
            Ok(()) => self.mark_changed(),
            Err(e) => self.warn(e.to_string()),
        }
    }

    /// A light's title: its name, or its kind's.
    pub(crate) fn light_title(rig: &LightRig, id: LightId) -> String {
        let Some((index, light)) = rig.lights.iter().enumerate().find(|(_, l)| l.id == id) else {
            return String::new();
        };
        light.name.clone().unwrap_or_else(|| light.default_name(index))
    }

    /// The light a console line names, by its title, case aside.
    fn light_called(rig: &LightRig, name: &str) -> Option<LightId> {
        let wanted = name.trim();
        rig.lights.iter().map(|l| l.id).find(|id| Self::light_title(rig, *id).eq_ignore_ascii_case(wanted))
    }

    /// `lights`: makes the block with the view's three lights, or with `-remove` deletes it;
    /// `hidden=` shuts or opens its eye.
    pub(crate) fn lights_from_console(&mut self, args: &Args) {
        if console_keys::flag(args, "remove") {
            if self.doc.lighting.is_none() {
                self.warn("There is no light-and-shadow block to remove");
                return;
            }
            self.set_lighting(None, false);
            self.say("Removed the light-and-shadow block: the view lights the part with its own lights again");
            return;
        }
        let made = self.doc.lighting.is_none();
        let mut rig = self.doc.lighting.clone().unwrap_or_else(|| self.new_rig());
        // Read as a yes or a no, not as "given": `hidden=0` opens the eye.
        if let Some(v) = args.get("hidden") {
            rig.hidden = !matches!(v.text().trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no");
        }
        self.set_lighting(Some(rig), false);
        self.select_block(outputs::BlockRef::Lighting);
        self.say(if made {
            "Added the light-and-shadow block with the view's three lights, as they light the part now -- \
             `light at=x,y,z` adds one fixed in the world, whose shadow falls on the plane"
                .to_string()
        } else {
            "The light-and-shadow block changed".to_string()
        });
    }

    /// `light 'name' at=… reach=… colour=… intensity=… toward=…`: changes the light of that name,
    /// or adds a point light by it; `-remove` takes the named light out. Makes the block first if
    /// there is none, so a script can start with a light.
    pub(crate) fn light_from_console(&mut self, args: &Args) {
        let verb = "light";
        let mut rig = self.doc.lighting.clone().unwrap_or_else(|| self.new_rig());
        let named = args.get("name").map(|v| v.text().trim().to_string()).filter(|n| !n.is_empty());
        let existing = named.as_deref().and_then(|n| Self::light_called(&rig, n));
        if console_keys::flag(args, "remove") {
            let Some(id) = existing else {
                self.warn(format!("No light is called {:?} -- `light 'name' -remove` takes out a light by its title", named.unwrap_or_default()));
                return;
            };
            let title = Self::light_title(&rig, id);
            rig.lights.retain(|l| l.id != id);
            self.set_lighting(Some(rig), false);
            self.say(format!("Took {title:?} out of the light-and-shadow block"));
            return;
        }
        let mut light = match existing.and_then(|id| rig.light(id)) {
            Some(light) => light.clone(),
            None => {
                if rig.lights.len() >= LightRig::MAX_LIGHTS {
                    self.warn(format!(
                        "The light-and-shadow block holds {} lights at most -- take one out first (`light 'name' -remove`)",
                        LightRig::MAX_LIGHTS
                    ));
                    return;
                }
                let mut light = LightRig::point(Place::at(0.0, 0.0, 0.0), 0.0);
                // A new light hangs over the part by default, a scene's width above its middle,
                // and reaches four times that: somewhere a shadow is seen, not the origin.
                let (centre, radius) = (self.camera.scene_centre, self.camera.scene_radius.max(1.0) as f64);
                light.kind = LightKind::Point {
                    at: Place::at(centre.x as f64, centre.y as f64, centre.z as f64 + 2.0 * radius),
                    reach: ParamRef::Literal(8.0 * radius),
                };
                light.name = named.clone();
                self.lay_an_untouched_plane(&mut rig);
                light
            }
        };
        if let Err(why) = self.light_keys(verb, args, &mut light) {
            self.warn(why);
            return;
        }
        let title_after = |rig: &LightRig, id| Self::light_title(rig, id);
        let id = light.id;
        match rig.lights.iter_mut().find(|l| l.id == id) {
            Some(slot) => *slot = light,
            None => rig.lights.push(light),
        }
        let title = title_after(&rig, id);
        self.set_lighting(Some(rig), false);
        self.select_block(outputs::BlockRef::Lighting);
        self.say(if existing.is_some() { format!("{title:?} changed") } else { format!("Added {title:?}, fixed in the world") });
    }

    /// Every key of `light` read into one light.
    fn light_keys(&self, verb: &str, args: &Args, light: &mut RigLight) -> Result<(), String> {
        let lookup = |t: &str| self.lookup(t);
        let number = |word: &str| -> Result<Option<ParamRef>, String> {
            args.get(word).map(|v| console_keys::param_one(verb, word, v, console_keys::Slot::Number, &lookup)).transpose()
        };
        if let Some(v) = args.get("colour").or_else(|| args.get("color")) {
            light.colour = console_keys::param_triple(verb, "colour", v, console_keys::Slot::Number, &lookup)?;
        }
        if let Some(i) = number("intensity")? {
            light.intensity = i;
        }
        match &mut light.kind {
            LightKind::Point { at, reach } => {
                if args.get("toward").is_some() {
                    return Err("`light toward=` aims a studio light; a point light is placed with `at=`".to_string());
                }
                if let Some(v) = args.get("at") {
                    *at = match console_keys::param_triple(verb, "at", v, console_keys::Slot::Number, &lookup) {
                        Ok(xyz) => Place::At(xyz),
                        Err(_) => Place::From { node: console_keys::block_called(verb, "at", &v.text(), &lookup)? },
                    };
                }
                if let Some(r) = number("reach")? {
                    if let ParamRef::Literal(mm) = r
                        && !(mm.is_finite() && mm >= 0.0)
                    {
                        return Err(format!("`{verb} reach=` wants millimetres from nought, nought for no dimming -- not {mm}"));
                    }
                    *reach = r;
                }
            }
            LightKind::Studio { toward } => {
                if args.get("at").is_some() || args.get("reach").is_some() {
                    return Err("A studio light turns with the view: it is aimed with `toward=right,up,back`, not placed".to_string());
                }
                if let Some(v) = args.get("toward") {
                    *toward = console_keys::param_triple(verb, "toward", v, console_keys::Slot::Number, &lookup)?;
                }
            }
        }
        if let Some(name) = args.get("rename").map(|v| v.text().trim().to_string()) {
            light.name = (!name.is_empty()).then_some(name);
        }
        Ok(())
    }

    /// `shadowplane origin=… axis=… on=… darkness=… falloff=…`: the plane the point lights'
    /// shadows fall on; `-under` lays it under the part as the part stands, before any other key
    /// is read, so a number typed beside it is kept. Makes the block first if there is none.
    pub(crate) fn shadow_plane_from_console(&mut self, args: &Args) {
        let verb = "shadowplane";
        let lookup = |t: &str| self.lookup(t);
        let mut rig = self.doc.lighting.clone().unwrap_or_else(|| self.new_rig());
        let read = (|| -> Result<(), String> {
            if console_keys::flag(args, "under") && !self.lay_plane_under_the_part(&mut rig) {
                return Err(format!("`{verb} -under` lays the plane under the part, and the part shows no body to lay it under"));
            }
            let plane = &mut rig.plane;
            if let Some(v) = args.get("on") {
                plane.frame = Frame::From { node: console_keys::block_called(verb, "on", &v.text(), &lookup)? };
            }
            if args.get("origin").is_some() || args.get("axis").is_some() {
                let (mut origin, mut axis) = match &plane.frame {
                    Frame::At { origin, axis } => (*origin, *axis),
                    _ => match Frame::default() {
                        Frame::At { origin, axis } => (origin, axis),
                        _ => unreachable!("the default frame is typed"),
                    },
                };
                if let Some(v) = args.get("origin") {
                    origin = console_keys::param_triple(verb, "origin", v, console_keys::Slot::Number, &lookup)?;
                }
                if let Some(v) = args.get("axis") {
                    axis = console_keys::axis_triple(verb, "axis", v, &lookup)?;
                }
                plane.frame = Frame::At { origin, axis };
            }
            if let Some(v) = args.get("darkness") {
                let d = console_keys::param_one(verb, "darkness", v, console_keys::Slot::Number, &lookup)?;
                if let ParamRef::Literal(x) = d
                    && !(0.0..=1.0).contains(&x)
                {
                    return Err(format!("`{verb} darkness=` is nought (no shadow) to one (black), not {x}"));
                }
                plane.darkness = d;
            }
            if let Some(v) = args.get("falloff") {
                let f = console_keys::param_one(verb, "falloff", v, console_keys::Slot::Number, &lookup)?;
                if let ParamRef::Literal(x) = f
                    && !(x.is_finite() && x >= 0.0)
                {
                    return Err(format!("`{verb} falloff=` wants millimetres from nought, not {x}"));
                }
                plane.falloff = f;
            }
            Ok(())
        })();
        if let Err(why) = read {
            self.warn(why);
            return;
        }
        self.set_lighting(Some(rig), false);
        self.select_block(outputs::BlockRef::Lighting);
        self.say("The shadow plane changed");
    }

    /// The eye: the block's lights, or the view's own.
    pub(crate) fn toggle_lighting_eye(&mut self) {
        let Some(mut rig) = self.doc.lighting.clone() else { return };
        rig.hidden = !rig.hidden;
        self.set_lighting(Some(rig), false);
    }

    /// The block's row and panel, drawn last in the list: it lights every body of every part.
    pub(crate) fn light_block(&mut self, ui: &mut egui::Ui) {
        let Some(before) = self.doc.lighting.clone() else { return };
        let mut rig = before.clone();
        let selected = self.selected_block == Some(outputs::BlockRef::Lighting);
        let mut eye_clicked = false;
        let mut state = egui::collapsing_header::CollapsingState::load_with_default_open(
            ui.ctx(),
            ui.make_persistent_id("light and shadow block"),
            true,
        );
        self.open_for_reveal(&mut state, ui.ctx(), RowKey::Lighting);
        state
            .show_header(ui, |ui| {
                let icon = egui::RichText::new("\u{1f441}").color(if before.hidden {
                    ui.visuals().weak_text_color()
                } else {
                    ui.visuals().strong_text_color()
                });
                let eye = ui.add_sized(egui::vec2(18.0, ui.spacing().interact_size.y), egui::Button::new(icon).frame(false));
                if eye
                    .on_hover_text(if before.hidden { "Light the part with these lights" } else { "Light the part with the view's own lights" })
                    .clicked()
                {
                    eye_clicked = true;
                }
                let Some(row) = self.list_row(ui, RowKey::Lighting, "Light and shadow", selected) else {
                    return;
                };
                if row.clicked() || row.secondary_clicked() {
                    self.select_block(outputs::BlockRef::Lighting);
                }
                row.context_menu(|ui| self.block_menu(ui, outputs::BlockRef::Lighting));
            })
            .body(|ui| {
                ui.label(
                    egui::RichText::new(
                        "The document's lights. The studio lights turn with the view, as the view's own do; a light fixed \
                         in the world casts its shadow on the plane below.",
                    )
                    .weak()
                    .small(),
                );
                let mut removed = None;
                let count = rig.lights.len();
                for index in 0..count {
                    let id = rig.lights[index].id;
                    let title = Self::light_title(&rig, id);
                    ui.separator();
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new(&title).strong());
                        if crate::row_widgets::remove_button(ui, "Take this light out of the block") {
                            removed = Some(id);
                        }
                    });
                    let mut light = rig.lights[index].clone();
                    self.light_controls(ui, &mut light);
                    rig.lights[index] = light;
                }
                if let Some(id) = removed {
                    rig.lights.retain(|l| l.id != id);
                }
                ui.add_enabled_ui(rig.lights.len() < LightRig::MAX_LIGHTS, |ui| {
                    if ui
                        .button("Add a light fixed in the world")
                        .on_hover_text("A point light over the part; its shadow falls on the plane below.")
                        .on_disabled_hover_text(format!("The block holds {} lights at most.", LightRig::MAX_LIGHTS))
                        .clicked()
                    {
                        let (centre, radius) = (self.camera.scene_centre, self.camera.scene_radius.max(1.0) as f64);
                        let mut light = LightRig::point(
                            Place::at(centre.x as f64, centre.y as f64, centre.z as f64 + 2.0 * radius),
                            8.0 * radius,
                        );
                        light.name = None;
                        self.lay_an_untouched_plane(&mut rig);
                        rig.lights.push(light);
                    }
                });
                ui.separator();
                ui.label(egui::RichText::new("Shadow plane").strong());
                let frame = rig.plane.frame;
                rig.plane.frame = self.frame_controls(ui, editors_stand_in(), "Facing:", frame, Some(Frame::default()));
                // The way back for a plane the part has outgrown, or one left through the middle
                // of it: there the part hides its own shadow and the block seems to cast none.
                let under = self.plane_under_the_part();
                ui.add_enabled_ui(under.is_some(), |ui| {
                    if ui
                        .button("Lay it under the part")
                        .on_hover_text(
                            "Lays the plane flat under the part as it stands, at the lowest the part reaches, with a \
                             falloff that suits its size. A plane that passes through the part has its shadow hidden \
                             by the part.",
                        )
                        .on_disabled_hover_text("The part shows no body to lay the plane under.")
                        .clicked()
                        && let Some((frame, falloff)) = under
                    {
                        rig.plane.frame = frame;
                        rig.plane.falloff = ParamRef::Literal(falloff);
                    }
                });
                let (d, _) = self.parametric_field_in(
                    ui,
                    "Darkness:",
                    rig.plane.darkness,
                    0.01,
                    0.0..=1.0,
                    "How dark a full shadow is on the plane: nought for none, one for black.",
                    "",
                );
                rig.plane.darkness = d;
                let (f, _) = self.parametric_field(
                    ui,
                    "Falloff:",
                    rig.plane.falloff,
                    0.1,
                    0.0..=1e6,
                    "One number for both: how soft the shadow's edge is, and how far from the part it fades away.",
                );
                rig.plane.falloff = f;
            });
        if eye_clicked {
            self.toggle_lighting_eye();
            return;
        }
        if rig != before {
            self.set_lighting(Some(rig), true);
        }
    }

    /// One light's numbers: where it is or which way it shines, its colour and its brightness.
    fn light_controls(&mut self, ui: &mut egui::Ui, light: &mut RigLight) {
        match &mut light.kind {
            LightKind::Studio { toward } => {
                let names = ["Right:", "Up:", "Back:"];
                for (axis, label) in names.iter().enumerate() {
                    let (v, _) = self.parametric_field_in(
                        ui,
                        label,
                        toward[axis],
                        0.01,
                        -10.0..=10.0,
                        "Which way the light is, in the view's own frame: to the right, up, and back toward you. It \
                         turns with the view.",
                        "",
                    );
                    toward[axis] = v;
                }
            }
            LightKind::Point { at, reach } => {
                let place = *at;
                *at = self.place_fields(ui, editors_stand_in(), "At:", place);
                let (r, _) = self.parametric_field(
                    ui,
                    "Reach:",
                    *reach,
                    1.0,
                    0.0..=1e9,
                    "How far the light reaches: it dims smoothly to nothing at this distance. Nought for no dimming.",
                );
                *reach = r;
            }
        }
        let (i, _) = self.parametric_field_in(ui, "Intensity:", light.intensity, 0.01, 0.0..=100.0, "How bright the light is.", "");
        light.intensity = i;
        // A colour picker where the colour is three typed numbers; a named number is left to the
        // console, which reads one.
        if let [ParamRef::Literal(r), ParamRef::Literal(g), ParamRef::Literal(b)] = light.colour {
            let mut rgb = [r as f32, g as f32, b as f32];
            ui.horizontal(|ui| {
                row_label(ui, "Colour:");
                egui::color_picker::color_edit_button_rgb(ui, &mut rgb).on_hover_text("The light's colour, linear.");
            });
            light.colour = rgb.map(|c| ParamRef::Literal(c as f64));
        }
    }
}

// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026 49form
//! The display settings, in a fold of their own under the view cube: how the part is looked at,
//! not what it is. A table of two columns under one line: each row's name in the left column and
//! what sets it in the right, and each column one width down the whole table.

use eframe::egui;
use egui::collapsing_header::CollapsingState;

use crate::row_widgets::channel;
use crate::view_cube::{view_cube_controls_rect, view_cube_rect, VIEWCUBE_MIN_VIEWPORT};
use crate::*;

/// The table's width, and its names' column.
const WIDTH: f32 = 196.0;
const NAMES: f32 = 92.0;

/// One row of the table: its name at the left, and what `add` lays out filling the right column
/// from its right edge, so what is added first stands rightmost. Returns the name's response,
/// which a switch takes for a click on itself. A colon at the name's end is left off: the
/// column says as much.
pub(crate) fn pair(ui: &mut egui::Ui, name: &str, add: impl FnOnce(&mut egui::Ui)) -> egui::Response {
    let height = ui.spacing().interact_size.y;
    ui.horizontal(|ui| {
        let named = ui
            .allocate_ui_with_layout(egui::vec2(NAMES, height), egui::Layout::left_to_right(egui::Align::Center), |ui| {
                ui.set_width(NAMES);
                ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Truncate);
                let words = egui::RichText::new(name.trim_end_matches(':')).weak();
                ui.add(egui::Label::new(words).selectable(false).sense(egui::Sense::click()))
            })
            .inner;
        let rest = egui::vec2(ui.available_width(), height);
        ui.allocate_ui_with_layout(rest, egui::Layout::right_to_left(egui::Align::Center), add);
        named
    })
    .inner
}

/// A fold's row, the whole of it one button: its words at the left and a triangle at the right,
/// pointing at the words while shut and down while open.
fn fold_row(ui: &mut egui::Ui, open: bool, words: &str, weak: bool) -> bool {
    let size = egui::vec2(ui.available_width(), ui.spacing().interact_size.y);
    let (rect, response) = ui.allocate_exact_size(size, egui::Sense::click());
    let visuals = ui.visuals();
    let lit = visuals.widgets.hovered.fg_stroke.color;
    let mark = if response.hovered() { lit } else { visuals.widgets.inactive.fg_stroke.color };
    let ink = if response.hovered() {
        lit
    } else if weak {
        visuals.weak_text_color()
    } else {
        visuals.text_color()
    };
    let font = egui::TextStyle::Body.resolve(ui.style());
    ui.painter().text(rect.left_center(), egui::Align2::LEFT_CENTER, words, font, ink);
    let (c, r) = (egui::pos2(rect.right() - 6.0, rect.center().y), 4.0);
    let points = if open {
        vec![c + egui::vec2(-r, -0.6 * r), c + egui::vec2(r, -0.6 * r), c + egui::vec2(0.0, 0.8 * r)]
    } else {
        vec![c + egui::vec2(0.6 * r, -r), c + egui::vec2(0.6 * r, r), c + egui::vec2(-0.8 * r, 0.0)]
    };
    ui.painter().add(egui::Shape::convex_polygon(points, mark, egui::Stroke::NONE));
    response.clicked()
}

/// A switch: its name in the names' column, which clicks it too, and its box at the right edge.
fn switch(ui: &mut egui::Ui, can: bool, on: bool, name: &str, hover: &str, why_not: &str) -> bool {
    let mut clicked = false;
    ui.add_enabled_ui(can, |ui| {
        let named = pair(ui, name, |ui| {
            let mut shown = on;
            let mark = ui.add(egui::Checkbox::without_text(&mut shown));
            clicked = mark.changed();
            mark.on_hover_text(hover).on_disabled_hover_text(why_not);
        });
        clicked |= named.clicked();
        named.on_hover_text(hover).on_disabled_hover_text(why_not);
    });
    clicked
}

impl App {
    /// The Display panel in the picture's upper right, under the view cube and its buttons, or
    /// where the cube would be when it is not shown. `clear` is the picture clear of the panels.
    pub(crate) fn display_corner(&mut self, ctx: &egui::Context, clear: egui::Rect) {
        let roomy = clear.width() >= VIEWCUBE_MIN_VIEWPORT && clear.height() >= VIEWCUBE_MIN_VIEWPORT;
        let cube = view_cube_rect(clear);
        // A line of its own words clear of the cube's buttons.
        let line = egui::TextStyle::Body.resolve(&ctx.global_style()).size;
        let top = if self.view.show_view_cube && roomy { view_cube_controls_rect(clear).max.y + 6.0 + line } else { cube.min.y };
        let id = egui::Id::new("display_corner");
        let mut state = CollapsingState::load_with_default_open(ctx, id, false);
        let open = state.is_open();
        let area = |part: &str, at: egui::Pos2| {
            egui::Area::new(id.with(part))
                .order(egui::Order::Middle)
                .pivot(egui::Align2::RIGHT_TOP)
                .fixed_pos(at)
                .constrain(false)
        };
        // **The heading is an area of its own**, as wide as the table, so it stands in one place
        // whether the rows are shown under it or not. Neither has a frame: they are words over
        // the picture, as the menu is.
        let heading = area("heading", egui::pos2(cube.max.x, top)).show(ctx, |ui| {
            ui.set_width(WIDTH);
            if fold_row(ui, open, "Display", false) {
                state.toggle(ui);
            }
        });
        state.store(ctx);
        if !open {
            return;
        }
        let under = heading.response.rect.bottom();
        area("rows", egui::pos2(cube.max.x, under)).show(ctx, |ui| {
            // Text truncates rather than widening the rows, which would move them.
            ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Truncate);
            ui.set_width(WIDTH);
            // The table's one line, under its heading.
            let (line, _) = ui.allocate_exact_size(egui::vec2(WIDTH, 1.0), egui::Sense::hover());
            let stroke = egui::Stroke::new(1.0_f32, ui.visuals().widgets.noninteractive.bg_stroke.color);
            ui.painter().hline(line.x_range(), line.center().y, stroke);
            // Scrolled only where the picture is too short for it. The least height is said as
            // well as the most: inside an area a scroll is otherwise held to the height the area
            // had the frame before, and clips the rows it just gained.
            let tall = (clear.bottom() - under - 40.0).max(80.0);
            egui::ScrollArea::vertical().max_height(tall).min_scrolled_height(tall).show(ui, |ui| {
                self.material_rows(ui);
                self.environment_row(ui);
                self.appearance_rows(ui);
                self.shadow_rows(ui);
            });
        });
    }

    /// The part's material: a preset to pick, with the channels underneath as the escape hatch.
    ///
    /// A fact about the part (D1): the whole part is aluminium, the way the whole part has a
    /// name. The preset list is what a designer reaches for; the channels are for whoever knows
    /// what roughness means, and are shown closed so they do not become the primary interface by
    /// accident (the shading spec §7).
    fn material_rows(&mut self, ui: &mut egui::Ui) {
        let material = self
            .doc
            .parts
            .get(&self.active_part)
            .and_then(|p| p.material.clone())
            .unwrap_or_default();
        // Derived from the channels, never stored — see `fieldform_scene::material`.
        let label = material.preset_name().unwrap_or("Custom");
        let mut next: Option<Material> = None;
        pair(ui, "Material", |ui| {
            egui::ComboBox::from_id_salt("part_material")
                .width(ui.available_width())
                .selected_text(label)
                .show_ui(ui, |ui| {
                    for preset in Material::presets() {
                        let is_this = material.preset_name() == Some(preset.name);
                        if ui
                            .selectable_label(is_this, preset.name)
                            .on_hover_text(preset.hint)
                            .clicked()
                        {
                            next = Some(Material::from(preset.material));
                        }
                    }
                });
        });
        let id = ui.make_persistent_id("part_appearance");
        let mut state = CollapsingState::load_with_default_open(ui.ctx(), id, false);
        if fold_row(ui, state.is_open(), "Appearance", true) {
            state.toggle(ui);
        }
        state.store(ui.ctx());
        if state.is_open() {
            let mut m = material.clone();
            let mut edited = false;
            // **The kind is not offered here, only obeyed.** It decides which rows appear
            // — clay has no flake, chrome has no lacquer — and it comes from the preset,
            // which is how anyone actually chooses one: you pick "car paint", not "paint,
            // and then these seven numbers". Offered as a control of its own it was a
            // second way to say what the preset had already said, and the two could
            // disagree on screen. `Material::with_kind` is still there for when there is a
            // reason to expose it; nothing calls it today, and that is the honest state.
            // What the colour *is* depends on the kind: a metal's is its reflectance.
            pair(ui, m.kind.color_label(), |ui| {
                // egui's picker works in linear light, which is what the material holds.
                let mut rgb = m.base_color.map(|c| c as f32);
                if egui::color_picker::color_edit_button_rgb(ui, &mut rgb).changed() {
                    m.base_color = rgb.map(f64::from);
                    edited = true;
                }
            });
            for slot in m.kind.channels() {
                let mut value = slot.get(&m);
                if channel(ui, slot.label(), &mut value, slot.range(), slot.hint()) {
                    slot.set(&mut m, value);
                    edited = true;
                }
            }
            if edited {
                next = Some(m.normalised());
            }
        }
        if let Some(m) = next {
            // The default is what `None` means; storing a copy of it would be a second
            // description of one appearance.
            self.set_part_material(if m == Material::default() { None } else { Some(m) });
        }
    }

    /// Which room the part is lit by, as a row beside the material.
    ///
    /// **Beside the material because they are one question.** What a surface looks like is the
    /// finish and the light together — chrome in a featureless room is a grey blob, and the
    /// zebra environment exists precisely to be looked at *through* a chrome finish.
    ///
    /// Chosen through `set_environment` rather than by assignment, so the first use of a room
    /// still bakes its maps and says so.
    fn environment_row(&mut self, ui: &mut egui::Ui) {
        let current = self.view.environment;
        let mut next = None;
        pair(ui, "Lighting", |ui| {
            egui::ComboBox::from_id_salt("part_environment")
                .width(ui.available_width())
                .selected_text(current.label())
                .show_ui(ui, |ui| {
                    for choice in fieldform_gpu::EnvironmentChoice::ALL {
                        if ui
                            .selectable_label(current == choice, choice.label())
                            .on_hover_text(choice.hint())
                            .clicked()
                            && choice != current
                        {
                            next = Some(choice);
                        }
                    }
                });
        });
        if let Some(choice) = next {
            self.set_environment(choice);
        }
    }

    /// The two shadow switches: the shadows and occlusion of a settled view, and the floor under
    /// the part that catches its shadow, which is drawn with them.
    fn shadow_rows(&mut self, ui: &mut egui::Ui) {
        let can = self.view.quality.occlusion();
        let why_not = "Display quality Fast draws no shadows";
        let shadows = can && self.view.idle_occlusion;
        if switch(ui, can, shadows, "Shadows", "Shadows and occlusion, once the view is still", why_not) {
            self.dispatch("view.idle_occlusion", &Args::new());
        }
        let on = can && self.view.idle_occlusion;
        let floor = self.view.ground_shadow;
        if switch(ui, on, floor, "Ground shadow", "The part's shadow on a floor under it", "Needs shadows on") {
            self.dispatch("view.ground_shadow", &Args::new());
        }
    }
}

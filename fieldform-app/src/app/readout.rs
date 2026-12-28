// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026 49form
//! The selected block's numbers, large, at the left of the full-window layout.
//!
//! **Not a second editor.** What it shows is what the block's own echo line would say, and what
//! it changes it changes by running a `set` line, so a number dragged here is checked, undone and
//! written to the console exactly as one typed there.

use crate::theme::chrome;
use crate::*;

/// Keys that say where a block is rather than how big it is, which the gizmo and the list hold.
const PLACING: [&str; 9] = ["centre", "from", "to", "origin", "axis", "turn", "translation", "rotation", "about"];

/// Keys whose number is not a length.
const UNITLESS: [&str; 14] = [
    "density", "t", "seed", "count", "turns", "arc", "azimuth", "polar", "cells_per_face", "jitter", "divisor", "n",
    "sides", "copies",
];

/// The id of the field a number is typed into.
const FIELD: &str = "readout_field";

/// The most numbers shown: the headline and two beneath it.
const SHOWN: usize = 3;

/// A number being dragged or typed, before it is written.
pub(crate) struct ReadoutEdit {
    block: NodeId,
    key: &'static str,
    /// Which of a triple's three, or none for a plain number.
    part: Option<usize>,
    value: f64,
    /// The text while it is being typed; none while it is being dragged.
    typed: Option<String>,
}

/// One number a block's line says, that can be read and written here.
#[derive(Debug, PartialEq)]
pub(crate) struct Figure {
    pub(crate) key: &'static str,
    pub(crate) part: Option<usize>,
    pub(crate) value: f64,
}

/// The figures among a block's keys, in the order its line says them.
pub(crate) fn figures(keys: &[(&'static str, String)]) -> Vec<Figure> {
    let mut out = Vec::new();
    for (key, value) in keys {
        if PLACING.contains(key) {
            continue;
        }
        if *key == "size" {
            let parts: Vec<f64> = value.split(',').filter_map(|v| v.trim().parse().ok()).collect();
            if parts.len() == 3 {
                out.extend(parts.iter().enumerate().map(|(i, v)| Figure { key, part: Some(i), value: *v }));
            }
        } else if let Ok(value) = value.parse::<f64>() {
            out.push(Figure { key, part: None, value });
        }
    }
    out.truncate(SHOWN);
    out
}

/// A number as short as it can be said: three places at most, no trailing noughts.
fn short(v: f64) -> String {
    let text = format!("{v:.3}");
    let text = text.trim_end_matches('0').trim_end_matches('.');
    if text == "-0" { "0".to_string() } else { text.to_string() }
}

fn label_of(figure: &Figure) -> String {
    let name = figure.key.replace('_', " ");
    match figure.part {
        Some(i) => format!("{name} {}", ["x", "y", "z"][i]),
        None => name,
    }
}

fn unit_of(key: &str) -> &'static str {
    match key {
        "angle" => "\u{b0}",
        k if UNITLESS.contains(&k) => "",
        _ => "mm",
    }
}

impl App {
    /// Draws the selected block's figures at `at`, if it has any.
    pub(crate) fn readout(&mut self, ctx: &egui::Context, at: egui::Pos2) {
        let Some(id) = self.selected_body else {
            self.layout.readout = None;
            return;
        };
        let Some(node) = self.part_graph().node(id).cloned() else { return };
        let names = echo::Names { doc: &self.doc };
        let (Ok(written), Ok(name)) = (echo::keys_of(&node, &names), names.block(id)) else { return };
        let figures = figures(&written.keys);
        if figures.is_empty() {
            return;
        }
        if self.layout.readout.as_ref().is_some_and(|e| e.block != id) {
            self.layout.readout = None;
        }
        // What to run once the drawing is over, since it rebuilds what is being read.
        let mut write: Option<(&'static str, String)> = None;
        egui::Area::new(egui::Id::new("floating_readout")).order(egui::Order::Middle).fixed_pos(at).show(ctx, |ui| {
            for (row, figure) in figures.iter().enumerate() {
                let head = if row == 0 { format!("{name} \u{2014} {}", label_of(figure)) } else { label_of(figure) };
                ui.add(egui::Label::new(egui::RichText::new(head).size(14.0).weak()).extend());
                let size = if row == 0 { 76.0 } else { 40.0 };
                if let Some(value) = self.figure(ui, id, figure, size)
                    && value != figure.value
                {
                    let text = match figure.part {
                        Some(part) => {
                            let mut three: Vec<String> = written
                                .keys
                                .iter()
                                .find(|(k, _)| *k == figure.key)
                                .map(|(_, v)| v.split(',').map(str::to_string).collect())
                                .unwrap_or_default();
                            if let Some(slot) = three.get_mut(part) {
                                *slot = short(value);
                            }
                            three.join(",")
                        }
                        None => short(value),
                    };
                    write = Some((figure.key, text));
                }
                if row == 0 {
                    let (rule, _) = ui.allocate_exact_size(egui::vec2(250.0, 2.0), egui::Sense::hover());
                    ui.painter().rect_filled(rule, 0.0, chrome::of(ui.visuals().dark_mode).brass);
                }
                ui.add_space(6.0);
            }
            ui.label(egui::RichText::new("drag, or click to type").monospace().weak().small());
        });
        if let Some((key, value)) = write
            && let Some(line) = echo::set_line(&name, &[(key, value)])
        {
            self.run_command(&line);
        }
    }

    /// One large number: dragged sideways, or clicked and typed. Returns the value once the drag
    /// is let go or the typing is entered.
    fn figure(&mut self, ui: &mut egui::Ui, block: NodeId, figure: &Figure, size: f32) -> Option<f64> {
        let mine = |e: &ReadoutEdit| e.block == block && e.key == figure.key && e.part == figure.part;
        let editing = self.layout.readout.as_ref().filter(|e| mine(e));
        if let Some(mut text) = editing.and_then(|e| e.typed.clone()) {
            let field = egui::TextEdit::singleline(&mut text)
                .id(egui::Id::new(FIELD))
                .font(egui::FontId::proportional(size))
                .desired_width(250.0);
            let response = ui.add(field);
            if response.lost_focus() {
                self.layout.readout = None;
                let entered = ui.input(|i| i.key_pressed(egui::Key::Enter));
                return text.trim().parse().ok().filter(|_| entered);
            }
            response.request_focus();
            if let Some(e) = self.layout.readout.as_mut() {
                e.typed = Some(text);
            }
            return None;
        }

        let value = editing.map_or(figure.value, |e| e.value);
        let shown = short(value);
        let unit = unit_of(figure.key);
        let galley = ui.painter().layout_no_wrap(shown.clone(), egui::FontId::proportional(size), chrome::of(ui.visuals().dark_mode).ink_strong);
        let number = galley.size();
        let small = (size * 0.3).max(13.0);
        let suffix = ui.painter().layout_no_wrap(unit.to_owned(), egui::FontId::proportional(small), chrome::of(ui.visuals().dark_mode).ink_weak);
        let room = egui::vec2(number.x + 8.0 + suffix.size().x, number.y);
        let (rect, response) = ui.allocate_exact_size(room, egui::Sense::click_and_drag());
        ui.painter().galley(rect.min, galley, chrome::of(ui.visuals().dark_mode).ink_strong);
        #[cfg(test)]
        if size > 50.0 {
            self.layout.readout_at = Some(rect);
        }
        ui.painter().galley(
            egui::pos2(rect.min.x + number.x + 8.0, rect.bottom() - suffix.size().y - size * 0.14),
            suffix,
            chrome::of(ui.visuals().dark_mode).ink_weak,
        );
        let response = response.on_hover_cursor(egui::CursorIcon::ResizeHorizontal);
        if response.drag_started() {
            self.layout.readout = Some(ReadoutEdit { block, key: figure.key, part: figure.part, value: figure.value, typed: None });
        }
        if response.dragged()
            && let Some(e) = self.layout.readout.as_mut()
        {
            // A step in proportion to where the number started, so a wall of 2 and a span of 800
            // both move usefully under the same pull.
            let step = (figure.value.abs() * 0.005).max(0.05);
            let next = e.value + f64::from(response.drag_delta().x) * step;
            e.value = if figure.value >= 0.0 { next.max(0.0) } else { next };
            ui.ctx().request_repaint();
        }
        if response.drag_stopped() {
            return self.layout.readout.take().map(|e| (e.value * 10.0).round() / 10.0);
        }
        if response.clicked() {
            // The whole number, so that what is typed takes its place.
            crate::app::inspector::select_whole_number(ui.ctx(), egui::Id::new(FIELD));
            self.layout.readout =
                Some(ReadoutEdit { block, key: figure.key, part: figure.part, value: figure.value, typed: Some(shown) });
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Only what says how big**: places and words are left out, a box's size is its three
    /// numbers, and no more than three are shown.
    #[test]
    fn the_figures_are_the_sizes_and_not_the_places() {
        let keys = [
            ("major_radius", "40".to_string()),
            ("minor_radius", "7".to_string()),
            ("centre", "0,0,0".to_string()),
            ("g", "g1".to_string()),
        ];
        let found = figures(&keys);
        assert_eq!(found.iter().map(|f| (f.key, f.value)).collect::<Vec<_>>(), [("major_radius", 40.0), ("minor_radius", 7.0)]);
        let cube = [("size", "10,20,30".to_string()), ("edge", "1".to_string())];
        assert_eq!(figures(&cube).iter().map(|f| f.value).collect::<Vec<_>>(), [10.0, 20.0, 30.0]);
    }

    #[test]
    fn a_number_is_said_as_short_as_it_can_be() {
        assert_eq!((short(40.0), short(-0.0), short(2.5), short(0.12345)), ("40".into(), "0".into(), "2.5".into(), "0.123".into()));
    }
}

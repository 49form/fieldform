// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026 49form
//! The two layouts: the classic panels beside the viewport, or the menu, command line and panels
//! floating over a viewport that fills the window. Both hold the same things and run the
//! same commands.

use crate::app::dock::Pane;
use crate::theme::chrome;
use crate::*;

/// The gap between a floating panel and the window's edge.
const MARGIN: f32 = 14.0;
/// The command line's height.
const COMMAND_HIGH: f32 = 24.0;
/// What is left beside the typing, so that a letter typed is in view before the field has grown
/// for it.
const COMMAND_SLACK: f32 = 24.0;

/// Whether the settings file asks for the full-window layout, which is also what it gets with
/// nothing saved.
pub(crate) fn saved_full_window() -> bool {
    full_window_of(crate::settings::read().as_deref())
}

fn full_window_of(settings: Option<&str>) -> bool {
    crate::settings::entries(settings).get("layout").and_then(|v| v.as_str()) != Some("docked")
}

impl App {
    pub(crate) fn toggle_full_window(&mut self) {
        self.layout.full_window = !self.layout.full_window;
        let full = self.layout.full_window;
        if !cfg!(test)
            && let Err(why) = crate::settings::write("layout", serde_json::json!(if full { "full" } else { "docked" }))
        {
            self.warn(format!("The layout could not be kept: {why}"));
        }
        self.say(if full { "Full-window layout" } else { "Docked layout" });
    }

    /// The menu bar, the title rows and the side panel, beside the viewport.
    pub(crate) fn docked_panels(&mut self, ui: &mut egui::Ui) {
        egui::Panel::top("fieldform_controls").show_inside(ui, |ui| {
            self.menu_bar(ui);
            if self.pane_shown(Pane::Shelf) {
                self.shelf_strip(ui, None);
            }
            ui.horizontal(|ui| {
                ui.heading("fieldform");
                // Which build this is. It used to be a warning — an unoptimized bake ran
                // ~70x slower and looked exactly like a hang — and it is now only a label,
                // because the workspace compiles the numeric crates optimized even in a dev
                // build. Kept because knowing which binary is on screen is worth a word, and
                // because this crate's own code really is unoptimized: picking and the cage
                // triangulation live here.
                if cfg!(debug_assertions) {
                    ui.label(egui::RichText::new("dev build").weak()).on_hover_text(
                        "This crate is unoptimized; the field, bake and subdivision crates \
                         are not, so the viewport runs at release speed. See the profile \
                         settings in Cargo.toml.",
                    );
                }
            });

            // **Visible and stoppable** (the MCP server spec §9.1): while a client is
            // connected the person sees it, and one click puts it out.
            if let Some(host) = &self.agent_link.host
                && host.clients() > 0
                && ui
                    .button(egui::RichText::new("agent connected").color(egui::Color32::from_rgb(230, 160, 40)))
                    .on_hover_text("An agent is connected and can edit this document. Click to disconnect it.")
                    .clicked()
            {
                host.disconnect_all();
            }
        });

        self.inspector(ui);
    }

    /// Everything that floats over the viewport in the full-window layout, all of it but the
    /// docked panels keeping clear of them.
    pub(crate) fn floating_panels(&mut self, ctx: &egui::Context, viewport: egui::Rect) {
        let docked = self.docked(viewport);
        let clear = docked.clear;
        self.top_menu(ctx, viewport);
        self.panes(ctx, &docked);
        // The blocks say the numbers themselves, so the readout gives way to them.
        if !self.layout.notebook_open {
            let top = (clear.center().y - 130.0).max(clear.top() + MARGIN + 24.0);
            self.readout(ctx, egui::pos2(clear.left() + MARGIN + 8.0, top));
        }
        // Last, so the console's history lies over the rest.
        self.command_line(ctx, viewport, clear);
    }

    /// The menu bar, at the top in the middle of the window, in a row nothing else stands in
    /// (`dock::MENU_ROW`); its titles are bare text over the picture.
    fn top_menu(&mut self, ctx: &egui::Context, window: egui::Rect) {
        egui::Area::new(egui::Id::new("floating_menu"))
            .order(egui::Order::Middle)
            .pivot(egui::Align2::CENTER_TOP)
            .fixed_pos(egui::pos2(window.center().x, window.top() + MARGIN))
            .show(ctx, |ui| self.bare_menu_bar(ui));
    }

    /// The command line at the foot of the window, bare text over the picture: what the console
    /// last said above it, and its history there while the line has the keyboard.
    ///
    /// **As wide as the panels at the sides leave** (the owner, 2026-12-29), and each line of it
    /// still about the window's middle: one too long to be centred there without running under a
    /// panel moves over by as much as it must ([`centred`]), and only one longer than the whole
    /// room is folded, or cut short where a single line is shown.
    fn command_line(&mut self, ctx: &egui::Context, window: egui::Rect, clear: egui::Rect) {
        let width = (clear.width() - 2.0 * MARGIN).max(60.0);
        let left = clear.left() + MARGIN;
        let focused = ctx.memory(|m| m.has_focus(crate::CONSOLE_INPUT_ID.with("console")));
        let line = egui::Area::new(egui::Id::new("floating_command"))
            .order(egui::Order::Middle)
            .pivot(egui::Align2::LEFT_BOTTOM)
            .fixed_pos(egui::pos2(left, clear.bottom() - MARGIN * 0.5))
            .show(ctx, |ui| {
                let (row, _) = ui.allocate_exact_size(egui::vec2(width, COMMAND_HIGH), egui::Sense::hover());
                let font = egui::TextStyle::Monospace.resolve(ui.style());
                let ink = chrome::of(ui.visuals().dark_mode);
                let long = |ui: &egui::Ui, text: &str| ui.painter().layout_no_wrap(text.to_owned(), font.clone(), ink.ink).size().x;
                // The field reaches as far to either side of its middle as there is room.
                let middle = centred(window, clear, (long(ui, &self.console.input) + COMMAND_SLACK).min(width));
                let half = (middle - row.left()).min(row.right() - middle).max(20.0);
                let field = egui::Rect::from_center_size(egui::pos2(middle, row.center().y), egui::vec2(2.0 * half, COMMAND_HIGH));
                // The typing is centred, and egui does not centre a field's hint, so the hint
                // is painted here and the prompt mark stands just before whichever is shown.
                let response = ui.put(
                    field,
                    self.console_edit("")
                        .frame(egui::Frame::NONE)
                        .horizontal_align(egui::Align::Center)
                        .vertical_align(egui::Align::Center)
                        .min_size(egui::vec2(0.0, COMMAND_HIGH))
                        .desired_width(field.width()),
                );
                let shown = match self.console.input.as_str() {
                    "" if response.has_focus() => "",
                    "" => "type a command",
                    typed => typed,
                };
                let text = long(ui, shown);
                if self.console.input.is_empty() && !response.has_focus() {
                    let weak = ui.visuals().weak_text_color();
                    ui.painter().text(field.center(), egui::Align2::CENTER_CENTER, shown, font.clone(), weak);
                }
                let mark = (middle - text * 0.5 - 8.0).max(row.left() + 8.0);
                ui.painter().text(egui::pos2(mark, field.center().y), egui::Align2::RIGHT_CENTER, ">", font.clone(), ink.brass);
                self.after_console_edit(ui, &response);
            })
            .response
            .rect;

        if self.console.log.is_empty() && self.console.progress.is_none() && self.console.compiling.is_none() {
            return;
        }
        egui::Area::new(egui::Id::new("floating_log"))
            .order(egui::Order::Middle)
            .pivot(egui::Align2::LEFT_BOTTOM)
            .fixed_pos(egui::pos2(left, line.top()))
            // The one line lets the picture be dragged through it; the history is scrolled.
            .interactable(focused)
            .show(ctx, |ui| {
                ui.set_width(width);
                if focused {
                    egui::ScrollArea::vertical()
                        .id_salt("floating_console_log")
                        .max_height(140.0)
                        .auto_shrink([false, true])
                        .stick_to_bottom(true)
                        .show(ui, |ui| self.centred_lines(ui, window, clear, usize::MAX));
                } else {
                    self.centred_lines(ui, window, clear, 1);
                }
            });
    }

    /// The console's last `count` lines, each about the window's middle as [`centred`] has it.
    fn centred_lines(&self, ui: &mut egui::Ui, window: egui::Rect, clear: egui::Rect, count: usize) {
        let font = egui::TextStyle::Monospace.resolve(ui.style());
        let room = ui.available_width();
        for (text, ink) in self.console_said(ui.visuals(), count) {
            let mut job = egui::text::LayoutJob::simple(text, font.clone(), ink, room);
            if count == 1 {
                job.wrap = egui::text::TextWrapping::truncate_at_width(room);
            }
            let galley = ui.painter().layout_job(job);
            let (row, _) = ui.allocate_exact_size(egui::vec2(room, galley.size().y), egui::Sense::hover());
            if ui.is_rect_visible(row) {
                let at = (centred(window, clear, galley.size().x) - galley.size().x * 0.5).max(row.left());
                ui.painter().galley(egui::pos2(at, row.top()), galley, ink);
            }
        }
    }
}

/// Where across the window something `width` wide stands: in the middle of the window, moved no
/// further than it takes to keep clear of the panels docked at the sides, and in the middle of
/// what they leave if it does not fit between them.
fn centred(window: egui::Rect, clear: egui::Rect, width: f32) -> f32 {
    let half = width * 0.5 + MARGIN;
    let (low, high) = (clear.left() + half, clear.right() - half);
    if low <= high { window.center().x.clamp(low, high) } else { clear.center().x }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The command line keeps to the window's middle when a panel docks**, and gives way only
    /// as far as a panel wide enough to reach it makes it.
    #[test]
    fn a_docked_panel_moves_the_middle_only_once_it_reaches_it() {
        let window = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1600.0, 900.0));
        let beside = |left: f32| egui::Rect::from_min_max(egui::pos2(left, 0.0), window.max);
        assert_eq!(centred(window, window, 460.0), 800.0);
        assert_eq!(centred(window, beside(400.0), 460.0), 800.0);
        assert_eq!(centred(window, beside(700.0), 460.0), 700.0 + 230.0 + MARGIN);
        assert_eq!(centred(window, beside(1300.0), 460.0), 1450.0);
    }

    /// **Nothing docks into the menu's row**, on whichever edge it docks.
    #[test]
    fn a_docked_panel_starts_below_the_menu() {
        use crate::app::dock::{below_menu, docked_layout, usual_places, Dock, MENU_ROW};
        let window = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1600.0, 900.0));
        for side in [Dock::Left, Dock::Right, Dock::Top, Dock::Bottom] {
            let mut places = usual_places();
            places[Pane::Blocks as usize].dock = side;
            let docked = docked_layout(&places, [true, false, false], [0.0; 3], below_menu(window));
            let card = docked.cards[Pane::Blocks as usize].expect("docked");
            assert!(card.top() > MENU_ROW, "{side:?}: {card:?}");
            assert!(docked.clear.top() >= MENU_ROW, "{side:?}: {:?}", docked.clear);
        }
    }

    /// **With nothing saved the window is the picture's**, and only a saved "docked" docks it.
    #[test]
    fn only_a_saved_docked_layout_docks_the_panels() {
        assert!(full_window_of(None));
        assert!(full_window_of(Some(r#"{ "display_quality": "Full" }"#)));
        assert!(full_window_of(Some(r#"{ "layout": "full" }"#)));
        assert!(!full_window_of(Some(r#"{ "layout": "docked" }"#)));
    }
}

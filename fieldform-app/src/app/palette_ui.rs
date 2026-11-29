// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026 49form
//! The command palette overlay (the interaction spec §5): Space, a few letters, Enter.

use crate::*;

/// The palette while it is open.
pub(crate) struct PaletteState {
    pub(crate) query: String,
    /// The row Enter runs.
    pub(crate) highlight: usize,
    /// Opened this frame: its field takes the keyboard.
    pub(crate) just_opened: bool,
    /// The commands it is narrowed to, when the marking menu's "More…" opened it (§7.2).
    pub(crate) only: Option<Vec<&'static str>>,
}

/// The palette's text field, so the keyboard can be handed to it.
pub(crate) const PALETTE_INPUT: &str = "command palette";

/// How many rows the palette shows at once.
const ROWS: usize = 12;

/// How many commands the palette remembers as run lately (§5.2).
pub(crate) const RECENT: usize = 20;

impl App {
    /// Opens the palette, empty, with the keyboard in its field.
    pub(crate) fn open_palette(&mut self, only: Option<Vec<&'static str>>) {
        // The key that opened it is not the first letter of the search.
        self.egui_ctx.input_mut(|i| i.events.retain(|e| !matches!(e, egui::Event::Text(_))));
        self.tools.palette = Some(PaletteState { query: String::new(), highlight: 0, just_opened: true, only });
        self.count_palette_opening();
    }

    /// Notes a command as run, for the palette's recency (§5.2).
    pub(crate) fn note_recent(&mut self, id: &'static str) {
        self.tools.recent.retain(|r| *r != id);
        self.tools.recent.insert(0, id);
        self.tools.recent.truncate(app::palette_ui::RECENT);
    }

    /// Draws the palette, if it is open, and runs what it is asked to.
    pub(crate) fn palette_ui(&mut self, ctx: &egui::Context) {
        let Some(mut state) = self.tools.palette.take() else { return };
        let mut hits = palette::ranked(&state.query, &self.tools.recent, &self.command_context());
        if let Some(only) = &state.only {
            hits.retain(|h| only.contains(&h.command.id));
        }
        // The library's entries, after the commands, as *Group › Name* (backlog item 168). Not
        // in a palette narrowed to a list of commands, which is the marking menu's More….
        let extension_hits = if state.only.is_some() {
            Vec::new()
        } else {
            palette::ranked_extensions(
                &state.query,
                crate::extensions::rows::palette_entries(self.extensions.library.as_ref()),
            )
        };
        let total = hits.len() + extension_hits.len();
        state.highlight = state.highlight.min(total.saturating_sub(1));
        let screen = ctx.content_rect();
        let width = 560.0_f32.min(screen.width() - 32.0);
        let at = egui::pos2(screen.center().x - width / 2.0, screen.top() + screen.height() * 0.18);
        let fid = egui::Id::new(PALETTE_INPUT);
        let mut run: Option<&'static commands::Command> = None;
        let mut passthrough: Option<String> = None;
        let mut close = false;
        let opened_now = state.just_opened;
        let shown = egui::Area::new(egui::Id::new("command palette area"))
            .order(egui::Order::Foreground)
            .fixed_pos(at)
            .show(ctx, |ui| {
                egui::Frame::popup(ui.style()).show(ui, |ui| {
                    ui.set_width(width);
                    let edit = ui.add(
                        egui::TextEdit::singleline(&mut state.query)
                            .id(fid)
                            .desired_width(f32::INFINITY)
                            .hint_text("Search commands, or type a console line")
                            .font(egui::TextStyle::Monospace),
                    );
                    if state.just_opened {
                        state.just_opened = false;
                        edit.request_focus();
                    }
                    if edit.changed() {
                        state.highlight = 0;
                    }
                    let (up, down, enter, escape) = ui.input(|i| {
                        (
                            i.key_pressed(egui::Key::ArrowUp),
                            i.key_pressed(egui::Key::ArrowDown),
                            i.key_pressed(egui::Key::Enter),
                            i.key_pressed(egui::Key::Escape),
                        )
                    });
                    if down && total > 0 {
                        state.highlight = (state.highlight + 1).min(total - 1);
                    }
                    if up {
                        state.highlight = state.highlight.saturating_sub(1);
                    }
                    let console_line = palette::is_console_line(&state.query);
                    if console_line {
                        ui.label(egui::RichText::new("Enter runs this line in the console").weak().small());
                    }
                    ui.separator();
                    // The window of rows around the highlight, so Down past the twelfth scrolls.
                    let first = state.highlight.saturating_sub(ROWS - 1);
                    for (i, hit) in hits.iter().enumerate().skip(first).take(ROWS) {
                        let c = hit.command;
                        let highlighted = i == state.highlight && !console_line;
                        let place = if c.category.is_empty() { "console".to_string() } else { c.category.join(" › ") };
                        let right = match c.binding_label() {
                            Some(key) => format!("{}   {key}", c.console_line()),
                            None => c.console_line(),
                        };
                        let name = egui::RichText::new(c.display_name.trim_end_matches("..."));
                        let name = if hit.available.is_ok() { name } else { name.weak() };
                        let row = ui.add(
                            egui::Button::selectable(highlighted, (name, egui::RichText::new(format!("  {place}")).weak().small()))
                                .shortcut_text(egui::RichText::new(right).weak())
                                .sense(egui::Sense::click_and_drag()),
                        );
                        // Dragged onto the shelf, it stays there (§10.2).
                        row.dnd_set_drag_payload(app::shelf::ShelfItem(c.id));
                        let row = match hit.available {
                            Ok(()) if !c.hint.is_empty() => row.on_hover_text(c.hint),
                            Ok(()) => row,
                            Err(why) => row.on_hover_text(why),
                        };
                        if let Err(why) = hit.available
                            && highlighted
                        {
                            ui.label(egui::RichText::new(why).weak().small());
                        }
                        if row.clicked() && hit.available.is_ok() {
                            run = Some(c);
                        }
                    }
                    for (j, (label, line)) in extension_hits.iter().enumerate() {
                        let i = hits.len() + j;
                        if i < first || i >= first + ROWS {
                            continue;
                        }
                        let highlighted = i == state.highlight && !console_line;
                        let row = ui.add(
                            egui::Button::selectable(
                                highlighted,
                                (egui::RichText::new(label.as_str()), egui::RichText::new("  Extensions").weak().small()),
                            )
                            .shortcut_text(egui::RichText::new(line.as_str()).weak()),
                        );
                        if row.clicked() {
                            passthrough = Some(line.clone());
                        }
                    }
                    if total == 0 && !console_line {
                        ui.label(egui::RichText::new("No command matches").weak());
                    }
                    // Enter in a single-line field gives its focus up, so the key is read here.
                    if enter && (edit.lost_focus() || edit.has_focus()) {
                        if console_line {
                            passthrough = Some(state.query.clone());
                        } else if let Some(hit) = hits.get(state.highlight)
                            && hit.available.is_ok()
                        {
                            run = Some(hit.command);
                        } else if let Some((_, line)) = state.highlight.checked_sub(hits.len()).and_then(|j| extension_hits.get(j)) {
                            passthrough = Some(line.clone());
                        }
                    }
                    if escape {
                        close = true;
                    }
                });
            });
        // **A left click anywhere else closes it** (the owner, 2026-11-07), as a click away from a
        // menu does. Only Esc used to, so a palette opened by a stray Space sat over the work until
        // somebody found the key. Not in the frame it opened, whose press -- the marking menu's
        // More… -- may be the one that opened it.
        if !opened_now && ctx.input(|i| i.pointer.primary_pressed()) && !shown.response.contains_pointer() {
            close = true;
        }
        if close || run.is_some() || passthrough.is_some() {
            if let Some(focused) = ctx.memory(|m| m.focused()) {
                ctx.memory_mut(|m| m.surrender_focus(focused));
            }
        } else {
            self.tools.palette = Some(state);
        }
        if let Some(line) = passthrough {
            // The palette and the console are one input path (§5.5).
            self.run_command(&line);
        }
        if let Some(c) = run {
            self.invoke_command(c);
        }
    }
}

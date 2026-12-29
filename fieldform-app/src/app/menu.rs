// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026 49form
//! The menu bar, and the help windows it opens.

use crate::*;

impl App {
    /// The menu bar, generated from the command registry (the interaction spec §10.1).
    ///
    /// It is not a fourth modality beside direct manipulation, the graph and expressions —
    /// those all edit the *document*, and this is the discoverable index of everything that can
    /// be done. See the interface-modality design note.
    ///
    /// **Nothing here builds an item.** Every row is a [`commands::Command`], in the table's
    /// order, with a line wherever its group changes; every row shows its key and its console
    /// line dimmed at the right, so the slow path teaches both fast ones (P5); and every click
    /// goes through [`App::invoke_command`], the one entry point every surface shares. This file
    /// used to hold sixty hand-built buttons beside a console table and a keymap that listed
    /// the same set again.
    pub(crate) fn menu_bar(&mut self, ui: &mut egui::Ui) {
        egui::MenuBar::new().ui(ui, |ui| self.menu_titles(ui));
    }

    /// The same bar no wider than its titles, for the full-window layout to centre: a
    /// [`egui::MenuBar`] takes all the width there is.
    pub(crate) fn bare_menu_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            egui::containers::menu::menu_style(ui.style_mut());
            self.menu_titles(ui);
        });
    }

    /// The top-level menus, in a row.
    fn menu_titles(&mut self, ui: &mut egui::Ui) {
        // Every top-level menu goes through `bars`, so that once one is open the pointer
        // moving onto another opens that one — see `menu_hover`.
        let mut bars = menu_hover::BarMenus::default();
        let mut chosen: Option<&'static commands::Command> = None;
        let mut typed: Option<String> = None;
        for (title, items) in commands::menu_bar() {
            bars.menu(ui, title, |ui| {
                self.menu_contents(ui, title, &items, &mut chosen, &mut typed);
            });
        }
        bars.follow_pointer(ui.ctx());
        self.act_on_menu(chosen, typed);
    }

    /// One top-level menu's rows.
    fn menu_contents(
        &mut self,
        ui: &mut egui::Ui,
        title: &str,
        items: &[commands::MenuItem],
        chosen: &mut Option<&'static commands::Command>,
        typed: &mut Option<String>,
    ) {
        // Asked only while a menu is open, since counting what a two-body tool can take is not
        // free and the bar is drawn every frame.
        let ctx = self.command_context();
        // The library's rows: the one menu whose contents are read from folders rather than from
        // the table. They go under the table's first group, which is the built-in block (the
        // airfoil block spec §2: "in a group of its own above the installed extensions"), and
        // above the rest of it.
        let mut items = items;
        if title == "Extensions" {
            let first_line = items.iter().position(|item| matches!(item, commands::MenuItem::Separator));
            let (built_in, rest) = match first_line {
                Some(at) => (&items[..at], &items[at + 1..]),
                None => (&items[..0], items),
            };
            if let Some(c) = menu_items(ui, built_in, &ctx) {
                *chosen = Some(c);
            }
            if !built_in.is_empty() {
                ui.separator();
            }
            let rows = crate::extensions::rows::menu_rows(self.extensions.library.as_ref());
            if let Some(line) = extension_rows(ui, &rows) {
                *typed = Some(line);
            }
            ui.separator();
            items = rest;
        }
        if let Some(c) = menu_items(ui, items, &ctx) {
            *chosen = Some(c);
        }
    }

    fn act_on_menu(&mut self, chosen: Option<&'static commands::Command>, typed: Option<String>) {
        if let Some(c) = chosen {
            self.invoke_command(c);
        }
        // A library row is its console line typed, and echoed as one.
        if let Some(line) = typed {
            self.run_command(&line);
        }
    }

    /// The About window, drawn over the viewport when asked for.
    pub(crate) fn help_windows(&mut self, ctx: &egui::Context) {
        // The keys are the keybinding panel's now (`app::keys_panel`), which lists every command's
        // keys and the mouse's and rebinds them; what is left here is About.
        egui::Window::new("About fieldform")
            .open(&mut self.show_about)
            .resizable(false)
            .collapsible(false)
            .pivot(egui::Align2::CENTER_CENTER)
            .default_pos(ctx.content_rect().center())
            .constrain_to(crate::app::dock::below_menu(ctx.content_rect()))
            .show(ctx, |ui| {
                if let Some(mark) = about_mark(ui.ctx()) {
                    ui.vertical_centered(|ui| {
                        ui.add(egui::Image::new(&mark).fit_to_exact_size(egui::vec2(96.0, 96.0)));
                    });
                    ui.add_space(6.0);
                }
                ui.label(format!("fieldform {}", env!("CARGO_PKG_VERSION")));
                ui.label("A field-based CAD kernel: geometry is a function, not a mesh.");
                ui.separator();
                if cfg!(debug_assertions) {
                    ui.label("dev build — numeric crates optimized, this one not");
                } else {
                    ui.label("release build");
                }

                // **Fidget's credit is gone, because the claim it made stopped being true.**
                // It read "its expression evaluator, JIT and interval arithmetic are what every
                // traced pixel and every pruned region go through", and none of that is so: the
                // viewport is our own generated WGSL, the pruning is the per-body box guard and
                // the skip grid, and on 2026-09-29 the last dependency went with `bridge.rs`,
                // which nothing had ever called. Neither binary links a fidget crate now --
                // `cargo tree -p fieldform-app -e normal` is the check.
                //
                // Nothing is owed by removing it. The comment here always said so: MPL-2.0 asks
                // only that the notice stay with the files it covers, and `vendor/fidget/`
                // carries its own. The credit was a courtesy, and a courtesy that misdescribes
                // what it credits is worse than none. If a fidget crate is ever linked into a
                // shipped binary again, put the line back -- and make it say what is true.
                // The third-party notice. LGPL asks that a work using the library says so and
                // names the licence; this is that, and it belongs somewhere a user can find it
                // rather than in a file beside the executable.
                //
                // **It is the notice, not the whole obligation.** Distributing this also means
                // offering the modified source of the LGPL parts, and — because OCCT is linked
                // statically here — either providing what is needed to relink against a
                // different build of it, or shipping it as a shared library instead. Neither is
                // owed until something is actually distributed, and `OPENCASCADE_VENDOR.md`
                // carries the detail; saying so here would be telling the user about a duty
                // that is the project's rather than theirs.
                ui.separator();
                ui.label(
                    egui::RichText::new("STEP import uses Open CASCADE Technology")
                        .strong(),
                );
                ui.label(
                    egui::RichText::new(
                        "OCCT is © Open CASCADE SAS and is used under the GNU LGPL 2.1 with \
                         the Open CASCADE exception. fieldform is not endorsed by or \
                         affiliated with Open CASCADE SAS.",
                    )
                    .small(),
                );
                ui.label(
                    egui::RichText::new("https://dev.opencascade.org")
                        .small()
                        .weak(),
                );
            });
    }
}

/// Draws one menu's items and answers the command clicked, if any.
///
/// Free of the `App` so it can draw while the `App` is borrowed for the context it reads, and
/// so what it does with a click is only to say which: running it is `invoke_command`'s.
///
/// The Extensions menu's library rows: each entry with the line that inserts it dimmed at the
/// right, as every menu row has its console line; greyed with its reason on hover where it cannot
/// be inserted. The line of the one clicked.
fn extension_rows(ui: &mut egui::Ui, rows: &[crate::extensions::rows::Row]) -> Option<String> {
    use crate::extensions::rows::Row;
    let mut typed = None;
    for row in rows {
        match row {
            Row::Note(text) => {
                ui.add_enabled(false, egui::Button::new(*text));
            }
            Row::Group(name, inner) => {
                ui.menu_button(name.as_str(), |ui| {
                    if let Some(line) = extension_rows(ui, inner) {
                        typed = Some(line);
                    }
                });
            }
            Row::Entry { label, line, available, hover } => {
                let right = egui::RichText::new(line.as_str()).weak();
                let response =
                    ui.add_enabled(available.is_ok(), egui::Button::new(label.as_str()).shortcut_text(right));
                let response = match available {
                    Ok(()) => response.on_hover_text(hover.as_str()),
                    Err(why) => response.on_disabled_hover_text(why.as_str()),
                };
                if response.clicked() {
                    typed = Some(line.clone());
                    ui.close();
                }
            }
        }
    }
    typed
}

/// A setting with a fixed value (Display quality › Fast) draws as a choice among its siblings; a
/// setting with none (Section) draws as a tick box; everything else is a button. Each row shows
/// its key and console line at the right, and says why when it is greyed out.
fn menu_items(
    ui: &mut egui::Ui,
    items: &[commands::MenuItem],
    ctx: &commands::Ctx,
) -> Option<&'static commands::Command> {
    let mut chosen = None;
    for item in items {
        match item {
            commands::MenuItem::Separator => {
                ui.separator();
            }
            commands::MenuItem::Submenu(title, inner) => {
                ui.menu_button(*title, |ui| {
                    if let Some(c) = menu_items(ui, inner, ctx) {
                        chosen = Some(c);
                    }
                });
            }
            commands::MenuItem::Command(c) => {
                let available = (c.context)(ctx);
                let label = commands::label(c, ctx);
                let right = egui::RichText::new(commands::menu_shortcut_text(c)).weak();
                // A command that turns a thing on and off draws as a tick box, not as one choice
                // among several.
                let tick = c.args.iter().all(|(key, _)| *key == "toggle");
                let response = match c.checked.map(|on| on(ctx)) {
                    Some(on) if tick => {
                        let mut ticked = on;
                        let checkbox = egui::Checkbox::new(
                            &mut ticked,
                            (label, egui::Atom::grow(), right),
                        );
                        ui.add_enabled(available.is_ok(), checkbox)
                    }
                    Some(on) => ui.add_enabled(
                        available.is_ok(),
                        egui::Button::selectable(on, label).shortcut_text(right),
                    ),
                    None => ui.add_enabled(
                        available.is_ok(),
                        egui::Button::new(label).shortcut_text(right).sense(egui::Sense::click_and_drag()),
                    ),
                };
                // A command row dragged out of the menu onto the shelf stays there (§10.2).
                response.dnd_set_drag_payload(app::shelf::ShelfItem(c.id));
                let response = match available {
                    Ok(()) if !c.hint.is_empty() => response.on_hover_text(c.hint),
                    Ok(()) => response,
                    Err(why) => response.on_disabled_hover_text(why),
                };
                if response.clicked() {
                    chosen = Some(*c);
                    ui.close();
                }
            }
        }
    }
    chosen
}

/// The window icon as a picture the interface can draw, made once and kept with the context.
/// `None` where the embedded file does not decode, which the About window then does without.
fn about_mark(ctx: &egui::Context) -> Option<egui::TextureHandle> {
    let id = egui::Id::new("about_mark");
    if let Some(kept) = ctx.data(|data| data.get_temp::<egui::TextureHandle>(id)) {
        return Some(kept);
    }
    let icon = crate::window_icon();
    if icon.width == 0 {
        return None;
    }
    let size = [icon.width as usize, icon.height as usize];
    let image = egui::ColorImage::from_rgba_unmultiplied(size, &icon.rgba);
    let mark = ctx.load_texture("about_mark", image, egui::TextureOptions::LINEAR);
    ctx.data_mut(|data| data.insert_temp(id, mark.clone()));
    Some(mark)
}

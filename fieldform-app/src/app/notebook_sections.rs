// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026 49form
//! The notebook's sections in the block list (backlog item 112, phase B; the notebook spec §8):
//! which heading each top-level row is drawn under, and the one console verb every edit to them
//! goes through, so a click on a heading and a typed line are the same command.

use crate::blocks::list::Block;
use crate::console_keys::RowCalled;
use crate::*;
use fieldform_ops::Command;
use fieldform_scene::{Notebook, NotebookSectionId, SectionRow};

/// The row of a section a block is, or `None` for one drawn under what it reads (a comb, a read).
/// The flag that says a section's rename field opened this frame, so it takes the focus once.
fn rename_opening(section: NotebookSectionId) -> egui::Id {
    egui::Id::new(("section rename opening", section))
}

/// Opens `section`'s heading for renaming: a draft of its name, and the flag that has the field
/// take the focus with the whole name selected on the frame it first draws (backlog item 169).
pub(crate) fn open_rename(ctx: &egui::Context, section: &fieldform_scene::NotebookSection) {
    ctx.data_mut(|d| {
        d.insert_temp(egui::Id::new(("section rename", section.id)), section.name.clone());
        d.insert_temp(rename_opening(section.id), true);
    });
}

pub(crate) fn section_row(block: &Block) -> Option<SectionRow> {
    Some(match *block {
        Block::Node(id) => SectionRow::Node(id),
        Block::Curve(id) | Block::Profile(id) => SectionRow::Curve(id),
        Block::Parameter(id) => SectionRow::Parameter(id),
        Block::Surface(id) => SectionRow::Surface(id),
        Block::Tessellation(id) => SectionRow::Tessellation(id),
        Block::Export(id) => SectionRow::Export(id),
        Block::Image(id) => SectionRow::Image(id),
        Block::Import(id) => SectionRow::Import(id),
        // And the light-and-shadow block, drawn last, being the whole document's.
        Block::Comb(_) | Block::Read(_) | Block::Lighting => return None,
    })
}

/// Whether this frame's click was in `rect`, and on what is drawn there rather than on a menu or a
/// window over it. For asking where a click was, whichever widget it was for.
pub(crate) fn clicked_in(ui: &egui::Ui, rect: egui::Rect) -> bool {
    let at = ui.input(|i| i.pointer.primary_clicked().then(|| i.pointer.interact_pos()).flatten());
    at.is_some_and(|at| rect.intersect(ui.clip_rect()).contains(at) && ui.ctx().layer_id_at(at) == Some(ui.layer_id()))
}

/// A section's name, against the size of a row's words.
const HEADING_SCALE: f32 = 1.25;

impl App {
    /// The section a top-level block is drawn under; the home section for one with no row of its
    /// own.
    pub(crate) fn section_of_block(&self, block: &Block) -> NotebookSectionId {
        match section_row(block) {
            Some(row) => self.doc.notebook.section_of(row),
            None => self.doc.notebook.home(),
        }
    }

    /// Stores `after` as the notebook's sections, as one undo step, and says `said`.
    fn set_notebook(&mut self, after: Notebook, said: String) {
        let before = self.doc.notebook.clone();
        if after == before {
            self.say(said);
            return;
        }
        let cmd: Box<dyn Command> = Box::new(fieldform_ops::SetNotebook::new(before, after));
        match self.stack.execute(&mut self.doc, cmd) {
            Ok(()) => {
                self.mark_changed();
                self.say(said);
            }
            Err(e) => self.warn(e.to_string()),
        }
    }

    /// The section `wanted` names, or a warning saying which there are.
    fn section_called(&mut self, key: &str, wanted: &str) -> Option<NotebookSectionId> {
        match self.doc.notebook.named(wanted) {
            Some(id) => Some(id),
            None => {
                let names: Vec<String> = self.doc.notebook.shown().into_iter().map(|s| format!("{:?}", s.name)).collect();
                self.warn(format!("`notebook {key}=` names no section called {wanted:?} \u{2014} there are {}", names.join(", ")));
                None
            }
        }
    }

    /// The name a section has, for what is said about it.
    fn section_name(&self, id: NotebookSectionId) -> String {
        self.doc.notebook.shown().into_iter().find(|s| s.id == id).map(|s| s.name).unwrap_or_default()
    }

    /// `notebook add="Wheels" after="Frame"`, `notebook rename="Frame" to="Chassis"`,
    /// `notebook move="Wheels" by=-1`, `notebook collapse="Wheels"`, `notebook expand="Wheels"`,
    /// `notebook put="Sphere_0" into="Wheels"`: one edit to the sections a line, each one undo step.
    /// And `notebook active="Wheels"`, which edits nothing: it says where new blocks go.
    pub(crate) fn notebook_from_console(&mut self, args: &Args) {
        let text = |k: &str| args.get(k).map(|v| v.text());
        let actions = ["active", "add", "rename", "move", "collapse", "expand", "put", "delete", "input", "uninput", "output"];
        let asked: Vec<&str> = actions.iter().copied().filter(|k| args.get(k).is_some()).collect();
        let [action] = asked.as_slice() else {
            self.warn(
                "`notebook` takes one of active=, add=, rename=, move=, collapse=, expand=, put= or delete= \u{2014} \
                 `notebook add=\"Wheels\"`, `notebook put=\"Sphere_0\" into=\"Wheels\"`",
            );
            return;
        };
        if *action == "active" {
            let Some(id) = self.section_called("active", &text("active").unwrap_or_default()) else { return };
            self.activate_section(id);
            self.say(format!("New blocks go to the section {:?}", self.section_name(id)));
            return;
        }
        let mut book = self.doc.notebook.clone();
        let mut added = None;
        if let Some(region) = ["input", "uninput", "output"].into_iter().find(|k| args.get(k).is_some()) {
            self.notebook_region_from_console(region, args);
            return;
        }
        let outcome: Result<String, String> = match *action {
            "add" => {
                let name = text("add").unwrap_or_default();
                let after = match text("after") {
                    Some(a) => match self.section_called("after", &a) {
                        Some(id) => Some(id),
                        None => return,
                    },
                    None => None,
                };
                book.add(after, &name)
                    .map(|id| {
                        added = Some(id);
                        format!("Added the section {:?}", book.shown().into_iter().find(|s| s.id == id).map(|s| s.name).unwrap_or_default())
                    })
                    .map_err(|e| e.to_string())
            }
            "rename" => {
                let Some(id) = self.section_called("rename", &text("rename").unwrap_or_default()) else { return };
                let Some(to) = text("to") else {
                    self.warn("`notebook rename=` wants `to=` \u{2014} `notebook rename=\"Frame\" to=\"Chassis\"`");
                    return;
                };
                let was = self.section_name(id);
                book.rename(id, &to).map(|()| format!("Renamed the section {was:?} to {:?}", to.trim())).map_err(|e| e.to_string())
            }
            "move" => {
                let Some(id) = self.section_called("move", &text("move").unwrap_or_default()) else { return };
                let by = match args.get("by").and_then(|v| v.text().trim().parse::<i64>().ok()) {
                    Some(by) if by != 0 => by,
                    _ => {
                        self.warn("`notebook move=` wants `by=`, a whole number of places: -1 up, 1 down");
                        return;
                    }
                };
                let name = self.section_name(id);
                book.shift(id, by).map(|()| format!("Moved the section {name:?} {} {}", by.unsigned_abs(), if by < 0 { "up" } else { "down" })).map_err(|e| e.to_string())
            }
            "collapse" | "expand" => {
                let collapsed = *action == "collapse";
                let Some(id) = self.section_called(action, &text(action).unwrap_or_default()) else { return };
                let name = self.section_name(id);
                book.set_collapsed(id, collapsed)
                    .map(|()| format!("{} the section {name:?}", if collapsed { "Collapsed" } else { "Expanded" }))
                    .map_err(|e| e.to_string())
            }
            "put" => {
                let wanted = text("put").unwrap_or_default();
                let Some(into) = text("into") else {
                    self.warn("`notebook put=` wants `into=` \u{2014} `notebook put=\"Sphere_0\" into=\"Wheels\"`");
                    return;
                };
                let Some(section) = self.section_called("into", &into) else { return };
                let Some(found) = self.row_called_from_console("notebook put", &wanted) else { return };
                let row = match found {
                    RowCalled::Block(id) => SectionRow::Node(id),
                    RowCalled::Curve(id) | RowCalled::Profile(id) => SectionRow::Curve(id),
                    RowCalled::Parameter(id) => SectionRow::Parameter(id),
                };
                let name = self.section_name(section);
                book.assign(row, section).map(|()| format!("Put {:?} under {name:?}", wanted.trim())).map_err(|e| e.to_string())
            }
            "delete" => {
                let Some(id) = self.section_called("delete", &text("delete").unwrap_or_default()) else { return };
                self.delete_section(id);
                return;
            }
            _ => unreachable!("one of the actions listed"),
        };
        match outcome {
            Ok(said) => self.set_notebook(book, said),
            Err(why) => self.warn(why),
        }
        // A section is added to put something in.
        if let Some(id) = added {
            self.activate_section(id);
        }
    }

    /// `notebook input="d" describe="2 to 10 mm"`, `notebook uninput="d"`, `notebook output="ball"`
    /// and `notebook output=none` (the notebook spec §9, phase D). An input or the output is a
    /// variable, so a row that is not one is made one first -- as one undo step with the
    /// declaration -- which is the spec's "making it a variable first if it is not one".
    fn notebook_region_from_console(&mut self, key: &str, args: &Args) {
        let wanted = args.get(key).map(|v| v.text()).unwrap_or_default().trim().to_string();
        if key == "output" && wanted.eq_ignore_ascii_case(console_keys::NOTHING) {
            let mut book = self.doc.notebook.clone();
            book.output = None;
            self.set_notebook(book, "The model has no output".to_string());
            return;
        }
        let Some(found) = self.row_called_from_console(&format!("notebook {key}"), &wanted) else { return };
        let row = match found {
            RowCalled::Block(id) => SectionRow::Node(id),
            RowCalled::Curve(id) | RowCalled::Profile(id) => SectionRow::Curve(id),
            RowCalled::Parameter(id) => SectionRow::Parameter(id),
        };
        if key == "uninput" {
            let mut book = self.doc.notebook.clone();
            if !book.remove_input(row) {
                self.warn(format!("{wanted:?} is not one of the model's inputs"));
                return;
            }
            self.set_notebook(book, format!("{wanted:?} is no longer a model input"));
            return;
        }
        let mark = self.stack.mark();
        // A block or a curve that is not a variable yet is made one, by the V's own path.
        let block = match row {
            SectionRow::Node(id) => Some(fieldform_scene::BlockKey::Node(id)),
            SectionRow::Curve(id) => Some(fieldform_scene::BlockKey::Curve(id)),
            _ => None,
        };
        if let Some(block) = block
            && self.doc.ownership(block) != fieldform_scene::Ownership::Variable
        {
            let warned = self.console.warnings;
            self.variable_from_console(&Args::new().with("name", Value::Str(wanted.clone())));
            if self.console.warnings > warned || self.doc.ownership(block) != fieldform_scene::Ownership::Variable {
                return;
            }
        }
        let mut book = self.doc.notebook.clone();
        let said = if key == "input" {
            let description = args.get("describe").map(|v| v.text()).unwrap_or_default();
            book.add_input(row, &description);
            format!("{wanted:?} is a model input")
        } else {
            book.output = Some(row);
            format!("{wanted:?} is the model's output")
        };
        self.set_notebook(book, said);
        self.stack.keep_since(mark, if key == "input" { "Make model input" } else { "Make model output" });
    }

    /// The Inputs region, above the sections: each input's row, and under it its description,
    /// typed into in place. Drawn only once the model has an input.
    pub(crate) fn inputs_region(&mut self, ui: &mut egui::Ui, rows: &[crate::blocks::list::BlockRow], nesting: &fieldform_scene::Nesting) {
        let inputs = self.doc.notebook.inputs.clone();
        if inputs.is_empty() {
            return;
        }
        ui.label(egui::RichText::new("Inputs").strong());
        for input in &inputs {
            let Some(row) = rows.iter().find(|r| section_row(&r.block) == Some(input.row)) else { continue };
            self.block_row(ui, row, nesting, None);
            let id = egui::Id::new(("input description", input.row));
            let mut text = ui.data(|d| d.get_temp::<String>(id)).unwrap_or_else(|| input.description.clone());
            let edit = ui.add(
                egui::TextEdit::singleline(&mut text)
                    .hint_text("what to give it: sensible values, units, what it costs")
                    .desired_width(f32::INFINITY),
            );
            if edit.changed() {
                ui.data_mut(|d| d.insert_temp(id, text.clone()));
            }
            if edit.lost_focus() {
                ui.data_mut(|d| d.remove::<String>(id));
                if text.trim() != input.description {
                    let name = self.section_row_label(&row.block);
                    self.run_command(&format!("notebook input=\"{name}\" describe=\"{}\"", text.trim().replace('"', "'")));
                }
            }
        }
        ui.separator();
    }

    /// The Output region, below the sections: the one block the model gives, as a chip that
    /// selects it, or a place to drop one.
    pub(crate) fn output_region(&mut self, ui: &mut egui::Ui) {
        ui.separator();
        let response = ui
            .horizontal(|ui| {
                ui.label(egui::RichText::new("Output").strong());
                match self.doc.notebook.output {
                    Some(row) => {
                        let block = match row {
                            SectionRow::Node(id) => Block::Node(id),
                            SectionRow::Curve(id) => Block::Curve(id),
                            SectionRow::Parameter(id) => Block::Parameter(id),
                            _ => return,
                        };
                        let name = self.section_row_label(&block);
                        if ui.button(&name).on_hover_text("The block this model gives; click to select it").clicked()
                            && let SectionRow::Node(id) = row
                        {
                            self.select_body(Some(id));
                        }
                        if ui.small_button("\u{2715}").on_hover_text("The model gives nothing").clicked() {
                            self.run_command(&format!("notebook output={}", console_keys::NOTHING));
                        }
                    }
                    None => {
                        ui.label(egui::RichText::new("drag a block here").weak());
                    }
                }
            })
            .response;
        if let Some(dragged) = response.dnd_release_payload::<crate::blocks::list::DraggedBlock>() {
            let name = self.body_label(dragged.id);
            self.run_command(&format!("notebook output=\"{name}\""));
        }
    }

    /// The model's input and output entries on a row's menu.
    pub(crate) fn region_menu_items(&mut self, ui: &mut egui::Ui, block: Block) {
        let Some(row) = section_row(&block) else { return };
        if !matches!(row, SectionRow::Node(_) | SectionRow::Curve(_) | SectionRow::Parameter(_)) {
            return;
        }
        let name = self.section_row_label(&block);
        if self.doc.notebook.is_input(row) {
            if ui.button("Remove from model inputs").clicked() {
                self.run_command(&format!("notebook uninput=\"{name}\""));
                ui.close();
            }
        } else if ui.button("Make model input").clicked() {
            self.run_command(&format!("notebook input=\"{name}\""));
            ui.close();
        }
        if self.doc.notebook.output != Some(row) && ui.button("Make model output").clicked() {
            self.run_command(&format!("notebook output=\"{name}\""));
            ui.close();
        }
    }

    /// Moves a top-level block's row under `section`, from the list (a drop on a heading, or the
    /// row's menu), through the same line the console takes where the row can be named.
    pub(crate) fn put_block_in_section(&mut self, block: &Block, section: NotebookSectionId) {
        let Some(row) = section_row(block) else { return };
        if self.doc.notebook.section_of(row) == section {
            return;
        }
        let mut book = self.doc.notebook.clone();
        if let Err(e) = book.assign(row, section) {
            self.warn(e.to_string());
            return;
        }
        let name = self.section_name(section);
        self.set_notebook(book, format!("Moved a row under {name:?}"));
    }

    /// "Move to section", on a row's menu, where there is more than one section to move to.
    pub(crate) fn section_submenu(&mut self, ui: &mut egui::Ui, block: Block) {
        if section_row(&block).is_none() {
            return;
        }
        self.region_menu_items(ui, block);
        let shown = self.doc.notebook.shown();
        if shown.len() < 2 {
            ui.separator();
            return;
        }
        let current = self.section_of_block(&block);
        ui.menu_button("Move to section", |ui| {
            for section in &shown {
                if ui.add_enabled(section.id != current, egui::Button::new(&section.name)).clicked() {
                    self.put_block_in_section(&block, section.id);
                    ui.close();
                }
            }
        });
        ui.separator();
    }

    /// The row a section's heading is drawn as: a chevron that collapses it, its name -- typed into
    /// in place after a double-click -- and a menu. A block dragged onto it is moved under it.
    pub(crate) fn section_heading(&mut self, ui: &mut egui::Ui, section: &fieldform_scene::NotebookSection, count: usize) {
        let draft_id = egui::Id::new(("section rename", section.id));
        let mut draft: Option<String> = ui.data(|d| d.get_temp::<String>(draft_id));
        // **A section's name is heavy and a quarter larger than a row's** (the owner's ruling,
        // 2026-12-29, backlog item 169): what says at a glance that the line is a heading and not
        // another row.
        let heading = egui::TextStyle::Body.resolve(ui.style()).size * HEADING_SCALE;
        // **The active section's heading is marked** (backlog item 230), since where the next block
        // goes is otherwise found out by adding one. The mark is painted under the words, at the
        // width the row turns out to have.
        let active = self.active_section() == section.id;
        let mark = ui.painter().add(egui::Shape::Noop);
        let mut fold_at = egui::Rect::NOTHING;
        let response = ui
            .horizontal(|ui| {
                // Painted, as a block's fold is: the interface's font has no small triangle and
                // drew an empty square.
                let size = egui::vec2(ui.spacing().indent, ui.spacing().icon_width);
                let (at, fold) = ui.allocate_exact_size(size, egui::Sense::click());
                fold_at = at;
                let openness = if section.collapsed { 0.0 } else { 1.0 };
                egui::collapsing_header::paint_default_icon(ui, openness, &fold);
                if fold.on_hover_text(if section.collapsed { "Show its blocks" } else { "Hide its blocks" }).clicked() {
                    let action = if section.collapsed { "expand" } else { "collapse" };
                    self.run_command(&format!("notebook {action}=\"{}\"", section.name));
                }
                match draft.as_mut() {
                    Some(text) => {
                        // **The focus is asked for once, on the frame the field opens**, with the
                        // whole name selected so typing replaces it (backlog item 169). Asked for
                        // every frame, it was taken straight back on the frame Enter gave it up,
                        // so `lost_focus` never fired and the field kept the keys.
                        let edit_id = egui::Id::new(("section rename field", section.id));
                        let opening = ui.data_mut(|d| d.remove_temp::<bool>(rename_opening(section.id))).is_some();
                        let width = (ui.available_width() - 8.0).max(80.0);
                        let field = egui::TextEdit::singleline(text).id(edit_id).desired_width(width);
                        let edit = ui.add(field.font(egui::FontId::proportional(heading)));
                        if opening {
                            edit.request_focus();
                            let mut state = egui::TextEdit::load_state(ui.ctx(), edit_id).unwrap_or_default();
                            let all = egui::text::CCursorRange::two(
                                egui::text::CCursor::new(0),
                                egui::text::CCursor::new(text.chars().count()),
                            );
                            state.cursor.set_char_range(Some(all));
                            state.store(ui.ctx(), edit_id);
                        }
                        // Enter or a click away keeps the name; Escape leaves it as it was.
                        if edit.lost_focus() {
                            let to = text.trim().to_string();
                            ui.data_mut(|d| d.remove::<String>(draft_id));
                            if !to.is_empty() && to != section.name && !ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                                self.run_command(&format!("notebook rename=\"{}\" to=\"{to}\"", section.name));
                            }
                            draft = None;
                        } else {
                            ui.data_mut(|d| d.insert_temp(draft_id, text.clone()));
                        }
                    }
                    None => {
                        let label = crate::row_widgets::heavy_label(ui, &section.name, heading, egui::Sense::click())
                            .on_hover_text(if active { "New blocks go here" } else { "Click to have new blocks go here" });
                        if label.double_clicked() {
                            open_rename(ui.ctx(), section);
                        }
                        if section.collapsed && count > 0 {
                            ui.label(egui::RichText::new(format!("({count})")).weak());
                        }
                        label.context_menu(|ui| self.section_menu(ui, section));
                    }
                }
            })
            .response;
        let band = response.rect.with_max_x(self.layout.rows.edge().unwrap_or(response.rect.right()).max(response.rect.right()));
        if active {
            // A bar at its left, clear of the fold, and a wash far fainter than a selected row's fill,
            // which is the same brass and says something else.
            let brass = ui.visuals().selection;
            let washed = band.with_min_x(band.left() - crate::theme::BAR_WIDTH);
            let shapes = vec![
                egui::Shape::rect_filled(washed, 0.0, brass.bg_fill.gamma_multiply(0.45)),
                egui::Shape::rect_filled(crate::theme::bar_rect(washed), 0.0, ui.visuals().hyperlink_color),
            ];
            ui.painter().set(mark, egui::Shape::Vec(shapes));
        } else if clicked_in(ui, band) && !clicked_in(ui, fold_at) {
            self.activate_section(section.id);
        }
        if let Some(dragged) = response.dnd_release_payload::<crate::blocks::list::DraggedBlock>() {
            self.put_block_in_section(&Block::Node(dragged.id), section.id);
        }
        if egui::DragAndDrop::has_payload_of_type::<crate::blocks::list::DraggedBlock>(ui.ctx()) && response.contains_pointer() {
            ui.painter().rect_stroke(response.rect, 0.0, ui.visuals().selection.stroke, egui::StrokeKind::Inside);
        }
    }

    /// A section heading's menu: rename, add one below, move up or down, delete.
    fn section_menu(&mut self, ui: &mut egui::Ui, section: &fieldform_scene::NotebookSection) {
        let shown = self.doc.notebook.shown();
        let at = shown.iter().position(|s| s.id == section.id).unwrap_or(0);
        if ui.button("Rename").clicked() {
            open_rename(ui.ctx(), section);
            ui.close();
        }
        if ui.button("Add section below").clicked() {
            self.run_command(&format!("notebook add=\"{}\" after=\"{}\"", fieldform_scene::NEW_SECTION, section.name));
            ui.close();
        }
        if ui.add_enabled(at > 0, egui::Button::new("Move up")).clicked() {
            self.run_command(&format!("notebook move=\"{}\" by=-1", section.name));
            ui.close();
        }
        if ui.add_enabled(at + 1 < shown.len(), egui::Button::new("Move down")).clicked() {
            self.run_command(&format!("notebook move=\"{}\" by=1", section.name));
            ui.close();
        }
        ui.separator();
        if ui.add_enabled(shown.len() > 1, egui::Button::new("Delete section")).clicked() {
            self.run_command(&format!("notebook delete=\"{}\"", section.name));
            ui.close();
        }
    }

    /// What a row is called, for what is said about it.
    fn section_row_label(&self, block: &Block) -> String {
        match *block {
            Block::Node(id) => self.body_label(id),
            Block::Curve(id) => self.doc.curves.get(&id).map(|c| c.name.clone()).unwrap_or_default(),
            Block::Profile(key) => self.profile_label(key),
            Block::Parameter(id) => self.doc.parameters.get(&id).map(|p| p.name.clone()).unwrap_or_default(),
            _ => "a block".to_string(),
        }
    }

    /// Deletes a section and every block in it; what its blocks were made from, released, goes to
    /// the section beside it (the notebook spec §8, the owner's ruling of 2026-11-27). Refused for
    /// the last section, and for one holding a number that something outside it reads.
    pub(crate) fn delete_section(&mut self, id: NotebookSectionId) {
        let mut book = self.doc.notebook.clone();
        match book.remove(id) {
            Ok(_) => {}
            Err(e) => {
                self.warn(format!("Cannot delete the section: {e}"));
                return;
            }
        }
        let name = self.section_name(id);
        let beside = self.doc.notebook.beside(id).expect("checked by `remove`");
        let was_active = self.active_section() == id;
        let list = self.list_readings();
        let rows = self.nested_blocks(&list.nesting);
        // A model input is drawn above the sections and is in none of them while it is one.
        let is_input = |b: &Block| section_row(b).is_some_and(|row| self.doc.notebook.is_input(row));
        let held: Vec<Block> =
            rows.iter().map(|r| r.block).filter(|b| self.section_of_block(b) == id && !is_input(b)).collect();
        let tops_before: std::collections::HashSet<SectionRow> = rows.iter().filter_map(|r| section_row(&r.block)).collect();
        // **A surface is refused by name**, not deleted.
        if held.iter().any(|b| matches!(b, Block::Surface(_))) {
            self.warn(format!("The section {name:?} holds a surface \u{2014} move it to another section first, or delete it on its own"));
            return;
        }
        // **One undo step, or none at all.** Each block goes by the rule its own Delete has, and
        // the history since the mark is folded into one entry; a block that refuses (a curve a
        // pipe in another part sweeps, a locked body) takes the whole delete back, document and
        // history both, and says why.
        let doc_before = self.doc.clone();
        let mark = self.stack.mark();
        let warned = self.console.warnings;
        for block in &held {
            match *block {
                Block::Node(node) => {
                    self.delete_body(node);
                }
                Block::Curve(curve) => self.delete_curve(curve),
                Block::Profile(key) => self.delete_block(outputs::BlockRef::Profile(key)),
                Block::Tessellation(t) => self.delete_block(outputs::BlockRef::Tessellation(t)),
                Block::Export(e) => self.delete_block(outputs::BlockRef::Export(e)),
                Block::Image(i) => self.delete_block(outputs::BlockRef::Image(i)),
                Block::Import(s) => self.delete_block(outputs::BlockRef::Import(s)),
                Block::Parameter(_) | Block::Surface(_) | Block::Comb(_) | Block::Read(_) | Block::Lighting => {}
            }
        }
        // **A named number goes with the section once nothing reads it**, which is an extension's
        // whole section, its numbers being read by its own blocks (item 231). One that something
        // outside still reads keeps the section: deleting it would put every field that reads it
        // back to a literal (the notebook spec §6.7), and nothing here should do that silently.
        // Over again while any went, since a number may be all that read another.
        let mut numbers: Vec<ParamId> =
            held.iter().filter_map(|b| if let Block::Parameter(p) = b { Some(*p) } else { None }).collect();
        loop {
            let before = numbers.len();
            numbers.retain(|p| {
                !matches!(remove_unread_parameter(&mut self.stack, &mut self.doc, &mut self.gesture, *p), Ok(true))
            });
            if numbers.is_empty() || numbers.len() == before {
                break;
            }
        }
        // The one to name is one that no other number left here reads: what reads it is outside,
        // where one that only its neighbour reads would go if the neighbour did.
        let last = numbers.iter().find(|p| !self.doc.parameters_reading(**p).iter().any(|by| numbers.contains(by)));
        if let Some(read) = last.or(numbers.first()) {
            let number = self.doc.parameters.get(read).map(|p| p.name.clone()).unwrap_or_default();
            self.doc = doc_before;
            self.stack.cancel_to(mark);
            self.mark_changed();
            self.rebuild_render_resources();
            self.warn(format!(
                "The section {name:?} was kept: it holds the number {number:?}, which something outside it reads \u{2014} \
                 move the number to another section first"
            ));
            return;
        }
        let list = self.list_readings();
        let after = self.nested_blocks(&list.nesting);
        let still: Vec<String> =
            after.iter().filter(|r| held.contains(&r.block)).map(|r| self.section_row_label(&r.block)).collect();
        if !still.is_empty() || self.console.warnings > warned {
            let why = self.console.log.last().map(|l| l.text.clone()).unwrap_or_default();
            self.doc = doc_before;
            self.stack.cancel_to(mark);
            self.mark_changed();
            self.rebuild_render_resources();
            self.warn(format!(
                "The section {name:?} was kept: {} could not be deleted \u{2014} {why}",
                if still.is_empty() { "a block".to_string() } else { still.join(", ") }
            ));
            return;
        }
        // What the deleted blocks were made from and nothing else reads is a top-level row now; it
        // goes to the section beside (the owner, 2026-11-27).
        let mut book = self.doc.notebook.clone();
        book.remove(id).expect("checked above");
        for row in after.iter().filter_map(|r| section_row(&r.block)).filter(|r| !tops_before.contains(r)) {
            let _ = book.assign(row, beside);
        }
        self.set_notebook(book, format!("Deleted the section {name:?} and {} block{}", held.len(), if held.len() == 1 { "" } else { "s" }));
        self.stack.keep_since(mark, "Delete section");
        if was_active {
            self.activate_section(beside);
        }
    }
}

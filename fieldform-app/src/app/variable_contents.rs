// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026 49form
//! A block variable's declared type, and its contents removed and replaced (backlog item 112,
//! phase C; the notebook spec §6.4 and §6.5).
//!
//! **Emptied, a variable keeps its name, its row and every reader's chip**: its node becomes
//! [`Node::Empty`], which the graph counts as a hole, so both compilers refuse what reads it by the
//! empty-slot path everything else uses and the viewport draws the rest. **Filled, the block put in
//! it moves inside it**: the variable's node takes the block's contents, and whatever read the block
//! reads the variable instead.
//!
//! **A consumer can never be handed something its slot did not expect**, because contents are only
//! ever put in a variable of their own type: a variable is declared as its contents' kind when it is
//! made, accepts only that kind, and widens to any body only from a body. A swap of contents within
//! the declared type changes no consumer's state (§15).

use crate::*;
use fieldform_scene::{BlockKey, Ownership, ANY, BODY};

/// A node's kind as its file writes it: `"sphere"`, `"cuboid"`, `"empty"`.
pub(crate) fn kind_tag(node: &Node) -> String {
    serde_json::to_value(node)
        .ok()
        .and_then(|v| v.get("kind").and_then(|k| k.as_str()).map(str::to_string))
        .unwrap_or_default()
}

/// Whether this build has heard of a node kind called `kind`: one it reads as anything other than
/// a node from a newer build, which is what an unknown kind reads as. Asked of the reader itself
/// rather than of a second list of kinds, which would drift from it.
pub(crate) fn is_known_kind(kind: &str) -> bool {
    !matches!(serde_json::from_value::<Node>(serde_json::json!({ "kind": kind })), Ok(Node::Unknown(_)))
}

/// Whether a variable declared `declared` may hold `node`.
pub(crate) fn accepts(declared: &str, node: &Node) -> bool {
    match declared {
        ANY => true,
        BODY => node.is_body(),
        kind => kind_tag(node) == kind,
    }
}

impl App {
    /// What variable `id` accepts: its declared type where one is written down, else its contents'
    /// kind, and anything for an empty variable with nothing written down.
    pub(crate) fn variable_type(&self, id: NodeId) -> String {
        if let Some(kind) = self.doc.notebook.declared_kind(id) {
            return kind.to_string();
        }
        match self.part_graph().node(id) {
            Some(Node::Empty) | None => ANY.to_string(),
            Some(node) => kind_tag(node),
        }
    }

    /// The block variable a line names, or a warning.
    fn block_variable_called(&mut self, word: &str, wanted: &str) -> Option<NodeId> {
        let found = self.row_called_from_console(word, wanted)?;
        match found {
            console_keys::RowCalled::Block(id) if self.doc.ownership(BlockKey::Node(id)) == Ownership::Variable => Some(id),
            console_keys::RowCalled::Block(_) => {
                self.warn(format!("{wanted:?} is not a variable \u{2014} `variable {wanted:?}` makes it one"));
                None
            }
            _ => {
                self.warn(format!(
                    "{wanted:?} is not a block variable \u{2014} a named number takes a value, and a curve is drawn"
                ));
                None
            }
        }
    }

    /// `variable 'ball' contents=none` empties it; `contents=box` puts the block called box in it,
    /// replacing what was there; `type=body` widens what it takes. One undo step each.
    pub(crate) fn variable_contents_from_console(&mut self, args: &Args) {
        let wanted = args.get("name").map(|v| v.text()).unwrap_or_default().trim().to_string();
        let Some(id) = self.block_variable_called("variable", &wanted) else { return };
        if let Some(kind) = args.get("type").map(|v| v.text().trim().to_lowercase()) {
            self.declare_variable_type(id, &kind);
            return;
        }
        let contents = args.get("contents").map(|v| v.text()).unwrap_or_default().trim().to_string();
        if contents.eq_ignore_ascii_case(console_keys::NOTHING) {
            self.empty_variable(id);
            return;
        }
        let Some(found) = self.row_called_from_console("variable contents", &contents) else { return };
        match found {
            console_keys::RowCalled::Block(source) => self.fill_variable(id, source),
            _ => self.warn(format!("{contents:?} is not a block, and a block variable holds a block")),
        }
    }

    /// Removes a variable's contents, keeping the variable, its name and every chip (§6.5). What
    /// the contents were made from is left behind, as a delete leaves it.
    pub(crate) fn empty_variable(&mut self, id: NodeId) {
        let name = self.body_label(id);
        if matches!(self.part_graph().node(id), Some(Node::Empty)) {
            self.say(format!("{name:?} is empty already"));
            return;
        }
        // The type it had, written down before the contents that said it go.
        let declared = self.variable_type(id);
        let mut graph = self.part_graph().clone();
        let Some(slot) = graph.node_mut(id) else { return };
        *slot = Node::Empty;
        let mut book = self.doc.notebook.clone();
        book.declare(id, &declared);
        let notebook = fieldform_ops::SetNotebook::new(self.doc.notebook.clone(), book);
        self.set_part_graph_with(graph, vec![Box::new(notebook)]);
        self.say(format!("Emptied {name:?}: it keeps its name and what reads it, and takes a {}", type_words(&declared)));
    }

    /// Puts block `source` in variable `id`, replacing what was there: the variable's node takes
    /// the block's contents, and what read the block reads the variable (§6.5).
    pub(crate) fn fill_variable(&mut self, id: NodeId, source: NodeId) {
        let name = self.body_label(id);
        let what = self.body_label(source);
        if source == id {
            self.warn(format!("{name:?} cannot hold itself"));
            return;
        }
        let declared = self.variable_type(id);
        let Some(node) = self.part_graph().node(source).cloned() else { return };
        if !accepts(&declared, &node) {
            self.warn(format!(
                "{name:?} takes a {}, and {what:?} is a {} \u{2014} `variable {name:?} type=body` widens it, or empty it first and declare it again",
                type_words(&declared),
                type_words(&kind_tag(&node)),
            ));
            return;
        }
        if self.part_graph().downstream_of(id).contains(&source) {
            self.warn(format!("{what:?} reads {name:?}, so it cannot also be inside it"));
            return;
        }
        let mut graph = self.part_graph().clone();
        graph.rewire_consumers(source, id);
        graph.remove(source);
        if let Some(slot) = graph.node_mut(id) {
            *slot = node;
        }
        let mut book = self.doc.notebook.clone();
        let alive = graph.nodes().map(|(n, _)| n).collect::<std::collections::HashSet<_>>();
        book.prune(&|row| !matches!(row, fieldform_scene::SectionRow::Node(n) if !alive.contains(&n)));
        // The declared type stays as written; an empty variable with nothing written down takes
        // the kind it was filled with.
        if book.declared_kind(id).is_none() {
            book.declare(id, &kind_tag(graph.node(id).expect("just filled")));
        }
        let notebook = fieldform_ops::SetNotebook::new(self.doc.notebook.clone(), book);
        self.set_part_graph_with(graph, vec![Box::new(notebook)]);
        self.say(format!("{what:?} is now inside {name:?}"));
    }

    /// Changes what variable `id` takes (§6.4): to any body from a body, back to its contents'
    /// own kind, or to anything at all while it is empty.
    pub(crate) fn declare_variable_type(&mut self, id: NodeId, kind: &str) {
        let name = self.body_label(id);
        let Some(node) = self.part_graph().node(id).cloned() else { return };
        // `any` is only what an empty variable with nothing written down reads as; it is never
        // declared, since a variable that took anything could hand a slot what it cannot read.
        if kind != BODY && (kind == ANY || kind == "empty" || !is_known_kind(kind)) {
            self.warn(format!("{kind:?} is not a type \u{2014} a variable takes a block's kind, such as sphere, or `body`"));
            return;
        }
        let allowed = match &node {
            Node::Empty => true,
            contents => kind == kind_tag(contents) || (kind == BODY && contents.is_body()),
        };
        if !allowed {
            self.warn(format!(
                "{name:?} holds a {} \u{2014} it can be declared a {} or any body while it does; empty it to declare anything else",
                type_words(&kind_tag(&node)),
                type_words(&kind_tag(&node)),
            ));
            return;
        }
        let mut book = self.doc.notebook.clone();
        book.declare(id, kind);
        let notebook = fieldform_ops::SetNotebook::new(self.doc.notebook.clone(), book);
        match self.stack.execute(&mut self.doc, Box::new(notebook)) {
            Ok(()) => {
                self.mark_changed();
                self.say(format!("{name:?} takes a {}", type_words(kind)));
            }
            Err(e) => self.warn(e.to_string()),
        }
    }

    /// An empty variable's panel: what it takes, and the blocks that could fill it.
    pub(crate) fn empty_variable_controls(&mut self, ui: &mut egui::Ui, id: NodeId) {
        let declared = self.variable_type(id);
        ui.label(format!("Empty \u{2014} takes a {}", type_words(&declared)));
        ui.label(
            egui::RichText::new("What reads it waits until it is filled. Fill it from the list below, or `variable 'name' contents=…`.")
                .weak(),
        );
        self.fill_menu(ui, id, &declared);
    }

    /// The blocks a variable could be filled with, as buttons.
    fn fill_menu(&mut self, ui: &mut egui::Ui, id: NodeId, declared: &str) {
        let reads_it = self.part_graph().downstream_of(id);
        let fits: Vec<(NodeId, String)> = self
            .part_graph()
            .nodes()
            .filter(|(n, node)| *n != id && !reads_it.contains(n) && !matches!(node, Node::Empty) && accepts(declared, node))
            .map(|(n, _)| (n, self.body_label(n)))
            .collect();
        if fits.is_empty() {
            ui.label(egui::RichText::new(format!("No block in this part is a {}.", type_words(declared))).weak());
            return;
        }
        let name = self.body_label(id);
        ui.menu_button("Fill with", |ui| {
            for (_, label) in &fits {
                if ui.button(label).clicked() {
                    self.run_command(&format!("variable \"{name}\" contents=\"{label}\""));
                    ui.close();
                }
            }
        });
    }

    /// A block dropped onto a variable's row (§6.5): onto an empty one it fills it, onto a full one
    /// it asks first, beside the row, and changes nothing until answered. The row is outlined while
    /// a block is held over it, in the selection colour where it fits and the error colour where it
    /// does not, as a reference field is.
    pub(crate) fn variable_row_drop(&mut self, ui: &mut egui::Ui, row: &egui::Response, id: NodeId) {
        use crate::blocks::list::DraggedBlock;
        let held = egui::DragAndDrop::payload::<DraggedBlock>(ui.ctx()).filter(|d| d.id != id);
        if let Some(held) = held
            && row.contains_pointer()
        {
            let declared = self.variable_type(id);
            let fits = self.part_graph().node(held.id).is_some_and(|n| accepts(&declared, n))
                && !self.part_graph().downstream_of(id).contains(&held.id);
            let colour = if fits { ui.visuals().selection.bg_fill } else { ui.visuals().error_fg_color };
            ui.painter().rect_stroke(
                row.rect.expand(1.0),
                2.0_f32,
                egui::Stroke::new(2.0_f32, colour),
                egui::StrokeKind::Outside,
            );
        }
        if let Some(dropped) = row.dnd_release_payload::<DraggedBlock>().filter(|d| d.id != id) {
            if matches!(self.part_graph().node(id), Some(Node::Empty)) {
                let (name, what) = (self.body_label(id), self.body_label(dropped.id));
                self.run_command(&format!("variable \"{name}\" contents=\"{what}\""));
            } else {
                self.notebook.asked_to_replace = Some((id, dropped.id));
            }
        }
        let Some((_, source)) = self.notebook.asked_to_replace.filter(|(v, _)| *v == id) else { return };
        if self.part_graph().node(source).is_none() {
            self.notebook.asked_to_replace = None;
            return;
        }
        let (name, what) = (self.body_label(id), self.body_label(source));
        let mut answered = None;
        egui::Window::new("Replace contents?")
            .id(egui::Id::new(("asked_to_replace", id)))
            .collapsible(false)
            .resizable(false)
            .fixed_pos(row.rect.left_bottom() + egui::vec2(0.0, 4.0))
            .show(ui.ctx(), |ui| {
                ui.label(format!("Put {what:?} in {name:?}, in place of what it holds?"));
                ui.horizontal(|ui| {
                    if ui.button("Replace").clicked() {
                        answered = Some(true);
                    }
                    if ui.button("Cancel").clicked() || ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                        answered = Some(false);
                    }
                });
            });
        if let Some(replace) = answered {
            self.notebook.asked_to_replace = None;
            if replace {
                self.run_command(&format!("variable \"{name}\" contents=\"{what}\""));
            }
        }
    }

    /// A block variable's entries on its row's menu: Remove contents, Replace contents, and what
    /// it takes.
    pub(crate) fn variable_menu_items(&mut self, ui: &mut egui::Ui, id: NodeId) {
        if self.doc.ownership(BlockKey::Node(id)) != Ownership::Variable {
            return;
        }
        let name = self.body_label(id);
        let declared = self.variable_type(id);
        let empty = matches!(self.part_graph().node(id), Some(Node::Empty));
        if !empty && ui.button("Remove contents").clicked() {
            self.run_command(&format!("variable \"{name}\" contents={}", console_keys::NOTHING));
            ui.close();
        }
        ui.menu_button(if empty { "Fill" } else { "Replace contents" }, |ui| self.fill_menu(ui, id, &declared));
        let contents_kind = self.part_graph().node(id).map(kind_tag).unwrap_or_default();
        let body = self.part_graph().node(id).is_some_and(|n| n.is_body() || matches!(n, Node::Empty));
        ui.menu_button(format!("Takes: {}", type_words(&declared)), |ui| {
            if !empty && declared != contents_kind && ui.button(format!("a {} only", type_words(&contents_kind))).clicked() {
                self.run_command(&format!("variable \"{name}\" type={contents_kind}"));
                ui.close();
            }
            if body && declared != BODY && ui.button("any body").clicked() {
                self.run_command(&format!("variable \"{name}\" type={BODY}"));
                ui.close();
            }
        });
        ui.separator();
    }
}

/// How a declared type reads in a sentence.
pub(crate) fn type_words(kind: &str) -> String {
    match kind {
        ANY => "anything".to_string(),
        BODY => "body".to_string(),
        "cuboid" => "box".to_string(),
        "skewed_box" => "skewed box".to_string(),
        other => other.replace('_', " "),
    }
}

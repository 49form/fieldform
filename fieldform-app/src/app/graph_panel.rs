// SPDX-License-Identifier: GPL-3.0-only
//! The graph view's seat in the application: reads the notebook's own nesting, draws the canvas,
//! and turns a click into the selection a click on the row would make.

use eframe::egui;
use fieldform_scene::{CurveId, NodeId};

use crate::blocks::list::Block;
use crate::graph_view::CurveRow;

use crate::App;

impl App {
    /// The notebook's blocks as the graph draws them, and the node a curve selection lights.
    ///
    /// One place, so the canvas and `find` read the same names.
    pub(crate) fn graph_model(&mut self) -> (crate::graph_view::model::GraphModel, Option<NodeId>) {
        self.refresh_profiles();
        // What the notebook says is wrong with each read and comb, asked before the borrows below:
        // a comb on a section traces its body to know.
        let reads: Vec<(fieldform_scene::SurfaceRead, Option<String>)> = self
            .doc
            .reads
            .iter()
            .filter(|r| r.part == self.active_part)
            .map(|r| (r.clone(), self.read_not_painting(r)))
            .collect();
        let combs: Vec<fieldform_scene::CurvatureComb> =
            self.doc.combs.iter().filter(|c| c.part == self.active_part).cloned().collect();
        let combs: Vec<(fieldform_scene::CurvatureComb, Option<String>)> =
            combs.into_iter().map(|c| { let why = self.section_comb_trouble(&c); (c, why) }).collect();
        let list = self.list_readings();
        let label = |id: NodeId| -> String {
            self.body_name(id).map(str::to_owned).unwrap_or_else(|| self.derived_label(id))
        };
        let nesting_ref = &list.nesting;
        let curve_row = |c: CurveId| match self.folded_curve_row(c, nesting_ref) {
            Some(Block::Profile(key)) => CurveRow::Profile(self.curve_ui.profiles.members(key).map_or(0, <[_]>::len)),
            None => self.curve_ui.profiles.key_of(c).map_or(CurveRow::Own, CurveRow::Inside),
            Some(_) => CurveRow::Own,
        };
        let mut sources = crate::graph_view::sources(
            &self.doc,
            self.part_graph(),
            &list.nesting,
            &list.listed,
            &label,
            &|id| {
                let has_eye = self.part_graph().node(id).is_some_and(|n| n.is_body()) || self.draws_as_overlay(id);
                has_eye.then(|| self.is_visible(id))
            },
            &curve_row,
        );
        // **The reads and the combs are blocks in the notebook, so they are nodes here**, each wired
        // from what it reads -- its body, its curve or its loop -- and from the named numbers it
        // uses, as a block's other inputs are. Records of the document rather than nodes of the
        // part, which is why they are added here and not read off the part's graph. Their rows are
        // called by the slot they fill, in the panel's words, since a read knows its slots: `Reads`
        // for what it reads, `Angle` for the number in its angle (the owner, 2026-11-22).
        const READS: &str = "Reads";
        let status = |why: &Option<String>| match why {
            Some(why) => crate::graph_view::model::Status::Warning(why.clone()),
            None => crate::graph_view::model::Status::Ok,
        };
        for (read, why) in &reads {
            let mut references = vec![read.body];
            let mut slots = vec![(read.body, READS.to_string())];
            for (slot, r) in crate::read_block::read_slots(read) {
                if let fieldform_scene::ParamRef::Named(p) = r
                    && self.doc.parameters.contains_key(&p)
                {
                    let number = crate::graph_view::number_id(p);
                    if !references.contains(&number) {
                        references.push(number);
                    }
                    slots.push((number, slot.to_string()));
                }
            }
            sources.push(crate::graph_view::model::Source {
                id: crate::graph_view::read_id(read.id),
                label: read.title().to_string(),
                variable: false,
                owners: Vec::new(),
                children: Vec::new(),
                references,
                slots,
                eye: Some(!read.hidden),
                locked: None,
                number: None,
                status: status(why),
                kind: crate::graph_view::model::Kind::Read(read.id),
                family: Block::Read(read.id).family(self.part_graph()),
            });
        }
        for (comb, why) in &combs {
            let reads_from = match (comb.curve, comb.section) {
                (Some(c), _) => Some(match curve_row(c) {
                    CurveRow::Inside(key) => crate::graph_view::curve_id(key),
                    _ => crate::graph_view::curve_id(c),
                }),
                (None, Some(section)) => Some(section.body),
                (None, None) => None,
            };
            sources.push(crate::graph_view::model::Source {
                id: crate::graph_view::comb_id(comb.id),
                label: comb.title().to_string(),
                variable: false,
                owners: Vec::new(),
                children: Vec::new(),
                references: reads_from.into_iter().collect(),
                slots: reads_from.into_iter().map(|id| (id, READS.to_string())).collect(),
                eye: Some(!comb.hidden),
                locked: None,
                number: None,
                status: status(why),
                kind: crate::graph_view::model::Kind::Comb(comb.id),
                family: Block::Comb(comb.id).family(self.part_graph()),
            });
        }
        // **And the notebook's other records, so every block is in both views** (the owner's rule,
        // 2026-11-29; backlog item 173): a tessellation wired from the body it meshes, an export
        // from the tessellation it writes, a saved image and the lighting reading the whole part,
        // and an import holding what came in with it -- its bodies, curves and surfaces drawn in
        // it, as its row holds them in the notebook. A click selects it as its row does.
        use crate::outputs::BlockRef;
        let record = |block: BlockRef, label: String, reads: Option<NodeId>, family: Block| {
            let (id, kind) = crate::graph_view::record_node(block);
            crate::graph_view::model::Source {
                id,
                label,
                variable: false,
                owners: Vec::new(),
                children: Vec::new(),
                references: reads.into_iter().collect(),
                slots: reads.into_iter().map(|r| (r, READS.to_string())).collect(),
                eye: None,
                locked: None,
                number: None,
                status: crate::graph_view::model::Status::Ok,
                kind,
                family: family.family(self.part_graph()),
            }
        };
        let tessellations: Vec<_> = self.doc.tessellations.iter().filter(|t| t.part == self.active_part).cloned().collect();
        for t in &tessellations {
            sources.push(record(BlockRef::Tessellation(t.id), t.title().to_string(), t.body, Block::Tessellation(t.id)));
        }
        for e in self.doc.exports.clone() {
            if tessellations.iter().any(|t| t.id == e.source) {
                let meshed = crate::graph_view::record_node(BlockRef::Tessellation(e.source)).0;
                sources.push(record(BlockRef::Export(e.id), e.title().to_string(), Some(meshed), Block::Export(e.id)));
            }
        }
        for image in self.doc.images.clone() {
            if image.part == self.active_part {
                sources.push(record(BlockRef::Image(image.id), image.title().to_string(), None, Block::Image(image.id)));
            }
        }
        if self.doc.lighting.is_some() {
            sources.push(record(BlockRef::Lighting, "Light and shadow".to_string(), None, Block::Lighting));
        }
        let mut imports: Vec<fieldform_scene::ImportSource> = self.doc.sources.values().cloned().collect();
        imports.sort_by_key(|s| s.id.raw());
        for import in imports {
            let id = crate::graph_view::record_node(BlockRef::Import(import.id)).0;
            let mut held: Vec<NodeId> = sources
                .iter()
                .filter(|s| s.kind == crate::graph_view::model::Kind::Block && self.body_source(s.id) == Some(import.id))
                .map(|s| s.id)
                .collect();
            held.extend(import.curves.iter().map(|c| crate::graph_view::curve_id(*c)));
            held.extend(import.surfaces.iter().map(|s| crate::graph_view::surface_node(*s)));
            held.retain(|h| sources.iter().any(|s| s.id == *h));
            if held.is_empty() {
                continue;
            }
            for source in sources.iter_mut().filter(|s| held.contains(&s.id)) {
                if !source.owners.contains(&id) {
                    source.owners.push(id);
                }
            }
            // Nested in it, as the notebook's import row holds them: each a row of its node.
            let mut node = record(BlockRef::Import(import.id), import.name.clone(), None, Block::Import(import.id));
            node.slots = held.iter().map(|h| (*h, "Holds".to_string())).collect();
            node.children = held;
            sources.push(node);
        }
        let model = crate::graph_view::model::build(&sources);
        // A selected record lights its own node; a selected curve the node that draws it: its
        // own, or its loop's.
        let record = match self.selected_block {
            Some(block @ (BlockRef::Read(_) | BlockRef::Comb(_) | BlockRef::Tessellation(_) | BlockRef::Export(_) | BlockRef::Image(_) | BlockRef::Lighting | BlockRef::Import(_))) => {
                Some(crate::graph_view::record_node(block).0)
            }
            _ => None,
        };
        let selected = record.or(self.selected_body).or_else(|| {
            self.selected_curve.map(|c| match curve_row(c) {
                CurveRow::Inside(key) => crate::graph_view::curve_id(key),
                _ => crate::graph_view::curve_id(c),
            })
        });
        (model, selected)
    }

    /// Whether the graph is on screen, in whichever layout.
    pub(crate) fn graph_visible(&self) -> bool {
        if self.layout.full_window { self.layout.graph_open } else { self.doc.graph_layout.shown }
    }

    /// Puts the list of blocks on screen, in whichever layout.
    pub(crate) fn show_notebook(&mut self) {
        if self.layout.full_window {
            self.layout.notebook_open = true;
        } else {
            self.doc.graph_layout.shown = false;
        }
    }

    /// The graph, `height` points tall above its toolbar.
    pub(crate) fn graph_panel(&mut self, ui: &mut egui::Ui, height: f32) {
        let (model, selected) = self.graph_model();
        // **Followed here as the notebook follows it, and remembered apart from it**, so that going
        // to the other view finds the selection there too. Every block is a node of its own, so
        // there is nothing to open: what it can lack is being on the sheet.
        if selected != self.notebook.graph_followed {
            self.notebook.graph_followed = selected;
            if let Some(id) = selected {
                self.graph_view.request_bring(id);
            }
        }
        let outcome = self.graph_view.show(ui, &model, selected, height, &mut self.doc.graph_layout);
        for (op, args) in outcome.commands {
            self.dispatch(op, &args);
        }
        // The padlock on a node turns the lock over, as the one on its row does.
        if let Some(id) = outcome.lock {
            self.set_locked(id, !self.doc.is_locked(id));
        }
        if let Some(id) = outcome.eye {
            // A read's or a comb's eye is its own, not a body's visibility.
            match model.nodes.iter().find(|n| n.id == id).map(|n| n.kind) {
                Some(crate::graph_view::model::Kind::Read(r)) => self.toggle_read_eye(r),
                Some(crate::graph_view::model::Kind::Comb(c)) => self.toggle_comb_eye(c),
                _ => self.toggle_visibility(id),
            }
        }
        if let Some(block) = outcome.clicked_record {
            self.select_block(block);
        }
        if let Some(block) = outcome.open_record {
            self.select_block(block);
            self.show_notebook();
        }
        if let Some(c) = outcome.clicked_curve {
            self.select_curve(c);
        }
        if let Some(id) = outcome.clicked {
            self.select_body(Some(id));
        }
        // V1's double-click is "show in notebook": the user is never stuck in a view-only graph.
        if let Some(id) = outcome.open_in_notebook {
            self.select_body(Some(id));
            self.show_notebook();
        }
    }
}

impl App {
    /// `find 'ball'` (Ctrl+F with no name): lights the nodes whose name contains the text and brings
    /// them into view. Without text it only puts the keyboard in the field. Presentation only (G3).
    pub(crate) fn find_from_console(&mut self, args: &fieldform_ops::Args) {
        if !self.graph_visible() {
            self.warn("Find searches the graph — `view show=graph` first");
            return;
        }
        let Some(text) = args.get("name").and_then(|v| v.as_str().map(str::to_owned)) else {
            self.graph_view.focus_find();
            return;
        };
        self.graph_view.set_find(&text);
        if text.trim().is_empty() {
            self.say("Find cleared".to_string());
            return;
        }
        let (model, _) = self.graph_model();
        let n = crate::graph_view::matching(&model, &text).len();
        if n == 0 {
            self.warn(format!("Nothing in the graph is called {text}"));
        } else {
            self.say(format!("{n} found for {text}"));
        }
    }

    /// `view show=|hide=|toggle=notebook|graph|shelf dock=left|right|top|bottom|float map=on|off`:
    /// which panels are on screen, where the full-window layout puts them, and the minimap.
    /// Presentation only, so it is not an undo step (G3).
    pub(crate) fn panel_from_console(&mut self, args: &fieldform_ops::Args) {
        let word = |key: &str| args.get(key).and_then(|v| v.as_str().map(str::to_ascii_lowercase));
        if let Some(toggle) = word("toggle") {
            self.toggle_panel(&toggle);
            return;
        }
        // `dock=` moves the view `show=` names, showing it if it was put away.
        let dock = args.get("dock").and_then(|v| v.as_str().map(str::to_ascii_lowercase));
        let dock = match dock {
            None => None,
            Some(_) if !self.layout.full_window => {
                self.warn("The classic layout has no panels to move — `fullwindow` first");
                return;
            }
            Some(word) => {
                let Some(dock) = crate::app::dock::Dock::from_word(&word) else {
                    self.warn(format!("No place called {word} — left, right, top, bottom or float"));
                    return;
                };
                let shown = args.get("show").and_then(|v| v.as_str().map(str::to_ascii_lowercase));
                let Some(pane) = shown.as_deref().and_then(crate::app::dock::Pane::from_word) else {
                    self.warn("`dock=` moves the view `show=` names: `view show=graph dock=left`");
                    return;
                };
                Some((pane, dock))
            }
        };
        if let Some(show) = word("show") {
            match show.as_str() {
                "graph" => {
                    // Framed on arrival: the panel's size is only known once it is drawn.
                    if !self.graph_visible() {
                        self.graph_view.request_frame(None);
                    }
                    if self.layout.full_window {
                        self.layout.graph_open = true;
                    } else {
                        self.doc.graph_layout.shown = true;
                    }
                }
                "notebook" | "list" => self.show_notebook(),
                "shelf" => self.layout.shelf_open = true,
                other => {
                    self.warn(format!("No view called {other} — graph, notebook or shelf"));
                    return;
                }
            }
        }
        if let Some(hide) = word("hide") {
            if !self.layout.full_window && hide != "shelf" {
                self.warn("The docked panel always shows one of the two — `fullwindow` first");
                return;
            }
            match hide.as_str() {
                "graph" => self.layout.graph_open = false,
                "notebook" | "list" => self.layout.notebook_open = false,
                "shelf" => self.layout.shelf_open = false,
                other => {
                    self.warn(format!("No view called {other} — graph, notebook or shelf"));
                    return;
                }
            }
        }
        if let Some(map) = args.get("map").and_then(|v| v.as_str().map(str::to_ascii_lowercase)) {
            self.graph_view.set_minimap(!matches!(map.as_str(), "off" | "no" | "false" | "0"));
        }
        // Which are shown is remembered with where they are.
        let shelf = [word("show"), word("hide")].into_iter().flatten().find(|w| w == "shelf").is_some();
        if (self.layout.full_window || shelf) && dock.is_none() && (word("show").is_some() || word("hide").is_some()) {
            self.keep_places();
        }
        if let Some((pane, dock)) = dock {
            self.set_dock(pane, dock);
            let title = pane.title();
            self.say(match dock {
                crate::app::dock::Dock::Float => format!("{title} floating"),
                side => format!("{title} docked {}", side.word()),
            });
            return;
        }
        if shelf {
            self.say(if self.layout.shelf_open { "Shelf shown" } else { "Shelf put away" });
            return;
        }
        let said = match (self.layout.full_window, self.layout.notebook_open, self.layout.graph_open) {
            (true, true, true) => "Blocks shown as a list and as a graph",
            (true, false, false) => "Blocks put away",
            (true, true, false) => "Blocks shown as a list",
            (true, false, true) => "Blocks shown as a graph",
            (false, ..) if self.doc.graph_layout.shown => "Blocks shown as a graph",
            (false, ..) => "Blocks shown as a list",
        };
        self.say(said);
    }

    /// The menu's tick: puts away what is shown and shows what is put away.
    fn toggle_panel(&mut self, word: &str) {
        let full = self.layout.full_window;
        let (shown, word) = match word {
            "notebook" | "list" => {
                (if full { self.layout.notebook_open } else { !self.doc.graph_layout.shown }, "notebook")
            }
            "graph" => (self.graph_visible(), "graph"),
            "shelf" => (self.layout.shelf_open, "shelf"),
            other => {
                self.warn(format!("No view called {other} — graph, notebook or shelf"));
                return;
            }
        };
        // The classic layout's side panel holds one of the two, so putting one away shows the other.
        let (key, word) = match (shown, full, word) {
            (false, ..) => ("show", word),
            (true, false, "notebook") => ("show", "graph"),
            (true, false, "graph") => ("show", "notebook"),
            (true, ..) => ("hide", word),
        };
        self.panel_from_console(&fieldform_ops::Args::new().with(key, fieldform_ops::Value::Str(word.into())));
    }
}

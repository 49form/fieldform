// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026 49form
//! The Airfoil block in the application: its command, its settle, its row and what it refuses
//! (the airfoil block spec).
//!
//! **The record and the arithmetic are the scene's** (`fieldform_scene::airfoil`): what a section
//! is, how it is laid on a frame and how its curves are written. What is here is the part that
//! needs a document being edited: reading the frame through the kernel, running the derivation in
//! the settle that follows every change, the console's `airfoil`, the inputs in the profile's row
//! and the refusals that keep a hand off curves the block draws.
//!
//! **One derivation, in the settle.** [`App::refresh_airfoils`] is called from
//! `App::settle_curves_on_points`, after ends are placed on their points and before relations are
//! re-derived, since a relation may follow an airfoil's curve. That settle runs after every edit,
//! undo, redo and open, so an airfoil is always where its numbers put it whichever path changed
//! them, and nothing else writes its curves.

use super::*;
use console_keys::{Lookup, Slot};
use echo::quoted;
use fieldform_ops::{Batch, Command, SetAirfoil};
use fieldform_scene::airfoil::{self, Drawn, Naca4};
use fieldform_scene::{Airfoil, AirfoilId, AirfoilShape, Frame, Laid};

/// The words that leave the tail as its section has it, where `trailing=` takes a number.
const AS_PUBLISHED: &[&str] = &["published", "blank", "none", ""];

/// What a new airfoil is before any key says otherwise (the airfoil block spec §3): a NACA 2412
/// of 100 mm chord with its tail as published, its nose on `frame`.
pub(crate) fn default_airfoil(frame: Frame) -> Airfoil {
    Airfoil {
        shape: AirfoilShape::naca4(2.0, 40.0, 12.0),
        chord: ParamRef::Literal(100.0),
        trailing: None,
        origin: ParamRef::Literal(0.0),
        pitch: ParamRef::Literal(0.0),
        reverse: false,
        frame,
        upper: CurveId::new(),
        lower: CurveId::new(),
        tail: CurveId::new(),
        broken: None,
    }
}

/// `airfoil` with the keys a line gives it applied: the one reading of the console's words, for a
/// new airfoil and for `block=` naming one that exists.
///
/// **Free of the `App`, so the words are held by a test without a window.** Nothing is checked
/// against a range here: a number may be a variable's name, and whether the numbers draw a section
/// is one question asked of all of them together, by `AirfoilValues::section`.
///
/// **`origin=` is the airfoil's own word** — the point along the chord that sits on the frame — so
/// the frame is typed with `at=` and `axis=` where other blocks say `origin=` and `axis=`, and
/// `plane=` takes it from a plane block.
pub(crate) fn airfoil_with_keys(
    mut airfoil: Airfoil,
    args: &Args,
    lookup: &dyn Fn(&str) -> Lookup,
) -> Result<Airfoil, String> {
    let verb = "airfoil";
    let one = |word: &str| {
        args.get(word).map(|v| console_keys::param_one(verb, word, v, Slot::Number, lookup)).transpose()
    };
    if let Some(v) = args.get("naca") {
        let digits = v.text();
        airfoil.shape = AirfoilShape::from_digits(&digits).ok_or_else(|| {
            format!("`{verb} naca=` is four digits, such as 2412: camber, where it is greatest, and thickness — not {digits}")
        })?;
    }
    let (camber, camber_at, thickness) = (one("camber")?, one("camber_at")?, one("thickness")?);
    match &mut airfoil.shape {
        AirfoilShape::Naca4 { camber: c, camber_at: at, thickness: t } => {
            *c = camber.unwrap_or(*c);
            *at = camber_at.unwrap_or(*at);
            *t = thickness.unwrap_or(*t);
        }
        AirfoilShape::Points { thickness: t, .. } => {
            if camber.is_some() || camber_at.is_some() {
                return Err(format!(
                    "`{verb} camber=` and `camber_at=` shape a NACA section, and this one is drawn from \
                     coordinates: `naca=` makes it one"
                ));
            }
            *t = thickness.unwrap_or(*t);
        }
    }
    airfoil.chord = one("chord")?.unwrap_or(airfoil.chord);
    if let Some(v) = args.get("trailing") {
        let text = v.text();
        airfoil.trailing = if AS_PUBLISHED.contains(&text.trim().to_ascii_lowercase().as_str()) {
            None
        } else {
            Some(console_keys::param_one(verb, "trailing", v, Slot::Number, lookup)?)
        };
    }
    airfoil.origin = one("origin")?.unwrap_or(airfoil.origin);
    airfoil.pitch = one("pitch")?.unwrap_or(airfoil.pitch);
    if args.get("reverse").is_some() {
        airfoil.reverse = console_keys::flag(args, "reverse");
    }
    let typed = args.get("at").is_some() || args.get("axis").is_some();
    match console_keys::block_named(verb, "plane", args, lookup)? {
        Some(_) if typed => {
            return Err(format!(
                "`{verb} plane=` takes its place from a plane, and `at=` and `axis=` type one: one or the other"
            ));
        }
        Some(node) => airfoil.frame = Frame::From { node },
        None if typed => {
            let (was_at, was_axis) = match &airfoil.frame {
                Frame::At { origin, axis } => (*origin, *axis),
                _ => ([ParamRef::Literal(0.0); 3], [ParamRef::Literal(0.0), ParamRef::Literal(0.0), ParamRef::Literal(1.0)]),
            };
            let origin = args
                .get("at")
                .map(|v| console_keys::param_triple(verb, "at", v, Slot::Number, lookup))
                .transpose()?
                .unwrap_or(was_at);
            let axis =
                args.get("axis").map(|v| console_keys::axis_triple(verb, "axis", v, lookup)).transpose()?.unwrap_or(was_axis);
            airfoil.frame = Frame::At { origin, axis };
        }
        None => {}
    }
    Ok(airfoil)
}

/// What a hand on the Shape field asked for.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ShapeChoice {
    /// A shape to take as it is: a four-digit section, or one the application carries.
    Shape(AirfoilShape),
    /// One of the person's own files, by where it is.
    File(std::path::PathBuf),
    /// *Import airfoil...*: files to be asked for.
    Import,
}

/// How wide the Shape list is, in points: room for a drawing and the longest name.
const SHAPE_LIST_WIDTH: f32 = 260.0;

/// How tall the Shape list grows before it scrolls.
const SHAPE_LIST_HEIGHT: f32 = 320.0;

/// How wide the small drawing of a section is: its chord.
const SECTION_DRAWING_WIDTH: f32 = 64.0;

/// What the Shape field opens: a field to search or type digits in, the sections in their
/// groups, and *Import airfoil...* at the foot. Answers what was chosen, if anything was.
///
/// Free of the `App` and of the menu it is shown in, so a test draws it and types into it.
pub(crate) fn shape_list(
    ui: &mut egui::Ui,
    library: &crate::airfoil_library::AirfoilLibrary,
    shape: &AirfoilShape,
    filter_key: egui::Id,
) -> Option<ShapeChoice> {
    use crate::airfoil_library::{GROUPS, YOURS};
    let mut choice: Option<ShapeChoice> = None;
    ui.set_min_width(SHAPE_LIST_WIDTH);
    let mut filter = ui.data(|d| d.get_temp::<String>(filter_key)).unwrap_or_default();
    let field =
        ui.add(egui::TextEdit::singleline(&mut filter).hint_text("Search, or four digits").desired_width(f32::INFINITY));
    // Asked before the field is given the keys back, which would make it a field that never
    // lost them.
    let entered = field.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
    // The list is opened to be typed in, so the field has the keys unless something else in
    // the list was given them.
    if !field.has_focus() && ui.memory(|m| m.focused().is_none()) {
        field.request_focus();
    }
    let mut first: Option<ShapeChoice> = None;
    let mut take = |ui: &mut egui::Ui, picked: bool, this: ShapeChoice| {
        if picked {
            choice = Some(this);
            ui.close();
        } else if first.is_none() {
            first = Some(this);
        }
    };
    egui::ScrollArea::vertical().max_height(SHAPE_LIST_HEIGHT).show(ui, |ui| {
        let typed = filter.trim();
        // Digits are the section they stand for, whether or not the list has it.
        if let Some(from_digits) = AirfoilShape::from_digits(typed) {
            let name = from_digits.name(&crate::airfoil_library::literal);
            let outline = crate::airfoil_library::outline_of(&from_digits);
            let picked = section_line(ui, &name, &outline, false).on_hover_text("Worked out from its formula").clicked();
            take(ui, picked, ShapeChoice::Shape(from_digits));
        }
        let mut any = false;
        for group in GROUPS {
            let mut offered = library.offered(group, &filter).peekable();
            if offered.peek().is_none() {
                continue;
            }
            any = true;
            ui.label(egui::RichText::new(*group).weak().small());
            for entry in offered {
                let picked = section_line(ui, &entry.name, &entry.outline, entry.shape.same_section(shape)).on_hover_text(&entry.from).clicked();
                // One of the person's own is taken by its file, which is what a line can say;
                // one the application carries is taken as it is.
                let this = if entry.group == YOURS {
                    ShapeChoice::File(std::path::PathBuf::from(&entry.from))
                } else {
                    ShapeChoice::Shape(entry.shape.clone())
                };
                take(ui, picked, this);
            }
        }
        if !any && typed.is_empty() {
            ui.label(egui::RichText::new("No sections").weak());
        }
        for (file, why) in &library.unread {
            ui.label(egui::RichText::new(format!("{file} is not a section: {why}")).weak().small());
        }
    });
    if entered && let Some(first) = first.take() {
        choice = Some(first);
        ui.close();
    }
    ui.separator();
    if ui
        .button("Import airfoil\u{2026}")
        .on_hover_text("Reads coordinate files and lists them under Yours; the first becomes this airfoil's shape")
        .clicked()
    {
        choice = Some(ShapeChoice::Import);
        ui.close();
    }
    if choice.is_some() {
        filter.clear();
    }
    ui.data_mut(|d| d.insert_temp(filter_key, filter));
    choice
}

/// One line of the Shape list: a small drawing of the section, and its name. `outline` is in
/// fractions of the chord, drawn at one scale both ways so a thick section looks thick.
fn section_line(ui: &mut egui::Ui, name: &str, outline: &[[f64; 2]], selected: bool) -> egui::Response {
    let height = ui.spacing().interact_size.y.max(22.0);
    let width = ui.available_width().max(SHAPE_LIST_WIDTH - 20.0);
    let (rect, response) = ui.allocate_exact_size(egui::vec2(width, height), egui::Sense::click());
    if ui.is_rect_visible(rect) {
        let visuals = ui.style().interact_selectable(&response, selected);
        if selected || response.hovered() {
            ui.painter().rect_filled(rect, 3.0, visuals.weak_bg_fill);
        }
        let colour = visuals.text_color();
        let left = rect.left() + 6.0;
        let line: Vec<egui::Pos2> = outline
            .iter()
            .map(|[x, y]| egui::pos2(left + *x as f32 * SECTION_DRAWING_WIDTH, rect.center().y - *y as f32 * SECTION_DRAWING_WIDTH))
            .collect();
        if line.len() > 1 {
            ui.painter().with_clip_rect(rect).add(egui::Shape::line(line, egui::Stroke::new(1.0_f32, colour)));
        }
        ui.painter().text(
            egui::pos2(left + SECTION_DRAWING_WIDTH + 10.0, rect.center().y),
            egui::Align2::LEFT_CENTER,
            name,
            egui::TextStyle::Button.resolve(ui.style()),
            colour,
        );
    }
    response
}

/// A curve name nothing in `doc` uses: `base`, or `base 2` and so on.
fn free_curve_name(doc: &Document, base: &str) -> String {
    let taken: std::collections::HashSet<&str> = doc.curves.values().map(|c| c.name.as_str()).collect();
    if !taken.contains(base) {
        return base.to_string();
    }
    (2..=taken.len() + 2)
        .map(|n| format!("{base} {n}"))
        .find(|candidate| !taken.contains(candidate.as_str()))
        .unwrap_or_else(|| base.to_string())
}

impl App {
    /// The airfoil that draws `curve`, if one that stands in the document does.
    pub(crate) fn airfoil_of(&self, curve: CurveId) -> Option<AirfoilId> {
        self.doc.airfoil_of(curve).map(|(id, _)| id)
    }

    /// The airfoil in hand: the one whose row or curve is selected.
    pub(crate) fn airfoil_in_hand(&self) -> Option<AirfoilId> {
        match self.selected_block {
            Some(outputs::BlockRef::Profile(key)) => self.airfoil_of(key),
            _ => self.selected_curve.and_then(|curve| self.airfoil_of(curve)),
        }
    }

    /// What an airfoil's shape is called as its numbers read now: `NACA 2412`, or its section's
    /// own name.
    pub(crate) fn airfoil_shape_name(&self, airfoil: &Airfoil) -> String {
        airfoil.shape.name(&|r| self.doc.resolve(r))
    }

    /// What an airfoil's row is called: the name given to it, or its shape's.
    ///
    /// **Two of the same shape are told apart by a number**, in the order they were made, so a line
    /// that says `block='NACA 2412 2'` names one airfoil. The number is not stored: it is the place
    /// among the unnamed airfoils of that shape, which is what `Profile N` is for a plain loop.
    pub(crate) fn airfoil_label(&self, id: AirfoilId) -> String {
        self.doc.airfoil_label(id).unwrap_or_else(|| "Airfoil".to_string())
    }

    /// The airfoil a console argument names, by what its row is called, case aside. The earliest
    /// made wins a tie.
    pub(crate) fn airfoil_named(&self, name: &str) -> Option<AirfoilId> {
        self.doc.airfoil_named(name)
    }

    /// The frame an airfoil lies on, as its curves are laid: the chord along its X, up along its
    /// Y, the span along their cross.
    ///
    /// Read through the kernel's `resolve_frame`, the one reader of a [`Frame`], so an airfoil on
    /// a plane lies where a sketch on that plane lies. **A frame built on the airfoil's own curves
    /// has nowhere to be laid**, and is refused by name rather than chased round.
    pub(crate) fn airfoil_laid(&self, airfoil: &Airfoil) -> Result<Laid, String> {
        let on_a_block = airfoil.nodes().next();
        let graph = on_a_block.and_then(|node| self.graph_holding(node)).unwrap_or_else(|| self.part_graph());
        if airfoil.nodes().any(|node| graph.node(node).is_none()) {
            return Err("the block it is placed on is gone — the curves keep their last place".to_string());
        }
        let own = airfoil.curves();
        let reads_itself = airfoil.frame_curve().is_some_and(|curve| own.contains(&curve))
            || airfoil.nodes().any(|node| {
                graph.subtree_of(node).into_iter().any(|block| {
                    graph.node(block).is_some_and(|n| n.curves().iter().any(|read| own.contains(read)))
                })
            });
        if reads_itself {
            return Err("it is placed on something built from its own curves, so it has nowhere to lie".to_string());
        }
        let numbers = |r: &ParamRef| self.doc.resolve(r);
        let (origin, rotation) = fieldform_field::resolve_frame(&self.doc, graph, &airfoil.frame, &numbers)
            .map_err(|_| "where it is placed cannot be read — the curves keep their last place".to_string())?;
        Ok(Laid::new(Point3::from(origin), rotation * Vector3::x(), rotation * Vector3::y()))
    }

    /// The curves an airfoil's numbers draw where it lies, or why they draw none: the row's line.
    pub(crate) fn airfoil_drawn(&self, airfoil: &Airfoil) -> Result<Drawn, String> {
        let values = airfoil.values(&|r| self.doc.resolve(r)).map_err(|e| e.to_string())?;
        let laid = self.airfoil_laid(airfoil)?;
        values.drawn(&laid).map_err(|e| e.to_string())
    }

    /// Works every airfoil's curves out again from its numbers and writes them. Answers whether
    /// any curve changed.
    ///
    /// **Run in the settle that follows every change** (`App::settle_curves_on_points`): an edit,
    /// an undo, a redo and an open all come through it, so a chord driven by a variable follows the
    /// variable and an airfoil on a plane follows the plane with no code of their own. An airfoil
    /// whose numbers cannot be used keeps its last good curves and says why on its row
    /// (`curve_ui.airfoil_notes`); it never draws a guess. One marked broken is left as found.
    pub(crate) fn refresh_airfoils(&mut self) -> bool {
        if self.doc.airfoils.is_empty() {
            self.curve_ui.airfoil_notes.clear();
            self.curve_ui.airfoil_readouts.clear();
            return false;
        }
        let ids: Vec<AirfoilId> = self.doc.airfoils.keys().copied().collect();
        self.curve_ui.airfoil_notes.retain(|id, _| ids.contains(id));
        self.curve_ui.airfoil_readouts.retain(|id, _| ids.contains(id));
        let mut changed = false;
        for id in ids {
            changed |= self.refresh_airfoil(id);
        }
        changed
    }

    /// One airfoil, derived and written. See [`Self::refresh_airfoils`].
    pub(crate) fn refresh_airfoil(&mut self, id: AirfoilId) -> bool {
        let Some(airfoil) = self.doc.airfoils.get(&id).cloned() else { return false };
        if !airfoil.stands_in(&self.doc) {
            self.curve_ui.airfoil_notes.remove(&id);
            return false;
        }
        let drawn = match self.airfoil_drawn(&airfoil) {
            Ok(drawn) => drawn,
            Err(why) => {
                self.curve_ui.airfoil_notes.insert(id, why);
                return false;
            }
        };
        self.curve_ui.airfoil_notes.remove(&id);
        self.curve_ui.airfoil_readouts.insert(id, [drawn.thickness_mm, drawn.gap_mm]);
        // The tail's line is named after its sides when it has to be made: `wing upper` gives
        // `wing tail`.
        let stem = self
            .doc
            .curve(airfoil.upper)
            .and_then(|c| c.name.strip_suffix(" upper").map(str::to_string))
            .unwrap_or_else(|| self.airfoil_label(id));
        let changed = airfoil::write(&mut self.doc, &airfoil, &drawn, &|doc| free_curve_name(doc, &format!("{stem} tail")));
        if changed && self.doc.curves.contains_key(&airfoil.tail) {
            // A line the settle has just made is new to the list: after its sides, where it belongs.
            self.stamp_curves_in_order(&[airfoil.tail]);
        }
        changed
    }

    /// Checks every airfoil's curves against its numbers, once, as a document is opened, and marks
    /// the ones that do not match. Nothing is moved.
    ///
    /// **Checked, not rewritten** (the airfoil block spec §6). A build that does not know the
    /// record lets its curves be edited like any others, so a file that has been through one may
    /// hold curves the numbers no longer draw. Writing them again would silently undo that edit;
    /// the mark leaves them as found and the row offers *Rebuild*. An airfoil whose numbers cannot
    /// be read is not marked: that is its row's note, and its curves are the last good ones.
    pub(crate) fn check_airfoils(&mut self) {
        let ids: Vec<AirfoilId> = self.doc.airfoils.keys().copied().collect();
        for id in ids {
            let Some(airfoil) = self.doc.airfoils.get(&id).cloned() else { continue };
            if !airfoil.stands_in(&self.doc) || airfoil.broken.is_some() {
                continue;
            }
            let Ok(drawn) = self.airfoil_drawn(&airfoil) else { continue };
            if let Some(why) = airfoil::check(&self.doc, &airfoil, &drawn) {
                let label = self.airfoil_label(id);
                self.warn(format!(
                    "{label} no longer matches its curves: {why}. They are left as found — Rebuild, in its row, \
                     draws them again from its numbers"
                ));
                if let Some(record) = self.doc.airfoils.get_mut(&id) {
                    record.broken = Some(why);
                }
            }
        }
    }

    /// Why a curve's points may not be moved, cut or claimed by hand, if an airfoil draws it.
    ///
    /// Its points are the block's: they are written from its numbers in every settle, so a hand on
    /// one would be overruled by the next. A refusal that names the airfoil and the way out is
    /// better than a point that snaps back. One question for every path that would change the
    /// curve — a drag, the manipulator, the console's `set`, a typed coordinate, a degree, a
    /// relation, a point block, a cut and a delete of one curve.
    pub(crate) fn airfoil_refusal(&self, curve: CurveId) -> Option<String> {
        let id = self.airfoil_of(curve)?;
        Some(format!(
            "\u{201c}{}\u{201d} is drawn by the airfoil {}: its shape is that block's numbers. \
             Make editable curves, in its row, turns it into plain curves",
            self.doc.curve(curve).map_or("That curve", |c| c.name.as_str()),
            quoted(&self.airfoil_label(id)),
        ))
    }

    /// What a loft's panel says when the airfoils among its sections mix a sharp tail with an
    /// open one (the airfoil block spec §7), and nothing when they do not.
    ///
    /// A loft lines sections up by their corners, and the smooth nose is not one: an open tail
    /// has two corners and a sharp tail one, so a loft of one of each matches its edges to
    /// different places. A reading and never a refusal — the loft is still built.
    pub(crate) fn mixed_tails(&self, sections: &[fieldform_scene::Outline]) -> Option<&'static str> {
        let mut sharp = [false, false];
        for section in sections {
            let fieldform_scene::Outline::Closed { profile } = section else { continue };
            let Some(airfoil) = profile.source().and_then(|curve| self.doc.airfoil_of(curve)).map(|(_, a)| a) else {
                continue;
            };
            // Sharp is a tail with no line across it, which is how the section is drawn.
            sharp[usize::from(self.doc.curves.contains_key(&airfoil.tail))] = true;
        }
        (sharp[0] && sharp[1]).then_some("One tail is sharp and one is open, so their edges will not line up.")
    }

    /// Names for a new airfoil's three curves, `<label> upper`, `<label> lower` and `<label>
    /// tail`, or `<label> 2 upper` and so on when any is taken: the three move together, so a
    /// profile's curves read as one thing in every list that offers them.
    fn airfoil_curve_names(&self, label: &str) -> [String; 3] {
        let taken: std::collections::HashSet<&str> = self.doc.curves.values().map(|c| c.name.as_str()).collect();
        (1..)
            .map(|n| if n == 1 { label.to_string() } else { format!("{label} {n}") })
            .map(|stem| [format!("{stem} upper"), format!("{stem} lower"), format!("{stem} tail")])
            .find(|names| names.iter().all(|name| !taken.contains(name.as_str())))
            .expect("an unbounded range has a free triple")
    }

    /// Where a new airfoil lies when nothing says: on the selected plane, else on the drawing
    /// plane, else on the world's XY.
    fn airfoil_frame_in_hand(&self) -> Frame {
        match self.selected_plane() {
            Some((plane, _, _)) => Frame::From { node: plane },
            None => self.drawing_frame().unwrap_or_default(),
        }
    }

    /// Makes an airfoil: its curves and its record, as one undo step, selected so that an extrude
    /// reads it at once. `None`, said, when its numbers draw no section.
    pub(crate) fn add_airfoil(&mut self, airfoil: Airfoil, name: Option<String>) -> Option<AirfoilId> {
        let drawn = match self.airfoil_drawn(&airfoil) {
            Ok(drawn) => drawn,
            Err(why) => {
                self.warn(why);
                return None;
            }
        };
        let id = AirfoilId::new();
        let shape = self.airfoil_shape_name(&airfoil);
        let names = self.airfoil_curve_names(name.as_deref().unwrap_or(&shape));
        let curves = airfoil::curves_of(&airfoil, &drawn, [&names[0], &names[1], &names[2]]);
        let made: Vec<CurveId> = curves.iter().map(|c| c.id).collect();
        let mut commands: Vec<Box<dyn Command>> =
            curves.into_iter().map(|c| Box::new(SetCurve::insert(c)) as Box<dyn Command>).collect();
        commands.push(Box::new(SetAirfoil::insert(id, airfoil.clone())));
        if let Some(name) = &name {
            commands.push(Box::new(fieldform_ops::SetName::new(fieldform_ops::Named::Profile(airfoil.upper), name)));
        }
        // Not a graph edit, so it ends any gesture a value drag had open rather than folding into it.
        self.gesture = None;
        if let Err(e) = self.stack.execute(&mut self.doc, Box::new(Batch::new("airfoil.create", commands))) {
            self.warn(e.to_string());
            return None;
        }
        // Stamped in order before anything else stamps them at one moment, so the upper curve is
        // the earliest and keys the row.
        self.stamp_curves_in_order(&made);
        self.after_document_change();
        // The loop is found without being joined: its ends are written from the same numbers, so
        // it needs no joint points and must not be given them.
        self.refresh_profiles_with(false);
        let key = self.curve_ui.profiles.key_of(airfoil.upper).unwrap_or(airfoil.upper);
        self.select_block(outputs::BlockRef::Profile(key));
        self.say(format!(
            "Added {}: chord {} mm, {:.2} mm thick, trailing edge {}",
            self.airfoil_label(id),
            echo::number(self.resolve(airfoil.chord)),
            drawn.thickness_mm,
            if drawn.tail.is_some() { format!("{:.2} mm", drawn.gap_mm) } else { "sharp".to_string() },
        ));
        Some(id)
    }

    /// Changes an airfoil's record as one undo step, its curves following in the settle.
    /// `false`, said, when the new numbers draw no section: the record is left as it was.
    pub(crate) fn set_airfoil(&mut self, id: AirfoilId, edited: Airfoil) -> bool {
        let Some(was) = self.doc.airfoils.get(&id).cloned() else { return false };
        if was == edited {
            return true;
        }
        if let Err(why) = self.airfoil_drawn(&edited) {
            self.warn(why);
            return false;
        }
        self.gesture = None;
        if let Err(e) = self.stack.execute(&mut self.doc, Box::new(SetAirfoil::new(id, Some(was), Some(edited)))) {
            self.warn(e.to_string());
            return false;
        }
        self.after_document_change();
        true
    }

    /// *Make editable curves*: takes the record away and leaves the curves where they are, as
    /// plain curves anyone may edit. One way, and one undo brings the airfoil back.
    pub(crate) fn make_airfoil_editable(&mut self, id: AirfoilId) {
        let Some(airfoil) = self.doc.airfoils.get(&id).cloned() else { return };
        let label = self.airfoil_label(id);
        // The row keeps what it was called: a name that was only ever the shape's is given to it
        // now, since nothing will work it out once the record has gone.
        let key = self.curve_ui.profiles.key_of(airfoil.upper);
        let mut commands: Vec<Box<dyn Command>> = vec![Box::new(SetAirfoil::remove(id, airfoil.clone()))];
        if let Some(key) = key.filter(|_| self.doc.airfoil_given_name(&airfoil).is_none()) {
            commands.push(Box::new(fieldform_ops::SetName::new(fieldform_ops::Named::Profile(key), &label)));
        }
        self.gesture = None;
        if let Err(e) = self.stack.execute(&mut self.doc, Box::new(Batch::new("airfoil.editable", commands))) {
            self.warn(e.to_string());
            return;
        }
        self.curve_ui.airfoil_edit_before = None;
        self.after_document_change();
        self.say(format!("{label} is plain curves now: its numbers are gone and its points are yours. Undo brings it back"));
    }

    /// *Rebuild*: draws a broken airfoil's curves again from its numbers and clears the mark, as
    /// one undo step, so the edit it overwrites can be had back.
    pub(crate) fn rebuild_airfoil(&mut self, id: AirfoilId) {
        let Some(was) = self.doc.airfoils.get(&id).cloned() else { return };
        let label = self.airfoil_label(id);
        if was.broken.is_none() {
            self.say(format!("{label} matches its curves already"));
            return;
        }
        let mended = Airfoil { broken: None, ..was.clone() };
        let drawn = match self.airfoil_drawn(&mended) {
            Ok(drawn) => drawn,
            Err(why) => {
                self.warn(why);
                return;
            }
        };
        // Written into a copy, so the curves' own commands carry both ends of the change.
        let mut after = self.doc.clone();
        after.airfoils.insert(id, mended.clone());
        let stem = label.clone();
        airfoil::write(&mut after, &mended, &drawn, &|doc| free_curve_name(doc, &format!("{stem} tail")));
        let mut commands: Vec<Box<dyn Command>> = vec![Box::new(SetAirfoil::new(id, Some(was.clone()), Some(mended)))];
        for curve in was.curves() {
            let (before, now) = (self.doc.curves.get(&curve).cloned(), after.curves.get(&curve).cloned());
            if before != now {
                commands.push(Box::new(SetCurve::new(curve, before, now)));
            }
        }
        self.gesture = None;
        if let Err(e) = self.stack.execute(&mut self.doc, Box::new(Batch::new("airfoil.rebuild", commands))) {
            self.warn(e.to_string());
            return;
        }
        self.after_document_change();
        self.say(format!("Rebuilt {label} from its numbers"));
    }

    /// Deletes an airfoil: its curves and its record together, as one entry on the history (the
    /// airfoil block spec §6).
    ///
    /// **Not while a block still reads one of its curves**, here or in another part: an extrude
    /// whose profile vanished stops evaluating. A plain profile's row is separated into loose
    /// curves in that case; an airfoil's is refused instead, since its row is where its numbers
    /// are, and *Make editable curves* is the way to keep the shape without the block.
    pub(crate) fn delete_airfoil(&mut self, id: AirfoilId) {
        let Some(airfoil) = self.doc.airfoils.get(&id).cloned() else { return };
        let label = self.airfoil_label(id);
        let members: Vec<CurveId> =
            airfoil.curves().into_iter().filter(|curve| self.doc.curves.contains_key(curve)).collect();
        let mut users: Vec<String> = self
            .part_graph()
            .nodes()
            .filter(|(_, n)| n.curves().iter().any(|c| members.contains(c)))
            .map(|(node, _)| self.body_label(node))
            .collect();
        let elsewhere = readers_in_other_parts(&self.doc, self.active_part, &members, |g, n| self.body_label_in(g, n));
        users.extend(elsewhere.readers.iter().cloned());
        users.sort();
        users.dedup();
        if !users.is_empty() {
            self.warn(format!(
                "{label} is read by {} — delete that first, or Make editable curves to keep the shape \
                 as plain curves",
                users.join(", ")
            ));
            return;
        }
        let mut commands = delete_row_commands(&self.doc, self.active_part, &members);
        commands.push(Box::new(SetAirfoil::remove(id, airfoil)));
        // A graph gesture in flight must not fold this into itself.
        self.gesture = None;
        if let Err(e) = self.stack.execute(&mut self.doc, Box::new(Batch::new("airfoil.delete", commands))) {
            self.warn(e.to_string());
            return;
        }
        self.curve_ui.airfoil_edit_before = None;
        self.selected_curve = None;
        self.clear_point_selection();
        self.after_document_change();
        self.say(format!("Deleted {label} and its {} curves", members.len()));
    }

    /// What one of an airfoil's curves says in its own row: what draws it, and — when its loop
    /// has come apart, so there is no profile row to hold the airfoil's inputs — the ways back.
    pub(crate) fn airfoil_curve_note(&mut self, ui: &mut egui::Ui, curve: CurveId, id: AirfoilId) {
        let label = self.airfoil_label(id);
        ui.label(
            egui::RichText::new(format!("Drawn by the airfoil {label}: its shape is that block's numbers."))
                .small()
                .weak(),
        );
        if self.curve_ui.profiles.key_of(curve).is_some() {
            return;
        }
        let broken = self.doc.airfoils.get(&id).and_then(|a| a.broken.clone());
        if let Some(why) = &broken {
            ui.colored_label(ui.visuals().warn_fg_color, format!("It no longer matches its curves: {why}."));
        }
        let (mut rebuild, mut editable) = (false, false);
        ui.horizontal(|ui| {
            if broken.is_some() {
                rebuild = ui
                    .small_button("Rebuild")
                    .on_hover_text("Draws the airfoil's curves again from its numbers, as one undoable edit")
                    .clicked();
            }
            editable = ui
                .small_button("Make editable curves")
                .on_hover_text("Turns the airfoil into plain curves, left where they are. Undo brings it back")
                .clicked();
        });
        let flag = if rebuild { Some("rebuild") } else { editable.then_some("editable") };
        if let Some(flag) = flag {
            let line = format!("airfoil block={} -{flag}", quoted(&label));
            self.echo_line(line.clone());
            self.run_command_unechoed(&line);
        }
    }

    /// `airfoil`: a wing profile from a few numbers.
    ///
    /// `airfoil naca=2412 chord=180 origin=25 pitch=3 'root'` makes one, on the selected plane or
    /// the drawing plane unless `plane=`, or `at=` and `axis=`, say where. `airfoil block=<name> …`
    /// changes one that exists, `-editable` turns it into plain curves and `-rebuild` draws a
    /// broken one again. With no `block=`, the two flags are about the airfoil in hand.
    pub(crate) fn airfoil_command(&mut self, args: &Args) {
        let verb = "airfoil";
        if console_keys::flag(args, "sections") {
            self.list_airfoil_sections();
            return;
        }
        let (editable, rebuild) = (console_keys::flag(args, "editable"), console_keys::flag(args, "rebuild"));
        let existing = match args.get("block").map(|v| v.text()) {
            Some(name) => match self.airfoil_named(&name) {
                Some(id) => Some(id),
                None => {
                    self.warn(format!("No airfoil is called {}", quoted(&name)));
                    return;
                }
            },
            None if editable || rebuild => match self.airfoil_in_hand() {
                Some(id) => Some(id),
                None => {
                    self.warn(format!(
                        "`{verb} -{}` is about an airfoil that exists: select one, or name it with `block=`",
                        if editable { "editable" } else { "rebuild" }
                    ));
                    return;
                }
            },
            None => None,
        };
        let name = args.get("name").map(|v| v.text().trim().to_string()).filter(|n| !n.is_empty());
        // The section a `library=` or a `file=` names, read before anything is made or changed.
        let shape = if editable || rebuild {
            None
        } else {
            match self.airfoil_shape_asked(args) {
                Ok(shape) => shape,
                Err(why) => {
                    self.warn(why);
                    return;
                }
            }
        };
        let Some(id) = existing else {
            let mut fresh = default_airfoil(self.airfoil_frame_in_hand());
            if let Some(shape) = shape {
                fresh.shape = shape;
            }
            let made = airfoil_with_keys(fresh, args, &|t| self.lookup(t));
            match made {
                Ok(airfoil) => {
                    self.add_airfoil(airfoil, name);
                }
                Err(why) => self.warn(why),
            }
            return;
        };
        if editable {
            self.make_airfoil_editable(id);
            return;
        }
        if rebuild {
            self.rebuild_airfoil(id);
            return;
        }
        let Some(mut was) = self.doc.airfoils.get(&id).cloned() else { return };
        if was.broken.is_some() {
            self.warn(format!(
                "{}'s curves were edited where its numbers were not read, and are left as found: \
                 `{verb} block=… -rebuild` draws them again, and then its numbers can change",
                self.airfoil_label(id)
            ));
            return;
        }
        if let Some(shape) = shape {
            was.shape = shape;
        }
        let edited = match airfoil_with_keys(was, args, &|t| self.lookup(t)) {
            Ok(edited) => edited,
            Err(why) => {
                self.warn(why);
                return;
            }
        };
        if !self.set_airfoil(id, edited) {
            return;
        }
        if let Some(name) = name {
            self.refresh_profiles_with(false);
            if let Some(key) = self.doc.airfoils.get(&id).and_then(|a| self.curve_ui.profiles.key_of(a.upper)) {
                self.rename_profile(key, &name);
            }
        }
        self.say(format!("{} changed", self.airfoil_label(id)));
    }

    /// The section a line's `library=` or `file=` names, read and ready, or `None` where the line
    /// names neither. The three ways of saying which section it is are one choice, so two of them
    /// on a line are refused rather than one of them winning.
    fn airfoil_shape_asked(&mut self, args: &Args) -> Result<Option<AirfoilShape>, String> {
        let said: Vec<&str> = ["naca", "library", "file"].into_iter().filter(|key| args.get(key).is_some()).collect();
        if let [one, other, ..] = said[..] {
            return Err(format!("`airfoil {one}=` and `{other}=` each say which section it is: one of them"));
        }
        if let Some(name) = args.get("library") {
            return self.airfoil_shape_from_library(&name.text()).map(Some);
        }
        if let Some(path) = args.get("file") {
            return self.airfoil_shape_from_file(&path.text()).map(Some);
        }
        Ok(None)
    }

    /// Runs a line that a control of the row stands for, and records it once: as the line, and
    /// not a second time as the change it made.
    ///
    /// For what a control does that the document alone cannot say afterwards. A section taken
    /// from a file is the case: the path is known at the click and is not kept (§6), so the line
    /// is written here, where it is known, and the echo that follows is told the change is said.
    pub(crate) fn airfoil_line(&mut self, line: String) {
        self.commit_session();
        self.echo_settle();
        let (moves, warned) = (self.document_moves, self.console.warnings);
        self.run_command_unechoed(&line);
        if self.document_moves != moves && self.console.warnings == warned {
            self.console.echo_log.push(line);
        }
        self.echo_rebase();
    }

    /// The inputs of an airfoil, at the head of its profile's row (the airfoil block spec §3, §7).
    ///
    /// **Every number is the shared number field**, so each can be named or driven by a variable
    /// like any block's. A drag changes the record and the curves live and puts *one* entry on the
    /// history when the hand comes off, the rule every drag here follows; a button, a tick and four
    /// typed digits are single steps. A number that draws no section leaves the last good curves
    /// and says why under the fields.
    pub(crate) fn airfoil_controls(&mut self, ui: &mut egui::Ui, id: AirfoilId) {
        let Some(airfoil) = self.doc.airfoils.get(&id).cloned() else { return };
        let label = self.airfoil_label(id);
        if let Some(why) = &airfoil.broken {
            ui.colored_label(
                ui.visuals().warn_fg_color,
                format!("These curves are not the ones its numbers draw: {why}. They are left as found."),
            );
            let mut rebuild = false;
            ui.horizontal(|ui| {
                row_label(ui, "");
                rebuild = ui
                    .button("Rebuild")
                    .on_hover_text("Draws the curves again from the numbers below, as one undoable edit")
                    .clicked();
            });
            if rebuild {
                let line = format!("airfoil block={} -rebuild", quoted(&label));
                self.echo_line(line.clone());
                self.run_command_unechoed(&line);
                return;
            }
        }
        let mut edited = airfoil.clone();
        let (mut touched, mut stepped) = (false, false);
        let shape_name = self.airfoil_shape_name(&airfoil);

        // The shape: one field that is a list to choose from and a place to type four digits.
        // Four digits are a shortcut for the three numbers under them, and only those three are
        // stored, so the code and the numbers cannot disagree.
        let mut asked: Option<ShapeChoice> = None;
        ui.horizontal(|ui| {
            grid_gaps(ui);
            row_label(ui, "Shape:");
            asked = self.airfoil_shape_field(ui, id, &airfoil.shape, &shape_name);
            if ui
                .button("Import airfoil\u{2026}")
                .on_hover_text(
                    "Reads coordinate files, .dat or .txt, several at once. Each is kept in your airfoils \
                     folder and listed under Yours, and the first becomes this airfoil's shape.",
                )
                .clicked()
            {
                asked = Some(ShapeChoice::Import);
            }
        });
        // A file and an import are lines of their own, run once the row is drawn.
        let mut after: Option<ShapeChoice> = None;
        match asked {
            Some(ShapeChoice::Shape(shape)) => {
                edited.shape = shape;
                stepped = true;
            }
            other => after = other,
        }

        let mut number = |this: &mut Self,
                          ui: &mut egui::Ui,
                          label: &str,
                          value: &mut ParamRef,
                          speed: f64,
                          range: std::ops::RangeInclusive<f64>,
                          suffix: &str,
                          hover: &str| {
            let (now, changed) = this.number_field(
                ui,
                label,
                *value,
                speed,
                range,
                hover,
                suffix,
                Naming::Offered,
                Labelled::Row,
                Grain::Continuous,
            );
            if changed {
                *value = now;
                touched = true;
            }
        };
        match &mut edited.shape {
            AirfoilShape::Naca4 { camber, camber_at, thickness } => {
                number(
                    self,
                    ui,
                    "Camber:",
                    camber,
                    0.05,
                    0.0..=airfoil::CAMBER_MAX,
                    " %",
                    "How much the middle line bends, in per cent of the chord: 0 to 9.5. Nought is symmetric",
                );
                number(
                    self,
                    ui,
                    "Camber at:",
                    camber_at,
                    0.5,
                    airfoil::CAMBER_AT_MIN..=airfoil::CAMBER_AT_MAX,
                    " %",
                    "Where the bend is greatest, in per cent of the chord from the nose: 10 to 90. Not read \
                     while the camber is nought",
                );
                number(
                    self,
                    ui,
                    "Thickness:",
                    thickness,
                    0.1,
                    0.01..=airfoil::THICKNESS_MAX,
                    " %",
                    "The greatest thickness, in per cent of the chord: above 0, to 40",
                );
            }
            AirfoilShape::Points { thickness, .. } => {
                number(
                    self,
                    ui,
                    "Thickness:",
                    thickness,
                    0.5,
                    1.0..=400.0,
                    " %",
                    "How thick it is drawn, in per cent of the section as its file has it: 100 leaves it alone",
                );
            }
        }
        number(self, ui, "Chord:", &mut edited.chord, 0.5, 0.001..=1.0e6, " mm", "Nose to tail: above 0");

        // The tail: as the section has it, or a gap typed in millimetres. Nought is sharp.
        let readout = self.curve_ui.airfoil_readouts.get(&id).copied();
        let as_published = match &airfoil.shape {
            AirfoilShape::Naca4 { .. } => "as published",
            AirfoilShape::Points { .. } => "as in its file",
        };
        ui.horizontal(|ui| {
            grid_gaps(ui);
            row_label(ui, "Trailing edge:");
            let mut left = edited.trailing.is_none();
            if ui
                .checkbox(&mut left, as_published)
                .on_hover_text(
                    "Leaves the tail open by the small amount the section is published with. A sharp \
                     edge has no thickness, so it cannot be made; untick to type the gap, and nought \
                     is sharp.",
                )
                .changed()
            {
                edited.trailing = if left { None } else { Some(ParamRef::Literal(readout.map_or(0.0, |r| r[1]))) };
                stepped = true;
            }
        });
        if let Some(mut trailing) = edited.trailing {
            // Up to the section's greatest thickness and no further: past that it is not a tail.
            let most = self.airfoil_thickest_mm(&edited).unwrap_or(1.0e6);
            number(
                self,
                ui,
                "Gap:",
                &mut trailing,
                0.02,
                0.0..=most.max(0.0),
                " mm",
                "How far apart the two sides end, square to the middle line: 0 to the section's \
                 greatest thickness. Nought is a sharp edge",
            );
            edited.trailing = Some(trailing);
        }
        number(
            self,
            ui,
            "Origin:",
            &mut edited.origin,
            0.5,
            -1000.0..=1000.0,
            " %",
            "The point along the chord that sits on the frame and that the pitch turns about, in per \
             cent of the chord from the nose. 25 is the quarter chord",
        );
        number(
            self,
            ui,
            "Pitch:",
            &mut edited.pitch,
            0.1,
            -360.0..=360.0,
            "\u{00b0}",
            "Turns it about the origin point. Positive lifts the nose, reversed or not",
        );
        ui.horizontal(|ui| {
            grid_gaps(ui);
            row_label(ui, "");
            if ui
                .checkbox(&mut edited.reverse, "Reverse")
                .on_hover_text("Mirrors it, so the nose points the other way along the frame")
                .changed()
            {
                stepped = true;
            }
        });
        let (frame, frame_stepped) = self.airfoil_frame_controls(ui, id, edited.frame);
        if frame != edited.frame {
            edited.frame = frame;
            if frame_stepped {
                stepped = true;
            } else {
                touched = true;
            }
        }

        // What the numbers come to, in millimetres.
        if let Some([thick, gap]) = readout {
            ui.horizontal(|ui| {
                grid_gaps(ui);
                row_label(ui, "");
                ui.label(
                    egui::RichText::new(format!(
                        "{thick:.2} mm thick  \u{00b7}  trailing edge {}",
                        if gap > fieldform_scene::JOINED_MM { format!("{gap:.2} mm") } else { "sharp".to_string() }
                    ))
                    .weak(),
                )
                .on_hover_text("The greatest thickness and the gap at the tail, as drawn");
            });
        }
        if let Some(note) = self.curve_ui.airfoil_notes.get(&id) {
            ui.colored_label(ui.visuals().warn_fg_color, format!("{note} The last good curves are kept."));
        }
        let mut make_editable = false;
        ui.horizontal(|ui| {
            grid_gaps(ui);
            row_label(ui, "");
            make_editable = ui
                .button("Make editable curves")
                .on_hover_text(
                    "Turns this into plain curves: the numbers above go and the curves stay where they \
                     are, with points that can be dragged. One way; undo brings the airfoil back.",
                )
                .clicked();
        });

        // **One history entry per gesture**: the record before the first change of it is kept,
        // and the entry is written when a frame passes with no change and no button held.
        if touched && self.curve_ui.airfoil_edit_before.is_none() {
            self.curve_ui.airfoil_edit_before = Some((id, airfoil.clone()));
        }
        let settled = !touched && !ui.input(|i| i.pointer.any_down());
        if edited != airfoil && airfoil.broken.is_none() {
            // Live: the record and the curves follow the hand, and so does whatever is built on them.
            self.doc.airfoils.insert(id, edited.clone());
            self.refresh_airfoil(id);
            fieldform_scene::relation::rederive(&mut self.doc);
            self.rebuild_curve_display();
            if edited.curves().iter().any(|curve| self.curve_shapes_a_body(*curve)) {
                self.refresh_scene_bounds();
                self.traced.invalidate(traced::Quality::Draft);
            }
            self.mark_changed();
        }
        let commit = if stepped && edited != airfoil {
            Some(airfoil.clone())
        } else if settled {
            self.curve_ui.airfoil_edit_before.take().filter(|(a, _)| *a == id).map(|(_, before)| before)
        } else {
            None
        };
        if let Some(before) = commit {
            // A step taken in the middle of a drag closes the drag with it.
            let before = self.curve_ui.airfoil_edit_before.take().filter(|(a, _)| *a == id).map_or(before, |(_, b)| b);
            let now = self.doc.airfoils.get(&id).cloned().unwrap_or(edited);
            if before != now {
                self.gesture = None;
                let command = Box::new(SetAirfoil::new(id, Some(before), Some(now)));
                if let Err(e) = self.stack.execute(&mut self.doc, command) {
                    self.warn(e.to_string());
                }
                self.after_document_change();
            }
        }
        if make_editable {
            let line = format!("airfoil block={} -editable", quoted(&label));
            self.echo_line(line.clone());
            self.run_command_unechoed(&line);
        }
        match after {
            Some(ShapeChoice::File(path)) => self.airfoil_line(format!(
                "airfoil block={} file={}",
                quoted(&label),
                quoted(&crate::airfoil_library::slashed(&path))
            )),
            Some(ShapeChoice::Import) => self.import_airfoils_dialog(id),
            _ => {}
        }
    }

    /// The Shape field: a button that reads as the section's name and opens the list of sections
    /// (the airfoil block spec §7). Answers what was chosen, if anything was.
    ///
    /// **One field to search and to type digits in.** What is typed narrows the list, by name;
    /// and where it is one to four digits the first line offered is the four-digit section they
    /// stand for, so `2412` and Enter is the whole of making one. Enter takes the first line
    /// shown. The list is in the groups of §5.3, each line with a small drawing of its section,
    /// the person's own files under *Yours*, and *Import airfoil...* at the foot.
    ///
    /// **The person's folder is read again each time the list is opened**, so a file put there by
    /// hand is listed without a restart.
    fn airfoil_shape_field(
        &mut self,
        ui: &mut egui::Ui,
        id: AirfoilId,
        shape: &AirfoilShape,
        shape_name: &str,
    ) -> Option<ShapeChoice> {
        use egui::containers::menu::{MenuButton, MenuConfig};
        let mut choice: Option<ShapeChoice> = None;
        let filter_key = egui::Id::new(("airfoil_shape_filter", id.raw()));
        let library = self.airfoil_sections();
        // Stays open while it is typed in and scrolled: a choice closes it.
        let config = MenuConfig::new().close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside);
        let (button, _) = MenuButton::new(format!("{shape_name}  \u{23f7}")).config(config).ui(ui, |ui| {
            choice = shape_list(ui, library, shape, filter_key);
        });
        let source = match shape {
            AirfoilShape::Points { source: Some(source), .. } => format!("{source}. "),
            _ => String::new(),
        };
        let opened = button
            .on_hover_text(format!("{source}Choose a section, or type four digits of a NACA section such as 2412"))
            .clicked();
        if opened {
            // Read the folder afresh for the list that is about to be shown.
            self.curve_ui.airfoil_library = None;
        }
        choice
    }

    /// The greatest thickness an airfoil's section has as published, in millimetres: how far its
    /// tail may open.
    fn airfoil_thickest_mm(&self, airfoil: &Airfoil) -> Option<f64> {
        let values = airfoil.values(&|r| self.doc.resolve(r)).ok()?;
        match values.shape {
            airfoil::ShapeValues::Naca4 { camber, camber_at, thickness } => {
                let section = Naca4 { m: camber / 100.0, p: camber_at / 100.0, t: thickness / 100.0, gap: None };
                Some(section.greatest_thickness() * values.chord)
            }
            airfoil::ShapeValues::Points { points, half_digit, thickness } => {
                let fitted = airfoil::Fitted::of(&points, half_digit).ok()?;
                Some(fitted.thickest() * thickness / 100.0 * values.chord)
            }
        }
    }

    /// Where an airfoil lies: typed, or taken from a plane. Answers the frame, and whether the
    /// change was a single step (a button or a pick) rather than a drag of a number.
    ///
    /// **Two of a frame's ways, the two a profile is placed by.** The other ways a frame can be
    /// given — along a line, between two blocks, on a curve — arrive from a file or a paste and are
    /// kept and read; they are shown as what they are, with Manual to type the place they resolve
    /// to.
    fn airfoil_frame_controls(&mut self, ui: &mut egui::Ui, id: AirfoilId, frame: Frame) -> (Frame, bool) {
        let mut out = frame;
        let mut stepped = false;
        let planes: Vec<(NodeId, String)> = self
            .part_graph()
            .nodes()
            .filter(|(_, node)| matches!(node, Node::Plane { .. }))
            .map(|(node, _)| (node, self.body_label(node)))
            .collect();
        ui.horizontal(|ui| {
            grid_gaps(ui);
            row_label(ui, "On:");
            let typed = matches!(out, Frame::At { .. });
            if ui
                .add(mode_button(typed, "Manual"))
                .on_hover_text("A point and a direction, entered here: the chord lies across the direction")
                .clicked()
                && !typed
            {
                let numbers = |r: &ParamRef| self.doc.resolve(r);
                let graph = out.nodes().next().and_then(|node| self.graph_holding(node)).unwrap_or_else(|| self.part_graph());
                out = fieldform_field::resolve_frame(&self.doc, graph, &out, &numbers)
                    .map(|(origin, rotation)| {
                        let axis = rotation * Vector3::z();
                        Frame::At {
                            origin: [origin.x, origin.y, origin.z].map(ParamRef::Literal),
                            axis: [axis.x, axis.y, axis.z].map(ParamRef::Literal),
                        }
                    })
                    .unwrap_or_default();
                stepped = true;
            }
            let on_plane = matches!(out, Frame::From { .. });
            if ui
                .add_enabled(!planes.is_empty() || on_plane, mode_button(on_plane, "Plane"))
                .on_hover_text(
                    "Lies on a plane in the document: the chord along the plane's X, up along its Y. \
                     Move the plane and the airfoil goes with it",
                )
                .on_disabled_hover_text("Needs a plane to lie on. Add one and this becomes available")
                .clicked()
                && !on_plane
                && let Some((plane, _)) = planes.first()
            {
                out = Frame::From { node: *plane };
                stepped = true;
            }
        });
        match out {
            Frame::At { origin, axis } => {
                let origin = self.xyz_row(ui, "At:", origin, 0.5, -1.0e6..=1.0e6, " mm");
                let axis = self.xyz_row(ui, "Span along:", axis, 0.01, -1.0e3..=1.0e3, "");
                out = Frame::At { origin, axis };
            }
            Frame::From { node } => {
                ui.horizontal(|ui| {
                    grid_gaps(ui);
                    row_label(ui, "Plane:");
                    let shown = planes
                        .iter()
                        .find(|(plane, _)| *plane == node)
                        .map_or_else(|| self.body_label(node), |(_, name)| name.clone());
                    egui::ComboBox::from_id_salt(("airfoil_plane", id.raw())).selected_text(shown).show_ui(ui, |ui| {
                        for (plane, name) in &planes {
                            if ui.selectable_label(*plane == node, name).clicked() && *plane != node {
                                out = Frame::From { node: *plane };
                                stepped = true;
                            }
                        }
                    });
                });
            }
            _ => {
                ui.horizontal(|ui| {
                    grid_gaps(ui);
                    row_label(ui, "");
                    ui.label(
                        egui::RichText::new("placed by a line or by two blocks — Manual types where that is").weak(),
                    );
                });
            }
        }
        (out, stepped)
    }
}

#[cfg(test)]
mod tests;

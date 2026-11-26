// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026 49form
//! Surface reads in the application: their verbs, their rows, their panels, what the viewport
//! paints for them, and the curvature legend.
//!
//! A read is a document thing (`fieldform_scene::SurfaceRead`) under Evaluate, one per body read
//! (the owner, 2026-11-21): isophotes, highlight lines or a curvature colour map, painted on the
//! body it is given, or a draft read tinted over its light, while every other body is lit. Nothing
//! it paints is stored; the lighting pass works it out from the surface every frame.

use crate::outputs::row_title;
use crate::*;
use fieldform_gpu::{BodyPaint, CurvatureColour, Draft, Highlights, Isophotes, Paint};
use fieldform_ops::Command;
use fieldform_scene::{CurvatureMeasure, ReadId, ReadKind, SurfaceRead, Sweep};
use std::time::Instant;

/// Everything about editing reads, none of it saved.
#[derive(Default)]
pub(crate) struct ReadRuns {
    /// The read being edited and when, with the reads as they were when the edit began -- the
    /// rule the comb follows, so a scrub on a number is one entry on the history.
    pub(crate) gesture: Option<(ReadId, Instant, Vec<SurfaceRead>)>,
}

/// Which read a verb makes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReadVerb {
    Isophotes,
    Highlights,
    Curvature,
    Draft,
}

impl ReadVerb {
    fn word(self) -> &'static str {
        match self {
            ReadVerb::Isophotes => "isophotes",
            ReadVerb::Highlights => "highlights",
            ReadVerb::Curvature => "curvature",
            ReadVerb::Draft => "draft",
        }
    }

    fn is(self, kind: &ReadKind) -> bool {
        matches!(
            (self, kind),
            (ReadVerb::Isophotes, ReadKind::Isophotes { .. })
                | (ReadVerb::Highlights, ReadKind::Highlights { .. })
                | (ReadVerb::Curvature, ReadKind::Curvature { .. })
                | (ReadVerb::Draft, ReadKind::Draft { .. })
        )
    }
}

impl App {
    /// The reads of the part being edited, in the order they were made.
    pub(crate) fn read_blocks(&self) -> Vec<ReadId> {
        self.doc.reads.iter().filter(|r| r.part == self.active_part).map(|r| r.id).collect()
    }

    pub(crate) fn surface_read(&self, id: ReadId) -> Option<&SurfaceRead> {
        self.doc.reads.iter().find(|r| r.id == id)
    }

    /// The read a console line names by its title, case aside.
    fn read_named(&self, name: &str) -> Option<ReadId> {
        let wanted = name.trim();
        self.doc.reads.iter().find(|r| r.title().eq_ignore_ascii_case(wanted)).map(|r| r.id)
    }

    /// Sets the whole list of reads as one undo step, or as part of the one a gesture on
    /// `gesture`'s panel already began.
    pub(crate) fn set_reads(&mut self, reads: Vec<SurfaceRead>, gesture: Option<ReadId>) {
        let now = self.doc.reads.clone();
        if now == reads {
            return;
        }
        let continues = gesture.is_some()
            && self.stack.peek_undo() == Some("reads.set")
            && self
                .read_runs
                .gesture
                .as_ref()
                .is_some_and(|(r, at, _)| Some(*r) == gesture && at.elapsed() < GESTURE_WINDOW);
        let before = match (&self.read_runs.gesture, continues) {
            (Some((_, _, before)), true) => before.clone(),
            _ => now,
        };
        self.read_runs.gesture = gesture.map(|r| (r, Instant::now(), before.clone()));
        self.gesture = None;
        let cmd: Box<dyn Command> = Box::new(fieldform_ops::SetReads::new(before, reads));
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

    fn edit_read(&mut self, id: ReadId, gesture: bool, change: impl FnOnce(&mut SurfaceRead)) {
        let mut reads = self.doc.reads.clone();
        let Some(read) = reads.iter_mut().find(|r| r.id == id) else { return };
        change(read);
        self.set_reads(reads, gesture.then_some(id));
    }

    /// The middle and radius of a body's extent, which highlight lights are hung over and a
    /// curvature scale starts from; the scene's where the body has no extent of its own.
    fn body_sphere(&self, body: NodeId) -> ([f64; 3], f64) {
        match self.body_extent(body).as_box() {
            Some((lo, hi)) => {
                let c = nalgebra::center(&lo, &hi);
                ([c.x, c.y, c.z], ((hi - lo).norm() * 0.5).max(1e-3))
            }
            None => {
                let c = self.camera.scene_centre;
                ([c.x as f64, c.y as f64, c.z as f64], (self.camera.scene_radius as f64).max(1e-3))
            }
        }
    }

    /// The body a new read reads when the line names none: the selected body, or the only one.
    pub(crate) fn body_in_hand(&self) -> Option<NodeId> {
        if let Some(id) = self.selected_body {
            return Some(id);
        }
        match self.drawn_bodies().as_slice() {
            [only] => Some(*only),
            _ => None,
        }
    }

    /// `isophotes`, `highlights`, `curvature` and `draft`: each makes a read of its kind on the body
    /// `body=` names, or the selected one, with whatever numbers the line gives; `block=` names a
    /// read that exists, to change it rather than make another. Every number is a number or a
    /// parameter's name.
    ///
    /// - `isophotes lines= x= y= z= vector= invert=`
    /// - `highlights lines= x= y= z= vector= along= height= invert= fit`
    /// - `curvature measure=gaussian|mean|maximum|minimum limit=`
    /// - `draft angle= tolerance= x= y= z= vector= flip=`, `line=` for `vector=` and `off` for
    ///   `hidden=1`, the words it took as an overlay of the whole view
    pub(crate) fn read_command(&mut self, kind: ReadVerb, args: &Args) {
        let verb = kind.word();
        let existing = match args.get("block").map(|v| v.text()) {
            Some(name) => match self.read_named(&name) {
                Some(id) => Some(id),
                None => {
                    self.warn(format!("No read is called {}", quoted(&name)));
                    return;
                }
            },
            None => None,
        };
        let named_body = match console_keys::block_named(verb, "body", args, &|t| self.lookup(t)) {
            Ok(b) => b,
            Err(why) => {
                self.warn(why);
                return;
            }
        };
        if let Some(body) = named_body
            && !self.part_graph().roots().contains(&body)
        {
            self.warn(format!(
                "`{verb} body=` paints a body, and {} is not one: it is read by another block",
                quoted(&self.body_label(body))
            ));
            return;
        }
        let mut read = match existing {
            Some(id) => {
                let Some(read) = self.surface_read(id).cloned() else { return };
                if !kind.is(&read.kind) {
                    self.warn(format!("{} is not {verb}: change it with its own verb", read.title()));
                    return;
                }
                read
            }
            None => {
                let Some(body) = named_body.or_else(|| self.body_in_hand()) else {
                    self.warn(format!("`{verb}` paints a body: select one, or name it with `{verb} body=…`"));
                    return;
                };
                let (centre, radius) = self.body_sphere(body);
                match kind {
                    ReadVerb::Isophotes => SurfaceRead::isophotes(self.active_part, body),
                    ReadVerb::Highlights => SurfaceRead::highlights(self.active_part, body, centre, radius),
                    ReadVerb::Curvature => SurfaceRead::curvature(self.active_part, body, radius),
                    ReadVerb::Draft => SurfaceRead::draft(self.active_part, body),
                }
            }
        };
        if let Some(body) = named_body {
            read.body = body;
        }
        if let Err(why) = self.read_keys(verb, args, &mut read) {
            self.warn(why);
            return;
        }
        if let Some(h) = args.get("hidden").map(|_| console_keys::flag(args, "hidden")) {
            read.hidden = h;
        }
        if args.get("off").is_some() {
            read.hidden = true;
        }
        if let Some(name) = args.get("name").map(|v| v.text().trim().to_string()) {
            read.name = (!name.is_empty()).then_some(name);
        }
        let title = read.title().to_string();
        let on = self.body_label(read.body);
        let id = read.id;
        let mut reads = self.doc.reads.clone();
        match reads.iter_mut().find(|r| r.id == id) {
            Some(slot) => *slot = read,
            None => reads.push(read),
        }
        self.set_reads(reads, None);
        if existing.is_some() {
            self.say(format!("{title} changed"));
        } else {
            self.select_block(outputs::BlockRef::Read(id));
            self.say(format!("Added {title} on {}", quoted(&on)));
        }
    }

    /// Every key of a read's own kind, read into it.
    fn read_keys(&self, verb: &str, args: &Args, read: &mut SurfaceRead) -> Result<(), String> {
        let number = |word: &str| -> Result<Option<ParamRef>, String> {
            args.get(word)
                .map(|v| console_keys::param_one(verb, word, v, console_keys::Slot::Number, &|t| self.lookup(t)))
                .transpose()
        };
        let lines = number("lines")?;
        if let Some(ParamRef::Literal(n)) = lines
            && !(SurfaceRead::MIN_LINES..=SurfaceRead::MAX_LINES).contains(&n)
        {
            return Err(format!("`{verb} lines=` is {} to {}, not {n}", SurfaceRead::MIN_LINES, SurfaceRead::MAX_LINES));
        }
        let invert = switch_value(verb, "invert", args)?;
        let body = read.body;
        match &mut read.kind {
            ReadKind::Isophotes { direction, lines: l, inverted } => {
                if let Some(n) = lines {
                    *l = n;
                }
                if let Some(d) = self.direction_keys(verb, args, direction)? {
                    *direction = d;
                }
                if let Some(on) = invert {
                    *inverted = on;
                }
            }
            ReadKind::Highlights { toward, along, lines: l, height, centre, radius, inverted } => {
                if let Some(n) = lines {
                    *l = n;
                }
                if let Some(d) = self.direction_keys(verb, args, toward)? {
                    *toward = d;
                }
                if let Some(value) = args.get("along") {
                    let xyz = axis_or_triple(value)
                        .ok_or_else(|| format!("`{verb} along=` wants x, y, z or three numbers, not {}", value.text()))?;
                    if xyz.iter().all(|v| *v == 0.0) {
                        return Err("Lights running along nought point nowhere".to_string());
                    }
                    *along = Sweep::Toward { xyz: xyz.map(ParamRef::Literal) };
                }
                if console_keys::flag(args, "fit") {
                    let (c, r) = self.body_sphere(body);
                    *centre = c;
                    *radius = r;
                    if matches!(height, ParamRef::Literal(_)) {
                        *height = ParamRef::Literal(SurfaceRead::HEIGHT_PER_RADIUS * r);
                    }
                }
                if let Some(h) = number("height")? {
                    if let ParamRef::Literal(mm) = h
                        && !(mm.is_finite() && mm > 0.0)
                    {
                        return Err(format!("`{verb} height=` wants millimetres above nought, not {mm}"));
                    }
                    *height = h;
                }
                if let Some(on) = invert {
                    *inverted = on;
                }
            }
            ReadKind::Curvature { measure, limit } => {
                if let Some(value) = args.get("measure") {
                    *measure = CurvatureMeasure::from_name(&value.text()).ok_or_else(|| {
                        let names: Vec<&str> = CurvatureMeasure::ALL.iter().map(|m| m.label()).collect();
                        format!("`{verb} measure=` is one of {}, not {}", names.join(", ").to_lowercase(), value.text())
                    })?;
                }
                if let Some(l) = number("limit")? {
                    if let ParamRef::Literal(v) = l
                        && !(v.is_finite() && v > 0.0)
                    {
                        return Err(format!("`{verb} limit=` is a curvature above nought, 1/mm, not {v}"));
                    }
                    *limit = l;
                }
            }
            ReadKind::Draft { pull, angle, tolerance, flipped } => {
                if let Some(d) = self.direction_keys(verb, args, pull)? {
                    *pull = d;
                }
                if let Some(a) = number("angle")? {
                    if let ParamRef::Literal(v) = a
                        && !(0.0..=SurfaceRead::MAX_DRAFT_DEG).contains(&v)
                    {
                        return Err(format!("`{verb} angle=` is 0 to {}\u{b0}, not {v}", SurfaceRead::MAX_DRAFT_DEG));
                    }
                    *angle = a;
                }
                if let Some(t) = number("tolerance")? {
                    if let ParamRef::Literal(v) = t
                        && !(SurfaceRead::MIN_TOLERANCE_DEG..=SurfaceRead::MAX_TOLERANCE_DEG).contains(&v)
                    {
                        return Err(format!(
                            "`{verb} tolerance=` is {} to {}\u{b0}, not {v}",
                            SurfaceRead::MIN_TOLERANCE_DEG,
                            SurfaceRead::MAX_TOLERANCE_DEG
                        ));
                    }
                    *tolerance = t;
                }
                if let Some(on) = switch_value(verb, "flip", args)? {
                    *flipped = on;
                }
            }
        }
        Ok(())
    }

    /// A direction from `x=`, `y=` and `z=` -- an axis not named keeps what it said, so `x=1`
    /// leans the direction rather than throwing its Y and Z away -- or along the curve `vector=`
    /// names. `None` when neither is said.
    fn direction_keys(&self, verb: &str, args: &Args, current: &Sweep) -> Result<Option<Sweep>, String> {
        let mut out = None;
        let typed: Vec<(usize, &str)> = ["x", "y", "z"].iter().copied().enumerate().filter(|(_, w)| args.get(w).is_some()).collect();
        if !typed.is_empty() {
            let mut xyz = match current {
                Sweep::Toward { xyz } => *xyz,
                _ => [ParamRef::Literal(0.0); 3],
            };
            for (i, word) in typed {
                xyz[i] = console_keys::param_one(verb, word, args.get(word).expect("said"), console_keys::Slot::Number, &|t| {
                    self.lookup(t)
                })?;
            }
            if xyz.iter().all(|r| self.resolve(*r) == 0.0) {
                return Err(format!("A `{verb}` direction of nought length points nowhere"));
            }
            out = Some(Sweep::Toward { xyz });
        }
        if let Some(name) = args.get("vector").or_else(|| args.get("line")).map(|v| v.text()) {
            match self.doc.curves.values().find(|c| c.name.eq_ignore_ascii_case(name.trim())) {
                Some(c) => out = Some(Sweep::Along { curve: c.id }),
                None => return Err(format!("No curve called {name} for `{verb} vector=`")),
            }
        }
        Ok(out)
    }

    /// What the lighting pass paints a read as now, or `None` where a direction cannot be read --
    /// a line deleted, three noughts.
    fn paint_for(&self, read: &SurfaceRead) -> Option<Paint> {
        let direction = |sweep: &Sweep| {
            fieldform_field::sweep_direction(&self.doc, sweep, &|r| Some(self.resolve(*r)))
        };
        let count = |r: &ParamRef| self.resolve(*r).round().clamp(SurfaceRead::MIN_LINES, SurfaceRead::MAX_LINES) as u32;
        Some(match &read.kind {
            ReadKind::Isophotes { direction: d, lines, inverted } => {
                Paint::Isophotes(Isophotes::new(direction(d)?, count(lines), *inverted))
            }
            ReadKind::Highlights { toward, along, lines, height, centre, radius, inverted } => {
                let n = count(lines);
                Paint::Highlights(Highlights {
                    height: self.resolve(*height).max(1e-6),
                    ..Highlights::over(
                        Point3::from(*centre),
                        *radius,
                        direction(toward)?,
                        direction(along)?,
                        n,
                        *inverted,
                    )
                })
            }
            ReadKind::Curvature { measure, limit } => {
                Paint::Curvature(CurvatureColour { measure: *measure, limit: self.resolve(*limit).abs().max(1e-12) })
            }
            ReadKind::Draft { pull, angle, tolerance, flipped } => {
                // The same function an extrude's sweep is read by, so "along that line" means the
                // same direction here that it means there.
                let pull = direction(pull)?;
                Paint::Draft(Draft::new(
                    if *flipped { -pull } else { pull },
                    self.resolve(*angle).clamp(0.0, SurfaceRead::MAX_DRAFT_DEG) as f32,
                    self.resolve(*tolerance).clamp(SurfaceRead::MIN_TOLERANCE_DEG, SurfaceRead::MAX_TOLERANCE_DEG) as f32,
                ))
            }
        })
    }

    /// Every body the viewport paints this frame, by its place among the drawn bodies: the
    /// active part's reads that are shown, on bodies that are drawn, the first made where two
    /// read one body, and no more than the lighting pass's table holds.
    pub(crate) fn body_paints(&self) -> Vec<BodyPaint> {
        let drawn = self.drawn_bodies();
        let mut out: Vec<BodyPaint> = Vec::new();
        for read in self.doc.reads.iter().filter(|r| r.part == self.active_part && !r.hidden) {
            let Some(index) = drawn.iter().position(|b| *b == read.body) else { continue };
            if out.iter().any(|p| p.body == index as u32) {
                continue;
            }
            let Some(paint) = self.paint_for(read) else { continue };
            out.push(BodyPaint { body: index as u32, paint });
            if out.len() == Paint::MAX_PAINTS {
                break;
            }
        }
        out
    }

    /// Why a read paints nothing now, or `None` where it paints its body.
    pub(crate) fn read_not_painting(&self, read: &SurfaceRead) -> Option<String> {
        if read.hidden {
            return None;
        }
        if !self.part_graph().roots().contains(&read.body) {
            return Some("It reads a body that is gone, or that another block now reads. Choose another.".into());
        }
        let drawn = self.drawn_bodies();
        if !drawn.contains(&read.body) {
            return Some("Its body is hidden, so there is nothing to paint.".into());
        }
        if self.paint_for(read).is_none() {
            return Some("Its direction cannot be read: a line it follows is gone, or it is three noughts.".into());
        }
        let earlier = self
            .doc
            .reads
            .iter()
            .take_while(|r| r.id != read.id)
            .find(|r| r.part == read.part && !r.hidden && r.body == read.body);
        if let Some(first) = earlier {
            return Some(format!("{} already paints this body, and one body shows one read.", first.title()));
        }
        let painting = self.body_paints();
        let index = drawn.iter().position(|b| *b == read.body).unwrap_or(usize::MAX) as u32;
        if !painting.iter().any(|p| p.body == index) {
            return Some(format!("{} reads are already painted, which is as many as one frame holds.", Paint::MAX_PAINTS));
        }
        None
    }

    /// The legend of every curvature map being painted: its title and its scale.
    pub(crate) fn curvature_legends(&self) -> Vec<(String, CurvatureColour)> {
        let painting = self.body_paints();
        let drawn = self.drawn_bodies();
        self.doc
            .reads
            .iter()
            .filter(|r| r.part == self.active_part && !r.hidden)
            .filter_map(|r| {
                let index = drawn.iter().position(|b| *b == r.body)? as u32;
                let paint = painting.iter().find(|p| p.body == index)?;
                match (paint.paint, &r.kind) {
                    (Paint::Curvature(c), ReadKind::Curvature { .. }) => Some((r.title().to_string(), c)),
                    _ => None,
                }
            })
            .collect()
    }

    /// A read's row and panel.
    pub(crate) fn read_block(&mut self, ui: &mut egui::Ui, id: ReadId) {
        let Some(before) = self.surface_read(id).cloned() else { return };
        let mut r = before.clone();
        let selected = self.selected_block == Some(outputs::BlockRef::Read(id));
        let reads = self.body_label(before.body);
        let bodies: Vec<(NodeId, String)> = self.drawn_bodies().into_iter().map(|b| (b, self.body_label(b))).collect();
        let trouble = self.read_not_painting(&before);
        let mut eye_clicked = false;
        let mut fit = false;

        let mut state = egui::collapsing_header::CollapsingState::load_with_default_open(
            ui.ctx(),
            ui.make_persistent_id(("surface read", id.raw())),
            true,
        );
        self.open_for_reveal(&mut state, ui.ctx(), RowKey::Read(id));
        state
            .show_header(ui, |ui| {
                let icon = egui::RichText::new("\u{1f441}").color(if before.hidden {
                    ui.visuals().weak_text_color()
                } else {
                    ui.visuals().strong_text_color()
                });
                let eye = ui.add_sized(egui::vec2(18.0, ui.spacing().interact_size.y), egui::Button::new(icon).frame(false));
                if eye
                    .on_hover_text(if before.hidden { "Paint the body with this read" } else { "Light the body as usual" })
                    .clicked()
                {
                    eye_clicked = true;
                }
                let title = format!("{}  \u{2014}  {reads}", row_title(before.name.as_deref(), before.default_name()));
                let Some(row) = self.list_row(ui, RowKey::Read(id), &title, selected) else {
                    return;
                };
                if row.clicked() || row.secondary_clicked() {
                    self.select_block(outputs::BlockRef::Read(id));
                }
                row.context_menu(|ui| self.block_menu(ui, outputs::BlockRef::Read(id)));
            })
            .body(|ui| {
                ui.horizontal(|ui| {
                    row_label(ui, "Reads:");
                    egui::ComboBox::from_id_salt(("read body", id.raw())).selected_text(reads.clone()).show_ui(ui, |ui| {
                        for (body, name) in &bodies {
                            if ui.selectable_label(r.body == *body, name).clicked() {
                                r.body = *body;
                            }
                        }
                    });
                })
                .response
                .on_hover_text("The body it paints. Every other body is lit as usual.");
                match &mut r.kind {
                    ReadKind::Isophotes { direction, lines, inverted } => {
                        let (n, _) = self.count_field(
                            ui,
                            "Lines:",
                            *lines,
                            SurfaceRead::MIN_LINES..=SurfaceRead::MAX_LINES,
                            "How many lines over the half-turn from facing the direction to facing away from it, at \
                             equal steps of angle. A face that sees the direction head on carries about half of them.",
                            "",
                        );
                        *lines = n;
                        let d = *direction;
                        *direction = self.direction_controls(ui, ("isophote direction", id.raw()), "Direction:", d, None, ISOPHOTE_WORDS, &[], None);
                        ui.checkbox(inverted, "Invert").on_hover_text("Grey lines on a black surface instead of black lines on grey.");
                    }
                    ReadKind::Highlights { toward, along, lines, height, radius, inverted, .. } => {
                        let (n, _) = self.count_field(
                            ui,
                            "Lines:",
                            *lines,
                            SurfaceRead::MIN_LINES..=SurfaceRead::MAX_LINES,
                            "How many lights across the width of the body they were hung over: a flat face that wide, \
                             facing them, carries about this many lines. A curved face carries more, since its normal \
                             sweeps across the lights as well.",
                            "",
                        );
                        *lines = n;
                        let t = *toward;
                        *toward = self.direction_controls(ui, ("highlight toward", id.raw()), "Lights at:", t, None, LIGHTS_WORDS, &[], None);
                        let a = *along;
                        *along = self.direction_controls(ui, ("highlight along", id.raw()), "Running:", a, None, LIGHTS_ALONG_WORDS, &[], None);
                        let (h, _) = self.parametric_field(
                            ui,
                            "Height:",
                            *height,
                            (*radius * 0.01).max(1e-3),
                            1e-3..=1e9,
                            "How far the lights hang from the middle of the body. Nearer lights spread the lines on a \
                             curved face, further ones crowd them: a small fillet under distant lights is lines too \
                             dense to read, which shows as a darker grey. Lights nearer than the body's own surface \
                             leave what is beyond them bare.",
                        );
                        *height = h;
                        ui.horizontal(|ui| {
                            ui.checkbox(inverted, "Invert").on_hover_text("Grey lines on a black surface instead of black lines on grey.");
                            fit = ui
                                .small_button("Place over body")
                                .on_hover_text(
                                    "Hang the lights over the body as it stands now. They stay where they were hung while \
                                     you edit, so a change in the lines is a change in the surface and not in the lights.",
                                )
                                .clicked();
                        });
                    }
                    ReadKind::Curvature { measure, limit } => {
                        ui.horizontal(|ui| {
                            row_label(ui, "Measure:");
                            for m in CurvatureMeasure::ALL {
                                if ui
                                    .add(mode_button(*measure == m, m.label()))
                                    .on_hover_text(match m {
                                        CurvatureMeasure::Gaussian => "The product of the two principal curvatures, shown as its signed square root so it shares the scale: positive on a dome or a bowl, negative on a saddle, nought wherever one direction is straight.",
                                        CurvatureMeasure::Mean => "The mean of the two principal curvatures: positive where the surface bulges outward, negative where it is hollow.",
                                        CurvatureMeasure::Maximum => "The larger principal curvature: the tightest the surface bends at each point.",
                                        CurvatureMeasure::Minimum => "The smaller principal curvature: the gentlest the surface bends, negative across a saddle.",
                                    })
                                    .clicked()
                                {
                                    *measure = m;
                                }
                            }
                        });
                        let (l, _) = self.parametric_field_in(
                            ui,
                            "Scale:",
                            *limit,
                            (self.resolve(*limit).abs() * 0.02).max(1e-6),
                            1e-9..=1e6,
                            "The curvature at the ends of the colour scale, 1/mm: red at this or more, blue at its \
                             negative, green at nought. A number, so two maps on two bodies compare.",
                            " /mm",
                        );
                        *limit = l;
                        let v = self.resolve(*limit).abs();
                        if v > 0.0 {
                            ui.label(egui::RichText::new(format!("Red at a radius of {} mm or tighter", shown(1.0 / v))).small().weak());
                        }
                    }
                    ReadKind::Draft { pull, angle, tolerance, flipped } => {
                        let p = *pull;
                        *pull = self.direction_controls(ui, ("draft pull", id.raw()), "Pull:", p, None, DRAFT_WORDS, &[], None);
                        let (a, _) = self.parametric_field_in(
                            ui,
                            "Angle:",
                            *angle,
                            0.1,
                            0.0..=SurfaceRead::MAX_DRAFT_DEG,
                            "The draft a face needs, in degrees from vertical along the pull: blue where it has \
                             this or more, red where it has less, vertical or undercut.",
                            "\u{b0}",
                        );
                        *angle = a;
                        let (t, _) = self.parametric_field_in(
                            ui,
                            "Tolerance:",
                            *tolerance,
                            0.05,
                            SurfaceRead::MIN_TOLERANCE_DEG..=SurfaceRead::MAX_TOLERANCE_DEG,
                            "How far either side of the angle the boundary blurs. Wider is softer on a curved face.",
                            "\u{b0}",
                        );
                        *tolerance = t;
                        ui.checkbox(flipped, "Flip").on_hover_text("Pull the other way: the read for the other half of the mould.");
                    }
                }
                if let Some(why) = &trouble {
                    ui.label(egui::RichText::new(format!("!! {why}")).small().color(ui.visuals().warn_fg_color));
                }
            });

        if eye_clicked {
            self.toggle_read_eye(id);
            return;
        }
        if fit {
            let (c, rad) = self.body_sphere(r.body);
            if let ReadKind::Highlights { centre, radius, height, .. } = &mut r.kind {
                *centre = c;
                *radius = rad;
                if matches!(height, ParamRef::Literal(_)) {
                    *height = ParamRef::Literal(SurfaceRead::HEIGHT_PER_RADIUS * rad);
                }
            }
        }
        if r != before && self.surface_read(id).is_some() {
            let reads = self.doc.reads.iter().map(|x| if x.id == id { r.clone() } else { x.clone() }).collect();
            self.set_reads(reads, Some(id));
        }
    }

    /// A read's eye turned over, as one undo step, with the line it is the same as: its row's eye
    /// and its node's in the graph both come here.
    pub(crate) fn toggle_read_eye(&mut self, id: ReadId) {
        let Some(read) = self.surface_read(id).cloned() else { return };
        let hide = !read.hidden;
        let verb = match read.kind {
            ReadKind::Isophotes { .. } => "isophotes",
            ReadKind::Highlights { .. } => "highlights",
            ReadKind::Curvature { .. } => "curvature",
            ReadKind::Draft { .. } => "draft",
        };
        self.echo_line(format!("{verb} block={} hidden={hide}", quoted(read.title())));
        self.edit_read(id, false, |k| k.hidden = hide);
    }

    /// Deletes a read, undoably. Its body is not touched.
    pub(crate) fn delete_read(&mut self, id: ReadId) {
        let Some(title) = self.surface_read(id).map(|r| r.title().to_string()) else { return };
        let mut reads = self.doc.reads.clone();
        reads.retain(|r| r.id != id);
        self.set_reads(reads, None);
        self.say(format!("Deleted {title}"));
    }

    pub(crate) fn rename_read(&mut self, id: ReadId, text: &str) {
        let name = (!text.trim().is_empty()).then(|| text.trim().to_string());
        self.edit_read(id, false, |r| r.name = name);
    }

    /// The read's given name, for a rename box to start from.
    pub(crate) fn read_given_name(&self, id: ReadId) -> String {
        self.surface_read(id).and_then(|r| r.name.clone()).unwrap_or_default()
    }

    /// The body a read paints, for its row to sit under.
    pub(crate) fn read_body(&self, id: ReadId) -> Option<NodeId> {
        self.surface_read(id).map(|r| r.body)
    }
}

/// Each number a read takes that may be a variable, with the word its panel gives it: what the
/// graph calls the row a variable feeds. A direction typed as three numbers is three slots; one
/// taken from a curve has none.
pub(crate) fn read_slots(read: &SurfaceRead) -> Vec<(&'static str, ParamRef)> {
    fn typed(out: &mut Vec<(&'static str, ParamRef)>, sweep: &Sweep, names: [&'static str; 3]) {
        if let Sweep::Toward { xyz } = sweep {
            out.extend(names.into_iter().zip(xyz.iter().copied()));
        }
    }
    let mut out = Vec::new();
    match &read.kind {
        ReadKind::Isophotes { direction, lines, .. } => {
            typed(&mut out, direction, ["Direction X", "Direction Y", "Direction Z"]);
            out.push(("Lines", *lines));
        }
        ReadKind::Highlights { toward, along, lines, height, .. } => {
            typed(&mut out, toward, ["Lights at X", "Lights at Y", "Lights at Z"]);
            typed(&mut out, along, ["Running X", "Running Y", "Running Z"]);
            out.push(("Lines", *lines));
            out.push(("Height", *height));
        }
        ReadKind::Curvature { limit, .. } => out.push(("Scale", *limit)),
        ReadKind::Draft { pull, angle, tolerance, .. } => {
            typed(&mut out, pull, ["Pull X", "Pull Y", "Pull Z"]);
            out.push(("Angle", *angle));
            out.push(("Tolerance", *tolerance));
        }
    }
    out
}

/// An on-or-off key, `1`/`0`, `true`/`false`, `on`/`off` or `yes`/`no`; `None` when not said.
fn switch_value(verb: &str, word: &str, args: &Args) -> Result<Option<bool>, String> {
    let Some(value) = args.get(word) else { return Ok(None) };
    let on = match value {
        Value::Bool(b) => Some(*b),
        Value::Int(n) => Some(*n != 0),
        Value::Float(f) => Some(*f != 0.0),
        Value::Str(s) => match s.to_ascii_lowercase().as_str() {
            "on" | "yes" | "true" => Some(true),
            "off" | "no" | "false" => Some(false),
            _ => None,
        },
        _ => None,
    };
    on.map(Some).ok_or_else(|| format!("`{verb} {word}=` wants 1 or 0, not {}", value.text()))
}

/// `x`, `y` or `z` as that axis, or three numbers `a,b,c`.
fn axis_or_triple(value: &Value) -> Option<[f64; 3]> {
    if let Value::Vec3(v) = value {
        return Some(*v);
    }
    let text = value.text();
    match text.trim().to_ascii_lowercase().as_str() {
        "x" => return Some([1.0, 0.0, 0.0]),
        "y" => return Some([0.0, 1.0, 0.0]),
        "z" => return Some([0.0, 0.0, 1.0]),
        _ => {}
    }
    let parts: Vec<f64> = text.split(',').map(|p| p.trim().parse::<f64>().ok()).collect::<Option<_>>()?;
    <[f64; 3]>::try_from(parts).ok()
}

/// A number as the panel says it: four significant figures, no trailing noise.
fn shown(x: f64) -> String {
    if x == 0.0 || !x.is_finite() {
        return format!("{x}");
    }
    let digits = (3 - x.abs().log10().floor() as i32).max(0) as usize;
    let text = format!("{x:.digits$}");
    if text.contains('.') { text.trim_end_matches('0').trim_end_matches('.').to_string() } else { text }
}

/// Draws a legend for each curvature map being painted, in the viewport's lower left: the scale
/// as a bar of the very colours the lighting pass paints, its ends and its middle labelled, and
/// the map's name above it. Several stack upward.
pub(crate) fn draw_curvature_legends(painter: &egui::Painter, rect: egui::Rect, legends: &[(String, CurvatureColour)]) {
    let (width, height, gap) = (180.0_f32, 10.0_f32, 46.0_f32);
    let font = egui::FontId::proportional(11.0);
    let text = egui::Color32::from_gray(220);
    for (i, (title, colour)) in legends.iter().enumerate() {
        let left = rect.left() + 14.0;
        let bottom = rect.bottom() - 18.0 - gap * i as f32;
        let bar = egui::Rect::from_min_size(egui::pos2(left, bottom - height), egui::vec2(width, height));
        painter.rect_filled(bar.expand(3.0), 3.0, egui::Color32::from_black_alpha(140));
        let steps = 60;
        for s in 0..steps {
            let t = (s as f64 + 0.5) / steps as f64 * 2.0 - 1.0;
            let c = colour.colour(t * colour.limit);
            let x0 = bar.left() + width * s as f32 / steps as f32;
            let x1 = bar.left() + width * (s + 1) as f32 / steps as f32;
            let to = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
            painter.rect_filled(
                egui::Rect::from_min_max(egui::pos2(x0, bar.top()), egui::pos2(x1 + 0.5, bar.bottom())),
                0.0,
                egui::Color32::from_rgb(to(c[0]), to(c[1]), to(c[2])),
            );
        }
        let limit = shown(colour.limit);
        for (at, label) in [(0.0, format!("\u{2212}{limit}")), (0.5, "0".to_string()), (1.0, format!("{limit} /mm"))] {
            let align = if at == 0.0 { egui::Align2::LEFT_TOP } else if at == 1.0 { egui::Align2::RIGHT_TOP } else { egui::Align2::CENTER_TOP };
            painter.text(egui::pos2(bar.left() + width * at, bar.bottom() + 3.0), align, label, font.clone(), text);
        }
        painter.text(
            egui::pos2(bar.left(), bar.top() - 4.0),
            egui::Align2::LEFT_BOTTOM,
            format!("{title} \u{2014} {}", colour.measure.label()),
            font.clone(),
            text,
        );
    }
}

use crate::image_export::quoted;

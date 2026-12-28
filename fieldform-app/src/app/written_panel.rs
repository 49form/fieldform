// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026 49form
//! The Expression block in the application: its verb, its panel and its verify action
//! (backlog item 40, the expression field spec §3.2, §5.1, §9, §10).

use crate::*;
use fieldform_scene::{Frame, Function, Node, ParamId, Written, WrittenClaim, WrittenDivisor};

/// What verify measured for a block, and when.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct WrittenVerdict {
    /// How far the field claimed more room than there was, in millimetres: nought is the
    /// contract kept, anything above it is holes in the traced picture.
    pub(crate) overstatement: f64,
    /// How far the gradient's length strayed from one, where it was measured.
    pub(crate) deviation: f64,
    /// Points of the region at which the text had no value.
    pub(crate) missing: usize,
    pub(crate) probes: usize,
    /// Of `outside` points off the surface, how many read flat: the reading, its divisor put
    /// back, changing by under [`FLAT_RATE`] a millimetre (backlog item 171).
    pub(crate) flat: usize,
    pub(crate) outside: usize,
    /// The divisor that would have kept the contract, where the one in use does not.
    pub(crate) suggested: Option<f64>,
    /// What the value is divided by now, and whether the block measured it.
    pub(crate) divisor: f64,
    pub(crate) measured: bool,
    /// The steepest the text itself rises over its region, a millimetre, and where in the
    /// block's frame: what a measured divisor is taken from.
    pub(crate) steepest: Option<(f64, [f64; 3])>,
    /// A place in the block's frame where the text's value jumps, where the measurement met
    /// one: left out of a measured divisor, since no divisor covers a jump.
    pub(crate) jump: Option<[f64; 3]>,
    /// How much of the distance the field reads just off its own surface: the middle of the
    /// places measured, and the tenth of them that read least. `None` where no surface was
    /// found in the region. See [`SHORT_RATE`].
    pub(crate) surface_rate: Option<(f64, f64)>,
    pub(crate) when: String,
}

/// **The rate under which a reading is flat**, a millimetre a millimetre with the divisor put
/// back. The soft shadow reads `12 · d / t` along its ray, so a reading growing at a twelfth of
/// the distance still lights a face fully; under a tenth, it starts to shade where nothing is.
pub(crate) const FLAT_RATE: f64 = 0.1;

/// **The share of the distance a written field reads at its surface, under which Verify and
/// `check` say so.** A field that never overstates keeps its contract and can still be a poor
/// distance: divided by its steepest slope it reads short wherever it is less steep, which for
/// a solid of flat faces and a few steep flanks is nearly all of its surface. Everything that
/// takes the reading for millimetres is then out by that much -- a blend's radius, an offset,
/// a shell's wall -- and a ray takes as many times the steps. Two sculptures were written so,
/// each a third of the distance, and every check there was passed them.
pub(crate) const SHORT_RATE: f64 = 0.9;

/// The cosine of the angle a surface's normal may turn in the reach its reading is taken over
/// and still be read as smooth: ten degrees. See [`surface_rate`].
const SMOOTH_COSINE: f64 = 0.985;

/// The share of the region outside the surface, over which Verify reports a flat reading.
const FLAT_SHARE: f64 = 0.05;

/// What a flat reading costs and what to do about it, on hover.
const FLAT_HELP: &str = "Off the surface the reading stops growing. That is still a bound, but the occlusion and the soft \
     shadow read the field off every face and take a reading that stops growing for material close by, so the part is \
     drawn dark. Take the most of it and the distance to a simpler shape that encloses the surface, which grows.";

impl WrittenVerdict {
    /// What to say of a field that reads short of the distance at its surface, where it does:
    /// how short, and what that does to whatever is built on it. The one wording, for Verify
    /// and for `check`.
    pub(crate) fn short_note(&self) -> Option<String> {
        let (middle, least) = self.surface_rate?;
        (middle < SHORT_RATE).then(|| {
            format!(
                "reads {middle:.2} of the distance at its surface ({least:.2} over the tenth of it that reads least): \
                 a blend's radius, an offset or a shell's wall on it comes out about {:.1} times what is typed, and a ray \
                 takes as many times the steps. A divisor has to cover the formula's steepest slope, so the field reads \
                 short wherever it is less steep: write it to rise a millimetre a millimetre where its surface is{}{}",
                1.0 / middle.max(1e-6),
                self.steepest
                    .map(|(slope, at)| format!(
                        ". It is steepest, {slope:.2} a millimetre, at ({:.0}, {:.0}, {:.0}) in its frame",
                        at[0], at[1], at[2]
                    ))
                    .unwrap_or_default(),
                // A typed divisor well over what the text needs is the whole of it, and the
                // block's own measurement is the cure.
                match self.steepest {
                    Some((slope, _)) if !self.measured && fieldform_field::divisor_for_slope(Some(slope)) < self.divisor * 0.95 => format!(
                        "; measured, its divisor would be {:.2} where {:.2} is typed (`divisor=measured`)",
                        fieldform_field::divisor_for_slope(Some(slope)),
                        self.divisor
                    ),
                    _ => String::new(),
                }
            )
        })
    }

    /// What to say of a text whose value jumps, where the measurement met a jump.
    pub(crate) fn jump_note(&self) -> Option<String> {
        let at = self.jump?;
        Some(format!(
            "its value jumps at ({:.0}, {:.0}, {:.0}) in its frame, which no divisor covers and a measured one leaves out: \
             harmless away from its surface, and where it jumps at its surface a ray steps through",
            at[0], at[1], at[2]
        ))
    }

    /// The share of the region outside the surface that reads flat, in per cent, where it is
    /// over [`FLAT_SHARE`].
    pub(crate) fn flat_share(&self) -> Option<f64> {
        (self.outside > 0 && self.flat as f64 > FLAT_SHARE * self.outside as f64)
            .then(|| 100.0 * self.flat as f64 / self.outside as f64)
    }
}

/// The sentence a person needs before they paste (the expression field spec §5.1).
pub(crate) const WRITTEN_HELP: &str = "Expressions here are v1. Angles are in degrees, not radians. There is no vector type \
and no p — write coordinates as x, y, z. There are no conditionals; use min, max, clamp and \
sign. SDF code copied from published sources will not work as written — and the parts that do \
parse may draw the wrong shape rather than failing. Rewrite it rather than pasting it.";

/// The width Tidy lays a formula out to, in characters.
const TIDY_WIDTH: usize = 60;

/// The text being typed into an Expression block's editor, and the block's accepted text it was
/// started from -- so a draft nobody has typed into follows the block when its text changes
/// from elsewhere (an undo, a console line, a rename), and one somebody has typed into is kept.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct FormulaDraft {
    pub(crate) text: String,
    pub(crate) base: String,
}

impl FormulaDraft {
    pub(crate) fn of(accepted: &str) -> Self {
        Self { text: accepted.to_string(), base: accepted.to_string() }
    }

    /// Takes the block's text `accepted` when it has changed under a draft nobody has typed into.
    pub(crate) fn follow(&mut self, accepted: &str) {
        if self.base != accepted {
            if !self.edited() {
                self.text = accepted.to_string();
            }
            self.base = accepted.to_string();
        }
    }

    /// Whether the draft says something other than the block's text. Space at either end is not
    /// something: the block keeps its text trimmed.
    pub(crate) fn edited(&self) -> bool {
        self.text.trim() != self.base.trim()
    }
}

/// The text an Expression block starts with: a sphere, written in the distance idiom.
pub(crate) fn default_text(radius: f64) -> String {
    format!("sqrt(x*x + y*y + z*z) - {radius}")
}

/// Whether a pasted text carries a float within a hair of π, 2π or π/2 -- radian code the
/// `pi` rule cannot catch, since nobody typed the word.
pub(crate) fn looks_like_radians(text: &str) -> bool {
    let mut number = String::new();
    let mut found = false;
    for c in text.chars().chain(std::iter::once(' ')) {
        if c.is_ascii_digit() || c == '.' {
            number.push(c);
            continue;
        }
        if let Ok(v) = number.parse::<f64>() {
            for known in [std::f64::consts::PI, std::f64::consts::TAU, std::f64::consts::FRAC_PI_2] {
                if (v - known).abs() < 0.002 {
                    found = true;
                }
            }
        }
        number.clear();
    }
    found
}

impl App {
    /// `expression [text="…"] [size=] [divisor=] [claim=distance|bound] [origin=] [axis=] ['name']`:
    /// an Expression block, selected. With no keys it is a written sphere.
    pub(crate) fn expression_command(&mut self, args: &Args) {
        let radius = DEFAULT_BODY_MM * 0.5;
        let names = |name: &str| self.doc.parameter_named(name);
        let text = match Written::parse(&default_text(radius), &names) {
            Ok(text) => text,
            Err(e) => {
                self.warn(format!("the default expression did not parse: {e}"));
                return;
            }
        };
        let side = ParamRef::Literal(DEFAULT_BODY_MM * 1.2);
        let node = Node::Expression {
            text,
            frame: Frame::default(),
            size: [side, side, side],
            divisor: WrittenDivisor::Measured,
            claim: WrittenClaim::LowerBound,
        };
        let node = match console_keys::expression_with_keys(node, "expression", args, &|t| self.lookup(t)) {
            Ok(node) => node,
            Err(why) => {
                self.warn(why);
                return;
            }
        };
        let mut graph = self.part_graph().clone();
        let id = graph.add(node);
        self.set_part_graph(graph);
        self.select_body(Some(id));
        self.next.boolean_b = Some(id);
        if self.next.boolean_a.is_none() || self.next.boolean_a == Some(id) {
            self.next.boolean_a = self.doc.listed_bodies(self.part_graph()).into_iter().find(|b| *b != id);
        }
        self.mark_changed();
        self.view.mode = ViewMode::Field;
        self.rebuild_render_resources();
        self.say("Added a written field: edit its text in the panel; its divisor is measured unless one is typed, and Verify measures what it claims");
    }

    /// The Expression block's panel: the text, the help a person needs before they paste, the
    /// region and its frame, the divisor and the claim, and verify's readout.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn expression_controls(
        &mut self,
        ui: &mut egui::Ui,
        id: NodeId,
        text: Written,
        frame: Frame,
        size: [ParamRef; 3],
        divisor: WrittenDivisor,
        claim: WrittenClaim,
    ) {
        ui.label("A field written as arithmetic over x, y, z in its frame, cut to its region.");
        ui.collapsing("Before you paste", |ui| {
            ui.label(egui::RichText::new(WRITTEN_HELP).small());
            ui.separator();
            ui.label(egui::RichText::new("Functions, angles in degrees:").small().strong());
            for f in Function::ALL {
                ui.label(egui::RichText::new(format!("{} — {}", f.name(), f.describes())).small().weak());
            }
        });
        ui.separator();

        // The text: typed into a draft over as many lines as it takes, applied by Ctrl+Enter or
        // Apply, the document unchanged until the text is accepted (§9, backlog item 170). The
        // draft is the application's; the node holds the last accepted text.
        let window_open = self.written.windows.contains(&id);
        let mut toggle_window = false;
        let mut tidy = false;
        ui.horizontal(|ui| {
            row_label(ui, "Text:");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                toggle_window = ui
                    .selectable_label(window_open, "\u{2922} Window")
                    .on_hover_text("Opens the formula in a window of its own, larger and unwrapped, beside the viewport.")
                    .clicked();
                tidy = ui
                    .small_button("Tidy")
                    .on_hover_text("Lays the formula out over lines at its loosest operators, one argument a line in a long call. Changes nothing it means; Apply to keep it.")
                    .clicked();
            });
        });
        if toggle_window {
            if window_open {
                self.written.windows.remove(&id);
            } else {
                self.written.windows.insert(id);
            }
        }
        if tidy {
            self.tidy_formula(id, text.source());
        }
        let edited = self.formula_editor_for(ui, id, &text, "panel", true);
        let new_text = match edited {
            Some(parsed) => {
                self.written.verdicts.remove(&id);
                parsed
            }
            None => text.clone(),
        };

        ui.separator();
        let new_frame = self.frame_controls(ui, id, "Axis:", frame, None);
        ui.separator();
        let mut new_size = size;
        for (axis, slot) in ["X:", "Y:", "Z:"].iter().zip(new_size.iter_mut()) {
            let (v, _) = self.parametric_field(ui, axis, *slot, 0.5, POSITIVE_MM, "The region's full extent along this axis of the frame.");
            *slot = v;
        }
        ui.separator();
        // The divisor: measured by the block unless somebody types one. What it is now is
        // shown either way, since it is the number everything built on the field reads by.
        let now = fieldform_field::written_divisor_of(&self.doc, &text, &size, &divisor);
        let mut new_divisor = divisor;
        ui.horizontal(|ui| {
            row_label(ui, "Divisor:");
            let mut measured = divisor == WrittenDivisor::Measured;
            let changed = ui
                .checkbox(&mut measured, "Measured")
                .on_hover_text(
                    "The value is divided by the steepest the text rises over its region, so it never claims more room \
                     than there is. Measured whenever the text, a number it reads or the region changes; untick to type \
                     one. A measurement, not a proof: Verify still checks the claim.",
                )
                .changed();
            if changed {
                new_divisor = if measured {
                    WrittenDivisor::Measured
                } else {
                    // Starts from what was measured, to four figures: a number to adjust.
                    let k = now.filter(|k| k.is_finite() && *k > 0.0).unwrap_or(1.0);
                    let figures = 10f64.powi(3 - k.abs().log10().floor() as i32);
                    WrittenDivisor::Typed(ParamRef::Literal((k * figures).round() / figures))
                };
            }
            if measured && let Some(k) = now {
                ui.label(egui::RichText::new(format!("{k:.3}")).monospace());
            }
        });
        if let (WrittenDivisor::Typed(typed), WrittenDivisor::Typed(_)) = (divisor, new_divisor) {
            let (typed, _) = self.parametric_field_in(
                ui,
                "k:",
                typed,
                0.1,
                0.001..=1.0e6,
                "k: how fast the text's value can change per millimetre, at most. The value is divided by it so it never claims more room than there is. One for a field written as a distance.",
                "",
            );
            new_divisor = WrittenDivisor::Typed(typed);
        }
        let mut new_claim = claim;
        ui.horizontal(|ui| {
            row_label(ui, "Claim:");
            egui::ComboBox::from_id_salt(("written claim", id.raw()))
                .selected_text(match new_claim { WrittenClaim::Distance => "Distance", WrittenClaim::LowerBound => "Lower bound" })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut new_claim, WrittenClaim::LowerBound, "Lower bound").on_hover_text("Safe: booleans are exact, tracing is safe, and a blend against it says it is approximate.");
                    ui.selectable_value(&mut new_claim, WrittenClaim::Distance, "Distance").on_hover_text("The value is the distance: an exact fillet radius. Verify checks it.");
                });
        });

        if new_text != text || new_frame != frame || new_size != size || new_divisor != divisor || new_claim != claim {
            self.replace_node(
                id,
                Node::Expression { text: new_text, frame: new_frame, size: new_size, divisor: new_divisor, claim: new_claim },
            );
            if new_size != size || new_divisor != divisor || new_claim != claim {
                self.written.verdicts.remove(&id);
            }
        }

        ui.separator();
        ui.horizontal(|ui| {
            if ui.button("Verify").on_hover_text("Samples the region and measures what the field claims: whether it ever overstates the distance, how far its gradient is from unit, and where the text has no value.").clicked() {
                self.verify_written(id);
            }
            match self.written.verdicts.get(&id) {
                None => {
                    ui.label(egui::RichText::new("Unverified").small().weak());
                }
                Some(v) => {
                    let over = if v.overstatement > 1e-9 {
                        egui::RichText::new(format!("overstates by {:.3} mm", v.overstatement)).small().color(ui.visuals().error_fg_color)
                    } else {
                        egui::RichText::new("never overstates").small()
                    };
                    ui.label(over);
                    ui.label(egui::RichText::new(format!("gradient off unit by {:.3}", v.deviation)).small());
                    if v.missing > 0 {
                        ui.label(egui::RichText::new(format!("{} of {} points have no value", v.missing, v.probes)).small().color(ui.visuals().warn_fg_color));
                    }
                    if let Some(share) = v.flat_share() {
                        ui.label(egui::RichText::new(format!("reads flat at {share:.0}% of the region outside it")).small().color(ui.visuals().warn_fg_color))
                            .on_hover_text(FLAT_HELP);
                    }
                    ui.label(egui::RichText::new(&v.when).small().weak());
                }
            }
        });
        if let Some(v) = self.written.verdicts.get(&id)
            && let Some(k) = v.suggested
        {
            let now = v.divisor;
            let how = if v.measured { "Measured, the divisor missed a steep place: typed," } else { "Measured, or typed," };
            ui.label(
                egui::RichText::new(format!("{how} a divisor of {k:.3} would keep the contract (now {now:.3}).")).small().color(ui.visuals().warn_fg_color),
            );
        }
    }

    /// The formula's editor and, under it, what a person needs to know about the draft in it --
    /// [`Self::formula_text`] then [`Self::formula_status`]. `Some` with the parsed text when it
    /// was applied this frame.
    fn formula_editor_for(&mut self, ui: &mut egui::Ui, id: NodeId, text: &Written, place: &'static str, wrap: bool) -> Option<Written> {
        let apply = self.formula_text(ui, id, text, place, wrap, 0.0);
        self.formula_status(ui, id, apply)
    }

    /// The editor for block `id`'s draft, `place` telling the panel's from the window's. A draft
    /// is made from the block's text the first time, and follows it while nobody has typed into
    /// it. Whether Ctrl+Enter was pressed in it.
    fn formula_text(&mut self, ui: &mut egui::Ui, id: NodeId, text: &Written, place: &'static str, wrap: bool, min_height: f32) -> bool {
        let accepted = text.source();
        let draft = self.written.drafts.entry(id).or_insert_with(|| FormulaDraft::of(accepted));
        draft.follow(accepted);
        let lines = draft.text.split('\n').count();
        let rows = if wrap { lines.clamp(2, 12) } else { lines.clamp(12, 40) };
        let doc = &self.doc;
        let names = |name: &str| doc.parameter_named(name);
        let output = formula_editor::formula_editor(ui, egui::Id::new(("formula", id.raw(), place)), &mut draft.text, &names, wrap, rows, min_height);
        if output.response.has_focus()
            && ui.input(|i| i.events.iter().any(|e| matches!(e, egui::Event::Paste(t) if looks_like_radians(t))))
        {
            self.written.notices.insert(
                id,
                "That paste carries a number near π: angles here are in degrees, so a radian formula draws the wrong shape.".to_string(),
            );
        }
        output.apply
    }

    /// Under the editor: the paste notice, where the draft's parse stops (line and column, as a
    /// person counts them), and for a draft that says something other than the block's text,
    /// that it is not applied, with Apply and Revert. `Some` with the parsed text when it was
    /// applied this frame, by Apply or by `apply` (Ctrl+Enter); a draft that does not parse is
    /// never applied.
    fn formula_status(&mut self, ui: &mut egui::Ui, id: NodeId, mut apply: bool) -> Option<Written> {
        if let Some(notice) = self.written.notices.get(&id).cloned() {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new(notice).small().color(ui.visuals().warn_fg_color));
                if ui.small_button("Dismiss").clicked() {
                    self.written.notices.remove(&id);
                }
            });
        }
        let doc = &self.doc;
        let names = |name: &str| doc.parameter_named(name);
        let draft = self.written.drafts.get_mut(&id)?;
        let error = formula_editor::parse_error(&draft.text, &names);
        if let Some((from, _, message)) = &error {
            let (line, column) = formula_editor::line_and_column(&draft.text, *from);
            ui.label(egui::RichText::new(format!("line {line}, column {column}: {message}")).small().color(ui.visuals().error_fg_color));
        }
        let mut revert = false;
        if draft.edited() {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Not applied").small().color(ui.visuals().warn_fg_color));
                apply |= ui
                    .add_enabled(error.is_none(), egui::Button::new("Apply").small())
                    .on_hover_text("Makes this the block's formula: Ctrl+Enter in the text does the same.")
                    .on_disabled_hover_text("The formula has a mistake in it: the line above says where.")
                    .clicked();
                revert = ui.small_button("Revert").on_hover_text("Puts back the block's formula as it is.").clicked();
            });
            ui.label(egui::RichText::new("Enter starts a line; Ctrl+Enter applies.").small().weak());
        } else {
            apply = false;
        }
        if revert {
            draft.text = draft.base.clone();
            return None;
        }
        if !apply || error.is_some() {
            return None;
        }
        let parsed = Written::parse(&draft.text, &names).ok()?;
        draft.text = parsed.source().to_string();
        draft.base = draft.text.clone();
        Some(parsed)
    }

    /// Tidy: the draft laid out over lines by `Written::tidied`, not yet applied. A draft that
    /// does not parse cannot be laid out, and the console says why.
    fn tidy_formula(&mut self, id: NodeId, accepted: &str) {
        let draft = self.written.drafts.entry(id).or_insert_with(|| FormulaDraft::of(accepted));
        let doc = &self.doc;
        let refused = match Written::parse(&draft.text, &|n| doc.parameter_named(n)) {
            Ok(parsed) => {
                let name = |p: ParamId| doc.parameters.values().find(|q| q.id == p).map(|q| q.name.clone()).unwrap_or_default();
                if let Some(laid) = parsed.tidied(&name, TIDY_WIDTH) {
                    draft.text = laid;
                }
                None
            }
            Err(e) => Some(e),
        };
        if let Some(e) = refused {
            self.warn(format!("Tidy lays out a formula that parses, and this one stops: {e}"));
        }
    }

    /// The formulas opened in windows of their own (backlog item 170): each larger than the
    /// panel's and unwrapped, scrolled both ways, with Tidy, Apply and Revert, editing the same
    /// draft the panel edits. Drawn every frame, whether or not the block's panel is, and closed
    /// with its block.
    pub(crate) fn formula_windows(&mut self, ctx: &egui::Context) {
        let open: Vec<NodeId> = self.written.windows.iter().copied().collect();
        for id in open {
            let Some(Node::Expression { text, frame, size, divisor, claim }) = self.part_graph().node(id).cloned() else {
                self.written.windows.remove(&id);
                continue;
            };
            let title = format!("{} \u{2014} formula", self.body_label(id));
            let mut keep = true;
            let mut applied = None;
            let mut tidy = false;
            // Opened beside the viewport, not over the panel it was opened from.
            let at = self.layout.clear.map_or(egui::pos2(380.0, 80.0), |r| r.left_top() + egui::vec2(16.0, 16.0));
            egui::Window::new(title)
                .id(egui::Id::new(("formula window", id.raw())))
                .open(&mut keep)
                .collapsible(false)
                .default_pos(at)
                .constrain_to(crate::app::dock::below_menu(ctx.content_rect()))
                .default_size([560.0, 360.0])
                .resizable(true)
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        tidy = ui.small_button("Tidy").on_hover_text("Lays the formula out over lines. Apply to keep it.").clicked();
                        ui.label(egui::RichText::new("x, y, z in the block's frame; angles in degrees").small().weak());
                    });
                    // The editor fills the window above its status lines, scrolled both ways.
                    let status_room = ui.spacing().interact_size.y * 3.0;
                    let room = (ui.available_height() - status_room).max(80.0);
                    let mut pressed = false;
                    egui::ScrollArea::both()
                        .auto_shrink([false, false])
                        .max_height(room)
                        .show(ui, |ui| pressed = self.formula_text(ui, id, &text, "window", false, room - 4.0));
                    applied = self.formula_status(ui, id, pressed);
                });
            if tidy {
                self.tidy_formula(id, text.source());
            }
            if let Some(parsed) = applied {
                self.written.verdicts.remove(&id);
                self.replace_node(id, Node::Expression { text: parsed, frame, size, divisor, claim });
            }
            if !keep {
                self.written.windows.remove(&id);
            }
        }
    }

    /// `verify target=<block>`: Verify for an Expression block, from the console (backlog item 40).
    /// The panel's button and this line run the same measurement and say the same thing.
    pub(crate) fn verify_written_from_console(&mut self, args: &Args) {
        let lookup = |t: &str| self.lookup(t);
        let target = match console_keys::operand_named("verify", "target", args, &lookup) {
            Ok(target) => target.and_then(|o| o.source()),
            Err(why) => {
                self.warn(why);
                return;
            }
        };
        match target {
            Some(id) if matches!(self.part_graph().node(id), Some(Node::Expression { .. })) => self.verify_written(id),
            Some(id) => self.warn(format!(
                "`verify target=` names an Expression block, and {} is not one -- bare `verify` checks the part",
                self.body_label(id)
            )),
            None => self.warn("`verify target=` names the Expression block to sample"),
        }
    }

    /// Verify (§3.2): the block compiled alone, its region sampled, and the three measurements
    /// the design names taken with the checks that already exist ([`measure_written`]).
    pub(crate) fn verify_written(&mut self, id: NodeId) {
        let graph = self.part_graph().clone();
        let measured = match measure_written(&self.doc, &graph, id) {
            Ok(Some(measured)) => measured,
            Ok(None) => return,
            Err(why) => {
                self.warn(why);
                return;
            }
        };
        let when = image_export::now_tokens();
        let flat = measured.flat_share().map(|s| format!("; reads flat at {s:.0}% of the region outside it, which the occlusion and the shadow draw dark")).unwrap_or_default();
        let short = measured.short_note().map(|note| format!("; {note}")).unwrap_or_default();
        let jump = measured.jump_note().map(|note| format!("; {note}")).unwrap_or_default();
        let WrittenVerdict { overstatement, deviation, missing, probes, suggested, divisor, measured: by_block, .. } = measured;
        self.written.verdicts.insert(id, WrittenVerdict { when: format!("{} {}", when.0, when.1), ..measured });
        let name = self.derived_label(id);
        if overstatement > 1e-9 {
            let cure = match (by_block, suggested) {
                (true, Some(k)) => format!(" Its divisor is measured, {divisor:.3}, and the measurement missed a steep place: a typed divisor of {k:.3} would keep the contract."),
                (false, Some(k)) => format!(" A divisor of {k:.3} would keep the contract, and `divisor=measured` has the block measure its own."),
                (_, None) => String::new(),
            };
            self.warn(format!("{name} overstates the distance by {overstatement:.3} mm: a ray following it walks through the surface.{cure}"));
        } else {
            let how = if by_block { "measured" } else { "typed" };
            self.say(format!("{name}: never overstates; divisor {divisor:.3}, {how}; gradient off unit by {deviation:.3}; {missing} of {probes} points have no value{flat}{short}{jump}"));
        }
    }
}

/// Verify's measurement of Expression block `id` in `graph`, apart from the application: the
/// block compiled alone, 4000 points scattered through its region, and the overstatement, the
/// gradient's departure from one and the points with no value read off them. `Ok(None)` when
/// `id` is not an Expression block. **The one measurement**, so a test that verifies a bundled
/// extension reads exactly what the panel's Verify reads.
pub(crate) fn measure_written(doc: &Document, graph: &Graph, id: NodeId) -> Result<Option<WrittenVerdict>, String> {
    let Some(node @ Node::Expression { .. }) = graph.node(id).cloned() else { return Ok(None) };
    let Node::Expression { divisor, .. } = &node else { return Ok(None) };
    let by_block = *divisor == WrittenDivisor::Measured;
    let alone = expect::graph_of(graph, id);
    let Some((lo, hi)) = fieldform_field::part_extent(doc, &alone).as_box() else {
        return Err("the written field has no region to sample".to_string());
    };
    let field = fieldform_field::GraphField::compile_graph(doc, &alone, MEASURE_TOLERANCE_MM)
        .map_err(|e| format!("the written field cannot be measured: {e}"))?;
    // Scattered through the region, off every lattice.
    let span = hi - lo;
    let probes: Vec<Point3<f64>> = (0..4000)
        .map(|i| {
            let t = i as f64 + 0.37;
            let u = |a: f64| 0.5 + 0.5 * (t * a).sin();
            Point3::new(lo.x + span.x * u(0.618), lo.y + span.y * u(0.271), lo.z + span.z * u(0.173))
        })
        .collect();
    use fieldform_field::ScalarField as _;
    let readings: Vec<f64> = probes.iter().map(|p| field.distance(*p)).collect();
    let missing = readings.iter().filter(|d| **d > 1e100).count();
    let outside: Vec<Point3<f64>> = probes.iter().zip(&readings).filter(|(_, d)| **d > 0.0 && **d < 1e100).map(|(p, _)| *p).collect();
    let step = (span.x.max(span.y).max(span.z) * 0.002).max(1e-4);
    let overstatement = fieldform_field::overstatement(&field, &outside, &fieldform_field::probe_directions(), step, 1.2);
    // Away from the surface and the region's own faces, where a gradient is defined.
    let inner: Vec<Point3<f64>> = probes
        .iter()
        .zip(&readings)
        .filter(|(p, d)| d.abs() > step * 4.0 && **d < 1e100 && (lo.x + step * 4.0..hi.x - step * 4.0).contains(&p.x) && (lo.y + step * 4.0..hi.y - step * 4.0).contains(&p.y) && (lo.z + step * 4.0..hi.z - step * 4.0).contains(&p.z))
        .map(|(p, _)| *p)
        .collect();
    let deviation = fieldform_field::gradient_deviation(&field, &inner, step * 0.5);
    let k_now = fieldform_field::written_divisor(doc, &node).unwrap_or(0.0);
    // What the divisor has to cover is the steepest the text rises anywhere in its region,
    // and that is the block's own measurement whether or not the block is using it. Suggested
    // where the divisor in use falls short of it, and where the field overstates all the same
    // -- a steep place the measurement stood between -- with the rate the probes met there:
    // the value is already over `k`, so the rate it reaches times `k` is what `k` should be.
    let found = fieldform_field::written_steepest(doc, &node);
    let steepest = found.and_then(|f| f.slope);
    let jump = found.and_then(|f| f.jump);
    let covers = fieldform_field::divisor_for_slope(steepest.map(|(slope, _)| slope));
    let suggested = (overstatement > 1e-9 || covers > k_now * (1.0 + fieldform_field::UNIT_SLOPE))
        .then(|| if overstatement > 1e-9 { covers.max(k_now * (1.0 + deviation)) } else { covers });
    // Where it reads flat off its surface. A bound that never overstates can still stop growing
    // -- a cap does -- and the occlusion and the soft shadow, which read the field off every
    // surface with the divisor put back, take a reading that stops growing for material close
    // by: a capped cyclide drew black (item 171). Measured where the gradient is, outside.
    let off: Vec<Point3<f64>> = inner.iter().copied().filter(|p| field.distance(*p) > 0.0).collect();
    let h = step * 0.5;
    let flat = off
        .iter()
        .filter(|p| {
            let d = |o: Vector3<f64>| field.distance(**p + o);
            let grad = Vector3::new(
                d(Vector3::x() * h) - d(-Vector3::x() * h),
                d(Vector3::y() * h) - d(-Vector3::y() * h),
                d(Vector3::z() * h) - d(-Vector3::z() * h),
            ) / (2.0 * h);
            grad.norm() * k_now < FLAT_RATE
        })
        .count();
    let surface_rate = surface_rate(&field, &probes, &readings, (lo, hi), step);
    Ok(Some(WrittenVerdict {
        overstatement,
        deviation,
        missing,
        probes: probes.len(),
        flat,
        outside: off.len(),
        suggested,
        divisor: k_now,
        measured: by_block,
        steepest: steepest.map(|(slope, at)| (slope, [at.x, at.y, at.z])),
        jump: jump.map(|at| [at.x, at.y, at.z]),
        surface_rate,
        when: String::new(),
    }))
}

/// How much of the distance `field` reads just off its own surface: of the places found on
/// it, the middle one's share and the share of the tenth that read least.
///
/// A quarter of the probes are walked down the field's own gradient onto its surface, and at
/// each the reading is taken a hundredth of the region out along the normal, over that
/// height: one for a distance, a third for a sum of three coordinates divided by five. Read
/// at the surface because that is where everything that takes the reading for millimetres
/// takes it. `None` with fewer than twenty places found, which is no surface to speak of.
///
/// **Read where the surface is smooth, and not beside its edges.** Outside a sharp edge the
/// most of two faces' distances reads the cosine of half the angle between them, 0.71 off a
/// square edge and 0.58 off a cube's corner, however truly each face is written: that is what
/// a lower bound is, and a blend against one is already marked approximate. A walk from far off
/// lands on an edge or a spike more often than on a face, so a solid of spikes written to the
/// millimetre read 0.79 here and was told to rewrite its formula. A place where the normal a
/// reach out is not the normal at the surface is beside an edge, and is left out.
fn surface_rate(
    field: &fieldform_field::GraphField,
    probes: &[Point3<f64>],
    readings: &[f64],
    (lo, hi): (Point3<f64>, Point3<f64>),
    step: f64,
) -> Option<(f64, f64)> {
    use fieldform_field::ScalarField as _;
    let h = step * 0.5;
    let gradient = |p: Point3<f64>| {
        let d = |o: Vector3<f64>| field.distance(p + o);
        Vector3::new(
            d(Vector3::x() * h) - d(-Vector3::x() * h),
            d(Vector3::y() * h) - d(-Vector3::y() * h),
            d(Vector3::z() * h) - d(-Vector3::z() * h),
        ) / (2.0 * h)
    };
    let reach = step * 5.0;
    // Clear of the region's own faces, where the reading is the region's and not the text's.
    let within = |p: &Point3<f64>| (0..3).all(|k| p[k] > lo[k] + reach * 2.0 && p[k] < hi[k] - reach * 2.0);
    let mut rates: Vec<f64> = probes
        .iter()
        .zip(readings)
        .step_by(4)
        .filter_map(|(start, reading)| {
            let (mut p, mut d) = (*start, *reading);
            for _ in 0..16 {
                if !d.is_finite() || d.abs() > 1e100 {
                    return None;
                }
                if d.abs() < step * 0.01 {
                    break;
                }
                let g = gradient(p);
                let squared = g.norm_squared();
                if !squared.is_finite() || squared < 1e-12 {
                    return None;
                }
                p -= g * (d / squared);
                d = field.distance(p);
            }
            if d.abs() >= step * 0.01 || !within(&p) {
                return None;
            }
            let out = gradient(p).try_normalize(1e-9)?;
            let above = gradient(p + out * reach).try_normalize(1e-9)?;
            if above.dot(&out) < SMOOTH_COSINE {
                return None;
            }
            let rise = (field.distance(p + out * reach) - d) / reach;
            rise.is_finite().then_some(rise)
        })
        .collect();
    if rates.len() < 20 {
        return None;
    }
    rates.sort_by(f64::total_cmp);
    Some((rates[rates.len() / 2], rates[rates.len() / 10]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_paste_near_pi_is_noticed_and_degrees_are_not() {
        assert!(looks_like_radians("sin(x * 6.28318 / cell)"));
        assert!(looks_like_radians("3.14159 * r"));
        assert!(looks_like_radians("atan(1) * 1.5708"));
        assert!(!looks_like_radians("sin(x * 360 / cell)"));
        assert!(!looks_like_radians("3.0 + 1.4"));
    }
}

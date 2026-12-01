// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026 49form
//! The Expression block in the application: its verb, its panel and its verify action
//! (backlog item 40, the expression field spec §3.2, §5.1, §9, §10).

use crate::*;
use fieldform_scene::{Frame, Function, Node, ParamId, Written, WrittenClaim};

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
    /// The divisor that would have kept the contract, where one would.
    pub(crate) suggested: Option<f64>,
    pub(crate) when: String,
}

/// **The rate under which a reading is flat**, a millimetre a millimetre with the divisor put
/// back. The soft shadow reads `12 · d / t` along its ray, so a reading growing at a twelfth of
/// the distance still lights a face fully; under a tenth, it starts to shade where nothing is.
pub(crate) const FLAT_RATE: f64 = 0.1;

/// The share of the region outside the surface, over which Verify reports a flat reading.
const FLAT_SHARE: f64 = 0.05;

/// What a flat reading costs and what to do about it, on hover.
const FLAT_HELP: &str = "Off the surface the reading stops growing. That is still a bound, but the occlusion and the soft \
     shadow read the field off every face and take a reading that stops growing for material close by, so the part is \
     drawn dark. Take the most of it and the distance to a simpler shape that encloses the surface, which grows.";

impl WrittenVerdict {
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
            divisor: ParamRef::Literal(1.0),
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
        self.say("Added a written field: edit its text in the panel, and Verify measures what it claims");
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
        divisor: ParamRef,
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
        let (new_divisor, _) = self.parametric_field_in(
            ui,
            "Divisor:",
            divisor,
            0.1,
            0.001..=1.0e6,
            "k: how fast the text's value can change per millimetre, at most. The value is divided by it so it never claims more room than there is. One for a field written as a distance.",
            "",
        );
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
            let now = self.resolve(divisor);
            ui.label(
                egui::RichText::new(format!("A divisor of {k:.3} would keep the contract (now {now:.3}).")).small().color(ui.visuals().warn_fg_color),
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
            let at = self.viewport_rect.map_or(egui::pos2(380.0, 80.0), |r| r.left_top() + egui::vec2(16.0, 16.0));
            egui::Window::new(title)
                .id(egui::Id::new(("formula window", id.raw())))
                .open(&mut keep)
                .default_pos(at)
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
        let WrittenVerdict { overstatement, deviation, missing, probes, suggested, .. } = measured;
        self.written.verdicts.insert(id, WrittenVerdict { when: format!("{} {}", when.0, when.1), ..measured });
        let name = self.derived_label(id);
        if overstatement > 1e-9 {
            self.warn(format!("{name} overstates the distance by {overstatement:.3} mm: a ray following it walks through the surface. A divisor of {:.3} would keep the contract.", suggested.unwrap_or_default()));
        } else {
            self.say(format!("{name}: never overstates; gradient off unit by {deviation:.3}; {missing} of {probes} points have no value{flat}"));
        }
    }
}

/// Verify's measurement of Expression block `id` in `graph`, apart from the application: the
/// block compiled alone, 4000 points scattered through its region, and the overstatement, the
/// gradient's departure from one and the points with no value read off them. `Ok(None)` when
/// `id` is not an Expression block. **The one measurement**, so a test that verifies a bundled
/// extension reads exactly what the panel's Verify reads.
pub(crate) fn measure_written(doc: &Document, graph: &Graph, id: NodeId) -> Result<Option<WrittenVerdict>, String> {
    let Some(Node::Expression { divisor, .. }) = graph.node(id).cloned() else { return Ok(None) };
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
    let k_now = divisor.resolve(&|p| doc.parameter_value(p)).unwrap_or(0.0);
    // A gradient over one is the rate the divisor has to cover: the value is already over
    // `k`, so the rate it reaches times `k` is what `k` should have been.
    let suggested = (overstatement > 1e-9 || deviation > 0.02).then_some(k_now * (1.0 + deviation));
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
    Ok(Some(WrittenVerdict {
        overstatement,
        deviation,
        missing,
        probes: probes.len(),
        flat,
        outside: off.len(),
        suggested,
        when: String::new(),
    }))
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

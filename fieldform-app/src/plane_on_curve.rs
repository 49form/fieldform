// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026 49form
//! Planes partway along a curve (backlog item 85, the plane placement spec §2–§3).
//!
//! **No new block.** A plane on a curve is the plane block standing on `Place::OnCurve` and facing
//! by `Turn::OnCurve`, the two naming the same curve and the same `at`, which the field reads
//! through one function (`fieldform_field::on_curve`): `at` by the curve's length, the roll carried
//! from its start so planes along one curve do not twist against each other. A combination the
//! panel does not recognise is shown as the rows it is made of, as any plane is.
//!
//! **A sketch drawn on one follows it, and a loop is the sketch's to break.** Sketches already
//! follow their plane (the sketcher spec §6.5), and their laying walks what a plane reads through
//! `Node::curves`, which now includes the curve a plane stands on -- so a plane moved along its
//! curve carries what was drawn on it, and a plane standing on its own sketch makes that sketch
//! Fixed with the reason said, which is the owner's ruling for a loop (2026-10-31). The plane spec's
//! dormant link (§1.1) is not built: Fix here writes the plane's numbers down and lets go of the
//! curve, and choosing the curve again puts it back where it stands.

use super::*;
use fieldform_scene::Place;

/// How far along each of `count` planes spread along a curve stands: the two ends included on an
/// open curve, and no second plane at the seam of a closed one, where 0 and 1 are the same place
/// (the plane placement spec §8, test 13).
pub(crate) fn spread(count: usize, closed: bool) -> Vec<f64> {
    match count {
        0 => Vec::new(),
        1 => vec![0.0],
        n if closed => (0..n).map(|i| i as f64 / n as f64).collect(),
        n => (0..n).map(|i| i as f64 / (n - 1) as f64).collect(),
    }
}

/// The most planes one line spreads along a curve: enough for any loft, and short of a slip of
/// the keyboard filling the list.
const MOST_PLANES: u32 = 200;

/// The plane block standing on `curve` at `at`, facing along it there.
pub(crate) fn plane_on(curve: CurveId, at: ParamRef, flipped: bool) -> Node {
    Node::Plane { origin: Place::OnCurve { curve, at }, flipped, turn: Turn::OnCurve { curve, at } }
}

/// The curve and how far along a plane stands, when it is a plane on a curve: its place and its
/// facing naming the same curve at the same `at`.
pub(crate) fn on_curve_of(node: &Node) -> Option<(CurveId, ParamRef)> {
    match node {
        Node::Plane { origin: Place::OnCurve { curve, at }, turn: Turn::OnCurve { curve: facing, at: facing_at }, .. }
            if curve == facing && at == facing_at =>
        {
            Some((*curve, *at))
        }
        _ => None,
    }
}

impl App {
    /// `plane on=<curve> [at=<0..1>] [count=<n>] [flipped]`: one plane partway along a curve, or
    /// `count` spread along it, made in one step. `at` is a number like any other -- a parameter,
    /// an expression -- and defaults to the start.
    pub(crate) fn plane_on_curve_command(&mut self, curve: CurveId, args: &Args) {
        let Some(closed) = self.doc.curve(curve).map(|c| c.is_closed()) else {
            self.warn("`plane on=` names a curve that is gone");
            return;
        };
        let flipped = console_keys::flag(args, "flipped");
        let lookup = |t: &str| self.lookup(t);
        let ats: Vec<ParamRef> = match (args.get("at"), args.get("count")) {
            (Some(_), Some(_)) => {
                self.warn("`plane on=<curve>` takes at= for one plane or count= for several, not both");
                return;
            }
            (None, Some(v)) => match console_keys::whole("plane", "count", v) {
                Ok(n) if (1..=MOST_PLANES).contains(&n) => spread(n as usize, closed).into_iter().map(ParamRef::Literal).collect(),
                Ok(n) => {
                    self.warn(format!("`plane count=` spreads 1 to {MOST_PLANES} planes along a curve, not {n}"));
                    return;
                }
                Err(why) => {
                    self.warn(why);
                    return;
                }
            },
            (Some(v), None) => match console_keys::param_one("plane", "at", v, console_keys::Slot::Number, &lookup) {
                Ok(at) => vec![at],
                Err(why) => {
                    self.warn(why);
                    return;
                }
            },
            (None, None) => vec![ParamRef::Literal(0.0)],
        };
        let mut graph = self.part_graph().clone();
        let made: Vec<NodeId> = ats.iter().map(|at| graph.add(plane_on(curve, *at, flipped))).collect();
        self.set_part_graph(graph);
        if let Some(last) = made.last() {
            self.select_body(Some(*last));
        }
        self.mark_changed();
        self.rebuild_render_resources();
        let name = self.doc.curve(curve).map(|c| c.name.clone()).unwrap_or_default();
        match made.len() {
            1 => self.say(format!("A plane on {name}, {:.2} of the way along it", self.resolve(ats[0]))),
            n => self.say(format!("{n} planes along {name}, evenly by its length")),
        }
    }

    /// The plane block's lines for standing on a curve: what it stands on, Along, and Fix here.
    /// Answers the plane's new place and facing when either changed.
    pub(crate) fn plane_on_curve_controls(
        &mut self,
        ui: &mut egui::Ui,
        id: NodeId,
        curve: CurveId,
        at: ParamRef,
    ) -> Option<(Place, Turn)> {
        let (name, closed) = self.doc.curve(curve).map_or_else(|| ("a curve that is gone".to_string(), false), |c| (c.name.clone(), c.is_closed()));
        ui.label(
            egui::RichText::new(format!(
                "Standing on {name}, square across it, turned no more than the curve turns from its start. \
                 Redraw the curve and this follows it, and so does anything sketched on this plane."
            ))
            .weak(),
        );
        let mut out = None;
        let (along, _) = self.parametric_field_in(
            ui,
            "Along:",
            at,
            0.005,
            ALONG_FRACTION,
            "How far along the curve, by its length: 0 at its start, 1 at its end. A number like any other: name it to drive several planes at once.",
            "",
        );
        if along != at {
            out = Some((Place::OnCurve { curve, at: along }, Turn::OnCurve { curve, at: along }));
        }
        if closed {
            ui.label(
                egui::RichText::new(
                    "A closed curve: 0 and 1 are the same place, but a plane carried once round it can come back \
                     turned about the curve, by as much as the curve twists in space.",
                )
                .small()
                .weak(),
            );
        }
        if ui
            .button("Fix here")
            .on_hover_text("Writes down where the plane stands and which way it faces as numbers, and stops it following the curve. Choose the curve again to put it back on it.")
            .clicked()
        {
            out = self.fixed_plane(id);
        }
        out
    }

    /// Where plane `id` stands and which way it faces, as typed numbers: what Fix here writes, so
    /// nothing moves when it lets go of what it was standing on.
    pub(crate) fn fixed_plane(&self, id: NodeId) -> Option<(Place, Turn)> {
        let Some(Node::Plane { origin, turn, .. }) = self.part_graph().node(id).cloned() else { return None };
        let numbers = |r: &ParamRef| Some(self.resolve(*r));
        let at = fieldform_field::resolve_place(&self.doc, self.part_graph(), &origin, &numbers).ok()?;
        let (x, y, z) = fieldform_field::turn_rotation(&self.doc, self.part_graph(), &turn, &numbers).euler_angles();
        Some((
            Place::at(at.x, at.y, at.z),
            Turn::By([ParamRef::Literal(x.to_degrees()), ParamRef::Literal(y.to_degrees()), ParamRef::Literal(z.to_degrees())]),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Spread along an open curve, the ends are planes; round a closed one, the seam holds one.
    #[test]
    fn planes_spread_along_a_curve_include_its_ends_and_not_a_closed_ones_seam_twice() {
        assert_eq!(spread(5, false), vec![0.0, 0.25, 0.5, 0.75, 1.0]);
        assert_eq!(spread(5, true), vec![0.0, 0.2, 0.4, 0.6, 0.8]);
        assert_eq!(spread(1, false), vec![0.0]);
        assert!(spread(0, true).is_empty());
    }
}

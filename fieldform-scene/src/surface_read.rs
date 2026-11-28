// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! A surface read: a block that paints one body with a diagnostic of its surface.
//!
//! **A reading, kept as a block** (the owner, 2026-11-21). Isophotes, highlight lines and a
//! curvature colour map each read the body they are given and paint it in the viewport in place
//! of its light, and a draft read tints it over its light, while every other body is lit as
//! before. Each has a name, an eye and a row, and
//! its numbers may be variables; it composes nothing and makes nothing, so it is a record of the
//! document beside the sections and the combs, and never a node of a part's graph. It reads its
//! body without owning it -- the comb's rule -- so adding one moves no row.
//!
//! What is drawn is worked out by the lighting pass from the surface every frame; nothing of it
//! is stored, for the reason a mesh is not.

use serde::{Deserialize, Serialize};

use crate::graph::ParamRef;
use crate::id::{NodeId, PartId, ReadId};
use crate::Sweep;

fn is_false(b: &bool) -> bool {
    !*b
}

/// One surface read.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SurfaceRead {
    /// What the document knows it by, whatever it is called.
    pub id: ReadId,
    /// A name given to it, or `None` for its kind's default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// The part whose list shows it: the part active when it was made.
    pub part: PartId,
    /// The body it paints. A body that is no longer a root of its part's graph -- consumed by a
    /// boolean since, or deleted -- is painted by nothing, and the row says so.
    pub body: NodeId,
    /// What it paints.
    pub kind: ReadKind,
    /// Hidden by its eye: the body is lit as if the read were not there.
    #[serde(default, skip_serializing_if = "is_false")]
    pub hidden: bool,
}

/// What a surface read paints.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "read", rename_all = "snake_case", deny_unknown_fields)]
pub enum ReadKind {
    /// A line wherever the normal makes one of `lines` evenly spaced angles with `direction`,
    /// over the half-turn from facing it to facing away.
    Isophotes {
        /// The direction the angle is measured from.
        direction: Sweep,
        /// How many lines over the half-turn, held to [`SurfaceRead::MIN_LINES`] and
        /// [`SurfaceRead::MAX_LINES`] where it is drawn.
        lines: ParamRef,
        /// Grey lines on a black surface, in place of black lines on a grey one.
        #[serde(default, skip_serializing_if = "is_false")]
        inverted: bool,
    },
    /// A line wherever the normal, carried on, meets one of a row of straight lights: `lines`
    /// of them across the width of the bounds they were hung over, in a plane `height` out
    /// from those bounds' middle toward `toward`, running along `along`.
    Highlights {
        /// The way from the body toward the lights' plane.
        toward: Sweep,
        /// The way the lights run. Only its part along their plane counts.
        along: Sweep,
        /// How many lights across the width of the bounds, held to the range an isophote's lines
        /// are.
        lines: ParamRef,
        /// How far the lights' plane stands from the middle of the bounds, in millimetres.
        height: ParamRef,
        /// Where the lights were hung: the middle and radius of the bounds they were hung over.
        /// Kept rather than read each frame, so an edit that grows the body does not move the
        /// lights and shift every line -- which would read as a change to the surface that was
        /// a change to the lights.
        centre: [f64; 3],
        /// The radius of those bounds, in millimetres: the row of lights is twice this wide.
        radius: f64,
        /// Grey lines on a black surface, in place of black lines on a grey one.
        #[serde(default, skip_serializing_if = "is_false")]
        inverted: bool,
    },
    /// The surface coloured by its curvature on a fixed scale: nought at the middle of the scale,
    /// `limit` and beyond at its ends.
    Curvature {
        /// Which curvature is shown.
        measure: CurvatureMeasure,
        /// The curvature at the ends of the scale, in 1/mm. Its sign does not matter.
        limit: ParamRef,
    },
    /// Each face coloured by whether it has `angle` of draft or more to leave a mould pulled along
    /// `pull` -- against it when `flipped`, the read for the other half -- the boundary blurred
    /// `tolerance` either side; both in degrees. Laid over the body's light rather than in place
    /// of it, so the finish still reads through.
    Draft {
        /// The way the mould is pulled off the body.
        pull: Sweep,
        /// The draft asked for, in degrees, held to [`SurfaceRead::MAX_DRAFT_DEG`].
        angle: ParamRef,
        /// The blur either side of the boundary, in degrees.
        tolerance: ParamRef,
        /// The read for the other half of the mould: draft is measured against `pull`.
        #[serde(default, skip_serializing_if = "is_false")]
        flipped: bool,
    },
}

/// Which curvature a colour map shows. Each is shown as a curvature in 1/mm, so one scale serves
/// all four: the Gaussian, which is a product of two curvatures, as the signed square root of
/// that product.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CurvatureMeasure {
    /// The product of the principal curvatures, shown as its signed square root: positive on a
    /// dome or a bowl, negative on a saddle, nought wherever one direction is straight.
    Gaussian,
    /// The mean of the principal curvatures: positive where the surface bulges outward.
    Mean,
    /// The larger principal curvature.
    Maximum,
    /// The smaller principal curvature.
    Minimum,
}

impl CurvatureMeasure {
    /// Every measure, in the order a list offers them.
    pub const ALL: [CurvatureMeasure; 4] =
        [CurvatureMeasure::Gaussian, CurvatureMeasure::Mean, CurvatureMeasure::Maximum, CurvatureMeasure::Minimum];

    /// What it is called, on a panel and in a typed line alike.
    pub fn label(self) -> &'static str {
        match self {
            CurvatureMeasure::Gaussian => "Gaussian",
            CurvatureMeasure::Mean => "Mean",
            CurvatureMeasure::Maximum => "Maximum",
            CurvatureMeasure::Minimum => "Minimum",
        }
    }

    /// The measure a typed name means, in any case and with spaces round it; `None` for a name
    /// that is none of the four.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|m| m.label().eq_ignore_ascii_case(name.trim()))
    }
}

impl SurfaceRead {
    /// The fewest lines a line read draws.
    pub const MIN_LINES: f64 = 8.0;
    /// The most lines a line read draws.
    pub const MAX_LINES: f64 = 256.0;
    /// How far highlight lights start from the middle of what they hang over, in its radii.
    pub const HEIGHT_PER_RADIUS: f64 = 1.5;
    /// The most draft a face can be asked for, in degrees.
    pub const MAX_DRAFT_DEG: f64 = 45.0;
    /// The narrowest blur either side of the draft asked for, in degrees.
    pub const MIN_TOLERANCE_DEG: f64 = 0.01;
    /// The widest blur either side of it, in degrees.
    pub const MAX_TOLERANCE_DEG: f64 = 10.0;

    /// Isophotes on `body`: 32 lines measured from straight up.
    pub fn isophotes(part: PartId, body: NodeId) -> Self {
        Self::of(
            part,
            body,
            ReadKind::Isophotes { direction: up(), lines: ParamRef::Literal(32.0), inverted: false },
        )
    }

    /// Highlight lines on `body`, the lights hung overhead over bounds of `radius` about
    /// `centre`, running along X, sixteen across.
    pub fn highlights(part: PartId, body: NodeId, centre: [f64; 3], radius: f64) -> Self {
        let radius = radius.max(1e-6);
        Self::of(
            part,
            body,
            ReadKind::Highlights {
                toward: up(),
                along: Sweep::Toward { xyz: [ParamRef::Literal(1.0), ParamRef::Literal(0.0), ParamRef::Literal(0.0)] },
                lines: ParamRef::Literal(16.0),
                height: ParamRef::Literal(Self::HEIGHT_PER_RADIUS * radius),
                centre,
                radius,
                inverted: false,
            },
        )
    }

    /// A curvature colour map on `body`: the mean curvature, saturating at the curvature of a
    /// ball the size of what it reads (`radius`), so a part's own overall roundness sits inside
    /// the scale and anything tighter shows at its ends.
    pub fn curvature(part: PartId, body: NodeId, radius: f64) -> Self {
        Self::of(
            part,
            body,
            ReadKind::Curvature { measure: CurvatureMeasure::Mean, limit: ParamRef::Literal(1.0 / radius.max(1e-6)) },
        )
    }

    /// A draft read on `body`: a mould opening straight up, three degrees asked for and a degree
    /// of blur either side -- what most mouldings ask for.
    pub fn draft(part: PartId, body: NodeId) -> Self {
        Self::of(
            part,
            body,
            ReadKind::Draft {
                pull: up(),
                angle: ParamRef::Literal(3.0),
                tolerance: ParamRef::Literal(1.0),
                flipped: false,
            },
        )
    }

    fn of(part: PartId, body: NodeId, kind: ReadKind) -> Self {
        Self { id: ReadId::new(), name: None, part, body, kind, hidden: false }
    }

    /// The name a read of this kind has until it is given one.
    pub fn default_name(&self) -> &'static str {
        match self.kind {
            ReadKind::Isophotes { .. } => "Isophotes",
            ReadKind::Highlights { .. } => "Highlight Lines",
            ReadKind::Curvature { .. } => "Curvature Colour",
            ReadKind::Draft { .. } => "Draft Analysis",
        }
    }

    /// What its row is called.
    pub fn title(&self) -> &str {
        self.name.as_deref().unwrap_or(self.default_name())
    }

    /// Every number it reads that may be a variable, so a parameter it names is not taken out
    /// of the document while it is read.
    pub fn params(&self) -> impl Iterator<Item = &ParamRef> {
        let refs: Vec<&ParamRef> = match &self.kind {
            ReadKind::Isophotes { direction, lines, .. } => {
                let mut out = sweep_refs(direction);
                out.push(lines);
                out
            }
            ReadKind::Highlights { toward, along, lines, height, .. } => {
                let mut out = sweep_refs(toward);
                out.extend(sweep_refs(along));
                out.push(lines);
                out.push(height);
                out
            }
            ReadKind::Curvature { limit, .. } => vec![limit],
            ReadKind::Draft { pull, angle, tolerance, .. } => {
                let mut out = sweep_refs(pull);
                out.push(angle);
                out.push(tolerance);
                out
            }
        };
        refs.into_iter()
    }

    /// The same, to rewrite: what a rename or a removal of a parameter walks.
    pub fn params_mut(&mut self) -> Vec<&mut ParamRef> {
        match &mut self.kind {
            ReadKind::Isophotes { direction, lines, .. } => {
                let mut out = sweep_refs_mut(direction);
                out.push(lines);
                out
            }
            ReadKind::Highlights { toward, along, lines, height, .. } => {
                let mut out = sweep_refs_mut(toward);
                out.extend(sweep_refs_mut(along));
                out.push(lines);
                out.push(height);
                out
            }
            ReadKind::Curvature { limit, .. } => vec![limit],
            ReadKind::Draft { pull, angle, tolerance, .. } => {
                let mut out = sweep_refs_mut(pull);
                out.push(angle);
                out.push(tolerance);
                out
            }
        }
    }
}

/// The numbers a direction is typed as; none for one taken from a curve.
fn sweep_refs(s: &Sweep) -> Vec<&ParamRef> {
    match s {
        Sweep::Toward { xyz } => xyz.iter().collect(),
        _ => Vec::new(),
    }
}

fn sweep_refs_mut(s: &mut Sweep) -> Vec<&mut ParamRef> {
    match s {
        Sweep::Toward { xyz } => xyz.iter_mut().collect(),
        _ => Vec::new(),
    }
}

fn up() -> Sweep {
    Sweep::Toward { xyz: [ParamRef::Literal(0.0), ParamRef::Literal(0.0), ParamRef::Literal(1.0)] }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A read of every kind goes to its file text and comes back as it went, and the text says
    /// which kind it is in a word a person can read.
    #[test]
    fn a_read_of_every_kind_round_trips_through_its_text() {
        let part = PartId::new();
        let body = NodeId::new();
        let mut isophotes = SurfaceRead::isophotes(part, body);
        isophotes.name = Some("check".into());
        let mut lit = SurfaceRead::highlights(part, body, [1.0, 2.0, 3.0], 40.0);
        if let ReadKind::Highlights { inverted, .. } = &mut lit.kind {
            *inverted = true;
        }
        let mut coloured = SurfaceRead::curvature(part, body, 50.0);
        coloured.hidden = true;
        let mut drafted = SurfaceRead::draft(part, body);
        if let ReadKind::Draft { flipped, .. } = &mut drafted.kind {
            *flipped = true;
        }
        for read in [isophotes, lit, coloured, drafted] {
            let text = serde_json::to_string(&read).expect("writes");
            assert!(text.contains(&format!("\"read\":\"{}\"", match read.kind {
                ReadKind::Isophotes { .. } => "isophotes",
                ReadKind::Highlights { .. } => "highlights",
                ReadKind::Curvature { .. } => "curvature",
                ReadKind::Draft { .. } => "draft",
            })), "{text}");
            let back: SurfaceRead = serde_json::from_str(&text).expect("reads");
            assert_eq!(back, read);
        }
    }

    /// Every number a read takes is offered to the parameter walk, so a variable it names is
    /// kept: three for a typed direction and the line count, six and two for the lights, one for
    /// the curvature's scale, and three for the pull with one each for the angle and its blur.
    #[test]
    fn every_number_a_read_takes_is_one_a_parameter_can_drive() {
        let (part, body) = (PartId::new(), NodeId::new());
        assert_eq!(SurfaceRead::isophotes(part, body).params().count(), 4);
        assert_eq!(SurfaceRead::highlights(part, body, [0.0; 3], 10.0).params().count(), 8);
        assert_eq!(SurfaceRead::curvature(part, body, 10.0).params().count(), 1);
        assert_eq!(SurfaceRead::draft(part, body).params().count(), 5);
        assert_eq!(SurfaceRead::draft(part, body).params_mut().len(), 5);
        let mut read = SurfaceRead::highlights(part, body, [0.0; 3], 10.0);
        assert_eq!(read.params_mut().len(), 8);
    }
}

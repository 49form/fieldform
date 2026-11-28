// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! Square: one patch from four curves that close a loop.
//!
//! The edges of the net are the curves' own control points, raised to a common degree each way,
//! which is exact; the interior is the discrete Coons net, which is not a guess at a surface
//! but the bilinearly blended Coons patch of those four curves written in the patch's basis.
//! That identity holds because the Bernstein basis reproduces linear functions: `(1 - v)` and
//! `v` at degree `q` have coefficients `1 - j/q` and `j/q`, so the blend of four edges is the
//! same blend of their control points at `s = i/p`, `t = j/q`. **Only at those parameters** —
//! any other spacing gives a perfectly smooth, different surface, and nothing about it looks
//! wrong.

use super::fit::fit_bezier;
use super::{bezier, Patch, PatchDirection, PatchError, PATCH_DEGREE_MAX, PATCH_DEGREE_MIN};
use crate::{Curve, JOINED_MM};
use nalgebra::Vector3;

/// Which of the four curves, by the edge of the patch it becomes.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum SquareEdge {
    /// Becomes the edge at `v = 0`, running along `u`, from the corner it shares with
    /// [`SquareEdge::U0`] to the one it shares with [`SquareEdge::U1`].
    V0,
    /// Becomes the edge at `v = 1`, opposite [`SquareEdge::V0`].
    V1,
    /// Becomes the edge at `u = 0`, running along `v`.
    U0,
    /// Becomes the edge at `u = 1`, opposite [`SquareEdge::U0`].
    U1,
}

impl std::fmt::Display for SquareEdge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            SquareEdge::V0 => "the v = 0 curve",
            SquareEdge::V1 => "the v = 1 curve",
            SquareEdge::U0 => "the u = 0 curve",
            SquareEdge::U1 => "the u = 1 curve",
        })
    }
}

/// The four curves, each named by the edge it becomes. Their own directions do not matter:
/// each is walked whichever way closes the loop, and [`Square::reversed`] says which were turned.
/// Which way `u` runs is set by which curve is named `u0`, and `v` by `v0`.
#[derive(Copy, Clone, Debug)]
pub struct SquareCurves<'a> {
    /// The curve that becomes the edge at `v = 0`.
    pub v0: &'a Curve,
    /// The curve that becomes the edge at `v = 1`.
    pub v1: &'a Curve,
    /// The curve that becomes the edge at `u = 0`.
    pub u0: &'a Curve,
    /// The curve that becomes the edge at `u = 1`.
    pub u1: &'a Curve,
}

/// A square's patch and what was done to the curves to make it.
#[derive(Clone, Debug, PartialEq)]
pub struct Square {
    /// The patch whose four edges are the four curves.
    pub patch: Patch,
    /// The widest of the four corners, in millimetres: how far a `u` curve's end sat from the
    /// `v` curve's end it meets. Never more than [`JOINED_MM`], or the square was refused.
    ///
    /// The `v` curves keep their corners and the `u` curves give theirs up, so a `u` curve's end
    /// can move by this much and no further. Reported rather than hidden, because "the edges are
    /// the curves" is a claim this number qualifies.
    pub corner_gap_mm: f64,
    /// Which curves were walked backwards, in the order `v0`, `v1`, `u0`, `u1`.
    pub reversed: [bool; 4],
    /// How far each edge sits from its curve where the curve is weighted, in the same order, in
    /// millimetres: an exact arc or conic is not a polynomial, so its edge is a fit to it, and
    /// this is the largest distance between the two. `None` for a curve that is its edge exactly.
    pub fitted_mm: [Option<f64>; 4],
}

/// Why four curves were not made into a square.
///
/// Each names the curve at fault by the edge it was to become, which is the name the caller gave
/// it.
#[derive(thiserror::Error, Debug, PartialEq)]
pub enum SquareError {
    /// A curve with an infinity or a NaN among its control points or its weights.
    #[error("{edge} has a control point or a weight that is not a finite number")]
    NotFinite {
        /// The curve at fault.
        edge: SquareEdge,
    },
    /// A curve of more than one span, where a patch's edge is a single polynomial.
    #[error("{edge} is more than one span; a patch edge is one polynomial")]
    MultiSpan {
        /// The curve at fault.
        edge: SquareEdge,
    },
    /// A curve of a higher degree than a patch may have, [`PATCH_DEGREE_MAX`].
    #[error("{edge} is degree {degree}, above the highest a patch can have, {PATCH_DEGREE_MAX}")]
    TooHigh {
        /// The curve at fault.
        edge: SquareEdge,
        /// Its degree.
        degree: usize,
    },
    /// A curve whose two ends are within [`JOINED_MM`] of each other: an edge of no length.
    #[error("{edge} starts where it ends, which would pinch the patch to a point along that edge")]
    Degenerate {
        /// The curve at fault.
        edge: SquareEdge,
    },
    /// Two curves that should share a corner and whose nearest ends are more than [`JOINED_MM`]
    /// apart. Reported rather than snapped shut.
    #[error(
        "{a} and {b} do not meet: their nearest ends are {gap_mm} mm apart, and the four curves must \
         close a loop; nothing is snapped"
    )]
    CornerOpen {
        /// One of the two curves: the `v` curve of the corner.
        a: SquareEdge,
        /// The other: the `u` curve it should meet.
        b: SquareEdge,
        /// How far apart their nearest ends are, in millimetres.
        gap_mm: f64,
    },
    /// A degree asked for that is lower than the pair of curves along that direction allows.
    #[error(
        "degree {asked} was asked for along {direction}, but the curves along it are already \
         degree {needed}; lowering a curve is a rebuild, which reports how far it moved"
    )]
    BelowCurves {
        /// The direction it was asked along.
        direction: PatchDirection,
        /// The degree asked for.
        asked: usize,
        /// The lowest those curves allow: the higher of their two degrees, and at least cubic.
        needed: usize,
    },
    /// A weighted curve that no polynomial of the edge's degree could be fitted to with its ends
    /// and its end tangents held.
    #[error(
        "{edge} is weighted and no polynomial of degree {degree} could be fitted to it with its end \
         tangents held; a higher degree may fit it"
    )]
    FitFailed {
        /// The curve at fault.
        edge: SquareEdge,
        /// The degree the fit was tried at.
        degree: usize,
    },
    /// The net was built and the patch refused it, for the reason carried.
    #[error(transparent)]
    Patch(#[from] PatchError),
}

/// One curve as it arrives, before the degree is known.
struct Incoming<'a> {
    curve: &'a Curve,
    edge: SquareEdge,
    /// Its control points, where it is a polynomial and so its own Bézier net; `None` where it is
    /// weighted and has to be fitted.
    exact: Option<Vec<Vector3<f64>>>,
    start: Vector3<f64>,
    end: Vector3<f64>,
    reversed: bool,
}

impl<'a> Incoming<'a> {
    fn new(curve: &'a Curve, edge: SquareEdge) -> Result<Self, SquareError> {
        let points: Vec<Vector3<f64>> = curve.control_points().iter().map(|p| p.coords).collect();
        let weights = curve.weights();
        // A comparison with NaN is false, so a NaN would pass every gate written as `gap > limit`
        // below and build a square; refuse it here, where it is still a fact about the curve.
        if !points.iter().all(|p| p.iter().all(|c| c.is_finite())) || !weights.iter().all(|w| w.is_finite()) {
            return Err(SquareError::NotFinite { edge });
        }
        // A single span with exactly `degree + 1` points: anything else with its knots at the ends
        // carries a dead basis function, and is not a Bézier however its knots read.
        if !curve.is_single_span() || points.len() != curve.degree() + 1 {
            return Err(SquareError::MultiSpan { edge });
        }
        if curve.degree() > PATCH_DEGREE_MAX {
            return Err(SquareError::TooHigh { edge, degree: curve.degree() });
        }
        let (start, end) = (points[0], points[points.len() - 1]);
        if (start - end).norm() <= JOINED_MM {
            return Err(SquareError::Degenerate { edge });
        }
        // Weights that are all the same cancel out of the rational form: that curve is exactly the
        // polynomial on the same control points, whatever the weights' value.
        let uniform = weights.iter().all(|&w| (w / weights[0] - 1.0).abs() <= 1e-12);
        Ok(Self { curve, edge, exact: uniform.then_some(points), start, end, reversed: false })
    }

    fn degree(&self) -> usize {
        self.curve.degree()
    }

    fn reverse(&mut self) {
        std::mem::swap(&mut self.start, &mut self.end);
        if let Some(points) = &mut self.exact {
            points.reverse();
        }
        self.reversed = !self.reversed;
    }

    /// Whether either end is within the joining figure of `corner`.
    fn meets(&self, corner: Vector3<f64>) -> bool {
        (self.start - corner).norm().min((self.end - corner).norm()) <= JOINED_MM
    }

    /// The edge's control points at `degree`, walked the way the loop needs, and how far they sit
    /// from the curve where they had to be fitted.
    fn at_degree(&self, degree: usize) -> Result<(Vec<Vector3<f64>>, Option<f64>), SquareError> {
        if let Some(points) = &self.exact {
            let mut points = points.clone();
            while points.len() < degree + 1 {
                points = bezier::elevate(&points);
            }
            return Ok((points, None));
        }
        let fitted = fit_bezier(self.curve, degree).ok_or(SquareError::FitFailed { edge: self.edge, degree })?;
        let mut points = fitted.points;
        if self.reversed {
            points.reverse();
        }
        Ok((points, Some(fitted.deviation_mm)))
    }
}

/// The degree along one direction: the higher of the pair and at least cubic, or the one asked
/// for if it is no lower than that.
fn degree_for(direction: PatchDirection, a: &Incoming, b: &Incoming, asked: Option<usize>) -> Result<usize, SquareError> {
    let needed = a.degree().max(b.degree()).max(PATCH_DEGREE_MIN);
    match asked {
        None => Ok(needed),
        Some(asked) if asked < needed => Err(SquareError::BelowCurves { direction, asked, needed }),
        Some(asked) if asked > PATCH_DEGREE_MAX => {
            Err(PatchError::DegreeOutOfRange { direction, degree: asked }.into())
        }
        Some(asked) => Ok(asked),
    }
}

/// Builds the patch whose four edges are the four curves.
///
/// `degree_u` and `degree_v` default to the higher of each opposite pair (and at least 3); a
/// higher one may be asked for, which raises both curves of the pair exactly. A lower one is
/// refused rather than fitted.
///
/// **The corners must meet**, within [`JOINED_MM`], the one figure everything else in the
/// document uses for "these ends meet". Beyond that the square is refused by name — the corner
/// and the gap — rather than snapped, because a snapped corner is an edge that is no longer the
/// curve somebody drew, and nothing would say so.
///
/// **A weighted curve is fitted, and says by how much.** An exact arc cannot be a polynomial
/// edge, so it is replaced by the polynomial of the edge's degree that keeps its ends and its end
/// tangents and lies nearest it elsewhere; [`Square::fitted_mm`] carries the largest distance
/// between them, and asking for a higher degree shrinks it.
pub fn square(curves: SquareCurves<'_>, degree_u: Option<usize>, degree_v: Option<usize>) -> Result<Square, SquareError> {
    let mut v0 = Incoming::new(curves.v0, SquareEdge::V0)?;
    let mut v1 = Incoming::new(curves.v1, SquareEdge::V1)?;
    let mut u0 = Incoming::new(curves.u0, SquareEdge::U0)?;
    let mut u1 = Incoming::new(curves.u1, SquareEdge::U1)?;

    // `v0`'s start is (0, 0) and its end (1, 0) — unless the `u` curves say otherwise: `u0` is the
    // edge at `u = 0`, so a `v0` drawn from `u1`'s corner to `u0`'s is turned round, not refused.
    if !(u0.meets(v0.start) && u1.meets(v0.end)) && u0.meets(v0.end) && u1.meets(v0.start) {
        v0.reverse();
    }
    // Each `u` curve is turned so that it starts at the `v0` end it meets.
    for (curve, corner) in [(&mut u0, v0.start), (&mut u1, v0.end)] {
        let (to_start, to_end) = ((curve.start - corner).norm(), (curve.end - corner).norm());
        if !(to_start.min(to_end) <= JOINED_MM) {
            return Err(SquareError::CornerOpen { a: SquareEdge::V0, b: curve.edge, gap_mm: to_start.min(to_end) });
        }
        if to_end < to_start {
            curve.reverse();
        }
    }
    // Then `v1` runs from where `u0` ends to where `u1` ends, whichever way round it was drawn: the
    // way whose two corners are nearer together, so an open loop is reported at the corner that
    // is actually open.
    let gaps = |c: &Incoming| ((c.start - u0.end).norm(), (c.end - u1.end).norm());
    let forward = gaps(&v1);
    let backward = ((v1.end - u0.end).norm(), (v1.start - u1.end).norm());
    if backward.0 + backward.1 < forward.0 + forward.1 {
        v1.reverse();
    }
    let (at_u0, at_u1) = gaps(&v1);
    if !(at_u0 <= JOINED_MM && at_u1 <= JOINED_MM) {
        let (b, gap_mm) = if at_u0 >= at_u1 { (SquareEdge::U0, at_u0) } else { (SquareEdge::U1, at_u1) };
        return Err(SquareError::CornerOpen { a: SquareEdge::V1, b, gap_mm });
    }

    let p = degree_for(PatchDirection::U, &v0, &v1, degree_u)?;
    let q = degree_for(PatchDirection::V, &u0, &u1, degree_v)?;
    let reversed = [v0.reversed, v1.reversed, u0.reversed, u1.reversed];
    let (v0, fit_v0) = v0.at_degree(p)?;
    let (v1, fit_v1) = v1.at_degree(p)?;
    let (u0, fit_u0) = u0.at_degree(q)?;
    let (u1, fit_u1) = u1.at_degree(q)?;

    // Raising and fitting both keep the ends exactly, so the gaps read now are the gaps the curves
    // were drawn with.
    let corner_gap_mm = [
        (u0[0] - v0[0]).norm(),
        (u1[0] - v0[p]).norm(),
        (u0[q] - v1[0]).norm(),
        (u1[q] - v1[p]).norm(),
    ]
    .into_iter()
    .fold(0.0, f64::max);

    let w = q + 1;
    let mut net = vec![Vector3::zeros(); (p + 1) * w];
    for i in 0..=p {
        net[i * w] = v0[i];
        net[i * w + q] = v1[i];
    }
    for j in 1..q {
        net[j] = u0[j];
        net[p * w + j] = u1[j];
    }
    let (c00, cp0, c0q, cpq) = (v0[0], v0[p], v1[0], v1[p]);
    for i in 1..p {
        let s = i as f64 / p as f64;
        for j in 1..q {
            let t = j as f64 / q as f64;
            let ruled_v = v0[i] * (1.0 - t) + v1[i] * t;
            let ruled_u = u0[j] * (1.0 - s) + u1[j] * s;
            let bilinear = c00 * ((1.0 - s) * (1.0 - t)) + cp0 * (s * (1.0 - t)) + c0q * ((1.0 - s) * t) + cpq * (s * t);
            net[i * w + j] = ruled_v + ruled_u - bilinear;
        }
    }
    Ok(Square {
        patch: Patch::from_vectors(p, q, net)?,
        corner_gap_mm,
        reversed,
        fitted_mm: [fit_v0, fit_v1, fit_u0, fit_u1],
    })
}

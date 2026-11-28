// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! The distance to a patch, and the sheet made by giving one a thickness.
//!
//! # The patch is the truth, and the field is read off it
//!
//! A sheet built for highlight inspection is judged by its normals and curvature, so its
//! surface is the patch itself and every value here comes from an exact foot point on it —
//! never from a grid, a mesh or an interpolated cache, any of which puts its own resolution into
//! the highlights. A cache may make the search cheaper; it may not stand in for the answer.
//!
//! # Why the search is not just Newton
//!
//! Distance to a curved surface has local minima, and Newton converges to whichever one it
//! starts nearest: a confident answer that is not the closest point. Seeding on a coarse grid
//! only makes that rarer — a 4×4 seed was measured disagreeing with a 24×24 one by over a
//! millimetre on a single bicubic. So the search is a branch and bound over sub-patches, each
//! bounded below by boxes round its own control net (the convex-hull property makes them contain
//! the sub-patch), and a sub-patch is set aside only when that bound already exceeds the nearest
//! point found.
//!
//! **A piece is finished by Newton only when it is proved to hold one minimum.** The proof is a
//! bound on the Hessian of the squared distance over the whole piece, taken from the piece's own
//! difference nets: where it is positive definite everywhere, the distance has one minimum there
//! and a descent finds it. "Small beside its distance" is not such a proof, and was measured
//! returning a foot 2 mm further than an edge of the same patch; nor is a fixed depth, since a
//! fold keeps two sheets in one piece at any size. A piece that cannot be proved is halved again,
//! down to a hard limit, and what is left unproved there is not trusted: its bound stays in the
//! answer as [`Foot::lower`], a distance the true one cannot be below. So the search can be cut
//! short without lying — near a centre of curvature, where every point of a cap is nearly as near
//! as every other, it stops at a budget and says how much it does not know.

use crate::{Normalization, ScalarField};
use fieldform_scene::{Patch, PatchDirection, PatchPoint, PatchSide};
use nalgebra::{Point3, Vector3};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// The deepest a piece is halved: 1/4096 of the patch across. A piece still unproved here is
/// finished by one descent and its bound kept in [`Foot::lower`]; at this size the bound's own
/// slack is far below a micron on any patch the tools make.
const HARD_DEPTH: u8 = 12;
/// Pieces taken off the heap before the search stops and reports what it has. Only a query near
/// a centre of curvature reaches it, where many pieces tie and none can be told from the others.
const PIECE_BUDGET: usize = 4096;
/// The foot is found when the offset is this close to perpendicular to both tangents — the
/// cosine of the angle from a right angle, so it means the same at every scale.
const PERPENDICULAR: f64 = 1e-12;
/// Newton steps before giving up on more accuracy; it converges in a handful near a foot.
const NEWTON_STEPS: usize = 40;
/// How much nearer than the best found a piece's bound must be to stay in the search, as a share
/// of that distance: a piece that could beat the answer by less than this is not worth halving.
const RELATIVE_SLACK: f64 = 1e-10;

/// Where on the patch a foot point landed.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum FootPlace {
    /// Strictly inside: the offset to the query is along the patch normal.
    Interior,
    /// On one edge and nowhere else.
    Edge(PatchSide),
    /// On a corner, where two edges meet.
    Corner,
}

/// The nearest point on a patch to a query.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Foot {
    /// The foot's parameter along `u`, in `[0, 1]`.
    pub u: f64,
    /// The foot's parameter along `v`, in `[0, 1]`.
    pub v: f64,
    /// The patch's position and derivatives at the foot, analytic.
    pub at: PatchPoint,
    /// From the query to the foot, in millimetres. A point on the patch, so never shorter than
    /// the true distance.
    pub distance: f64,
    /// A distance the true one is proved not to be below. Equal to `distance` within a part in
    /// 10¹⁰ wherever the search finished; lower where it stopped at its budget or at its depth
    /// limit with a piece it could not prove, by as much as it could not rule out.
    pub lower: f64,
    /// Whether the foot is inside the patch, on an edge or on a corner.
    pub place: FootPlace,
}

impl Foot {
    /// How much the search could not rule out: `distance − lower`.
    pub fn doubt(&self) -> f64 {
        self.distance - self.lower
    }
}

fn place_of(u: f64, v: f64) -> FootPlace {
    let on_u = if u <= 0.0 {
        Some(PatchSide::U0)
    } else if u >= 1.0 {
        Some(PatchSide::U1)
    } else {
        None
    };
    let on_v = if v <= 0.0 {
        Some(PatchSide::V0)
    } else if v >= 1.0 {
        Some(PatchSide::V1)
    } else {
        None
    };
    match (on_u, on_v) {
        (None, None) => FootPlace::Interior,
        (Some(side), None) | (None, Some(side)) => FootPlace::Edge(side),
        (Some(_), Some(_)) => FootPlace::Corner,
    }
}

/// The distance from a point to an axis-aligned box: nought inside it.
fn box_distance(x: Point3<f64>, lo: Point3<f64>, hi: Point3<f64>) -> f64 {
    let outside = Vector3::from_fn(|k, _| (lo[k] - x[k]).max(x[k] - hi[k]).max(0.0));
    outside.norm()
}

/// A lower bound on the distance from `x` to every point of `net` over its range.
///
/// The larger of two boxes round the control points, both of which contain the patch by the
/// convex-hull property: the axis-aligned one, and one turned to the net's own corners — its
/// normal across the two diagonals and a tangent along `u`. **The turned one is what prunes.** An
/// axis-aligned box round a piece lying at 45° is as thick as it is wide, so it reads a piece
/// beside the foot as near as the foot itself and the search keeps halving pieces that cannot
/// win; measured, that was most of the cost of a foot.
fn hull_bound(net: &Patch, x: Point3<f64>) -> f64 {
    let (lo, hi) = net.control_bounds();
    let aligned = box_distance(x, lo, hi);
    let (p, q) = (net.degree_u(), net.degree_v());
    let (c00, cp0, c0q, cpq) = (net.point(0, 0), net.point(p, 0), net.point(0, q), net.point(p, q));
    let Some(n) = (cpq - c00).cross(&(c0q - cp0)).try_normalize(1e-300) else {
        return aligned;
    };
    let along = (cp0 - c00) + (cpq - c0q);
    let Some(t) = (along - n * along.dot(&n)).try_normalize(1e-300) else {
        return aligned;
    };
    let axes = [n, t, n.cross(&t)];
    let mut low = [f64::INFINITY; 3];
    let mut high = [f64::NEG_INFINITY; 3];
    for point in net.points() {
        let offset = point - x;
        for k in 0..3 {
            let c = offset.dot(&axes[k]);
            low[k] = low[k].min(c);
            high[k] = high[k].max(c);
        }
    }
    let turned = (0..3).map(|k| low[k].max(-high[k]).max(0.0).powi(2)).sum::<f64>().sqrt();
    // The projections are rounded; shave the bound by as much so it stays below the truth.
    let shave = 8.0 * f64::EPSILON * (lo.coords.amax().max(hi.coords.amax()).max(x.coords.amax()));
    aligned.max(turned - shave)
}

/// The ball round a set of vectors: the middle of their box, and the farthest of them from it.
/// Every convex combination of the set lies inside it.
fn ball(vectors: impl Iterator<Item = Vector3<f64>> + Clone) -> (Vector3<f64>, f64) {
    let (mut lo, mut hi) = (Vector3::repeat(f64::INFINITY), Vector3::repeat(f64::NEG_INFINITY));
    for v in vectors.clone() {
        lo = lo.inf(&v);
        hi = hi.sup(&v);
    }
    let centre = (lo + hi) * 0.5;
    let radius = vectors.map(|v| (v - centre).norm()).fold(0.0, f64::max);
    (centre, radius)
}

/// The least and the most `a · b` can be with `a` in one ball and `b` in another.
fn dot_bounds((a, ra): (Vector3<f64>, f64), (b, rb): (Vector3<f64>, f64)) -> (f64, f64) {
    let spread = ra * b.norm() + rb * a.norm() + ra * rb;
    let middle = a.dot(&b);
    (middle - spread, middle + spread)
}

/// What can be proved about where a piece's nearest point to `x` lies.
#[derive(Copy, Clone, Debug, PartialEq)]
enum Judgement {
    /// Half the squared distance is strictly convex over the whole piece, so the piece holds one
    /// minimum and a descent from anywhere in it reaches that minimum.
    Convex,
    /// The distance falls the same way across the whole piece along `u`, along `v`, or both:
    /// `Some(true)` toward the high side, `Some(false)` toward the low side. The piece's nearest
    /// point is then on that side.
    Falls { u: Option<bool>, v: Option<bool> },
    /// Neither: the piece must be halved to learn more.
    Unknown,
}

/// The ball round each of a net's rows of differences: the control points less `x`, both first
/// derivatives and the three second ones, each over the piece.
///
/// A derivative of a Bézier patch is a Bézier patch whose net is the differenced one, so each
/// derivative lies, everywhere in the piece, in the ball round its own difference net; and `S − x`
/// in the ball round the net less `x`.
struct Balls {
    r: (Vector3<f64>, f64),
    du: (Vector3<f64>, f64),
    dv: (Vector3<f64>, f64),
    duu: (Vector3<f64>, f64),
    duv: (Vector3<f64>, f64),
    dvv: (Vector3<f64>, f64),
}

fn balls(net: &Patch, x: Point3<f64>) -> Balls {
    let (p, q) = (net.degree_u(), net.degree_v());
    let at = |i: usize, j: usize| net.point(i, j).coords;
    let (pf, qf) = (p as f64, q as f64);
    let grid = |a: usize, b: usize| (0..a).flat_map(move |i| (0..b).map(move |j| (i, j)));
    Balls {
        r: ball(net.points().iter().map(|point| point - x)),
        du: ball(grid(p, q + 1).map(|(i, j)| (at(i + 1, j) - at(i, j)) * pf)),
        dv: ball(grid(p + 1, q).map(|(i, j)| (at(i, j + 1) - at(i, j)) * qf)),
        duu: ball(grid(p - 1, q + 1).map(|(i, j)| (at(i + 2, j) - at(i + 1, j) * 2.0 + at(i, j)) * (pf * (pf - 1.0)))),
        dvv: ball(grid(p + 1, q - 1).map(|(i, j)| (at(i, j + 2) - at(i, j + 1) * 2.0 + at(i, j)) * (qf * (qf - 1.0)))),
        duv: ball(grid(p, q).map(|(i, j)| (at(i + 1, j + 1) - at(i + 1, j) - at(i, j + 1) + at(i, j)) * (pf * qf))),
    }
}

/// The least `|S_w|² + (S − x) · S_ww` can be, for `S_w` in one ball and `S_ww` in another: the
/// second derivative of half the squared distance along one parameter.
fn bend_low(r: (Vector3<f64>, f64), first: (Vector3<f64>, f64), second: (Vector3<f64>, f64)) -> f64 {
    (first.0.norm() - first.1).max(0.0).powi(2) + dot_bounds(r, second).0
}

/// What can be proved about where the piece's nearest point to `x` lies; see [`Judgement`].
///
/// Convexity is read from the Hessian `JᵀJ + Σ rₖ ∇²Sₖ`: positive diagonal lower bounds whose
/// product beats the square of the off-diagonal's upper bound make it positive definite
/// everywhere in the piece. That proof can never be had where the nearest point is on an edge of
/// the patch seen from far off — the distance there is no minimum of the surface, only of its
/// range — so the slope is read as well: where `(S − x) · S_u` keeps one sign over the whole
/// piece, the distance falls that way along `u` throughout, and the piece's nearest point is on
/// that side. Both are conservative: a piece that fails them only costs another halving.
fn judge(net: &Patch, x: Point3<f64>) -> Judgement {
    let b = balls(net, x);
    let (gu_lo, gu_hi) = dot_bounds(b.r, b.du);
    let (gv_lo, gv_hi) = dot_bounds(b.r, b.dv);
    let falls = |lo: f64, hi: f64| {
        if hi < 0.0 {
            Some(true)
        } else if lo > 0.0 {
            Some(false)
        } else {
            None
        }
    };
    let (u, v) = (falls(gu_lo, gu_hi), falls(gv_lo, gv_hi));
    if u.is_some() || v.is_some() {
        return Judgement::Falls { u, v };
    }
    let huu = bend_low(b.r, b.du, b.duu);
    let hvv = bend_low(b.r, b.dv, b.dvv);
    let (uv_lo, uv_hi) = dot_bounds(b.du, b.dv);
    let (ruv_lo, ruv_hi) = dot_bounds(b.r, b.duv);
    let huv = (uv_lo + ruv_lo).abs().max((uv_hi + ruv_hi).abs());
    // A margin for the rounding of the bounds themselves: a piece on the edge of convexity is
    // halved rather than trusted.
    if huu > 0.0 && hvv > 0.0 && huu * hvv > huv * huv * (1.0 + 1e-6) {
        Judgement::Convex
    } else {
        Judgement::Unknown
    }
}

/// Whether the distance along one edge of a piece is proved strictly convex: the edge's own
/// control points, the curve along the other parameter.
fn edge_convex(points: &[Point3<f64>], x: Point3<f64>) -> bool {
    let n = points.len() - 1;
    let nf = n as f64;
    let at = |k: usize| points[k].coords;
    let r = ball(points.iter().map(|p| p - x));
    let first = ball((0..n).map(|k| (at(k + 1) - at(k)) * nf));
    let second = ball((0..n - 1).map(|k| (at(k + 2) - at(k + 1) * 2.0 + at(k)) * (nf * (nf - 1.0))));
    bend_low(r, first, second) > 0.0
}

/// One piece of the patch still in the running: its net, its range, and how near it could be.
struct Piece {
    bound: f64,
    /// Ties broken by the order pieces were made, so the search is the same search every time.
    order: u64,
    net: Patch,
    u: (f64, f64),
    v: (f64, f64),
    depth: u8,
}

impl PartialEq for Piece {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Piece {}
impl PartialOrd for Piece {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Piece {
    /// Reversed, so the standard max-heap hands out the *nearest* piece first.
    fn cmp(&self, other: &Self) -> Ordering {
        other.bound.total_cmp(&self.bound).then_with(|| other.order.cmp(&self.order))
    }
}

/// Which way the squared distance falls from `(u, v)` along each free parameter, with a parameter
/// held at a bound by a gradient pushing outward counted as held.
fn gradient(r: &Vector3<f64>, at: &PatchPoint, u: f64, v: f64, lo: (f64, f64), hi: (f64, f64)) -> (f64, f64, bool, bool) {
    let (gu, gv) = (r.dot(&at.du), r.dot(&at.dv));
    let held_u = (u <= lo.0 && gu > 0.0) || (u >= hi.0 && gu < 0.0);
    let held_v = (v <= lo.1 && gv > 0.0) || (v >= hi.1 && gv < 0.0);
    (if held_u { 0.0 } else { gu }, if held_v { 0.0 } else { gv }, held_u, held_v)
}

/// Whether `(u, v)` is a foot: the offset perpendicular to every tangent that is free to move.
fn stationary(r: &Vector3<f64>, at: &PatchPoint, u: f64, v: f64, lo: (f64, f64), hi: (f64, f64), noise: f64) -> bool {
    let rn = r.norm();
    if rn <= noise {
        return true;
    }
    let (gu, gv, _, _) = gradient(r, at, u, v, lo, hi);
    // The offset is only known to within the position's rounding, so close to the surface the
    // angle it can be held to is that rounding over the distance, not the cosine asked for.
    let tolerance = PERPENDICULAR * rn + 4.0 * noise;
    gu.abs() <= tolerance * at.du.norm() && gv.abs() <= tolerance * at.dv.norm()
}

/// Descent on half the squared distance, clamped to `[lo, hi]` in each parameter, from `start`.
/// Returns the foot it reached and whether that foot is stationary.
///
/// A parameter held at a bound by a gradient pushing outward is fixed and the step taken in the
/// other alone, which is what makes an edge or a corner a foot like any other. The step is
/// Newton's where the Hessian over the free parameters is positive definite, and the Hessian
/// shifted until it is where it is not — far beyond a concave region's centre of curvature —
/// which keeps the step a descent direction without the zigzag a plain Gauss–Newton step makes
/// against a clamp. Every step must lower the distance by a share of what its slope promised;
/// one that cannot is tried as a plain steepest descent before the run is called finished.
fn descend(patch: &Patch, x: Point3<f64>, start: (f64, f64), lo: (f64, f64), hi: (f64, f64), noise: f64) -> (Foot, bool) {
    let (mut u, mut v) = start;
    let mut at = patch.derivatives(u, v);
    let mut r = at.position - x;
    let mut f = r.norm_squared();
    for _ in 0..NEWTON_STEPS {
        if stationary(&r, &at, u, v, lo, hi, noise) {
            break;
        }
        let rn = f.sqrt();
        let (gu, gv, held_u, held_v) = gradient(&r, &at, u, v, lo, hi);
        let (juu, juv, jvv) = (at.du.dot(&at.du), at.du.dot(&at.dv), at.dv.dot(&at.dv));
        let (mut huu, mut huv, mut hvv) = (juu + r.dot(&at.duu), juv + r.dot(&at.duv), jvv + r.dot(&at.dvv));
        if held_u {
            (huu, huv) = (1.0, 0.0);
        }
        if held_v {
            (hvv, huv) = (1.0, 0.0);
        }
        // Shift the Hessian up to positive definite: its smaller eigenvalue, raised to a small
        // share of the metric's scale.
        let floor = 1e-6 * (juu + jvv).max(f64::MIN_POSITIVE);
        let smallest = 0.5 * (huu + hvv) - (0.25 * (huu - hvv).powi(2) + huv * huv).sqrt();
        if smallest < floor {
            let shift = floor - smallest;
            huu += shift;
            hvv += shift;
        }
        let det = huu * hvv - huv * huv;
        let newton = ((-hvv * gu + huv * gv) / det, (huv * gu - huu * gv) / det);
        let steepest = (-gu / juu.max(f64::MIN_POSITIVE), -gv / jvv.max(f64::MIN_POSITIVE));
        let slope_here = gu * gu + gv * gv;
        let mut moved = false;
        'directions: for (su, sv) in [newton, steepest] {
            let (su, sv) = (if held_u { 0.0 } else { su }, if held_v { 0.0 } else { sv });
            // The slope of half the squared distance along the step, which is negative.
            let promised = gu * su + gv * sv;
            if !(promised < 0.0) {
                continue;
            }
            let mut lambda = 1.0;
            while lambda > 1e-12 {
                let (nu, nv) = ((u + lambda * su).clamp(lo.0, hi.0), (v + lambda * sv).clamp(lo.1, hi.1));
                let next = patch.derivatives(nu, nv);
                let nr = next.position - x;
                let nf = nr.norm_squared();
                // Armijo on the squared distance; and, below the rounding of the position, where
                // the squared distance is flat and cannot tell two feet apart, a step that brings
                // the offset nearer perpendicular.
                let sufficient = nf <= f + 2.0e-4 * lambda * promised;
                let level = nf <= f + noise * (2.0 * rn + noise);
                let (ngu, ngv, _, _) = gradient(&nr, &next, nu, nv, lo, hi);
                if (nu != u || nv != v) && (sufficient || (level && ngu * ngu + ngv * ngv < slope_here)) {
                    (u, v, at, r, f) = (nu, nv, next, nr, nf);
                    moved = true;
                    break 'directions;
                }
                lambda *= 0.5;
            }
        }
        if !moved {
            break;
        }
    }
    let converged = stationary(&r, &at, u, v, lo, hi, noise);
    (Foot { u, v, at, distance: f.sqrt(), lower: f.sqrt(), place: place_of(u, v) }, converged)
}

/// The nearest point on `patch` to `x`, over the patch's own range `[0, 1]²`, with a proved lower
/// bound on the distance beside it ([`Foot::lower`]).
pub fn closest_point(patch: &Patch, x: Point3<f64>) -> Foot {
    let (lo, hi) = patch.control_bounds();
    // How far an evaluated position can sit from the true one: de Casteljau's rounding is a few
    // ulps of the largest coordinate in play, the query's included, since `S − x` is what is read.
    let magnitude = lo.coords.amax().max(hi.coords.amax()).max(x.coords.amax()).max(1.0);
    let tiny = 64.0 * f64::EPSILON * magnitude;
    let whole = ((0.0, 0.0), (1.0, 1.0));
    let finish = |from: Foot| {
        // Whatever piece a foot was found in, finish it over the whole patch: the true foot may be
        // just across that piece's border.
        let (again, _) = descend(patch, x, (from.u, from.v), whole.0, whole.1, tiny);
        if again.distance < from.distance { again } else { from }
    };

    // A good first answer makes the bound prune from the start: Newton from the middle, and from
    // the nearest corner.
    let mut best = descend(patch, x, (0.5, 0.5), whole.0, whole.1, tiny).0;
    let corner = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]
        .into_iter()
        .min_by(|a, b| (patch.evaluate(a.0, a.1) - x).norm().total_cmp(&(patch.evaluate(b.0, b.1) - x).norm()))
        .expect("four corners");
    let from_corner = descend(patch, x, corner, whole.0, whole.1, tiny).0;
    if from_corner.distance < best.distance {
        best = from_corner;
    }

    let slack = |best: &Foot| RELATIVE_SLACK * best.distance + tiny;
    // The least bound of every piece that was finished without proof.
    let mut unproved = f64::INFINITY;
    let mut order = 0;
    let mut pieces = BinaryHeap::new();
    pieces.push(Piece { bound: hull_bound(patch, x), order, net: patch.clone(), u: (0.0, 1.0), v: (0.0, 1.0), depth: 0 });
    let mut taken = 0;
    let mut left_open = f64::INFINITY;
    // The least bound of every piece set aside for being no nearer than the best found.
    let mut pruned = f64::INFINITY;
    while let Some(piece) = pieces.pop() {
        // Everything left is at least this far away, and the nearest found is no further.
        if piece.bound >= best.distance - slack(&best) {
            left_open = piece.bound;
            break;
        }
        taken += 1;
        if taken > PIECE_BUDGET {
            left_open = piece.bound;
            break;
        }
        let range = ((piece.u.0, piece.v.0), (piece.u.1, piece.v.1));
        let middle = (0.5 * (piece.u.0 + piece.u.1), 0.5 * (piece.v.0 + piece.v.1));
        match judge(&piece.net, x) {
            Judgement::Convex => {
                let (foot, converged) = descend(patch, x, middle, range.0, range.1, tiny);
                if foot.distance < best.distance {
                    best = finish(foot);
                }
                if converged {
                    continue;
                }
            }
            Judgement::Falls { u, v } => {
                // The side the distance falls toward, and whether that side is an edge of the
                // patch or a border shared with another piece.
                let side = |falls: Option<bool>, (low, high): (f64, f64)| {
                    falls.map(|toward_high| {
                        let at = if toward_high { high } else { low };
                        (at, toward_high, at <= 0.0 || at >= 1.0)
                    })
                };
                let (su, sv) = (side(u, piece.u), side(v, piece.v));
                // A nearest point on a border shared with another piece is that piece's too, and
                // is found or bounded there.
                if su.is_some_and(|(_, _, edge)| !edge) || sv.is_some_and(|(_, _, edge)| !edge) {
                    continue;
                }
                let (p, q) = (piece.net.degree_u(), piece.net.degree_v());
                // Falling both ways: the nearest point is that corner of the patch. Falling one
                // way onto an edge of the patch: it is on that edge, a curve along the other
                // parameter, found exactly if the distance along it is proved convex.
                let edge = match (su, sv) {
                    (Some((u_at, _, _)), Some((v_at, _, _))) => {
                        let (foot, _) = descend(patch, x, (u_at, v_at), (u_at, v_at), (u_at, v_at), tiny);
                        if foot.distance < best.distance {
                            best = finish(foot);
                        }
                        continue;
                    }
                    (Some((u_at, high, _)), None) => {
                        let i = if high { p } else { 0 };
                        let points: Vec<Point3<f64>> = (0..=q).map(|j| piece.net.point(i, j)).collect();
                        Some((points, (u_at, middle.1), (u_at, piece.v.0), (u_at, piece.v.1)))
                    }
                    (None, Some((v_at, high, _))) => {
                        let j = if high { q } else { 0 };
                        let points: Vec<Point3<f64>> = (0..=p).map(|i| piece.net.point(i, j)).collect();
                        Some((points, (middle.0, v_at), (piece.u.0, v_at), (piece.u.1, v_at)))
                    }
                    (None, None) => None,
                };
                if let Some((points, start, lo, hi)) = edge
                    && edge_convex(&points, x)
                {
                    let (foot, converged) = descend(patch, x, start, lo, hi, tiny);
                    if foot.distance < best.distance {
                        best = finish(foot);
                    }
                    if converged {
                        continue;
                    }
                }
            }
            Judgement::Unknown => {}
        }
        if piece.depth >= HARD_DEPTH {
            // At the floor and not proved: the piece's own minimum may be below anything a descent
            // found in it, by no more than its bound allows.
            let (foot, _) = descend(patch, x, middle, range.0, range.1, tiny);
            if foot.distance < best.distance {
                best = finish(foot);
            }
            unproved = unproved.min(piece.bound);
            continue;
        }
        let (um, vm) = (middle.0, middle.1);
        let halves = |net: &Patch, direction| net.split(direction, 0.5).expect("a half is inside the range");
        let (left, right) = halves(&piece.net, PatchDirection::U);
        for (net, u) in [(left, (piece.u.0, um)), (right, (um, piece.u.1))] {
            let (low, high) = halves(&net, PatchDirection::V);
            for (net, v) in [(low, (piece.v.0, vm)), (high, (vm, piece.v.1))] {
                // A piece of a piece is no nearer than the piece was: the parent's bound holds
                // for it too, and the child's own boxes may only tighten it.
                let bound = hull_bound(&net, x).max(piece.bound);
                if bound < best.distance - slack(&best) {
                    order += 1;
                    pieces.push(Piece { bound, order, net, u, v, depth: piece.depth + 1 });
                } else {
                    pruned = pruned.min(bound);
                }
            }
        }
    }
    // Polish: a foot is returned only once no descent from it can lower it further.
    for _ in 0..8 {
        let polished = finish(best);
        if polished.distance < best.distance {
            best = polished;
        } else {
            break;
        }
    }
    // Every part of the patch is in one of: a proved piece, whose minimum was found; a piece set
    // aside, no nearer than its own bound; an unproved piece at the floor; or a piece still on
    // the heap, none of whose bounds is below `left_open`.
    best.lower = best.distance.min(pruned).min(unproved).min(left_open).max(0.0);
    best
}

/// The signed distance to the patch, positive on the side its normal `S_u × S_v` faces — where
/// the foot is inside the patch.
///
/// `None` where the foot is on an edge or a corner. A free edge has no side: the offset there is
/// not along the normal, and either sign is wrong somewhere near it. Inside a quilt an edge is
/// shared and its sign comes from the neighbours' normals together; that is the quilt's to say,
/// not one patch's.
pub fn signed_distance(patch: &Patch, x: Point3<f64>) -> Option<(f64, Foot)> {
    let foot = closest_point(patch, x);
    (foot.place == FootPlace::Interior).then(|| {
        // The proved lower bound, not the found distance: a field built on this must not claim
        // more room than there is.
        let side = (x - foot.at.position).dot(&foot.at.normal());
        (if side < 0.0 { -foot.lower } else { foot.lower }, foot)
    })
}

/// A sheet thickened to the back of its surface, from the signed distance `s` to that surface:
/// the surface itself is the front, and the thickness `T` goes behind it.
///
/// `|s + T/2| − T/2`, which is `max(s, −s − T)`: the slab between the surface and its offset
/// `T` behind. Rounding appears only at the back; the front keeps every feature line it has.
///
/// **Not a distance everywhere the foot is inside the patch**, though it reads like one. Behind
/// the surface beyond `T` it is exact; in front, only while the sheet does not curl far enough
/// to show its back to the point — a roll measured reading long by its whole thickness there,
/// against back-face points nearer than the front it measured to. [`OneSidedSheet`] says so.
pub fn behind(s: f64, thickness: f64) -> f64 {
    (s + 0.5 * thickness).abs() - 0.5 * thickness
}

/// A patch given a thickness centred on it: every point within `T/2` of the patch.
///
/// **An exact distance everywhere**, because the distance to a set less a constant is the
/// distance to that set's offset. Open edges and corners come out rounded with radius `T/2`,
/// which is what the offset of an edge is.
#[derive(Clone, Debug)]
pub struct CentredSheet {
    /// The patch the sheet is centred on.
    pub patch: Patch,
    /// The whole thickness, in millimetres.
    pub thickness: f64,
}

impl CentredSheet {
    /// A sheet of `thickness` about `patch`. A thickness below nought is taken as nought.
    pub fn new(patch: Patch, thickness: f64) -> Self {
        Self { patch, thickness: thickness.max(0.0) }
    }
}

impl ScalarField for CentredSheet {
    /// The proved lower bound on the distance to the patch, less half the thickness: never more
    /// than the true distance, and equal to it wherever the search finished (see [`Foot::lower`]).
    fn distance(&self, p: Point3<f64>) -> f64 {
        closest_point(&self.patch, p).lower - 0.5 * self.thickness
    }

    fn normal(&self, p: Point3<f64>) -> Option<Vector3<f64>> {
        self.distance_and_normal(p).1
    }

    /// The patch's own normal wherever the foot is inside it, turned to face the query.
    ///
    /// Not the offset direction `(x − f)/d`, which is the same thing in exact arithmetic and
    /// carries the foot's rounding into every highlight; the patch normal is analytic at the
    /// foot and is what the surface's shading should be. At an edge or corner the offset
    /// direction is the true normal of the rounded end, and is used; and so it is inside, where
    /// the patch has no tangent plane at the foot.
    fn distance_and_normal(&self, p: Point3<f64>) -> (f64, Option<Vector3<f64>>) {
        let foot = closest_point(&self.patch, p);
        let offset = p - foot.at.position;
        let normal = match foot.place {
            FootPlace::Interior => foot
                .at
                .unit_normal()
                .map(|n| if offset.dot(&n) < 0.0 { -n } else { n })
                .or_else(|| offset.try_normalize(1e-300)),
            _ => offset.try_normalize(1e-300).or_else(|| foot.at.unit_normal()),
        };
        (foot.lower - 0.5 * self.thickness, normal)
    }

    fn normalization(&self) -> Normalization {
        Normalization::Distance
    }

    /// Read from both of the centre's answers. Above, the found distance: every value in the box is
    /// a lower bound on a true distance, and no true distance in the box exceeds the centre's by
    /// more than the half-diagonal. Below, the proved one, less what the search could not rule out
    /// at the centre — a value elsewhere in the box sits below its own true distance by no more
    /// than the search's slack there, which is as small as the centre's wherever the search
    /// finished — and never less than the gap between the box and the patch's control box, which
    /// holds whatever the search did.
    fn interval(&self, lo: Point3<f64>, hi: Point3<f64>) -> (f64, f64) {
        let centre = Point3::from((lo.coords + hi.coords) * 0.5);
        let slack = (hi - lo).norm() * 0.5;
        let foot = closest_point(&self.patch, centre);
        let half = 0.5 * self.thickness;
        let (clo, chi) = self.patch.control_bounds();
        let apart = Vector3::from_fn(|k, _| (clo[k] - hi[k]).max(lo[k] - chi[k]).max(0.0)).norm();
        let below = foot.lower - slack - 2.0 * foot.doubt() - 2.0 * RELATIVE_SLACK * foot.distance;
        (below.max(apart) - half, foot.distance + slack - half)
    }
}

/// A patch given a thickness behind it: the front is the patch itself, and the thickness `T` goes
/// back along its normals.
///
/// # The solid, and why its value promises only a sign
///
/// The solid is every point `S − rN` for `r` from 0 to `T` — the patch swept back along its unit
/// normals — closed along each free edge by the ruled wall of those normals, square to both faces.
/// That is the wall rule: at a foot inside the patch the value is [`behind`]; at a foot on an edge
/// or a corner, the query is outside unless it lies on that foot's own normal segment, and the
/// value is the distance to that segment, `√(α² + m(β)²)`, with `β` the offset along the normal,
/// `α` the offset across it and `m` how far `β` lies outside `[−T, 0]`.
///
/// The sign is that solid's, provided `T` is below the patch's normal reach, so the normal
/// segments do not cross. The magnitude is not a distance and is not a bound either: beside a
/// wall whose edge turns or twists it reads long, and where the sheet curls far enough to show
/// its back to a point in front it reads long by up to `T`, against points of the back that are
/// nearer than the front it measured to. So the field reports [`Normalization::SignOnly`], and
/// carries an honest clearance beside its value: `max(d − T, 0)` outside, with `d` the distance to
/// the patch — every point of the solid is within `T` of the patch — and nought inside.
///
/// Measured by an independent design check against a brute-force model of the swept solid: the
/// sign agreed everywhere on ten patches, the value was exact outside a flat sheet of any outline,
/// and the clearance never read long.
#[derive(Clone, Debug)]
pub struct OneSidedSheet {
    /// The patch that is the sheet's front face.
    pub patch: Patch,
    /// The whole thickness, in millimetres, behind the side the patch's normal `S_u × S_v` faces.
    pub thickness: f64,
}

impl OneSidedSheet {
    /// A sheet of `thickness` behind `patch`. A thickness below nought is taken as nought.
    pub fn new(patch: Patch, thickness: f64) -> Self {
        Self { patch, thickness: thickness.max(0.0) }
    }

    /// The value, the clearance, the normal and the foot, all from one search.
    fn read(&self, x: Point3<f64>) -> (f64, f64, Option<Vector3<f64>>, Foot) {
        let t = self.thickness;
        let foot = closest_point(&self.patch, x);
        let d = foot.lower;
        let offset = x - foot.at.position;
        let Some(n) = foot.at.unit_normal() else {
            // No tangent plane at the foot, so no side: read as outside, by the distance to the
            // patch, which is never more than the distance to the solid's own boundary there.
            return (d, (d - t).max(0.0), offset.try_normalize(1e-300), foot);
        };
        let beta = offset.dot(&n);
        let (value, normal) = match foot.place {
            FootPlace::Interior => {
                let s = if beta < 0.0 { -d } else { d };
                // Front of the slab or back: the gradient of `|s + T/2| − T/2`.
                (behind(s, t), Some(if s + 0.5 * t >= 0.0 { n } else { -n }))
            }
            FootPlace::Edge(_) | FootPlace::Corner => {
                let across = offset - n * beta;
                let alpha = across.norm();
                let m = beta.max(-beta - t).max(0.0);
                let noise = 64.0 * f64::EPSILON * x.coords.amax().max(1.0);
                if alpha <= noise && m == 0.0 {
                    // On the foot's own normal segment: inside, by the nearer face.
                    let value = -(-beta).min(t + beta);
                    (value, Some(if -beta <= t + beta { n } else { -n }))
                } else {
                    let value = (alpha * alpha + m * m).sqrt();
                    let along = if beta > 0.0 { n * m } else if beta < -t { -n * m } else { Vector3::zeros() };
                    (value, (across + along).try_normalize(1e-300))
                }
            }
        };
        let clearance = if value > 0.0 { (d - t).max(0.0) } else { 0.0 };
        (value, clearance, normal, foot)
    }
}

impl ScalarField for OneSidedSheet {
    fn distance(&self, p: Point3<f64>) -> f64 {
        self.read(p).0
    }

    fn clearance(&self, p: Point3<f64>) -> f64 {
        self.read(p).1
    }

    fn distance_and_clearance(&self, p: Point3<f64>) -> (f64, f64) {
        let (value, clearance, _, _) = self.read(p);
        (value, clearance)
    }

    /// The patch's own normal at a foot inside it, turned to the face nearer the query; at an edge
    /// foot, the direction away from the foot's normal segment.
    ///
    /// Owed: inside the sheet near a wall the nearest boundary is the wall, whose normal is square
    /// to the face normal given here.
    fn normal(&self, p: Point3<f64>) -> Option<Vector3<f64>> {
        self.read(p).2
    }

    fn distance_and_normal(&self, p: Point3<f64>) -> (f64, Option<Vector3<f64>>) {
        let (value, _, normal, _) = self.read(p);
        (value, normal)
    }

    fn normalization(&self) -> Normalization {
        Normalization::SignOnly
    }

    /// No bound: the value can jump, at a wall the sheet's edge turns along.
    fn lipschitz(&self) -> f64 {
        f64::INFINITY
    }

    fn feature_size(&self) -> Option<f64> {
        Some(self.thickness)
    }

    /// Both channels enclosed, from the envelope `max(−d, d − T) ≤ value ≤ d` with `d` the distance
    /// to the patch, and `0 ≤ clearance ≤ max(d − T, 0)`: above, the found distance at the centre
    /// plus the half-diagonal; below, the proved one less the half-diagonal and `T`, as
    /// [`CentredSheet::interval`] reads it, and never below `−T/2`, the deepest any point of a slab
    /// `T` thick can be. Tightened from below by the gap to the control box, which holds whatever
    /// the search did.
    fn interval(&self, lo: Point3<f64>, hi: Point3<f64>) -> (f64, f64) {
        let centre = Point3::from((lo.coords + hi.coords) * 0.5);
        let slack = (hi - lo).norm() * 0.5;
        let foot = closest_point(&self.patch, centre);
        let t = self.thickness;
        let (clo, chi) = self.patch.control_bounds();
        let apart = Vector3::from_fn(|k, _| (clo[k] - hi[k]).max(lo[k] - chi[k]).max(0.0)).norm();
        let below = foot.lower - slack - 2.0 * foot.doubt() - 2.0 * RELATIVE_SLACK * foot.distance;
        ((below.max(apart) - t).max(-0.5 * t), foot.distance + slack)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{gradient_deviation, overstatement, probe_directions};

    fn probes(seed: u64, n: usize, lo: Point3<f64>, hi: Point3<f64>) -> Vec<Point3<f64>> {
        let mut s = seed;
        let mut next = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        (0..n).map(|_| Point3::from(Vector3::from_fn(|k, _| lo[k] + (hi[k] - lo[k]) * next()))).collect()
    }

    /// Flat on z = 0 over 100 × 80, unevenly spaced in both directions, facing +z.
    fn flat() -> Patch {
        let rows = (0..=4)
            .map(|i| {
                (0..=3)
                    .map(|j| {
                        let (s, t) = (i as f64 / 4.0, j as f64 / 3.0);
                        Point3::new(100.0 * s.powf(1.5), 80.0 * (t + 0.2 * t * (1.0 - t)), 0.0)
                    })
                    .collect()
            })
            .collect();
        Patch::from_rows(rows).unwrap()
    }

    /// Curved both ways and unevenly parametrised: degree 5 by 4.
    fn wavy() -> Patch {
        let rows = (0..=5)
            .map(|i| {
                (0..=4)
                    .map(|j| {
                        let (a, b) = (i as f64, j as f64);
                        Point3::new(20.0 * a + 2.0 * (b * 1.7).sin(), 20.0 * b + 1.5 * (a * 1.3).cos(), 12.0 * (0.8 * a).sin() * (0.6 * b).cos())
                    })
                    .collect()
            })
            .collect();
        Patch::from_rows(rows).unwrap()
    }

    /// Distance from `p` to the rectangle `[0, 100] × [0, 80]` in the plane z = 0.
    fn to_rectangle(p: Point3<f64>) -> f64 {
        let dx = (-p.x).max(p.x - 100.0).max(0.0);
        let dy = (-p.y).max(p.y - 80.0).max(0.0);
        (dx * dx + dy * dy + p.z * p.z).sqrt()
    }

    /// The acceptance property for a flat patch: both sheets are the analytic slab — the centred
    /// one everywhere, its ends rounded; the one thickened behind wherever its foot is inside.
    #[test]
    fn a_flat_patch_sheet_is_the_slab_it_should_be() {
        let patch = flat();
        let sheet = CentredSheet::new(patch.clone(), 4.0);
        for p in probes(7, 400, Point3::new(-20.0, -20.0, -15.0), Point3::new(120.0, 100.0, 15.0)) {
            let want = to_rectangle(p) - 2.0;
            assert!((sheet.distance(p) - want).abs() < 1e-9, "centred at {p}: {} against {want}", sheet.distance(p));
            let inside = p.x > 1e-6 && p.x < 100.0 - 1e-6 && p.y > 1e-6 && p.y < 80.0 - 1e-6;
            match signed_distance(&patch, p) {
                Some((s, _)) => {
                    assert!(inside, "a foot inside the patch for a point beyond its edge, {p}");
                    assert!((s - p.z).abs() < 1e-9, "signed at {p}: {s}");
                    let slab = p.z.max(-p.z - 4.0);
                    assert!((behind(s, 4.0) - slab).abs() < 1e-9, "behind at {p}");
                }
                None => assert!(!inside, "no foot inside the patch for {p}, which is over it"),
            }
        }
    }

    /// The nearest of a dense sweep of a patch's own points to `x`: a distance the true one cannot
    /// exceed, and within the sweep's spacing of it.
    fn swept(samples: &[Point3<f64>], x: Point3<f64>) -> f64 {
        samples.iter().map(|s| (s - x).norm()).fold(f64::INFINITY, f64::min)
    }

    fn sweep(patch: &Patch, n: usize) -> Vec<Point3<f64>> {
        (0..=n)
            .flat_map(|a| (0..=n).map(move |b| (a as f64 / n as f64, b as f64 / n as f64)))
            .map(|(u, v)| patch.evaluate(u, v))
            .collect()
    }

    /// Alternating rows, so a far query sees ridges whose minima are all about equally near.
    fn ripple() -> Patch {
        let rows = (0..=9)
            .map(|i| {
                let z = if i % 2 == 0 { 20.0 } else { -20.0 };
                (0..=3).map(|j| Point3::new(100.0 * i as f64 / 9.0, 80.0 * j as f64 / 3.0, z)).collect()
            })
            .collect();
        Patch::from_rows(rows).unwrap()
    }

    /// Alternating in both directions: a field of bumps and hollows, degree 9 each way.
    fn egg_crate() -> Patch {
        let rows = (0..=9)
            .map(|i| {
                (0..=9)
                    .map(|j| {
                        let z = if (i + j) % 2 == 0 { 40.0 } else { -40.0 };
                        Point3::new(100.0 * i as f64 / 9.0, 100.0 * j as f64 / 9.0, z)
                    })
                    .collect()
            })
            .collect();
        Patch::from_rows(rows).unwrap()
    }

    /// The nearest point found is the nearest point there is, against a dense sweep of the patch:
    /// never beaten by any sampled point, within the sweep's spacing of the best, and with a proved
    /// lower bound no higher than any of them. **Far as well as near**: a rule that trusted a piece
    /// for being small beside its distance passed this at 25 mm and missed by 2 mm at 300, and by
    /// 17 mm on the bumps.
    #[test]
    fn the_foot_is_the_global_nearest_far_and_near() {
        for (name, patch) in [("wavy", wavy()), ("ripple", ripple()), ("egg crate", egg_crate())] {
            let n = 240;
            let samples = sweep(&patch, n);
            // The widest step between neighbouring samples: the true nearest point is within it
            // of some sample, so the sweep's best can read long by no more than that.
            let spacing = (0..=n)
                .flat_map(|a| (0..n).map(move |b| (a, b)))
                .map(|(a, b)| {
                    let along_v = (samples[a * (n + 1) + b + 1] - samples[a * (n + 1) + b]).norm();
                    let along_u = if a < n { (samples[(a + 1) * (n + 1) + b] - samples[a * (n + 1) + b]).norm() } else { 0.0 };
                    along_u.max(along_v)
                })
                .fold(0.0, f64::max);
            for (box_lo, box_hi, n) in [
                (Point3::new(-10.0, -10.0, -25.0), Point3::new(110.0, 90.0, 25.0), 40),
                (Point3::new(-410.0, -410.0, -425.0), Point3::new(510.0, 490.0, 425.0), 160),
            ] {
                for x in probes(11, n, box_lo, box_hi) {
                    let foot = closest_point(&patch, x);
                    let best = swept(&samples, x);
                    assert!(foot.distance <= best + 1e-9, "{name} at {x}: a sample is nearer, {best} against {}", foot.distance);
                    assert!(best - foot.distance <= spacing, "{name} at {x}: the sweep's best is {best}, the foot {}", foot.distance);
                    assert!(foot.lower <= foot.distance && foot.lower <= best + 1e-9, "{name} at {x}: lower {} above a sample", foot.lower);
                    assert!(foot.doubt() <= 1e-9 * foot.distance + 1e-9, "{name} at {x}: the search left {} unproved", foot.doubt());
                    assert!(((foot.at.position - x).norm() - foot.distance).abs() < 1e-12 * foot.distance.max(1.0));
                }
            }
        }
    }

    /// Where the nearest point is an edge and the middle of the patch is a saddle of the distance,
    /// the descent must end stationary on the edge, not stalled a few thousandths away zigzagging
    /// off the clamp.
    #[test]
    fn a_foot_beside_a_saddle_ends_stationary_on_its_edge() {
        let rows = (0..=3)
            .map(|i| {
                (0..=3)
                    .map(|j| {
                        let (s, t) = (i as f64 / 3.0, j as f64 / 3.0);
                        Point3::new(100.0 * s, 80.0 * t, 32.0 * (s - 0.5) * (t - 0.5))
                    })
                    .collect()
            })
            .collect();
        let saddle = Patch::from_rows(rows).unwrap();
        let x = Point3::new(-30.0, 120.0, 250.0);
        let foot = closest_point(&saddle, x);
        assert_eq!(foot.place, FootPlace::Edge(PatchSide::U0), "{foot:?}");
        assert!((foot.distance - 262.554023745).abs() < 1e-6, "{}", foot.distance);
        let r = foot.at.position - x;
        assert!(r.dot(&foot.at.dv).abs() <= 1e-9 * r.norm() * foot.at.dv.norm(), "not perpendicular along the edge");
    }

    /// A net that doubles back on itself puts two sheets of the surface a fraction of a millimetre
    /// apart inside one small piece. A piece is trusted to one descent only when it is proved to
    /// hold one minimum, so a query just off either sheet finds the sheet it is beside.
    #[test]
    fn a_fold_is_halved_until_each_sheet_is_its_own_piece() {
        for (p, apex) in [(3, 0.47), (5, 0.3), (7, 0.62), (9, 0.55)] {
            let rows = (0..=p)
                .map(|i| {
                    let s = i as f64 / p as f64;
                    let tent = 1.0 - (s - apex).abs() / f64::max(apex, 1.0 - apex);
                    (0..=4).map(|j| Point3::new(100.0 * j as f64 / 4.0, 40.0 * tent, 0.05 * s)).collect()
                })
                .collect();
            let hairpin = Patch::from_rows(rows).unwrap();
            for k in 0..60 {
                let u0 = (apex - 0.06 + 0.12 * k as f64 / 59.0).clamp(0.01, 0.99);
                let v0 = 0.3 + 0.4 * ((k * 7) % 11) as f64 / 10.0;
                let at = hairpin.derivatives(u0, v0);
                let Some(n) = at.unit_normal() else { continue };
                for eps in [1e-6, 1e-4, -1e-4, 1e-2] {
                    let x = at.position + n * eps;
                    let foot = closest_point(&hairpin, x);
                    // The point it was built from is |eps| away, so the foot can be no further.
                    let bound = f64::abs(eps) * (1.0 + 1e-9) + 1e-9;
                    assert!(foot.distance <= bound, "degree {p} apex {apex} at u {u0}, eps {eps}: {}", foot.distance);
                }
            }
        }
    }

    /// A trough: two walls and a floor. From these points Newton started in the middle of the
    /// patch stops on the floor, a real local minimum, and the nearer wall is the answer — so the
    /// test fails if the search is only seeds and Newton.
    #[test]
    fn near_a_fold_the_nearer_of_two_minima_is_the_one_found() {
        let section = [(-30.0, 40.0), (-36.0, -12.0), (0.0, -14.0), (36.0, -12.0), (30.0, 40.0)];
        let rows = section
            .iter()
            .map(|&(y, z)| (0..=3).map(|j| Point3::new(100.0 * j as f64 / 3.0, y, z)).collect())
            .collect();
        let trough = Patch::from_rows(rows).unwrap();
        for x in [Point3::new(50.0, 0.2, 24.0), Point3::new(50.0, 0.05, 24.0)] {
            // Straight and evenly spaced along x, so the foot is in the query's own section and a
            // fine walk over `u` there, polished by golden section, is the true answer.
            let v = x.x / 100.0;
            let at = |u: f64| (trough.evaluate(u, v) - x).norm();
            let walk = 20_000;
            let k = (0..=walk).min_by(|&a, &b| at(a as f64 / walk as f64).total_cmp(&at(b as f64 / walk as f64))).unwrap();
            let (mut a, mut b) = (((k as f64 - 1.0) / walk as f64).max(0.0), ((k as f64 + 1.0) / walk as f64).min(1.0));
            let g = 0.5 * (5f64.sqrt() - 1.0);
            for _ in 0..80 {
                let (c, d) = (b - g * (b - a), a + g * (b - a));
                if at(c) < at(d) { b = d } else { a = c }
            }
            let truth = at(0.5 * (a + b));
            let from_middle = descend(&trough, x, (0.5, 0.5), (0.0, 0.0), (1.0, 1.0), 1e-12).0;
            assert!(from_middle.distance > truth + 1e-3, "at {x} the middle start finds the answer, so this query tests nothing");
            let foot = closest_point(&trough, x);
            assert!((foot.distance - truth).abs() < 1e-9, "at {x}: {} against {truth}", foot.distance);
        }
    }

    #[test]
    fn the_centred_sheet_has_unit_gradient_away_from_its_medial_axis() {
        let sheet = CentredSheet::new(wavy(), 3.0);
        // Over the patch and a little off it, outside the sheet but nearer the patch than any
        // centre of curvature: where the distance is smooth.
        let points: Vec<Point3<f64>> = probes(5, 200, Point3::new(5.0, 5.0, -20.0), Point3::new(95.0, 75.0, 20.0))
            .into_iter()
            .filter(|&p| {
                let d = sheet.distance(p);
                d > 0.5 && d < 6.0
            })
            .collect();
        assert!(points.len() > 30, "only {} usable points", points.len());
        let worst = gradient_deviation(&sheet, &points, 1e-4);
        assert!(worst < 1e-5, "gradient magnitude strays from 1 by {worst}");
    }

    #[test]
    fn the_centred_sheet_never_claims_more_room_than_there_is() {
        let sheet = CentredSheet::new(wavy(), 2.0);
        let points = probes(9, 16, Point3::new(-15.0, -15.0, -30.0), Point3::new(115.0, 95.0, 30.0));
        let worst = overstatement(&sheet, &points, &probe_directions(), 0.1, 1.2);
        assert!(worst <= 0.1, "a march overshot the surface by {worst} mm");
    }

    #[test]
    fn the_sheet_normal_is_the_patch_normal_where_the_foot_is_inside() {
        let patch = wavy();
        let sheet = CentredSheet::new(patch.clone(), 2.0);
        for p in probes(3, 60, Point3::new(10.0, 10.0, -15.0), Point3::new(90.0, 70.0, 15.0)) {
            let foot = closest_point(&patch, p);
            if foot.place != FootPlace::Interior {
                continue;
            }
            let n = sheet.normal(p).unwrap();
            let offset = (p - foot.at.position).normalize();
            assert!((n - offset).norm() < 1e-9, "at {p}: {n} against the offset {offset}");
            assert!(n.cross(&foot.at.normal()).norm() < 1e-12 * foot.at.normal().norm(), "along the patch normal");
        }
    }

    #[test]
    fn the_interval_contains_every_value_in_its_box() {
        let sheet = CentredSheet::new(wavy(), 2.0);
        for (lo, hi) in [
            (Point3::new(10.0, 10.0, -5.0), Point3::new(30.0, 25.0, 5.0)),
            (Point3::new(-40.0, -40.0, 40.0), Point3::new(-20.0, -10.0, 60.0)),
            (Point3::new(60.0, 20.0, 10.0), Point3::new(140.0, 120.0, 90.0)),
        ] {
            let (a, b) = sheet.interval(lo, hi);
            for p in probes(1, 60, lo, hi) {
                let d = sheet.distance(p);
                assert!(a <= d && d <= b, "{d} outside [{a}, {b}] at {p}");
            }
        }
    }

    #[test]
    fn repeated_evaluation_is_bit_identical() {
        let sheet = CentredSheet::new(wavy(), 2.0);
        for p in probes(13, 30, Point3::new(-10.0, -10.0, -20.0), Point3::new(110.0, 90.0, 20.0)) {
            let first = sheet.distance_and_normal(p);
            for _ in 0..3 {
                assert_eq!(sheet.distance_and_normal(p), first, "at {p}");
            }
        }
    }

    /// The signed distance to the box `[0, 100] × [0, 80] × [−t, 0]`.
    fn to_prism(p: Point3<f64>, t: f64) -> f64 {
        let centre = Vector3::new(50.0, 40.0, -0.5 * t);
        let half = Vector3::new(50.0, 40.0, 0.5 * t);
        let q = (p.coords - centre).abs() - half;
        q.sup(&Vector3::zeros()).norm() + q.max().min(0.0)
    }

    /// Behind a flat sheet the solid is a prism, whatever the outline, and outside it the wall rule
    /// is its exact distance: the square wall at each free edge, with no bead and no rounding.
    /// Inside, only the sign is promised.
    #[test]
    fn a_flat_one_sided_sheet_is_its_prism_outside() {
        let t = 3.0;
        let sheet = OneSidedSheet::new(flat(), t);
        assert_eq!(sheet.normalization(), Normalization::SignOnly);
        for p in probes(17, 600, Point3::new(-20.0, -20.0, -15.0), Point3::new(120.0, 100.0, 15.0)) {
            let truth = to_prism(p, t);
            let (value, clearance) = sheet.distance_and_clearance(p);
            assert_eq!(value <= 0.0, truth <= 0.0, "the side at {p}: {value} against {truth}");
            if truth > 0.0 {
                assert!((value - truth).abs() < 1e-9, "outside at {p}: {value} against {truth}");
                assert!(clearance <= truth + 1e-9 && clearance >= 0.0, "clearance {clearance} at {p}, true {truth}");
            } else {
                assert_eq!(clearance, 0.0, "nothing is claimed inside");
            }
        }
    }

    /// The clearance is the number a tracer steps by, so it must never read long: against points
    /// of the solid itself — the patch swept back along its normals — none is nearer the query
    /// than the clearance says.
    #[test]
    fn a_one_sided_sheets_clearance_never_reads_long() {
        let patch = wavy();
        let t = 2.0;
        let sheet = OneSidedSheet::new(patch.clone(), t);
        let n = 120;
        let mut cloud = Vec::new();
        for a in 0..=n {
            for b in 0..=n {
                let at = patch.derivatives(a as f64 / n as f64, b as f64 / n as f64);
                let normal = at.unit_normal().unwrap();
                for k in 0..=4 {
                    cloud.push(at.position - normal * (t * k as f64 / 4.0));
                }
            }
        }
        for p in probes(23, 120, Point3::new(-30.0, -30.0, -30.0), Point3::new(130.0, 110.0, 30.0)) {
            let clearance = sheet.clearance(p);
            let nearest = cloud.iter().map(|c| (c - p).norm()).fold(f64::INFINITY, f64::min);
            assert!(clearance <= nearest + 1e-9, "at {p} the clearance {clearance} passes a point of the solid {nearest} away");
        }
        let worst = overstatement(&sheet, &probes(29, 16, Point3::new(-15.0, -15.0, -30.0), Point3::new(115.0, 95.0, 30.0)), &probe_directions(), 0.1, 1.2);
        assert!(worst <= 0.1, "a march by the clearance overshot by {worst} mm");
    }

    #[test]
    fn a_one_sided_sheets_interval_encloses_its_values_and_its_clearances() {
        let sheet = OneSidedSheet::new(wavy(), 2.0);
        for (lo, hi) in [
            (Point3::new(10.0, 10.0, -5.0), Point3::new(30.0, 25.0, 5.0)),
            (Point3::new(-40.0, -40.0, 40.0), Point3::new(-20.0, -10.0, 60.0)),
            (Point3::new(95.0, 20.0, -10.0), Point3::new(140.0, 60.0, 10.0)),
        ] {
            let (a, b) = sheet.interval(lo, hi);
            for p in probes(3, 80, lo, hi) {
                let (value, clearance) = sheet.distance_and_clearance(p);
                assert!(a <= value && value <= b, "value {value} outside [{a}, {b}] at {p}");
                assert!(a <= clearance && clearance <= b, "clearance {clearance} outside [{a}, {b}] at {p}");
            }
        }
    }
}

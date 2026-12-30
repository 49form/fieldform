// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! The blend: the smooth minimum a fillet is made of, its bound and taper, and what it divides by.

use super::graph_lipschitz;
use fieldform_scene::{BooleanOp, Document, Graph, NodeId};

/// Smooth minimum: a fillet of radius `k` where two surfaces meet, at the continuity the
/// exponent selects.
///
/// ```text
/// f(a, b) = max(k, min(a, b)) − ( (k−a)₊ⁿ + (k−b)₊ⁿ )^(1/n)
/// ```
///
/// # Why the radius is the radius
///
/// At n = 2 this is a quarter circle: on two perpendicular walls the profile has constant
/// curvature 1/k along its whole length, and the surface sits where a ball of radius k rolled
/// into the corner would touch. Both measurements agree, which is what makes it honest to
/// call the number a radius.
///
/// The polynomial smooth minimum this replaced did not have that property. The same k
/// measured 0.707 k by curvature at the apex and 0.854 k by where the surface sat, because
/// the profile is not an arc at all — so there was no radius to report, only a blend size.
/// It also perturbed each surface across a band 2k wide, where on two walls meeting
/// transversally this one stops k from the join. `blend_profile` in fieldform-field's examples
/// reproduces both tables.
///
/// # The region it changes
///
/// ```text
/// Z = { p : a(p) < k  and  b(p) < k }
/// ```
///
/// Wherever *not both* operands read under `k`, one of `(k−a)₊`, `(k−b)₊` is zero, the n-norm
/// is the other gap, and the expression collapses to `min(a, b)`: the zero set is the hard
/// boolean's there, exactly.
///
/// **Z is not "within k of the join".** For two surfaces crossing transversally it is a band
/// about the join near the surface, which is the case the radius is named for. But it also
/// holds the whole overlap interior of two unioned bodies, and *any face the operands share or
/// nearly share*, however far from a join: on coplanar tops a = b, and the blended top sits
/// `k(1 − 2^(−1/n))` above the hard one — 0.293 k at G1 — over the whole overlap.
/// `a_shared_face_under_a_blend_rises_by_the_documented_amount` holds that number, and
/// the blend-integrity-spec design note §1 is the statement this paragraph follows.
///
/// # What this returns is not what a blend reports
///
/// This is the raw form, and inside Z its slope reaches 2^(1/n) where the operand gradients
/// are parallel -- and above a shared face it overstates *outside* Z as well, by the height
/// the face rose. [`blend`] reports [`blend_bound`] instead, which has this form's zero set and
/// never overstates; nothing but that, the tapering path and the tests that measure the
/// profile should call this directly.
pub(crate) fn smooth_min(a: f64, b: f64, k: f64, exponent: f64) -> f64 {
    if k <= 0.0 {
        return a.min(b);
    }
    let x = (k - a).max(0.0);
    let y = (k - b).max(0.0);
    let n = exponent;
    k.max(a.min(b)) - (x.powf(n) + y.powf(n)).powf(1.0 / n)
}

/// Bounds [`smooth_min`] over intervals of its operands.
///
/// The blend never exceeds a hard `min` — a fillet only ever adds material — so the upper end
/// is the hard union's. For the lower end, write `m` for `min(a, b)`: below `k` the blend is
/// `m` minus the amount the n-norm exceeds the larger of the two gaps, which is at most
/// `(2^(1/n) − 1)(k − m)`, and at or above `k` it is exactly `m`. That bound grows with depth
/// rather than being the constant `k/4` the polynomial blend allowed, which is the price of
/// the exponent family being exact at the surface — see [`smooth_min`].
pub(crate) fn smooth_min_interval(
    (a_lo, a_hi): (f64, f64),
    (b_lo, b_hi): (f64, f64),
    k: f64,
    exponent: f64,
) -> (f64, f64) {
    let hi = a_hi.min(b_hi);
    let lo = a_lo.min(b_lo);
    if k <= 0.0 {
        return (lo, hi);
    }
    let slack = (2f64.powf(1.0 / exponent) - 1.0) * (k - lo).max(0.0);
    (lo - slack, hi)
}

/// The blended form of each boolean.
///
/// Subtraction and intersection are the same fillet with signs flipped: subtracting `b` is
/// intersecting with its complement, and the complement of a distance field is its negation,
/// so a smooth maximum is a smooth minimum of the negated operands.
///
/// **Divided by [`blend_divisor`], which moves no surface.** In its zone the smooth minimum's
/// gradient is the two operand gradients under weights of unit conjugate norm, and where ∇a
/// and ∇b are parallel — a face the operands share — its magnitude is 2^(1/n), so the
/// undivided value overstated the distance by that factor on both sides of the raised face
/// (blend-integrity-spec §2.2). A positive constant leaves every zero crossing, and so every
/// fillet radius, exactly where it was.
///
/// `k_eff` is the radius *this point* gets — `k` itself unless a critical surface is near, see
/// [`tapered`] — and `taper` is what that costs the divisor.
pub(crate) fn blend(op: BooleanOp, a: f64, b: f64, k: f64, exponent: f64, k_eff: f64, taper: f64) -> f64 {
    // A part with critical marks tapers its fillets through a form of its own, and that form
    // keeps the constant divisor its proof was made for. Everything else is bounded exactly.
    let tapering = taper > 0.0 || k_eff < k;
    let form = |a: f64, b: f64| {
        if !tapering {
            blend_bound(a, b, k, exponent)
        } else if k_eff < k {
            smooth_min_tapering(a, b, k_eff, exponent)
        } else {
            smooth_min(a, b, k, exponent)
        }
    };
    let raw = match op {
        BooleanOp::Union => form(a, b),
        BooleanOp::Difference => -form(-a, b),
        BooleanOp::Intersection => -form(-a, -b),
    };
    if tapering { raw / blend_divisor(k, exponent, taper) } else { raw }
}

/// What a blend reports: the blend's own surface, and a value that never overstates the
/// distance to it, **without dividing anything**.
///
/// Option A of blend-integrity-spec §3 divided [`smooth_min`] by 2^(1/n) everywhere. It is safe,
/// and it compounds: a blend of a blend of a blend is short by that factor each time, so eight
/// bodies chained by seven fillets read 2^(7/2) = 11 times short, and the tracer took 27 million
/// readings of a scene that took 4 million unioned. Option B as the spec words it -- "exact
/// outside the zone Z, divided inside" -- is not sound: on the spec's own shared face, a point
/// 2k above it is outside Z, where the blend returns `min(a, b) = 2k`, and the raised surface
/// is 1.707k away. The undivided value overstates outside Z too.
///
/// This is what both were reaching for. **Read the blend as a function of the two operand
/// values.** Its zero set is a curve Γ in the (a, b) plane -- the ray `a = 0, b ≥ k`, the ray
/// `b = 0, a ≥ k`, and between them the arc `(k−a)ⁿ + (k−b)ⁿ = kⁿ` -- and this returns the
/// signed distance from `(a, b)` to Γ **in the max-norm**. Two lines make it a bound:
///
/// 1. A distance to a set, in any norm, changes by at most the norm of the step:
///    `|h(P) − h(Q)| ≤ ‖P − Q‖∞`.
/// 2. `a` and `b` each change by at most a millimetre a millimetre, so between two points of
///    space `‖(Δa, Δb)‖∞ ≤ |Δp|`.
///
/// So `h(a(p), b(p))` changes by at most a millimetre a millimetre, whatever the operands'
/// gradients are doing -- parallel, opposed or square -- and it is nought exactly on the
/// blended surface, so its size is never more than the distance to that surface. It is the
/// *largest* function of `(a, b)` with that property, so nothing built this way reads longer.
/// No divisor, so nothing to compound.
///
/// What it buys, against the raw form `f` and option A's `f / 2^(1/n)`:
///
/// - always `|f| / 2^(1/n) ≤ |h| ≤ |f|`, with `f`'s sign -- never worse than A, and the pair is
///   what [`smooth_min_interval`]'s hull below rests on;
/// - `h` **is the nearer operand** wherever the other is further by `k` or more
///   (`b ≥ |a| + k`), so away from a join a blend hands on the distance it was given, and a
///   chain of them is as cheap to march as a union;
/// - on a shared face it is exact: `a = b = 2k` reads 1.707k, which is the distance to the
///   raised face, where `f` says 2k and A says 1.41k.
///
/// The nearest point of Γ in the max-norm is found along the diagonal `(1, 1)`, since the arc
/// falls as it runs and a square growing about `(a, b)` first touches it with a corner. With
/// `x = k − a`, `y = k − b`, the diagonal keeps `x − y` and crosses the arc where the sum
/// `x + y` is [`arc_crossing`]: one square root at n = 2, a cube root at n = 3, two square
/// roots at n = 4. Those are the exponents a fillet is offered -- G1, G2 and the chamfer's one
/// -- so **nothing a fillet can be is divided any more**; an exponent with no closed form
/// still gets option A's division, which is sound and is what it had.
///
/// Still a `LowerBound` and reported as one: inside the join's reach it understates, by up to
/// 2^(1/n) across the middle of a fillet between square walls.
///
/// **A chamfer has a closed form too, and a simpler one** (exponent one). Its zero set's middle
/// piece is the segment `x + y = k` between the two rays, so the diagonal through the point
/// meets it where the gaps' sum is `k`: the max-norm distance is `|k − (x + y)| / 2`, crossing
/// exactly when the two gaps differ by no more than `k`. The spec's halving is this distance on
/// the diagonal and short of it off it, so the bevel is bounded here rather than divided.
pub(crate) fn blend_bound(a: f64, b: f64, k: f64, exponent: f64) -> f64 {
    if k <= 0.0 {
        return a.min(b);
    }
    if exponent == 1.0 {
        let (x, y) = (k - a, k - b);
        let mut nearest = a.abs().max(y.max(0.0)).min(b.abs().max(x.max(0.0)));
        if (x - y).abs() <= k {
            nearest = nearest.min((k - (x + y)).abs() * 0.5);
        }
        let inside = x.max(0.0) + y.max(0.0) > k;
        return if inside { -nearest } else { nearest };
    }
    if !has_closed_form(exponent) {
        return smooth_min(a, b, k, exponent) / 2f64.powf(1.0 / exponent);
    }
    let (x, y) = (k - a, k - b);
    // The two straight pieces of Γ: a distance along one axis, and how far short of the
    // piece's end the point is along the other.
    let mut nearest = a.abs().max(y.max(0.0)).min(b.abs().max(x.max(0.0)));
    // The arc, where the diagonal through the point crosses it -- which it does exactly when
    // the two gaps differ by no more than the radius.
    if let Some(along) = arc_crossing(x - y, k, exponent) {
        nearest = nearest.min((along - (x + y)).abs() * 0.5);
    }
    // Inside the blended solid is past Γ: the gaps' n-norm exceeds the radius.
    let inside = x.max(0.0).powf(exponent) + y.max(0.0).powf(exponent) > k.powf(exponent);
    if inside { -nearest } else { nearest }
}

/// Whether [`blend_bound`] has the arc's crossing in closed form at this exponent: the chamfer's
/// one, G1's two, G2's three, and four.
pub(crate) fn has_closed_form(exponent: f64) -> bool {
    matches!(exponent, 1.0 | 2.0 | 3.0 | 4.0)
}

/// Where the diagonal through gaps `(x, y)` crosses the arc `x'ⁿ + y'ⁿ = kⁿ`, as the sum
/// `x' + y'` there, or `None` where the diagonal misses the arc's quadrant -- which is when the
/// gaps differ by more than the radius, `d = x − y` being what the diagonal keeps.
///
/// With `x' = (s + d)/2` and `y' = (s − d)/2` the arc's equation in the sum `s` is
///
/// ```text
/// n = 1:  s = k                         the chamfer's segment, no root at all
/// n = 2:  s² + d² = 2k²               one square root
/// n = 3:  s³ + 3d²s = 4k³             a depressed cubic with one real root (Cardano)
/// n = 4:  s⁴ + 6d²s² + d⁴ = 8k⁴       a quadratic in s², two square roots
/// ```
///
/// `blend_bound` and `blend_bound_normal` in the shader's prelude carry the same three, and
/// `the_blends_bound_is_the_max_norm_distance_to_its_own_zero_set` holds each against the arc
/// sampled densely.
pub(crate) fn arc_crossing(d: f64, k: f64, exponent: f64) -> Option<f64> {
    if d.abs() > k {
        return None;
    }
    let (d2, k2) = (d * d, k * k);
    if exponent == 1.0 {
        // The chamfer's middle piece is the segment `x' + y' = k` itself.
        Some(k)
    } else if exponent == 2.0 {
        Some((2.0 * k2 - d2).sqrt())
    } else if exponent == 3.0 {
        // Cardano gives `∛(2k³ + r) + ∛(2k³ − r)` with `r = √(4k⁶ + d⁶)`; the second root is of
        // a difference that cancels to almost nothing, and in the shader's single precision
        // the cube root of that noise was a tenth of a millimetre on a cone's edge. The two
        // radicands multiply to `−d⁶`, so the second root is `−d² / ∛(2k³ + r)`: the same
        // number, with nothing subtracted. Both compilers write it this way.
        let k3 = k2 * k;
        let root = (4.0 * k3 * k3 + d2 * d2 * d2).sqrt();
        let first = (2.0 * k3 + root).cbrt();
        Some(first - d2 / first)
    } else if exponent == 4.0 {
        let s2 = (8.0 * (d2 * d2 + k2 * k2)).sqrt() - 3.0 * d2;
        Some(s2.max(0.0).sqrt())
    } else {
        None
    }
}

/// How a profile solid's rims are cut, resolved: the reach typed, the shape's exponent and which
/// ends (the round chamfer spec §4). A reach of nought is a hard rim and leaves every solid as
/// it was.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rim {
    pub reach: f64,
    pub exponent: f64,
    pub ends: fieldform_scene::RimEnds,
    /// `Some(s)` where the two readings a rim joins have gradients square to each other, or
    /// nearly: the join is then the exact rounded corner of the plane (`cut`), read through
    /// `s ≥ 1`, which is what the angle between them can cost. `None` keeps the max-norm bound,
    /// which holds at any angle. The compile decides, since only it knows the solid.
    pub square: Option<f64>,
    /// A chamfer's second leg: how far in from the side the end is cut, where that differs
    /// from `reach`, how far back from the end the side is (the round chamfer spec §9.2). Only
    /// a chamfer carries one; the compile leaves it `None` for every other shape.
    pub second: Option<f64>,
}

impl Default for Rim {
    fn default() -> Self {
        Rim {
            reach: 0.0,
            exponent: 2.0,
            ends: fieldform_scene::RimEnds::Both,
            square: None,
            second: None,
        }
    }
}

impl Rim {
    pub fn is_hard(&self) -> bool {
        !(self.reach > 0.0)
    }

    /// The two legs of the bevel, `(along the side, along the end)`: the reach both ways unless
    /// a second leg says otherwise.
    pub fn legs(&self) -> (f64, f64) {
        (self.reach, self.second.unwrap_or(self.reach))
    }

    /// The readings scaled so that a bevel of two legs is the one-number bevel's zero set, and
    /// the number it is read at: `x·m/s_y`, `y·m/s_x`, `m = min(s_x, s_y)`.
    ///
    /// The bevel leaves the side `s_x` back from the end and the end `s_y` in from the side, so
    /// its plane is `x/s_y + y/s_x = −1` in readings negative inside; scaled, that is
    /// `x' + y' = −m`, the equal-legged bevel's. Each scale is at most one, so a reading that
    /// moved a millimetre a millimetre moves no faster scaled, and every bound below holds as
    /// it did. With equal legs the scales are one and nothing changes.
    fn scaled(&self, x: f64, y: f64) -> (f64, f64, f64) {
        match self.second {
            Some(s_y) if self.exponent == 1.0 && s_y > 0.0 && self.reach > 0.0 => {
                let m = self.reach.min(s_y);
                (x * m / s_y, y * m / self.reach, m)
            }
            _ => (x, y, self.reach),
        }
    }

    /// Where the side wall meets an end, rounded or chamfered: the section's reading `x` and the
    /// slab's `y` intersected through the blend's own bound.
    ///
    /// **The spec's `prism(x + r, y + r) − r` and `max(x, y, (x + y + c)/2)` are this, to the
    /// same zero set** -- the rounded intersection is the blend's union with both signs turned,
    /// at n = 2 for the circle, 3 for G2, 1 for the bevel -- so a rim is one more reader of
    /// [`blend_bound`] rather than a second fillet written beside the first.
    ///
    /// **And the bound is why no new divisor is needed** where the spec's own argument would
    /// have wanted one. Its claim that the combination is 1-Lipschitz holds only while the two
    /// readings' gradients are square to each other -- true of an upright extrude, false under a
    /// draft, a lean, a taper or a loft, which is why every one of those takes the larger of the
    /// two rather than the corner. `blend_bound` is a distance in the max-norm of its two
    /// arguments, so it moves no faster than the faster of them *whatever angle their gradients
    /// meet at*: a solid already divided so each reading is a bound stays a bound, by the same
    /// divisor, with its rims rounded.
    pub fn join(&self, x: f64, y: f64) -> f64 {
        let (x, y, k) = self.scaled(x, y);
        -blend_bound(-x, -y, k, self.exponent)
    }

    /// The rim's reading of `x` against `y`: the exact corner where the readings are square
    /// (`square`), the max-norm bound where they are not.
    ///
    /// **Why the bound was not enough** (2026-10-18, the owner: "the occlusion looks wrong").
    /// [`blend_bound`] is a max-norm distance, and along the arc's own normal at forty-five
    /// degrees the max-norm reads `1/√2` of the Euclidean distance -- `0.707`, measured on every
    /// rim and every shape by `examples/rim_ao_reading.rs`. The still's occlusion steps out
    /// along the normal and takes a reading short of the step for nearby material, so every
    /// rounded rim wore a shadow of about forty per cent that nothing cast. Where the two
    /// readings' gradients are square to each other the exact rounded corner of the plane,
    /// composed with them, is a true distance along that normal and still 1-Lipschitz, so it
    /// reads `1.000` there; where they lean by `θ` its rate is at most `√(1 + cos θ)`, and
    /// dividing by that keeps it a bound. The bound stays for the solids whose readings lean
    /// far: a leaning or drafted extrude, a sweep, a loft.
    pub fn cut(&self, x: f64, y: f64) -> f64 {
        match self.square {
            None => self.join(x, y),
            Some(scale) => self.join_square(x, y, scale),
        }
    }

    /// The exact rounded corner of the `(x, y)` plane -- [`crate::primitive::edged`]'s two-axis
    /// form, which is the inset box grown by a ball at G1, the bevel between square faces at a
    /// chamfer, the cube norm at G2 -- read through `scale`, and never under the hard corner.
    ///
    /// **`y` is clamped at the reach before the corner is read, and what was clamped off is
    /// taken back.** The angle between the readings is only bounded near the cap -- a point
    /// `y` out from a cap plane at radius `r` leans by `y/r` -- so the corner is read as if the
    /// point stood no further out than the reach, where the lean is at most `k/r`, and the
    /// rest of the way out is subtracted; a distance can only grow by what a point moves, so
    /// that is still a bound. Beyond the reach the hard corner reads exactly anyway, and wins
    /// the `max`.
    fn join_square(&self, x: f64, y: f64, scale: f64) -> f64 {
        let k = self.reach;
        if !(k > 0.0) {
            return x.max(y);
        }
        // Clamped only where the readings lean (`scale > 1`): square readings are exact at any
        // distance, and clamping them would dull the far end for nothing.
        let yy = if scale > 1.0 { y.min(k) } else { y };
        let near = match self.second {
            // A bevel of two legs between square faces, exactly: the hard corner, or the
            // bevel's plane `s_x·x + s_y·y + s_x·s_y = 0` read as the true distance to it.
            Some(s_y) if self.exponent == 1.0 && s_y > 0.0 => {
                let hard = crate::primitive::edged(&[x, yy], crate::primitive::Edge { reach: 0.0, exponent: 1.0 });
                let bevel = (k * x + s_y * yy + k * s_y) / k.hypot(s_y);
                hard.max(bevel) - (y - yy)
            }
            _ => {
                let edge = crate::primitive::Edge { reach: k, exponent: self.exponent };
                crate::primitive::edged(&[x, yy], edge) - (y - yy)
            }
        };
        (near / scale).max(x.max(y))
    }

    /// The same where only one end may be rounded: `slab` the solid's reading along its length,
    /// `|toward| − half`, and `toward` how far past the middle of that length the point sits,
    /// positive toward the end.
    ///
    /// **The rounded end's own slab joined, and the other end's taken hard**:
    /// `max(join(x, s_rounded), s_other)`. The slab is the larger of the two ends' readings,
    /// `toward − half` and `−toward − half`, so this is the same solid at the end it rounds and
    /// the hard one at the end it leaves. It is a bound by the same argument as [`Rim::join`],
    /// since the larger of two bounds is one. At the hard end the join reads exactly the section,
    /// because the rounded end's slab is the whole length away and the arc only reaches `k` --
    /// which is what the compile's refusal of a rim longer than the solid keeps true. Both ends is
    /// [`Rim::join`] itself, so a solid rimmed at both ends reads what it always did.
    ///
    /// The hard end does not take the corner outside both readings that a hard solid takes where
    /// they are square, so it reads short there: a sphere trace spends a few steps it would not
    /// have, and the rounded solid was a bound already.
    pub fn join_ends(&self, x: f64, slab: f64, toward: f64) -> f64 {
        let half = toward.abs() - slab;
        match self.ends {
            fieldform_scene::RimEnds::Both => self.cut(x, slab),
            fieldform_scene::RimEnds::End => self.cut(x, toward - half).max(-toward - half),
            fieldform_scene::RimEnds::Start => self.cut(x, -toward - half).max(toward - half),
        }
    }

    /// How much of the length a rim may take: half of it with both ends rounded, where the two
    /// roundings would otherwise meet, and all of it with one.
    pub fn room_along(&self, length: f64) -> f64 {
        match self.ends {
            fieldform_scene::RimEnds::Both => length * 0.5,
            _ => length,
        }
    }
}

/// The radius a fillet gets at a point `gap` millimetres clear of the nearest critical surface:
///
/// ```text
/// k_eff = clamp(gap, 0, k)          gap = min over marks ( |F_crit| − clearance )
/// ```
///
/// Nought on the critical surface and across its clearance band, the whole radius once the gap
/// exceeds it, and in between a fillet that thins as it approaches (the blend integrity spec
/// §6). `gap` is infinite in a part with no marks, so this is `k` and nothing is tapered.
pub(crate) fn tapered(k: f64, gap: f64) -> f64 {
    gap.max(0.0).min(k)
}

/// [`smooth_min`] for a radius that is on its way to nought, without the jump.
///
/// `smooth_min` answers `min(a, b)` for `k ≤ 0`, and that is *not* the limit of its own form:
/// where both operands are negative — the overlap interior, which is inside Z however small
/// `k` is — the form tends to `−‖(a, b)‖ₙ` and `min` is `−max(|a|, |b|)`. For a radius that
/// is simply typed as nought that does not matter, since nothing is on either side of it. For
/// one that *reaches* nought at the edge of a clearance band it is a step in the value across
/// that edge, up to 0.414 of the depth at G1 — invisible from outside, where the value is
/// positive, and a ledge in the cavity wall of anything that shells or insets the part.
///
/// So a tapering blend keeps the form all the way down. At `k_eff = 0` it reads
///
/// ```text
/// f₀(a, b) = max(0, min(a, b)) − ‖((−a)₊, (−b)₊)‖ₙ
/// ```
///
/// which is `min(a, b)` exactly wherever the operands are not both negative, is negative
/// exactly where `min(a, b)` is, and is zero exactly where `min(a, b)` is. **Its surface is the
/// hard boolean's surface, point for point**; only the magnitude deep inside the overlap
/// differs. That is the sense in which a protected face is exact, and it is the sense that
/// matters — see the proof beside [`taper_ratio`].
fn smooth_min_tapering(a: f64, b: f64, k_eff: f64, exponent: f64) -> f64 {
    let x = (k_eff - a).max(0.0);
    let y = (k_eff - b).max(0.0);
    k_eff.max(a.min(b)) - (x.powf(exponent) + y.powf(exponent)).powf(1.0 / exponent)
}

/// What a tapering fillet's divisor has to allow for, as a ratio: how fast the gap to the
/// critical surfaces can change over how fast this fillet's own operands can. Nought in a part
/// with no critical marks, which is what leaves [`blend_divisor`] at its §3 value.
///
/// **Asked of the graph, by the field and the shader alike**, the way a driven offset's divisor
/// is: two paths that worked it out separately and differed would put the surface in the same
/// place and scale the field around it, which no residual shows.
///
/// # What is proved, and what "exact" means (spec §6.1 and §6.2)
///
/// Write `κ = clamp(g, 0, k)` for the radius at a point, `g` the gap, and
/// `f(a, b, κ) = max(κ, m) − ‖((κ−a)₊, (κ−b)₊)‖ₙ` with `m = min(a, b)`.
///
/// 1. **On the clearance band the surface is the hard one.** There `g ≤ 0`, so `κ = 0` and
///    `f = f₀`, whose sign and zero set are those of `m` ([`smooth_min_tapering`]). Every
///    rounded blend in the part is in that state at that point, so by induction up the graph
///    each one's sign is the hard boolean's of its operands' signs, and the part's surface
///    within the band is the hard part's — *all* of it, the air side included. Nothing enters
///    the band that the hard part does not put there.
/// 2. **Beyond the band a fillet intrudes by at most `(2^(1/n) − 1)·d`**, `d` the distance
///    past the band's edge. Material is added where `f < 0 ≤ m`. For `m ≥ κ`, `f = m`. For
///    `0 ≤ m < κ` the larger of the two gaps is `κ − m` and the n-norm is at most `2^(1/n)`
///    times it, so `m − f ≤ (2^(1/n) − 1)(κ − m) ≤ (2^(1/n) − 1)κ`, and `κ ≤ g ≤ d·L_g`.
///    So added material lies where the hard part reads under `0.414·d` at G1 — a wedge that
///    closes to nothing at the band. Per blend; nested blends add, each by its own `κ`.
/// 3. **The value still never overstates.** In Z, `∂f/∂κ = 1 − s` with
///    `s = (xⁿ⁻¹ + yⁿ⁻¹)/‖(x, y)‖ₙⁿ⁻¹ ∈ [1, 2^(1/n)]`, so `|∂f/∂κ| ≤ 2^(1/n) − 1`; outside Z
///    it is nought. `κ` is a clamp of `g` and moves no faster than `g` does, `L_g`. With the
///    operands moving at most `L` — and *continuity in κ all the way to nought*, which is what
///    [`smooth_min_tapering`] is for —
///
///    ```text
///    |∇f| ≤ 2^(1/n)·L + (2^(1/n) − 1)·L_g
///    ```
///
///    Divided by `2^(1/n) + (2^(1/n) − 1)·L_g/L`, the blend moves no faster than its steeper
///    operand, which is what `lipschitz_of` reports for it. `L_g/L` is this function; at one,
///    the divisor is `2^(1+1/n) − 1 ≈ 1.83` at G1, the spec's figure.
pub fn taper_ratio(document: &Document, graph: &Graph, node: NodeId) -> f64 {
    let gap_rate = graph
        .critical()
        .iter()
        .map(|mark| graph_lipschitz(document, graph, mark.node))
        .fold(0.0, f64::max);
    if gap_rate <= 0.0 {
        return 0.0;
    }
    // **A blend's first join, for a blend of more than two.** Each join of the chain a list
    // stands for would take its own operands' rate, and the first pair's is the least of those,
    // so its ratio -- the greatest -- holds for every join; for two operands it is the one join.
    let own = graph
        .node(node)
        .map(|n| match n {
            fieldform_scene::Node::Blend { inputs, .. } => inputs.iter().take(2).filter_map(|o| o.source()).collect(),
            n => n.inputs(),
        })
        .unwrap_or_default()
        .into_iter()
        .map(|input| graph_lipschitz(document, graph, input))
        .fold(0.0, f64::max);
    // An operand that does not move at all cannot be what bounds the blend; one is the rate
    // every leaf here reports, and the honest floor.
    gap_rate / own.max(1e-9)
}

/// What a rounded blend's value is divided by: 2^(1/n), or 1 for a hard join.
///
/// Option A of blend-integrity-spec §3 — one constant, everywhere, including far outside the
/// zone where the undivided value was already exact. That is the known cost, and the zone-local
/// divisor that buys it back (option B) has to be proved before it is substituted.
///
/// `taper` is [`taper_ratio`], nought in a part with no critical marks.
pub(crate) fn blend_divisor(k: f64, exponent: f64, taper: f64) -> f64 {
    // [`blend_bound`] divides by nothing: a fillet of any shape offered, in a part with no
    // critical marks, costs the tracer no steps, and a chain of them costs none either.
    if k <= 0.0 || (taper <= 0.0 && has_closed_form(exponent)) {
        return 1.0;
    }
    let steepest = 2f64.powf(1.0 / exponent);
    steepest + (steepest - 1.0) * taper
}

/// How fast a blend's reading can change per millimetre of *radius*, which is what a radius
/// following a ramp costs ([`super::lipschitz::driven_blend_divisor`]).
///
/// [`blend_bound`] at every shape a fillet is offered is the max-norm distance to the zero set
/// Γ(k), and Γ moves by at most `dk` when `k` does: its two rays end at `(0, k)` and `(k, 0)`, and the arc
/// between them is `(k − k·u, k − k·v)` over the unit curve `uⁿ + vⁿ = 1`, whose rate in `k` is
/// `(1 − u, 1 − v)` with both parts in `[0, 1]`. A distance to a set moves by no more than the
/// set does, so the rate is **one**.
///
/// Every other form is [`smooth_min`] over its divisor: `max(k, min(a, b)) − ‖((k−a)₊, (k−b)₊)‖ₙ`,
/// whose first term rises at most one in `k` and whose norm rises at most `2^(1/n)` (Hölder:
/// `x^(n−1) + y^(n−1) ≤ 2^(1/n) · ‖(x, y)‖ₙ^(n−1)`), so `1 + 2^(1/n)` before the division by
/// `2^(1/n)` and **`1 + 2^(−1/n)`** after it -- 1.71 at G1's tapering form, 1.79 at G2. The
/// tapering form keeps the constant divisor its proof was made for, so a part with critical
/// marks takes this rate at every exponent.
pub(crate) fn blend_radius_rate(exponent: f64, tapers: bool) -> f64 {
    if !tapers && has_closed_form(exponent) {
        1.0
    } else {
        1.0 + 2f64.powf(-1.0 / exponent)
    }
}

/// What a rounded pattern's value is divided by: W^(1/n), W the instances its window sums.
///
/// The n-ary version of [`blend_divisor`]. `2·reach + 1` cells are walked unless that covers
/// the pattern, in which case every instance is; and the copies a block leaves out — skipped, or
/// the body's own when the block does not hold it — are not summed. The shader computes the same
/// number from the same three slots.
///
/// Tapered, it is the same argument as [`taper_ratio`]'s third part with `W^(1/n)` for
/// `2^(1/n)`: the form's rate in `κ` is at most `W^(1/n) − 1`.
pub(crate) fn pattern_join_divisor(
    reach: usize,
    instances: usize,
    left_out: usize,
    exponent: f64,
    taper: f64,
) -> f64 {
    let held = instances - left_out;
    let summed = (2 * reach + 1).min(held).max(1);
    let steepest = (summed as f64).powf(1.0 / exponent);
    steepest + (steepest - 1.0) * taper
}

/// Whether a rounded pattern reads the distance to its own join outside itself ([`join_bound`])
/// rather than its form over [`pattern_join_divisor`].
///
/// **Only where every copy is read.** The distance to the join depends on each copy within a
/// radius of the *nearest* one, and a window promises only the copies within a radius of the
/// *surface*: far out, a copy the window leaves off can be nearly as near as the nearest, and a
/// reading that did not know of it would claim room there is not. A grid is left as it was, its
/// window being two. So is a part with critical marks, whose divisor was proved for the form.
///
/// **And only where nothing above it reads it anywhere but at its own surface or inside it**
/// ([`read_at_its_surface`]). A longer reading leaves the pattern where it is and moves whatever
/// is made from the reading outside it: a fillet that rounds it into something else, an offset
/// outward. Those shapes were drawn from the divided form and are left so.
///
/// Asked of the graph by the field, the shader and the shading's scale, so that the three cannot
/// come to different answers.
pub fn pattern_reads_its_join(
    document: &Document,
    graph: &Graph,
    pattern: NodeId,
    layout: &crate::PatternLayout,
    radius: f64,
) -> bool {
    join_read(document, graph, pattern, layout, radius).is_some()
}

/// Whether a rounded pattern that reads its join ([`pattern_reads_its_join`]) has its inside
/// facing out of a body somewhere: under a shell or an offset inward, whose wall stands in it.
///
/// **What the shading has to be told.** Such a pattern reads the distance outside itself and its
/// form over the divisor inside, and a body made so shows both: a vase's outer face is the
/// pattern's own and reads truly beside it, and its inner face, a wall's thickness in, reads
/// short by the divisor. One scale for the part is wrong on one face or the other, so the
/// still's occlusion and shadow measure the rate beside each hit of such a body, as they do for
/// a written field.
pub fn pattern_shows_its_inside(
    document: &Document,
    graph: &Graph,
    pattern: NodeId,
    layout: &crate::PatternLayout,
    radius: f64,
) -> bool {
    join_read(document, graph, pattern, layout, radius) == Some(true)
}

/// `None` where a rounded pattern keeps its divided form; otherwise whether its inside faces
/// out of a body ([`pattern_shows_its_inside`]).
fn join_read(
    document: &Document,
    graph: &Graph,
    pattern: NodeId,
    layout: &crate::PatternLayout,
    radius: f64,
) -> Option<bool> {
    let Some(fieldform_scene::Node::Pattern { input, .. }) = graph.node(pattern) else {
        return None;
    };
    let input = input.source()?;
    let every_copy = graph.critical().is_empty()
        && !matches!(layout.shape, crate::PatternShape::Grid { .. })
        && 2 * super::pattern_reach_in(document, graph, input, layout, radius) + 1
            >= layout.total as usize;
    if !every_copy {
        return None;
    }
    read_at_its_surface(document, graph, pattern, Held::default(), 0)
}

/// What stands between a rounded pattern and a block that reads it, as far as it bears on
/// which side of the pattern that block's own readings come from.
#[derive(Clone, Copy, Default)]
struct Held {
    /// A wall has been stood in the pattern: a shell, or an offset inward. What is read from
    /// here up has the pattern's inside facing out of it.
    inward: bool,
    /// And it has been taken away from something since, so that what is read from here up has
    /// the pattern's *outside* inside it.
    taken_away: bool,
}

/// Whether every block above `node` uses only which side of the pattern's surface a point is on,
/// or how deep inside the pattern it is, so that a longer reading outside it moves none of their
/// surfaces: `None` where one does not, and otherwise whether the pattern's inside is left
/// facing out of a body.
///
/// A rounded cut and a rounded overlap are here, since both of their operands are nought or less
/// all along the fillet. A rounded union is not: its fillet stands outside both. Taken away from
/// something, a pattern is read from inside, where [`join_bound`] is the divided form still and
/// the shading has to scale by the divisor; that is left as it was.
///
/// **A shell and an offset inward are here**, since the wall they stand is inside the pattern,
/// where its reading is the form it always was. A shell is the body less the body drawn in, and
/// the shader is handed it written out so, as an offset inward taken away from the body. So an
/// offset inward may be taken away (`Held::inward`), and from there up the sides are changed
/// about (`Held::taken_away`): what reads how deep inside *that* a point is reads the pattern's
/// outside, and keeps the divided form. Asked of the shell or of what it is written out as, the
/// answer is the same one.
///
/// A list of what may, so that a block nobody has thought about keeps the divided form.
fn read_at_its_surface(
    document: &Document,
    graph: &Graph,
    node: NodeId,
    held: Held,
    depth: usize,
) -> Option<bool> {
    use fieldform_scene::{BooleanOp, Node};
    // A graph that cycles is refused, but not before this is asked.
    if depth > 256 {
        return None;
    }
    let mut inside = held.inward;
    for (id, reader) in graph.nodes().filter(|(_, reader)| reader.inputs().contains(&node)) {
        let first_only = |inputs: &[fieldform_scene::Operand]| {
            inputs.iter().skip(1).all(|slot| slot.source() != Some(node))
        };
        let only_taken_away = |inputs: &[fieldform_scene::Operand]| {
            inputs.first().is_some_and(|slot| slot.source() != Some(node))
        };
        // What the reader makes of it: `None` where it may not, else how it is held from here.
        let above = match reader {
            Node::Boolean { op: BooleanOp::Difference, inputs } if first_only(inputs) => Some(held),
            // A wall stood in the pattern, taken away from a body: the shell, written out.
            Node::Boolean { op: BooleanOp::Difference, inputs }
                if only_taken_away(inputs) && held.inward && !held.taken_away =>
            {
                Some(Held { taken_away: true, ..held })
            }
            Node::Boolean { op: BooleanOp::Difference, .. } => None,
            Node::Boolean { .. } => Some(held),
            // These read how deep inside their operands a point is.
            Node::Blend { op: BooleanOp::Difference, inputs, .. } => {
                (first_only(inputs) && !held.taken_away).then_some(held)
            }
            Node::Blend { op: BooleanOp::Intersection, .. } => (!held.taken_away).then_some(held),
            Node::Blend { fillet, .. } | Node::Pattern { fillet, .. } => fillet.is_plainly_hard().then_some(held),
            Node::Transform { .. }
            | Node::Scale { .. }
            | Node::Mirror { .. }
            | Node::Twist { .. }
            | Node::Attract { .. } => Some(held),
            Node::Shell { thickness, .. } => {
                (!held.taken_away && document.resolve(thickness).is_some_and(|t| t >= 0.0))
                    .then_some(Held { inward: true, ..held })
            }
            Node::Offset { distance, .. } => (!held.taken_away
                && distance.driver().is_none()
                && document.resolve(distance).is_some_and(|d| d <= 0.0))
            .then_some(Held { inward: true, ..held }),
            _ => None,
        };
        inside |= read_at_its_surface(document, graph, id, above?, depth + 1)?;
    }
    Some(inside)
}

/// How many of a rounded pattern's nearest copies [`join_bound`] reads one by one.
///
/// The rest are taken as near as the farthest of these. Eight because that is two vectors of
/// the shader's, and because more than eight within a radius of the nearest is a place where the
/// copies have run into each other, as blades do at the axis they are turned about.
pub(crate) const JOIN_KEPT: usize = 8;

/// The nearest [`JOIN_KEPT`] readings a rounded pattern has met, least first.
#[derive(Clone, Copy)]
pub(crate) struct NearestCopies([f64; JOIN_KEPT]);

impl NearestCopies {
    pub(crate) fn none() -> Self {
        Self([f64::INFINITY; JOIN_KEPT])
    }

    #[inline]
    pub(crate) fn offer(&mut self, mut value: f64) {
        for kept in &mut self.0 {
            let least = kept.min(value);
            value = kept.max(value);
            *kept = least;
        }
    }
}

/// A rounded pattern's value, from its form `h`, the readings of its nearest copies, how many
/// copies there are past those, and the divisor its form is owed.
///
/// **Outside, how far every reading has to fall together for the form to read nought**, which is
/// the max-norm distance to the join in the space of the copies' readings: the form rises in each
/// of them, so falling together is the soonest way there. With `a` the least reading and `e` the
/// others' excess over it, that is `a − k + τ` where
///
/// ```text
/// Σ (τ − eᵢ)₊ⁿ = kⁿ          τ in [k / W^(1/n), k]
/// ```
///
/// No reading rises faster than a distance, so neither does this and it claims no more room than
/// there is -- [`blend_bound`]'s argument for any number of operands. The divided form is a bound
/// by the same argument and a poor one: by √41 for a ring of forty-one, wherever the point stands.
///
/// The copies past the nearest [`JOIN_KEPT`] are taken to read what the farthest of those does.
/// They read no less, so the sum is no smaller than it should be and `τ` no larger; and an order
/// statistic moves no faster than the readings do.
///
/// `τ` is found from above by Newton's steps, which on a norm -- convex, and rising -- never pass
/// it. **The last step is not divided by the slope.** The norm rises at least one for one, so
/// falling by the whole of what is left lands at or below `τ`, and the answer is a bound however
/// few steps came before it.
///
/// **Inside it is the divided form, as it always was.** The distance would be as good a bound
/// there, but a fillet that cuts into a pattern reads its inside, and a truer reading would move
/// that fillet's surface.
pub(crate) fn join_bound(
    h: f64,
    k: f64,
    nearest: &NearestCopies,
    past: usize,
    exponent: f64,
    divisor: f64,
) -> f64 {
    let divided = h / divisor;
    if h <= 0.0 {
        return divided;
    }
    let least = nearest.0[0];
    let excess = |i: usize| nearest.0[i] - least;
    let mut tau = k;
    for step in 0..JOIN_STEPS {
        let (mut sum, mut slope) = (0.0f64, 0.0f64);
        for i in 0..JOIN_KEPT {
            let x = tau - excess(i);
            if x > 0.0 {
                let of = if i + 1 == JOIN_KEPT { 1.0 + past as f64 } else { 1.0 };
                let lower = x.powf(exponent - 1.0);
                slope += of * lower;
                sum += of * lower * x;
            }
        }
        let norm = sum.powf(1.0 / exponent);
        let slope = slope / norm.powf(exponent - 1.0);
        tau -= (norm - k) / if step + 1 < JOIN_STEPS { slope } else { 1.0 };
    }
    divided.max(least - k + tau.max(k / divisor))
}

/// How many steps [`join_bound`] takes, the safe one included.
const JOIN_STEPS: usize = 4;

// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! One Bézier curve's arithmetic, which a patch applies row by row and column by column.
//!
//! **Everything here is de Casteljau**: repeated interpolation between neighbouring control
//! points. Every intermediate inside the parameter range is a convex combination of the control
//! points, so the rounding stays at the scale of the points themselves rather than of a
//! power-basis coefficient, which can be orders of magnitude larger at degree 9. The same
//! triangle that evaluates also splits, and that is what makes a split *shared* rather than
//! merely close: the point on the cut is computed once and handed to both halves.
//!
//! Interpolation is written `a * (1 - t) + b * t` everywhere, and nowhere else, so that a step
//! at `t = 0` or `t = 1` copies a point exactly. [`restrict`] leans on that to agree with
//! [`split`] to the bit on the ranges they share.

use nalgebra::Vector3;

/// The most control points one row may have: a degree-9 row.
pub(crate) const MAX_POINTS: usize = super::PATCH_DEGREE_MAX + 1;

#[inline]
fn lerp(a: Vector3<f64>, b: Vector3<f64>, t: f64, s: f64) -> Vector3<f64> {
    a * s + b * t
}

/// Loads `n` points into a fixed buffer, so the hot path never allocates.
#[inline]
fn load(n: usize, point: impl Fn(usize) -> Vector3<f64>) -> [Vector3<f64>; MAX_POINTS] {
    assert!(
        (1..=MAX_POINTS).contains(&n),
        "a Bézier row has 1 to {MAX_POINTS} points, not {n}"
    );
    let mut b = [Vector3::zeros(); MAX_POINTS];
    for (i, slot) in b.iter_mut().enumerate().take(n) {
        *slot = point(i);
    }
    b
}

/// The point at `t` on the curve through `n` control points.
///
/// The same interpolations in the same order as [`jet`]'s, so the two agree to the bit about
/// where the curve is.
pub(crate) fn point(n: usize, point: impl Fn(usize) -> Vector3<f64>, t: f64) -> Vector3<f64> {
    let mut b = load(n, point);
    let s = 1.0 - t;
    for len in (2..=n).rev() {
        for i in 0..len - 1 {
            b[i] = lerp(b[i], b[i + 1], t, s);
        }
    }
    b[0]
}

/// The point, first derivative and second derivative at `t`.
///
/// Read off the last levels of the triangle rather than from a second, differentiated set of
/// points: three points from the end, the curve is a quadratic whose second difference is the
/// second derivative up to the factor `n(n-1)`; two from the end, a line whose difference is the
/// first derivative up to `n`.
pub(crate) fn jet(n: usize, point: impl Fn(usize) -> Vector3<f64>, t: f64) -> [Vector3<f64>; 3] {
    let mut b = load(n, point);
    let degree = n - 1;
    let zero = Vector3::zeros();
    if degree == 0 {
        return [b[0], zero, zero];
    }
    let s = 1.0 - t;
    let mut len = n;
    while len > 3 {
        for i in 0..len - 1 {
            b[i] = lerp(b[i], b[i + 1], t, s);
        }
        len -= 1;
    }
    let second = if degree >= 2 {
        (b[2] - b[1] * 2.0 + b[0]) * (degree * (degree - 1)) as f64
    } else {
        zero
    };
    if len == 3 {
        for i in 0..2 {
            b[i] = lerp(b[i], b[i + 1], t, s);
        }
    }
    let first = (b[1] - b[0]) * degree as f64;
    [lerp(b[0], b[1], t, s), first, second]
}

/// The two halves of the curve either side of `t`, each over its own `[0, 1]`.
///
/// The left half's last point and the right half's first are the same value, the curve's point
/// at `t`, assigned to both — so two patches made by one split meet with no gap at all, not a
/// gap of one rounding.
pub(crate) fn split(points: &[Vector3<f64>], t: f64) -> (Vec<Vector3<f64>>, Vec<Vector3<f64>>) {
    let n = points.len();
    let mut b = points.to_vec();
    let mut left = vec![Vector3::zeros(); n];
    let mut right = vec![Vector3::zeros(); n];
    left[0] = b[0];
    right[n - 1] = b[n - 1];
    let s = 1.0 - t;
    for r in 1..n {
        for i in 0..n - r {
            b[i] = lerp(b[i], b[i + 1], t, s);
        }
        left[r] = b[0];
        right[n - 1 - r] = b[n - 1 - r];
    }
    (left, right)
}

/// The same polynomial over `[a, b]`, re-expressed over `[0, 1]`.
///
/// By blossoming: the `k`-th new control point is the polar form with `k` arguments at `b` and
/// the rest at `a`, which is `k` de Casteljau steps at `b` followed by the rest at `a`. Nothing
/// requires the range to lie inside `[0, 1]`, which is what lets the same call shrink a patch,
/// take a sub-range of an edge for a T-junction, or continue the polynomial past its edge.
///
/// The steps at `b` come first deliberately. A step at 0 or 1 copies a point exactly, so over
/// `[0, t]` this computes the very interpolations [`split`] does for its left half, and over
/// `[t, 1]` those for its right half — the two agree to the bit, and a patch restricted to the
/// half of a split is the half of the split.
pub(crate) fn restrict(points: &[Vector3<f64>], a: f64, b: f64) -> Vec<Vector3<f64>> {
    let n = points.len();
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        let mut c = points.to_vec();
        let mut len = n;
        for step in 0..n - 1 {
            let t = if step < k { b } else { a };
            let s = 1.0 - t;
            for i in 0..len - 1 {
                c[i] = lerp(c[i], c[i + 1], t, s);
            }
            len -= 1;
        }
        out.push(c[0]);
    }
    out
}

/// The same curve at one degree higher: `n + 1` points in place of `n`.
///
/// Exact in exact arithmetic — the new curve is the old one written with one more term — and
/// each new point is a convex combination of two old ones, so in floating point it moves by no
/// more than a rounding of the points it came from.
pub(crate) fn elevate(points: &[Vector3<f64>]) -> Vec<Vector3<f64>> {
    let n = points.len();
    let m = n as f64; // the new degree
    let mut out = Vec::with_capacity(n + 1);
    out.push(points[0]);
    for i in 1..n {
        let a = i as f64 / m;
        out.push(points[i - 1] * a + points[i] * (1.0 - a));
    }
    out.push(points[n - 1]);
    out
}

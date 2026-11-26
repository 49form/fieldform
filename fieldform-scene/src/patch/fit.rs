// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! A polynomial edge for a curve that is not one: the fit, and how far it sits from the curve.
//!
//! A patch is a polynomial and an exact arc is not, so a weighted curve offered as a patch edge
//! cannot be that edge exactly. It is approximated, and the approximation is never silent: the
//! largest distance between the curve and its stand-in comes back with it.
//!
//! # What is held and what is fitted
//!
//! Both ends are held exactly, so the corners of a patch are where the curves' corners are. Both
//! end tangent *directions* are held exactly, so an edge fitted to an arc still leaves its
//! neighbour as smoothly as the arc did. Everything else — the two tangent lengths and every
//! interior control point — is a least-squares fit to points on the curve.
//!
//! # Why the fit is geometric
//!
//! Fitting `P(t)` to `R(t)` at the same `t` asks the polynomial to copy the weighted curve's
//! *speed* as well as its shape, and the speed is the part a polynomial is bad at. What matters
//! for an edge is the shape. So each sample is matched to the nearest point of the fit rather
//! than the point at its own parameter, and fit and matching are repeated until they settle:
//! the samples slide to where the polynomial would rather have them. On a quarter circle that
//! is the difference between an error that falls by five for each degree and one that falls by
//! hundreds.

use super::bezier;
use crate::Curve;
use nalgebra::{DMatrix, DVector, Vector3};

/// Points taken on the curve to fit against. Many more than any fit has unknowns (twenty at
/// degree 9), and enough that the largest deviation cannot hide between two of them.
const SAMPLES: usize = 129;
/// Points the finished fit is measured against, finer than it was fitted to.
const CHECK_SAMPLES: usize = 513;
/// Rounds of fitting and re-matching before the best so far is taken.
const ROUNDS: usize = 60;

/// A polynomial stand-in for a curve, and the largest distance between them.
pub(crate) struct Fitted {
    pub points: Vec<Vector3<f64>>,
    pub deviation_mm: f64,
}

fn bernstein_row(degree: usize, t: f64) -> Vec<f64> {
    // de Casteljau on the basis itself: start from 1 and raise the degree one step at a time.
    let mut b = vec![0.0; degree + 1];
    b[0] = 1.0;
    for k in 1..=degree {
        for i in (1..=k).rev() {
            b[i] = b[i] * (1.0 - t) + b[i - 1] * t;
        }
        b[0] *= 1.0 - t;
    }
    b
}

/// The parameter of the point on `points`' curve nearest `q`, from a starting guess.
fn nearest_parameter(points: &[Vector3<f64>], q: Vector3<f64>, mut t: f64) -> f64 {
    for _ in 0..8 {
        let [p, d1, d2] = bezier::jet(points.len(), |i| points[i], t);
        let r = p - q;
        let slope = r.dot(&d1);
        let bend = d1.dot(&d1) + r.dot(&d2);
        if bend <= 0.0 {
            break;
        }
        let next = (t - slope / bend).clamp(0.0, 1.0);
        if (next - t).abs() < 1e-15 {
            t = next;
            break;
        }
        t = next;
    }
    t
}

/// The largest distance from the curve to the fit, over a walk finer than the fit was made on.
fn deviation(curve: &Curve, points: &[Vector3<f64>]) -> f64 {
    let (lo, hi) = curve.domain();
    // A polyline of the fit to start each projection from the right stretch of it.
    let walk: Vec<Vector3<f64>> =
        (0..=256).map(|k| bezier::point(points.len(), |i| points[i], k as f64 / 256.0)).collect();
    let mut worst: f64 = 0.0;
    for k in 0..CHECK_SAMPLES {
        let q = curve.evaluate(lo + (hi - lo) * k as f64 / (CHECK_SAMPLES - 1) as f64).coords;
        let nearest = (0..walk.len())
            .min_by(|&a, &b| (walk[a] - q).norm_squared().total_cmp(&(walk[b] - q).norm_squared()))
            .expect("the walk is not empty");
        let t = nearest_parameter(points, q, nearest as f64 / 256.0);
        worst = worst.max((bezier::point(points.len(), |i| points[i], t) - q).norm());
    }
    worst
}

/// A degree-`degree` polynomial Bézier fitted to `curve`: ends and end tangent directions held,
/// the rest by least squares on distance. `None` where there is nothing sound to return — a
/// curve with no tangent at an end, or a fit whose tangent came out pointing backwards.
pub(crate) fn fit_bezier(curve: &Curve, degree: usize) -> Option<Fitted> {
    assert!(degree >= 3, "a fit holds two ends and two tangents, which is a cubic at least");
    let (lo, hi) = curve.domain();
    let at = |k: usize| lo + (hi - lo) * k as f64 / (SAMPLES - 1) as f64;
    let samples: Vec<Vector3<f64>> = (0..SAMPLES).map(|k| curve.evaluate(at(k)).coords).collect();
    let (start, end) = (samples[0], samples[SAMPLES - 1]);
    let leaving = curve.derivatives(lo).1.try_normalize(1e-300)?;
    let arriving = curve.derivatives(hi).1.try_normalize(1e-300)?;

    // Chord length to begin with: nearer to how a polynomial would walk the shape than the
    // weighted curve's own parameter is.
    let mut along = vec![0.0; SAMPLES];
    for k in 1..SAMPLES {
        along[k] = along[k - 1] + (samples[k] - samples[k - 1]).norm();
    }
    let total = along[SAMPLES - 1];
    if total <= 0.0 {
        return None;
    }
    let mut t: Vec<f64> = along.iter().map(|a| a / total).collect();

    // Unknowns: the two tangent lengths, then the interior points' coordinates.
    let inner = degree - 3;
    let unknowns = 2 + 3 * inner;
    let mut best: Option<Fitted> = None;
    for _ in 0..ROUNDS {
        let mut a = DMatrix::<f64>::zeros(3 * SAMPLES, unknowns);
        let mut b = DVector::<f64>::zeros(3 * SAMPLES);
        for k in 0..SAMPLES {
            let basis = bernstein_row(degree, t[k]);
            let fixed = start * (basis[0] + basis[1]) + end * (basis[degree - 1] + basis[degree]);
            for c in 0..3 {
                let row = 3 * k + c;
                a[(row, 0)] = basis[1] * leaving[c];
                a[(row, 1)] = -basis[degree - 1] * arriving[c];
                for i in 0..inner {
                    a[(row, 2 + 3 * i + c)] = basis[2 + i];
                }
                b[row] = samples[k][c] - fixed[c];
            }
        }
        let x = a.svd(true, true).solve(&b, 1e-13).ok()?;
        if !(x[0] > 0.0 && x[1] > 0.0) {
            break;
        }
        let mut points = Vec::with_capacity(degree + 1);
        points.push(start);
        points.push(start + leaving * x[0]);
        for i in 0..inner {
            points.push(Vector3::new(x[2 + 3 * i], x[3 + 3 * i], x[4 + 3 * i]));
        }
        points.push(end - arriving * x[1]);
        points.push(end);

        let deviation_mm = deviation(curve, &points);
        let improved = best.as_ref().is_none_or(|b| deviation_mm < b.deviation_mm);
        let settled = best.as_ref().is_some_and(|b| deviation_mm > b.deviation_mm * (1.0 - 1e-3));
        if improved {
            best = Some(Fitted { points: points.clone(), deviation_mm });
        }
        if settled {
            break;
        }
        // Slide each sample to the parameter where the fit comes nearest it; the ends stay put.
        for k in 1..SAMPLES - 1 {
            t[k] = nearest_parameter(&points, samples[k], t[k]);
        }
    }
    best
}

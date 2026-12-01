// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! A frame partway along a curve (backlog item 85): the plane placement spec §8, tests 1–5 --
//! the parts that would be silently wrong if done the obvious way.

use super::*;
use crate::spine::Spine;
use fieldform_scene::{Curve, CurveId};
use nalgebra::{Point3, Vector3};

fn cubic(points: [[f64; 3]; 4]) -> Curve {
    Curve::new(
        CurveId::new(),
        "c",
        3,
        points.iter().map(|p| Point3::new(p[0], p[1], p[2])).collect(),
        vec![1.0; 4],
        vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
        false,
    )
    .expect("a clamped cubic Bezier is a curve")
}

fn degrees_between(a: Vector3<f64>, b: Vector3<f64>) -> f64 {
    a.normalize().dot(&b.normalize()).clamp(-1.0, 1.0).acos().to_degrees()
}

/// Test 1: **`at` is a fraction of the length, not of the parameter.** A cubic whose control points
/// crowd its start: the frame at 0.5 is halfway along the curve as drawn, and nowhere near the
/// parameter's midpoint.
#[test]
fn halfway_along_a_curve_is_halfway_by_its_length_not_its_parameter() {
    let c = cubic([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [100.0, 40.0, 0.0]]);
    let (p, _) = on_curve(&c, 0.5);
    let spine = Spine::of_curve(&c, crate::DEFAULT_TOLERANCE_MM);
    let near = spine.nearest(p).expect("a spine");
    assert!((near.arc - spine.length() * 0.5).abs() < 1e-6, "{} of {}", near.arc, spine.length());
    let (lo, hi) = c.domain();
    let by_parameter = c.evaluate(0.5 * (lo + hi));
    assert!((by_parameter - p).norm() > 5.0, "the parameter's midpoint is {:.2} mm away", (by_parameter - p).norm());
}

/// Test 2: **the same `at` a ramp reads.** The fraction a ramp's nearest point reports, at the
/// place a frame was put, is the fraction it was put at.
#[test]
fn a_frame_put_at_a_fraction_is_read_back_at_that_fraction() {
    let c = cubic([[0.0, 0.0, 0.0], [10.0, 30.0, 5.0], [40.0, -20.0, 0.0], [60.0, 10.0, -8.0]]);
    let spine = Spine::of_curve(&c, crate::DEFAULT_TOLERANCE_MM);
    for at in [0.0, 0.1, 0.37, 0.5, 0.82, 0.99, 1.0] {
        let (p, _) = on_curve(&c, at);
        let t = spine.nearest(p).expect("a spine").t;
        assert!((t - at).abs() < 1e-9, "put at {at}, read at {t}");
        assert!((fraction_along(&c, p) - at).abs() < 1e-9);
    }
    // An open curve holds the fraction to its ends.
    assert_eq!(on_curve(&c, 1.7).0, on_curve(&c, 1.0).0);
    assert_eq!(on_curve(&c, -0.3).0, on_curve(&c, 0.0).0);
}

/// Test 3: **a closed curve wraps**: 1.25 is 0.25, and 1 is 0.
#[test]
fn round_a_closed_curve_a_fraction_wraps() {
    let square = Curve::polyline(
        CurveId::new(),
        "square",
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(10.0, 0.0, 0.0),
            Point3::new(10.0, 10.0, 0.0),
            Point3::new(0.0, 10.0, 0.0),
        ],
        true,
    )
    .expect("a closed polyline");
    for (a, b) in [(1.25, 0.25), (1.0, 0.0), (-0.25, 0.75)] {
        let (pa, ra) = on_curve(&square, a);
        let (pb, rb) = on_curve(&square, b);
        assert!((pa - pb).norm() < 1e-9, "{a} and {b}: {pa} against {pb}");
        assert!((ra.matrix() - rb.matrix()).norm() < 1e-9, "{a} and {b} face differently");
    }
    // Halfway round a 40 mm square is the far corner.
    assert!((on_curve(&square, 0.5).0 - Point3::new(10.0, 10.0, 0.0)).norm() < 1e-9);
}

/// Test 4: **at the start it is the facing a plane standing at the curve's start has**, to within
/// the flattening: the roll is seeded there with `Turn::Tangent`'s.
#[test]
fn at_the_start_a_frame_on_a_curve_faces_as_one_at_its_start_does() {
    let c = cubic([[0.0, 0.0, 0.0], [10.0, 30.0, 5.0], [40.0, -20.0, 0.0], [60.0, 10.0, -8.0]]);
    let (p, r) = on_curve(&c, 0.0);
    let (lo, hi) = c.domain();
    let start = c.evaluate(lo);
    let tangent = rotation_from_z(c.evaluate(lo + (hi - lo) * 1e-4) - start);
    assert!((p - start).norm() < 1e-9);
    // The facing differs by the flattening alone -- its first chord against the curve's own
    // tangent, 0.83 degrees here at 0.01 mm -- and the roll by no more than the facing does, since it
    // is seeded from the same tangent `Turn::Tangent` reads.
    let normal = degrees_between(r * Vector3::z(), tangent * Vector3::z());
    let roll = degrees_between(r * Vector3::x(), tangent * Vector3::x());
    assert!(normal < 1.5, "the normal differs by {normal:.3} degrees");
    assert!(roll <= normal + 1e-3, "the roll differs by {roll:.3} degrees, the normal by {normal:.3}");
}

/// Test 5: **no roll jump through `-Z`.** A curve whose tangent passes within a degree of
/// straight down: frames at a hundred fractions along it never turn about the curve more than its
/// own bending allows -- while the shortest turn from `+Z` at each, kept here as the
/// counter-example, swings by most of a half turn.
#[test]
fn frames_along_a_curve_through_straight_down_do_not_spin() {
    let c = cubic([[0.0, 0.0, 0.0], [10.0, 0.0, -10.0], [10.0, 0.2, -20.0], [0.0, 0.2, -30.0]]);
    let mut steepest = 180.0_f64;
    let (mut carried, mut shortest) = (0.0_f64, 0.0_f64);
    let mut last: Option<(Vector3<f64>, Vector3<f64>)> = None;
    for i in 0..100 {
        let (_, r) = on_curve(&c, i as f64 / 99.0);
        let z = r * Vector3::z();
        steepest = steepest.min(degrees_between(z, -Vector3::z()));
        let x = r * Vector3::x();
        let naive = rotation_from_z(z) * Vector3::x();
        if let Some((x0, n0)) = last {
            carried = carried.max(degrees_between(x0, x));
            shortest = shortest.max(degrees_between(n0, naive));
        }
        last = Some((x, naive));
    }
    assert!(steepest < 1.0, "the curve passes within a degree of -Z: {steepest:.2}");
    assert!(carried < 5.0, "the carried roll turns {carried:.2} degrees in a step");
    assert!(shortest > 45.0, "the counter-example should spin, and turned only {shortest:.2}");
}

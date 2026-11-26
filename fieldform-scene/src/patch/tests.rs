// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
use super::*;
use crate::{Curve, CurveId, JOINED_MM};
use super::PATCH_COORDINATE_MAX;

/// A patch with nothing special about it: non-planar, unevenly spaced, every point different.
fn wavy(p: usize, q: usize) -> Patch {
    let mut points = Vec::new();
    for i in 0..=p {
        for j in 0..=q {
            let (a, b) = (i as f64, j as f64);
            points.push(Point3::new(
                100.0 * a / p as f64 + 4.0 * (2.1 * b + a).sin(),
                80.0 * b / q as f64 + 3.0 * (1.7 * a - b).cos(),
                15.0 * (1.3 * a + 0.7 * b).sin() + 5.0 * (0.9 * a * b).cos(),
            ));
        }
    }
    Patch::new(p, q, points).unwrap()
}

/// The largest coordinate in play, so tolerances are relative to the geometry, not to 1.
fn scale(patch: &Patch) -> f64 {
    patch.points().iter().map(|p| p.coords.amax()).fold(1.0, f64::max)
}

const DEGREE_PAIRS: [(usize, usize); 6] = [(3, 3), (3, 9), (4, 7), (6, 5), (8, 4), (9, 9)];

fn binomial(n: usize, k: usize) -> f64 {
    (0..k).fold(1.0, |acc, i| acc * (n - i) as f64 / (i + 1) as f64)
}

fn bernstein(n: usize, k: usize, t: f64) -> f64 {
    binomial(n, k) * t.powi(k as i32) * (1.0 - t).powi((n - k) as i32)
}

/// A net as rows of vectors, differenced `ku` times along `u` and `kv` along `v`, with the
/// falling-factorial factors: the control net of the `(ku, kv)` derivative. Bernstein
/// arithmetic, sharing nothing with de Casteljau.
fn differenced(patch: &Patch, ku: usize, kv: usize) -> (Vec<Vec<Vector3<f64>>>, f64) {
    let mut net: Vec<Vec<Vector3<f64>>> =
        (0..=patch.degree_u()).map(|i| patch.row(i).iter().map(|p| p.coords).collect()).collect();
    let mut factor = 1.0;
    for _ in 0..ku {
        factor *= (net.len() - 1) as f64;
        net = net.windows(2).map(|w| w[0].iter().zip(&w[1]).map(|(a, b)| b - a).collect()).collect();
    }
    for _ in 0..kv {
        factor *= (net[0].len() - 1) as f64;
        net = net.iter().map(|r| r.windows(2).map(|w| w[1] - w[0]).collect()).collect();
    }
    (net, factor)
}

fn reference(patch: &Patch, ku: usize, kv: usize, u: f64, v: f64) -> Vector3<f64> {
    let (net, factor) = differenced(patch, ku, kv);
    let (n, m) = (net.len() - 1, net[0].len() - 1);
    let mut sum = Vector3::zeros();
    for (i, row) in net.iter().enumerate() {
        for (j, x) in row.iter().enumerate() {
            sum += x * (bernstein(n, i, u) * bernstein(m, j, v));
        }
    }
    sum * factor
}

fn grid(n: usize) -> impl Iterator<Item = (f64, f64)> {
    (0..=n).flat_map(move |a| (0..=n).map(move |b| (a as f64 / n as f64, b as f64 / n as f64)))
}

fn near(a: Vector3<f64>, b: Vector3<f64>, tolerance: f64) -> bool {
    (a - b).norm() <= tolerance
}

#[test]
fn a_patch_passes_through_its_four_corner_points() {
    let s = wavy(4, 7);
    for (u, v, i, j) in [(0.0, 0.0, 0, 0), (1.0, 0.0, 4, 0), (0.0, 1.0, 0, 7), (1.0, 1.0, 4, 7)] {
        assert_eq!(s.evaluate(u, v), s.point(i, j), "corner ({u}, {v})");
    }
}

/// Against the Bernstein sum and its differenced nets, which share no arithmetic with the
/// de Casteljau triangle: all six answers, at every degree pair, across the patch.
#[test]
fn every_derivative_agrees_with_the_bernstein_form_at_every_degree_pair() {
    for (p, q) in DEGREE_PAIRS {
        let s = wavy(p, q);
        let tolerance = 1e-12 * scale(&s);
        for (u, v) in grid(6) {
            let d = s.derivatives(u, v);
            let checks = [
                ("S", d.position.coords, (0, 0)),
                ("S_u", d.du, (1, 0)),
                ("S_v", d.dv, (0, 1)),
                ("S_uu", d.duu, (2, 0)),
                ("S_uv", d.duv, (1, 1)),
                ("S_vv", d.dvv, (0, 2)),
            ];
            for (name, got, (ku, kv)) in checks {
                let want = reference(&s, ku, kv, u, v);
                // A k-th derivative is k differences of the net times up to 9^k, so its rounding
                // scales with that factor too.
                let factor = (p.max(q) as f64).powi((ku + kv) as i32);
                assert!(
                    near(got, want, tolerance * factor),
                    "degree ({p}, {q}) {name} at ({u}, {v}): {got} against {want}"
                );
            }
        }
    }
}

#[test]
fn the_position_with_the_derivatives_is_evaluate_to_the_bit() {
    let s = wavy(9, 5);
    for (u, v) in grid(9) {
        assert_eq!(s.derivatives(u, v).position, s.evaluate(u, v));
    }
}

/// The surface's own rate of change, by finite differences of `evaluate`: a check that the
/// derivatives are derivatives of *this* surface, which the Bernstein check cannot make on its
/// own since both read the same net.
#[test]
fn the_derivatives_are_the_rates_of_change_of_evaluate() {
    let s = wavy(5, 4);
    let h = 1e-4;
    for (u, v) in [(0.31, 0.62), (0.5, 0.5), (0.87, 0.13)] {
        let f = |du: f64, dv: f64| s.evaluate(u + du, v + dv).coords;
        let d = s.derivatives(u, v);
        let fd_u = (f(h, 0.0) - f(-h, 0.0)) / (2.0 * h);
        let fd_v = (f(0.0, h) - f(0.0, -h)) / (2.0 * h);
        let fd_uv = (f(h, h) - f(h, -h) - f(-h, h) + f(-h, -h)) / (4.0 * h * h);
        assert!(near(d.du, fd_u, 1e-5 * d.du.norm()), "S_u {} vs {}", d.du, fd_u);
        assert!(near(d.dv, fd_v, 1e-5 * d.dv.norm()), "S_v {} vs {}", d.dv, fd_v);
        assert!(near(d.duv, fd_uv, 1e-4 * d.duv.norm().max(1.0)), "S_uv {} vs {}", d.duv, fd_uv);
    }
}

#[test]
fn raising_either_degree_does_not_move_the_surface() {
    let s = wavy(3, 4);
    let mut raised = s.clone();
    for (direction, to) in [(PatchDirection::U, 5), (PatchDirection::V, 6), (PatchDirection::U, 9), (PatchDirection::V, 9)] {
        raised = raised.elevated(direction, to).unwrap();
        assert_eq!(raised.degree(direction), to);
        for (u, v) in grid(8) {
            let (a, b) = (raised.derivatives(u, v), s.derivatives(u, v));
            let tolerance = 1e-11 * scale(&s);
            assert!(near(a.position.coords, b.position.coords, tolerance), "moved at ({u}, {v})");
            assert!(near(a.du, b.du, tolerance * 10.0) && near(a.dv, b.dv, tolerance * 10.0));
            assert!(near(a.duv, b.duv, tolerance * 100.0), "S_uv moved at ({u}, {v})");
        }
    }
    assert_eq!((raised.degree_u(), raised.degree_v()), (9, 9));
}

#[test]
fn lowering_a_degree_is_refused_and_so_is_raising_past_nine() {
    let s = wavy(5, 5);
    assert_eq!(
        s.elevated(PatchDirection::U, 4),
        Err(PatchError::Lowering { direction: PatchDirection::U, from: 5, to: 4 })
    );
    assert_eq!(
        s.elevated(PatchDirection::V, 10),
        Err(PatchError::DegreeOutOfRange { direction: PatchDirection::V, degree: 10 })
    );
    assert_eq!(s.elevated(PatchDirection::V, 5).as_ref(), Ok(&s), "the same degree is the same patch");
}

/// The acceptance property for splitting: each half, at its own parameters, is the original at
/// the corresponding ones — to the arithmetic's own precision, not to a tolerance chosen to pass.
#[test]
fn a_split_patch_evaluates_as_the_original_at_corresponding_parameters() {
    let s = wavy(7, 4);
    let tolerance = 1e-12 * scale(&s);
    for at in [0.3, 0.5, 0.71] {
        for direction in [PatchDirection::U, PatchDirection::V] {
            let (left, right) = s.split(direction, at).unwrap();
            for (a, b) in grid(8) {
                let (l, r) = match direction {
                    PatchDirection::U => (s.evaluate(at * a, b), s.evaluate(at + (1.0 - at) * a, b)),
                    PatchDirection::V => (s.evaluate(a, at * b), s.evaluate(a, at + (1.0 - at) * b)),
                };
                assert!(near(left.evaluate(a, b).coords, l.coords, tolerance), "{direction} at {at}");
                assert!(near(right.evaluate(a, b).coords, r.coords, tolerance), "{direction} at {at}");
            }
        }
    }
}

/// Two patches made by one split meet with no gap at all: the cut's control points are the same
/// numbers in both, so the shared edge is shared by construction rather than within a tolerance.
#[test]
fn the_halves_of_a_split_share_their_cut_to_the_bit() {
    let s = wavy(6, 5);
    let (left, right) = s.split(PatchDirection::U, 0.37).unwrap();
    assert_eq!(left.row(6), right.row(0));
    let (lower, upper) = s.split(PatchDirection::V, 0.62).unwrap();
    assert_eq!(lower.column(5), upper.column(0));
}

#[test]
fn a_restriction_to_either_half_is_that_half_of_the_split_to_the_bit() {
    let s = wavy(5, 8);
    for direction in [PatchDirection::U, PatchDirection::V] {
        let (left, right) = s.split(direction, 0.43).unwrap();
        assert_eq!(s.restricted(direction, 0.0, 0.43).unwrap(), left, "{direction}: [0, t]");
        assert_eq!(s.restricted(direction, 0.43, 1.0).unwrap(), right, "{direction}: [t, 1]");
    }
}

/// Past its edge a restriction is the same polynomial continued, which is the natural
/// extension; restricted back, it is the patch it came from.
#[test]
fn a_range_past_the_edge_continues_the_same_polynomial() {
    let s = wavy(5, 4);
    let extended = s.restricted(PatchDirection::V, 0.0, 1.25).unwrap();
    for (u, b) in grid(10) {
        let v = 1.25 * b;
        let want = reference(&s, 0, 0, u, v);
        assert!(near(extended.evaluate(u, b).coords, want, 1e-10 * scale(&s)), "at ({u}, {v})");
    }
    let back = extended.restricted(PatchDirection::V, 0.0, 0.8).unwrap();
    for (a, b) in back.points().iter().zip(s.points()) {
        assert!(near(a.coords, b.coords, 1e-10 * scale(&s)), "{a} came back from {b}");
    }
}

#[test]
fn a_split_or_restriction_outside_its_range_is_refused() {
    let s = wavy(3, 3);
    assert_eq!(s.split(PatchDirection::U, 0.0), Err(PatchError::SplitOutside { at: 0.0 }));
    assert_eq!(s.split(PatchDirection::V, 1.0), Err(PatchError::SplitOutside { at: 1.0 }));
    assert_eq!(s.restricted(PatchDirection::U, 0.6, 0.6), Err(PatchError::EmptyRange { from: 0.6, to: 0.6 }));
}

/// The orientation flip: the same points, the other normal.
#[test]
fn transposing_keeps_every_point_and_turns_the_normal_over() {
    let s = wavy(4, 7);
    let t = s.transposed();
    assert_eq!((t.degree_u(), t.degree_v()), (7, 4));
    for (u, v) in grid(7) {
        let (a, b) = (t.derivatives(u, v), s.derivatives(v, u));
        assert!(near(a.position.coords, b.position.coords, 1e-12 * scale(&s)));
        assert!(near(a.normal(), -b.normal(), 1e-10 * b.normal().norm().max(1.0)), "at ({u}, {v})");
    }
    assert_eq!(t.transposed(), s, "twice is where it started");
}

#[test]
fn reversing_a_direction_keeps_every_point_and_turns_the_normal_over() {
    let s = wavy(5, 3);
    for direction in [PatchDirection::U, PatchDirection::V] {
        let r = s.reversed(direction);
        for (u, v) in grid(6) {
            let (cu, cv) = match direction {
                PatchDirection::U => (1.0 - u, v),
                PatchDirection::V => (u, 1.0 - v),
            };
            let (a, b) = (r.derivatives(u, v), s.derivatives(cu, cv));
            assert!(near(a.position.coords, b.position.coords, 1e-12 * scale(&s)));
            assert!(near(a.normal(), -b.normal(), 1e-10 * b.normal().norm().max(1.0)));
        }
    }
}

/// The loop convention every orientation check in a quilt rests on: closed, and counter-clockwise
/// seen from the side the normal points to.
#[test]
fn the_boundary_loop_closes_and_runs_counter_clockwise_about_the_normal() {
    // Flat, unevenly spaced, so the turning sense is a property of the loop and not of symmetry.
    let mut rows = Vec::new();
    for i in 0..=4 {
        let mut row = Vec::new();
        for j in 0..=3 {
            let (a, b) = (i as f64, j as f64);
            row.push(Point3::new(10.0 * a + b * b, 7.0 * b + 0.5 * a * a, 0.0));
        }
        rows.push(row);
    }
    let s = Patch::from_rows(rows).unwrap();
    let up = s.derivatives(0.5, 0.5).normal();
    assert!(up.z > 0.0, "this net faces +z");

    let polygon: Vec<Point3<f64>> = PatchSide::LOOP.iter().flat_map(|&side| s.boundary(side)).collect();
    for pair in PatchSide::LOOP.windows(2) {
        assert_eq!(s.boundary(pair[0]).last(), s.boundary(pair[1]).first(), "{:?} meets {:?}", pair[0], pair[1]);
    }
    assert_eq!(s.boundary(PatchSide::U0).last(), s.boundary(PatchSide::V0).first(), "the loop closes");
    let area: f64 = polygon
        .iter()
        .zip(polygon.iter().cycle().skip(1))
        .map(|(a, b)| a.x * b.y - b.x * a.y)
        .sum();
    assert!(area > 0.0, "counter-clockwise about +z, signed area {area}");

    // And the flip walks every shared edge the other way, which is what makes it the flip.
    let t = s.transposed();
    assert_eq!(t.boundary(PatchSide::V0), s.boundary(PatchSide::U0).into_iter().rev().collect::<Vec<_>>());
}

#[test]
fn an_iso_curve_lies_on_the_patch() {
    let s = wavy(6, 4);
    for t in [0.0, 0.29, 0.5, 1.0] {
        let along_v = s.iso_u(t);
        let along_u = s.iso_v(t);
        for k in 0..=10 {
            let a = k as f64 / 10.0;
            let on_v = bezier::point(along_v.len(), |j| along_v[j].coords, a);
            let on_u = bezier::point(along_u.len(), |i| along_u[i].coords, a);
            assert!(near(on_v, s.evaluate(t, a).coords, 1e-12 * scale(&s)));
            assert!(near(on_u, s.evaluate(a, t).coords, 1e-12 * scale(&s)));
        }
    }
}

#[test]
fn the_patch_stays_inside_its_control_box() {
    let s = wavy(9, 3);
    let (lo, hi) = s.control_bounds();
    for (u, v) in grid(20) {
        let p = s.evaluate(u, v);
        let slack = 1e-12 * scale(&s);
        assert!((0..3).all(|k| p[k] >= lo[k] - slack && p[k] <= hi[k] + slack), "{p} left [{lo}, {hi}]");
    }
}

#[test]
fn a_patch_round_trips_through_its_file_form_and_a_malformed_one_is_refused() {
    let s = wavy(4, 6);
    let text = serde_json::to_string(&s).unwrap();
    let back = serde_json::from_str::<Patch>(&text).unwrap();
    assert_eq!((back.degree_u(), back.degree_v()), (4, 6));
    // Within a rounding, not to the bit: the JSON parser as configured is not round-trip exact
    // and lands an ulp away on some numbers, as it does for every curve in a document.
    for (a, b) in back.points().iter().zip(s.points()) {
        assert!(near(a.coords, b.coords, 1e-12 * scale(&s)), "{a} read back as {b}");
    }

    let flat = |n: usize| vec![Point3::origin(); n];
    assert_eq!(
        Patch::new(2, 3, flat(12)),
        Err(PatchError::DegreeOutOfRange { direction: PatchDirection::U, degree: 2 })
    );
    assert_eq!(
        Patch::new(3, 10, flat(44)),
        Err(PatchError::DegreeOutOfRange { direction: PatchDirection::V, degree: 10 })
    );
    assert_eq!(
        Patch::new(3, 3, flat(15)),
        Err(PatchError::PointCount { degree_u: 3, degree_v: 3, needed: 16, got: 15 })
    );
    let mut bad = flat(16);
    bad[9].y = f64::NAN;
    assert_eq!(Patch::new(3, 3, bad), Err(PatchError::NotFinite { index: 9 }));
    assert!(serde_json::from_str::<Patch>(r#"{"degree_u":3,"degree_v":3,"points":[]}"#).is_err());
}

// --- Square ---

fn bezier_curve(points: &[[f64; 3]]) -> Curve {
    let n = points.len();
    let knots = std::iter::repeat_n(0.0, n).chain(std::iter::repeat_n(1.0, n)).collect();
    Curve::new(
        CurveId::new(),
        "edge",
        n - 1,
        points.iter().map(|&[x, y, z]| Point3::new(x, y, z)).collect(),
        vec![1.0; n],
        knots,
        false,
    )
    .unwrap()
}

fn on_curve(c: &Curve, t: f64) -> Vector3<f64> {
    let (lo, hi) = c.domain();
    c.evaluate(lo + (hi - lo) * t).coords
}

/// Four curves of four different degrees closing a loop — a line among them — with two drawn
/// the wrong way round.
fn loop_of_four() -> [Curve; 4] {
    let v0 = bezier_curve(&[[0.0, 0.0, 0.0], [30.0, -5.0, 8.0], [70.0, 4.0, -6.0], [100.0, 0.0, 0.0]]);
    // Drawn from (100, 80) back to (0, 80).
    let v1 = bezier_curve(&[
        [100.0, 80.0, 5.0],
        [80.0, 90.0, 12.0],
        [60.0, 75.0, -4.0],
        [40.0, 88.0, 9.0],
        [20.0, 70.0, 3.0],
        [0.0, 80.0, 2.0],
    ]);
    let u0 = bezier_curve(&[[0.0, 0.0, 0.0], [0.0, 80.0, 2.0]]);
    // Drawn from (100, 80) down to (100, 0).
    let u1 = bezier_curve(&[[100.0, 80.0, 5.0], [110.0, 40.0, 20.0], [100.0, 0.0, 0.0]]);
    [v0, v1, u0, u1]
}

fn curves(c: &[Curve; 4]) -> SquareCurves<'_> {
    SquareCurves { v0: &c[0], v1: &c[1], u0: &c[2], u1: &c[3] }
}

/// The acceptance property for Square: the four boundary iso-curves of the patch are the four
/// curves, to machine precision, whichever way each was drawn and whatever its degree.
#[test]
fn a_square_reproduces_its_four_curves_as_its_edges() {
    let c = loop_of_four();
    let made = square(curves(&c), None, None).unwrap();
    let s = &made.patch;
    assert_eq!((s.degree_u(), s.degree_v()), (5, 3), "the higher of each pair, and at least cubic");
    assert_eq!(made.reversed, [false, true, false, true]);
    assert_eq!(made.corner_gap_mm, 0.0);
    let tolerance = 1e-12 * scale(s);
    for k in 0..=40 {
        let t = k as f64 / 40.0;
        assert!(near(s.evaluate(t, 0.0).coords, on_curve(&c[0], t), tolerance), "v = 0 at {t}");
        assert!(near(s.evaluate(t, 1.0).coords, on_curve(&c[1], 1.0 - t), tolerance), "v = 1 at {t}");
        assert!(near(s.evaluate(0.0, t).coords, on_curve(&c[2], t), tolerance), "u = 0 at {t}");
        assert!(near(s.evaluate(1.0, t).coords, on_curve(&c[3], 1.0 - t), tolerance), "u = 1 at {t}");
    }
}

/// The interior is the bilinearly blended Coons patch of the four curves, evaluated the long
/// way: two ruled surfaces less the bilinear one through the corners.
#[test]
fn a_square_is_the_coons_patch_of_its_curves() {
    let c = loop_of_four();
    for (degree_u, degree_v) in [(None, None), (Some(7), Some(4)), (Some(9), Some(9))] {
        let s = square(curves(&c), degree_u, degree_v).unwrap().patch;
        let corner = |u: f64, v: f64| s.evaluate(u, v).coords;
        let (c00, c10, c01, c11) = (corner(0.0, 0.0), corner(1.0, 0.0), corner(0.0, 1.0), corner(1.0, 1.0));
        for (u, v) in grid(9) {
            let coons = on_curve(&c[0], u) * (1.0 - v)
                + on_curve(&c[1], 1.0 - u) * v
                + on_curve(&c[2], v) * (1.0 - u)
                + on_curve(&c[3], 1.0 - v) * u
                - (c00 * ((1.0 - u) * (1.0 - v)) + c10 * (u * (1.0 - v)) + c01 * ((1.0 - u) * v) + c11 * (u * v));
            assert!(
                near(s.evaluate(u, v).coords, coons, 1e-11 * scale(&s)),
                "degree ({}, {}) at ({u}, {v})",
                s.degree_u(),
                s.degree_v()
            );
        }
    }
}

#[test]
fn a_square_whose_corner_is_open_is_refused_by_name_and_not_snapped() {
    let mut c = loop_of_four();
    c[2] = bezier_curve(&[[0.0, 0.0, 0.0], [0.0, 80.0, 2.5]]);
    match square(curves(&c), None, None) {
        Err(SquareError::CornerOpen { a: SquareEdge::V1, b: SquareEdge::U0, gap_mm }) => {
            assert!((gap_mm - 0.5).abs() < 1e-12, "{gap_mm}")
        }
        other => panic!("expected the open corner, got {other:?}"),
    }
    // Inside the joining figure the corner closes, and how far it was open is said.
    c[2] = bezier_curve(&[[0.0, 0.0, 0.0], [0.0, 80.0, 2.0 + 0.5 * JOINED_MM]]);
    let made = square(curves(&c), None, None).unwrap();
    assert!((made.corner_gap_mm - 0.5 * JOINED_MM).abs() < 1e-12, "{}", made.corner_gap_mm);
}

#[test]
fn a_square_refuses_what_a_polynomial_edge_cannot_be() {
    let c = loop_of_four();
    let two_spans = Curve::polyline(
        CurveId::new(),
        "bent",
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(5.0, 40.0, 0.0), Point3::new(0.0, 80.0, 2.0)],
        false,
    )
    .unwrap();
    let bent = SquareCurves { u0: &two_spans, ..curves(&c) };
    assert_eq!(square(bent, None, None), Err(SquareError::MultiSpan { edge: SquareEdge::U0 }));

    assert_eq!(
        square(curves(&c), Some(4), None),
        Err(SquareError::BelowCurves { direction: PatchDirection::U, asked: 4, needed: 5 })
    );
    assert_eq!(
        square(curves(&c), None, Some(10)),
        Err(SquareError::Patch(PatchError::DegreeOutOfRange { direction: PatchDirection::V, degree: 10 }))
    );
}

/// The largest distance from `curve` to the polynomial edge it became, measured the long way: a
/// dense walk of the curve against a dense walk of the edge, refined locally. Shares nothing with
/// the fit's own measurement.
fn deviation_by_walking(curve: &Curve, edge: &[Point3<f64>]) -> f64 {
    let n = edge.len();
    let on_edge = |t: f64| bezier::point(n, |k| edge[k].coords, t);
    let walk: Vec<Vector3<f64>> = (0..=4000).map(|k| on_edge(k as f64 / 4000.0)).collect();
    let (lo, hi) = curve.domain();
    let mut worst: f64 = 0.0;
    for k in 0..=1000 {
        let q = curve.evaluate(lo + (hi - lo) * k as f64 / 1000.0).coords;
        let i = (0..walk.len()).min_by(|&a, &b| (walk[a] - q).norm().total_cmp(&(walk[b] - q).norm())).unwrap();
        // Golden section on the bracket either side of the nearest sample.
        let (mut a, mut b) = (((i as f64) - 1.0).max(0.0) / 4000.0, ((i as f64) + 1.0).min(4000.0) / 4000.0);
        let g = 0.5 * (5f64.sqrt() - 1.0);
        for _ in 0..60 {
            let (c, d) = (b - g * (b - a), a + g * (b - a));
            if (on_edge(c) - q).norm() < (on_edge(d) - q).norm() { b = d } else { a = c }
        }
        worst = worst.max((on_edge(0.5 * (a + b)) - q).norm());
    }
    worst
}

/// An exact quarter circle as the `u = 0` curve: weighted, so not a polynomial, so its edge is a
/// fit to it — with the arc's ends and end tangents kept exactly, the largest distance reported,
/// the report the truth, and a higher degree a closer fit.
#[test]
fn a_weighted_arc_becomes_a_fitted_edge_that_says_how_far_it_sits() {
    let c = loop_of_four();
    let w = std::f64::consts::FRAC_1_SQRT_2;
    // From (0, 0, 0) to (0, 80, 2), bowed out to x = -40 and back: a weighted quadratic.
    let arc = Curve::new(
        CurveId::new(),
        "arc",
        2,
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(-40.0, 40.0, 1.0), Point3::new(0.0, 80.0, 2.0)],
        vec![1.0, w, 1.0],
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        false,
    )
    .unwrap();
    let mut last = f64::INFINITY;
    for degree_v in [3, 5, 7, 9] {
        let made = square(SquareCurves { u0: &arc, ..curves(&c) }, None, Some(degree_v)).unwrap();
        let [fit_v0, fit_v1, fit_u0, fit_u1] = made.fitted_mm;
        assert_eq!((fit_v0, fit_v1, fit_u1), (None, None, None), "only the weighted curve is fitted");
        let reported = fit_u0.expect("the arc is fitted");
        let edge: Vec<Point3<f64>> = made.patch.boundary(PatchSide::U0).into_iter().rev().collect();
        let measured = deviation_by_walking(&arc, &edge);
        assert!(
            (reported - measured).abs() <= 0.02 * measured + 1e-9,
            "degree {degree_v}: reported {reported} mm, measured {measured} mm"
        );
        assert!(reported < last, "degree {degree_v} fits no closer than the one below it");
        last = reported;
        // The ends are the arc's, so the corners still meet, and the tangents leave as the arc's do.
        assert!((edge[0] - Point3::new(0.0, 0.0, 0.0)).norm() < 1e-12);
        assert!((edge[degree_v] - Point3::new(0.0, 80.0, 2.0)).norm() < 1e-12);
        let (start_tangent, end_tangent) = (arc.derivatives(0.0).1.normalize(), arc.derivatives(1.0).1.normalize());
        assert!(((edge[1] - edge[0]).normalize() - start_tangent).norm() < 1e-12);
        assert!(((edge[degree_v] - edge[degree_v - 1]).normalize() - end_tangent).norm() < 1e-12);
    }
    assert!(last < 1e-3, "at degree 9 a quarter-ish arc fits within a micron: {last} mm");
}

/// Equal weights cancel out of the rational form, so the curve is exactly the polynomial on its
/// own control points and is not fitted.
#[test]
fn a_curve_whose_weights_are_all_equal_is_its_own_polynomial() {
    let c = loop_of_four();
    let points = c[2].control_points().to_vec();
    let heavy = Curve::new(CurveId::new(), "heavy", 1, points, vec![2.5, 2.5], vec![0.0, 0.0, 1.0, 1.0], false).unwrap();
    let made = square(SquareCurves { u0: &heavy, ..curves(&c) }, None, None).unwrap();
    assert_eq!(made.fitted_mm[2], None);
    for k in 0..=20 {
        let t = k as f64 / 20.0;
        assert!(near(made.patch.evaluate(0.0, t).coords, on_curve(&heavy, t), 1e-12 * scale(&made.patch)));
    }
}

/// The `u` curves name which corner is `u = 0`, so a `v = 0` curve drawn the other way is turned
/// round like any other, and the square is the same square.
#[test]
fn a_v0_drawn_the_other_way_is_turned_round_not_refused() {
    let c = loop_of_four();
    let backwards = Curve::new(
        CurveId::new(),
        "v0 backwards",
        c[0].degree(),
        c[0].control_points().iter().rev().copied().collect(),
        vec![1.0; c[0].control_points().len()],
        c[0].knots().to_vec(),
        false,
    )
    .unwrap();
    let made = square(SquareCurves { v0: &backwards, ..curves(&c) }, None, None).unwrap();
    let reference = square(curves(&c), None, None).unwrap();
    assert!(made.reversed[0], "v0 is reported turned");
    for (a, b) in made.patch.points().iter().zip(reference.patch.points()) {
        assert_eq!(a, b, "the same square");
    }
}

/// A NaN fails every comparison, so a corner check written as `gap > limit` would pass it; the
/// curve is refused before any corner is looked at.
#[test]
fn a_curve_with_a_nan_end_is_refused_by_name() {
    let c = loop_of_four();
    let broken = Curve::new(
        CurveId::new(),
        "broken",
        1,
        vec![Point3::new(100.0, 0.0, 0.0), Point3::new(100.0, f64::NAN, 5.0)],
        vec![1.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        false,
    )
    .unwrap();
    assert_eq!(
        square(SquareCurves { u1: &broken, ..curves(&c) }, None, None),
        Err(SquareError::NotFinite { edge: SquareEdge::U1 })
    );
}

/// An open loop is reported at the corner that is open. The `v = 1` curve here meets `u0`'s end
/// exactly and misses `u1`'s by 10 mm; turned the other way, both its ends would miss by 9 mm,
/// and choosing by the larger gap reported a 9 mm gap at a corner that meets.
#[test]
fn an_open_loop_is_reported_at_the_corner_that_is_open() {
    let line = |a: [f64; 3], b: [f64; 3]| bezier_curve(&[a, b]);
    let (a, b, d, cc) = ([0.0, 0.0, 0.0], [9.0, 0.0, 0.0], [0.0, 50.0, 0.0], [9.0, 50.0, 0.0]);
    let y = [62.0 / 18.0, 50.0 + (81.0 - (62.0f64 / 18.0).powi(2)).sqrt(), 0.0];
    let (v0, u0, u1, v1) = (line(a, b), line(a, d), line(b, cc), line(d, y));
    match square(SquareCurves { v0: &v0, v1: &v1, u0: &u0, u1: &u1 }, None, None) {
        Err(SquareError::CornerOpen { a: SquareEdge::V1, b: SquareEdge::U1, gap_mm }) => {
            assert!((gap_mm - 10.0).abs() < 1e-9, "{gap_mm}")
        }
        other => panic!("expected the open corner at u1, 10 mm, got {other:?}"),
    }
}

#[test]
#[should_panic(expected = "outside")]
fn a_net_point_past_its_row_is_refused_rather_than_read_from_the_next() {
    let s = wavy(8, 3);
    let _ = s.point(0, 4);
}

#[test]
fn a_patch_too_far_out_is_refused_and_so_is_a_range_that_would_be() {
    let mut points = vec![Point3::new(0.0, 0.0, 0.0); 16];
    points[5].x = 2.0 * PATCH_COORDINATE_MAX;
    assert_eq!(Patch::new(3, 3, points), Err(PatchError::TooFar { index: 5 }));
    let s = wavy(9, 9);
    assert_eq!(s.restricted(PatchDirection::U, 0.0, 1e9), Err(PatchError::RangeTooFar { from: 0.0, to: 1e9 }));
}

/// Where the tangents are parallel the cross product is rounding, of the tangents' own size, and
/// normalising it would give a unit vector pointing anywhere.
#[test]
fn a_patch_with_no_tangent_plane_has_no_normal() {
    // Row 0 squeezed to a point a few ulps across, ten metres out: the edge at u = 0 has no
    // direction along v, so neither has the normal there.
    let mut rows = Vec::new();
    for i in 0..=3 {
        let mut row = Vec::new();
        for j in 0..=3 {
            let base = Point3::new(1e4, 1e4, 1e4);
            let spread = if i == 0 { 1e-12 } else { 10.0 * i as f64 };
            row.push(base + Vector3::new(spread * j as f64, 30.0 * i as f64, spread * (j as f64).sin()));
        }
        rows.push(row);
    }
    let pole = Patch::from_rows(rows).unwrap();
    assert_eq!(pole.derivatives(0.0, 0.5).unit_normal(), None);
    assert!(pole.derivatives(0.5, 0.5).unit_normal().is_some(), "and an ordinary point still has one");
}

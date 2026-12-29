// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! The airfoil record held to the specification's properties, without an application: what its
//! numbers draw, where it is laid, and what writing it does to a document's curves.

use super::*;
use crate::id::AirfoilId;
use nalgebra::Vector3;

fn world() -> Laid {
    Laid::new(Point3::origin(), Vector3::x(), Vector3::y())
}

/// A frame nobody would get by accident: off the origin, turned, and tilted out of every plane.
fn tilted() -> Laid {
    let x = Vector3::new(1.0, 2.0, 0.5).normalize();
    let y = Vector3::new(-2.0, 1.0, 0.0).normalize();
    Laid::new(Point3::new(30.0, -12.0, 7.0), x, y)
}

fn airfoil(shape: AirfoilShape) -> Airfoil {
    Airfoil {
        shape,
        chord: ParamRef::Literal(100.0),
        trailing: None,
        origin: ParamRef::Literal(0.0),
        pitch: ParamRef::Literal(0.0),
        reverse: false,
        frame: Frame::default(),
        upper: CurveId::new(),
        lower: CurveId::new(),
        tail: CurveId::new(),
        broken: None,
    }
}

fn literal(r: &ParamRef) -> Option<f64> {
    match r {
        ParamRef::Literal(v) => Some(*v),
        _ => None,
    }
}

fn drawn(airfoil: &Airfoil, frame: &Laid) -> Result<Drawn, AirfoilError> {
    airfoil.values(&literal)?.drawn(frame)
}

/// A document with `airfoil` standing in it, its curves as its numbers draw them on the world's
/// own frame.
fn standing(airfoil: &Airfoil) -> (Document, AirfoilId) {
    let mut doc = Document::new();
    let first = drawn(airfoil, &world()).expect("the fixture draws");
    for curve in curves_of(airfoil, &first, ["wing upper", "wing lower", "wing tail"]) {
        doc.curves.insert(curve.id, curve);
    }
    let id = AirfoilId::new();
    doc.airfoils.insert(id, airfoil.clone());
    (doc, id)
}

fn tail_name(_: &Document) -> String {
    "wing tail".to_string()
}

/// **Four digits are a way of typing three numbers, and the name is read back from the numbers.**
#[test]
fn four_digits_write_three_numbers_and_the_name_reads_them_back() {
    for (digits, numbers, name) in [
        ("2412", (2.0, 40.0, 12.0), "NACA 2412"),
        ("0012", (0.0, 0.0, 12.0), "NACA 0012"),
        // A console reads `0012` as the number twelve, so twelve is the same section.
        ("12", (0.0, 0.0, 12.0), "NACA 0012"),
        ("6409", (6.0, 40.0, 9.0), "NACA 6409"),
        ("4415", (4.0, 40.0, 15.0), "NACA 4415"),
    ] {
        let shape = AirfoilShape::from_digits(digits).unwrap_or_else(|| panic!("{digits} is four digits"));
        assert_eq!(shape, AirfoilShape::naca4(numbers.0, numbers.1, numbers.2), "{digits}");
        assert_eq!(shape.name(&literal), name, "{digits}");
    }
    for not in ["", "24120", "24a2", "2.5", "-212"] {
        assert!(AirfoilShape::from_digits(not).is_none(), "{not:?} is not four digits");
    }
    // Numbers that are not whole digits have no code, and the name says what they are.
    assert_eq!(AirfoilShape::naca4(2.5, 40.0, 12.0).name(&literal), "NACA-type 2.5 / 40 / 12");
    assert_eq!(AirfoilShape::naca4(2.0, 45.0, 12.0).name(&literal), "NACA-type 2 / 45 / 12");
    // A symmetric section is 00 whatever its unread second number holds.
    assert_eq!(AirfoilShape::naca4(0.0, 40.0, 9.0).name(&literal), "NACA 0009");
    // A number with no value is not guessed at.
    let named = AirfoilShape::Naca4 {
        camber: ParamRef::Named(ParamId::new()),
        camber_at: ParamRef::Literal(40.0),
        thickness: ParamRef::Literal(12.0),
    };
    assert_eq!(named.name(&literal), "NACA-type ? / 40 / 12");
}

/// **A value outside its range is refused, with the range**, and so is a number with no value.
#[test]
fn a_number_outside_its_range_is_refused_with_the_range() {
    let base = airfoil(AirfoilShape::naca4(2.0, 40.0, 12.0));
    let refused = |edit: &dyn Fn(&mut Airfoil)| {
        let mut a = base.clone();
        edit(&mut a);
        drawn(&a, &world()).expect_err("out of range").to_string()
    };
    assert_eq!(refused(&|a| a.chord = ParamRef::Literal(0.0)), "Chord is 0; it must be above 0 mm");
    assert_eq!(
        refused(&|a| a.shape = AirfoilShape::naca4(2.0, 40.0, 41.0)),
        "Thickness is 41; it must be above 0 and at most 40 %"
    );
    assert_eq!(refused(&|a| a.shape = AirfoilShape::naca4(2.0, 40.0, 0.0)), "Thickness is 0; it must be above 0 and at most 40 %");
    assert_eq!(refused(&|a| a.shape = AirfoilShape::naca4(10.0, 40.0, 12.0)), "Camber is 10; it must be 0 to 9.5 %");
    assert_eq!(refused(&|a| a.shape = AirfoilShape::naca4(2.0, 5.0, 12.0)), "Camber at is 5; it must be 10 to 90 %");
    assert_eq!(refused(&|a| a.trailing = Some(ParamRef::Literal(-0.1))), "Trailing edge is -0.1; it must be 0 mm or more");
    let wide = refused(&|a| a.trailing = Some(ParamRef::Literal(12.5)));
    assert!(wide.starts_with("Trailing edge is 12.5; it must be 0 to 12.003"), "{wide}");
    assert_eq!(refused(&|a| a.pitch = ParamRef::Named(ParamId::new())), "Pitch has no value");
    // Where the camber is greatest is not read while there is none, so nothing refuses it.
    let mut symmetric = base.clone();
    symmetric.shape = AirfoilShape::naca4(0.0, 0.0, 12.0);
    assert!(drawn(&symmetric, &world()).is_ok());
    // And the thickest tail the range allows still draws.
    let mut open = base.clone();
    open.trailing = Some(ParamRef::Literal(12.0));
    assert!(drawn(&open, &world()).is_ok());
}

/// **The chord lies along the frame's X with the nose toward −X, up is its Y, and the origin is
/// the point of the chord that sits on the frame.**
#[test]
fn the_section_is_laid_chord_along_x_with_its_origin_on_the_frame() {
    let mut a = airfoil(AirfoilShape::naca4(2.0, 40.0, 12.0));
    a.chord = ParamRef::Literal(180.0);
    let d = drawn(&a, &world()).unwrap();
    let (nose, tail_up, tail_down) = (d.upper[0], d.upper[d.upper.len() - 1], d.lower[d.lower.len() - 1]);
    assert!(nose.coords.norm() < 1e-12, "origin 0 puts the nose on the frame: {nose}");
    assert_eq!(d.lower[0], nose, "the two sides start at one point");
    assert!((tail_up.x - 180.0).abs() < 0.5 && (tail_down.x - 180.0).abs() < 0.5, "the chord runs to +X");
    assert!(tail_up.y > tail_down.y, "the upper side is the one toward +Y");
    assert!(d.upper.iter().chain(&d.lower).all(|p| p.z == 0.0), "it lies in the frame's own plane");
    assert!((d.thickness_mm - 0.12003 * 180.0).abs() < 0.01, "{}", d.thickness_mm);
    assert!((d.gap_mm - 0.021 * 0.12 * 180.0).abs() < 1e-9, "{}", d.gap_mm);
    assert_eq!(d.tail, Some([tail_up, tail_down]), "the tail's line joins the two ends");

    // A quarter of the chord on the frame, on a frame that is not the world's.
    a.origin = ParamRef::Literal(25.0);
    let frame = tilted();
    let d = drawn(&a, &frame).unwrap();
    let (nose, off) = frame.local_of(d.upper[0]);
    assert!((nose[0] + 45.0).abs() < 1e-9 && nose[1].abs() < 1e-9 && off.abs() < 1e-9, "the nose is a quarter chord back: {nose:?}");
    assert!(d.upper.iter().chain(&d.lower).all(|p| frame.local_of(*p).1.abs() < 1e-9), "every point is on the frame");
}

/// **Positive pitch lifts the nose, reversed or not, and the origin point does not move.**
#[test]
fn pitch_lifts_the_nose_reversed_or_not() {
    let frame = tilted();
    for reverse in [false, true] {
        let mut a = airfoil(AirfoilShape::naca4(2.0, 40.0, 12.0));
        a.origin = ParamRef::Literal(25.0);
        a.reverse = reverse;
        let level = a.values(&literal).unwrap();
        a.pitch = ParamRef::Literal(3.0);
        let pitched = a.values(&literal).unwrap();

        // The point of the chord that sits on the frame, and the nose and tail of the chord line.
        let (pivot, nose, tail) = ([0.25, 0.0], [0.0, 0.0], [1.0, 0.0]);
        let at = |v: &AirfoilValues, p: [f64; 2]| frame.local_of(frame.lay(v.across(p))).0;
        assert!(at(&level, pivot)[0].abs() < 1e-12 && at(&level, pivot)[1].abs() < 1e-12);
        assert!(at(&pitched, pivot)[0].abs() < 1e-12 && at(&pitched, pivot)[1].abs() < 1e-12, "the origin point stays on the frame");
        assert!(at(&level, nose)[1].abs() < 1e-12, "level, the nose is on the chord line");
        let (lifted, dropped) = (at(&pitched, nose)[1], at(&pitched, tail)[1]);
        assert!(lifted > 0.0 && dropped < 0.0, "reverse {reverse}: nose at {lifted}, tail at {dropped}");
        assert!((lifted - 25.0 * 3f64.to_radians().sin()).abs() < 1e-9, "by the pitch, about the origin: {lifted}");
        // Reversed, the nose points the other way along X.
        let nose_x = at(&level, nose)[0];
        assert!(if reverse { nose_x > 0.0 } else { nose_x < 0.0 }, "reverse {reverse}: nose at x = {nose_x}");
        // Reversing is a mirror and not a turn: up stays up.
        assert!(at(&level, [0.3, 0.06])[1] > 0.0);
    }
}

/// **A changed number moves points and changes no structure**: the curves keep their ids, their
/// names and their number of control points, and only what changed is written.
#[test]
fn a_changed_number_rewrites_the_curves_in_place() {
    let mut a = airfoil(AirfoilShape::naca4(2.0, 40.0, 12.0));
    let (mut doc, _) = standing(&a);
    let same = drawn(&a, &world()).unwrap();
    assert!(!write(&mut doc, &a, &same, &tail_name), "nothing changed, so nothing is written");

    let before = doc.curves[&a.upper].clone();
    a.chord = ParamRef::Literal(150.0);
    a.shape = AirfoilShape::naca4(4.0, 30.0, 15.0);
    assert!(write(&mut doc, &a, &drawn(&a, &world()).unwrap(), &tail_name));
    let after = &doc.curves[&a.upper];
    assert_eq!((after.id, after.name.as_str()), (before.id, "wing upper"));
    assert_eq!(after.control_points().len(), before.control_points().len());
    assert_eq!(after.control_points().len(), SPANS + 3);
    assert_ne!(after.knots(), before.knots(), "the knots follow where the camber is greatest");
    assert_eq!(doc.curves.len(), 3);
    assert!(check(&doc, &a, &drawn(&a, &world()).unwrap()).is_none());
}

/// **Turning the tail off and on keeps its id**: sharp, the line leaves the document; open again,
/// the same curve is back.
#[test]
fn turning_the_tail_off_and_on_keeps_its_id() {
    let mut a = airfoil(AirfoilShape::naca4(2.0, 40.0, 12.0));
    let (mut doc, _) = standing(&a);
    assert!(doc.curves.contains_key(&a.tail), "published, the tail is open by 0.25 mm on 100");
    let published = doc.curves[&a.tail].clone();

    a.trailing = Some(ParamRef::Literal(0.0));
    let sharp = drawn(&a, &world()).unwrap();
    assert!(sharp.tail.is_none() && sharp.gap_mm < 1e-12);
    assert!(write(&mut doc, &a, &sharp, &tail_name));
    assert!(!doc.curves.contains_key(&a.tail) && doc.curves.len() == 2, "a sharp tail has no line");
    let (up, low) = (&doc.curves[&a.upper], &doc.curves[&a.lower]);
    assert!((up.ends().1 - low.ends().1).norm() < JOINED_MM, "and the two sides end at one point");

    a.trailing = None;
    assert!(write(&mut doc, &a, &drawn(&a, &world()).unwrap(), &tail_name));
    assert_eq!(doc.curves[&a.tail], published, "the same curve, under the same id");

    // A gap asked for in millimetres is that gap.
    a.trailing = Some(ParamRef::Literal(0.5));
    let open = drawn(&a, &world()).unwrap();
    assert!((open.gap_mm - 0.5).abs() < 1e-9);
    write(&mut doc, &a, &open, &tail_name);
    assert!((doc.curves[&a.tail].length(1e-6) - 0.5).abs() < 1e-6);
}

/// **A folded section is refused and the last curves stay.**
#[test]
fn a_folded_section_is_refused_and_the_last_curves_stay() {
    let mut a = airfoil(AirfoilShape::naca4(2.0, 40.0, 12.0));
    let (doc, _) = standing(&a);
    let before = doc.curves.clone();
    a.shape = AirfoilShape::from_digits("9130").unwrap();
    let refused = drawn(&a, &world()).expect_err("a 9130 folds");
    assert_eq!(refused, AirfoilError::Folds);
    assert_eq!(
        refused.to_string(),
        "This section folds through itself near the nose. Reduce the camber or thickness, or move the camber back."
    );
    // With nothing drawn there is nothing to write, so the document is as it was.
    assert_eq!(doc.curves, before);
    // An ordinary section with a great deal of camber is far from it.
    a.shape = AirfoilShape::from_digits("8212").unwrap();
    assert!(drawn(&a, &world()).is_ok());
}

/// **A curve edited where this record is not known is found on the check and not moved**: the
/// check says which point and how far, and a broken airfoil's curves are never written.
#[test]
fn an_edited_curve_is_found_and_a_broken_airfoil_is_not_written() {
    let mut a = airfoil(AirfoilShape::naca4(2.0, 40.0, 12.0));
    let (mut doc, id) = standing(&a);
    let wanted = drawn(&a, &world()).unwrap();
    assert_eq!(check(&doc, &a, &wanted), None, "as saved, the curves are the ones the numbers draw");

    let moved = doc.curves[&a.upper].control_points()[5] + Vector3::new(0.0, 0.75, 0.0);
    doc.curve_mut(a.upper).unwrap().set_control_point(5, moved);
    let why = check(&doc, &a, &wanted).expect("a point was moved");
    assert_eq!(why, "point 5 of wing upper is 0.750 mm from where the airfoil draws it");

    a.broken = Some(why);
    doc.airfoils.insert(id, a.clone());
    assert!(!write(&mut doc, &a, &wanted, &tail_name), "a broken airfoil is left as found");
    assert_eq!(doc.curves[&a.upper].control_points()[5], moved);

    // Rebuilt, it is written again and checks clean.
    a.broken = None;
    assert!(write(&mut doc, &a, &wanted, &tail_name));
    assert_eq!(check(&doc, &a, &wanted), None);

    // A tail line that has gone while the tail is open is a difference too.
    doc.curves.remove(&a.tail);
    assert_eq!(check(&doc, &a, &wanted).as_deref(), Some("the line across the tail is missing"));
}

/// **An airfoil whose sides have gone draws nothing and holds nothing**: it is not written, it
/// owns no curve, and a variable only it reads is free to go.
#[test]
fn an_airfoil_whose_curves_have_gone_waits_and_holds_nothing() {
    let mut a = airfoil(AirfoilShape::naca4(2.0, 40.0, 12.0));
    let (mut doc, id) = standing(&a);
    let chord = doc.add_parameter("chord", 120.0);
    a.chord = ParamRef::Named(chord);
    doc.airfoils.insert(id, a.clone());
    assert!(doc.parameter_is_read(chord, None), "an airfoil reads the variable that drives its chord");
    assert_eq!(doc.airfoil_of(a.lower).map(|(found, _)| found), Some(id));
    let values = a.values(&|r| doc.resolve(r)).unwrap();
    assert_eq!(values.chord, 120.0, "the variable is followed");

    let wanted = values.drawn(&world()).unwrap();
    doc.curves.remove(&a.upper);
    assert!(!a.stands_in(&doc));
    assert!(!write(&mut doc, &a, &wanted, &tail_name), "nothing is put back by the settle");
    assert!(!doc.curves.contains_key(&a.upper));
    assert!(doc.airfoil_of(a.lower).is_none() && !doc.parameter_is_read(chord, None));
}

/// **The record survives a save as its numbers**, and writes nothing it does not hold.
#[test]
fn an_airfoil_round_trips() {
    let plain = airfoil(AirfoilShape::naca4(2.0, 40.0, 12.0));
    let json = serde_json::to_value(&plain).unwrap();
    let keys: Vec<&str> = json.as_object().unwrap().keys().map(String::as_str).collect();
    assert_eq!(keys, ["chord", "lower", "origin", "pitch", "shape", "tail", "upper"], "{json}");
    assert_eq!(serde_json::from_value::<Airfoil>(json).unwrap(), plain);

    let mut full = plain.clone();
    full.trailing = Some(ParamRef::Literal(0.5));
    full.reverse = true;
    full.frame = Frame::From { node: NodeId::new() };
    full.broken = Some("point 5 of wing upper is 0.750 mm from where the airfoil draws it".to_string());
    full.chord = ParamRef::Named(ParamId::new());
    full.shape = AirfoilShape::Points {
        name: "LS(1)-0413".to_string(),
        source: Some("NASA TM X-74018".to_string()),
        points: vec![[1.0, 0.0], [0.5, 0.06], [0.0, 0.0], [0.5, -0.04], [1.0, 0.0]],
        half_digit: 5e-6,
        thickness: ParamRef::Literal(100.0),
    };
    let json = serde_json::to_string(&full).unwrap();
    assert_eq!(serde_json::from_str::<Airfoil>(&json).unwrap(), full, "{json}");
    let by_id: std::collections::BTreeMap<AirfoilId, Airfoil> = [(AirfoilId::new(), full)].into_iter().collect();
    let json = serde_json::to_string(&by_id).unwrap();
    assert_eq!(serde_json::from_str::<std::collections::BTreeMap<AirfoilId, Airfoil>>(&json).unwrap(), by_id);
}

/// **A copy names its own curves and nothing of the original's**, and there is no copy at all
/// when something it names has none.
#[test]
fn a_redirected_airfoil_names_only_the_copies() {
    let (plane, variable) = (NodeId::new(), ParamId::new());
    let mut a = airfoil(AirfoilShape::naca4(2.0, 40.0, 12.0));
    a.frame = Frame::From { node: plane };
    a.pitch = ParamRef::Named(variable);
    let curves: std::collections::HashMap<CurveId, CurveId> = a.curves().into_iter().map(|c| (c, CurveId::new())).collect();
    let (new_plane, new_variable) = (NodeId::new(), ParamId::new());
    let copy = a
        .redirected(&|c| curves.get(&c).copied(), &|n| (n == plane).then_some(new_plane), &|p| (p == variable).then_some(new_variable))
        .expect("everything it names has a copy");
    assert_eq!(copy.curves(), [curves[&a.upper], curves[&a.lower], curves[&a.tail]]);
    assert_eq!(copy.frame, Frame::From { node: new_plane });
    assert_eq!(copy.pitch, ParamRef::Named(new_variable));
    assert_eq!(copy.shape, a.shape);
    assert!(a.redirected(&|c| curves.get(&c).copied(), &|_| None, &|p| Some(p)).is_none(), "its plane has no copy");
    assert!(a.redirected(&|_| None, &|n| Some(n), &|p| Some(p)).is_none(), "its curves have no copy");
}

// ---- A section from coordinates (the airfoil block spec §5) ----

/// A four-digit section as a table would print it: `stations` a side from the nose to the tail,
/// closer together toward both, every number rounded to `places` places.
fn tabled(section: &Naca4, stations: usize, places: i32) -> [Vec<[f64; 2]>; 2] {
    let scale = 10f64.powi(places);
    let round = |v: f64| (v * scale).round() / scale;
    [true, false].map(|upper| {
        (0..stations)
            .map(|i| {
                let x = 0.5 * (1.0 - (std::f64::consts::PI * i as f64 / (stations - 1) as f64).cos());
                let point = section.point(x, upper);
                [round(point[0]), round(point[1])]
            })
            .collect()
    })
}

fn printed(points: &[[f64; 2]], places: usize) -> String {
    points.iter().map(|p| format!("{:.places$} {:.places$}\n", p[0], p[1])).collect()
}

/// A table as a file in loop order: from the tail over the top, round the nose and back.
fn loop_file(title: &str, sides: &[Vec<[f64; 2]>; 2], places: usize) -> String {
    let looped: Vec<[f64; 2]> = sides[0].iter().rev().chain(sides[1].iter().skip(1)).copied().collect();
    format!("{title}\n{}", printed(&looped, places))
}

/// A section read from a file's text, as an airfoil of chord 100 on the world's frame.
fn from_file(text: &str) -> Airfoil {
    let read = read_coordinates(text).expect("the file reads");
    airfoil(AirfoilShape::from_coordinates(read, "untitled", None))
}

fn section_of(airfoil: &Airfoil) -> AirfoilSection {
    airfoil.values(&literal).expect("literal numbers").section().expect("the section draws")
}

/// The height of a side where it is at `x` along the chord: a side runs one way, nose to tail.
fn height(side: &Spline, x: f64) -> f64 {
    let (mut lo, mut hi) = side.domain();
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if side.point(mid)[0] < x {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    side.point(0.5 * (lo + hi))[1]
}

/// Whether two sections are the same curves to a billionth of the chord.
fn same_section(a: &AirfoilSection, b: &AirfoilSection) -> bool {
    let alike = |a: &Spline, b: &Spline| {
        a.points.len() == b.points.len()
            && a.points.iter().zip(&b.points).all(|(p, q)| (p[0] - q[0]).hypot(p[1] - q[1]) < 1e-9)
            && a.knots.iter().zip(&b.knots).all(|(k, l)| (k - l).abs() < 1e-9)
    };
    alike(&a.upper, &b.upper) && alike(&a.lower, &b.lower)
}

/// The greatest difference in direction, in degrees, and in place, as a fraction of the chord,
/// between a fitted section and the formula it was tabled from, from 5 % to 97 % of the chord.
fn worst_against_the_formula(fitted: &AirfoilSection, formula: &Naca4) -> (f64, f64) {
    let (mut turn, mut off) = (0.0f64, 0.0f64);
    for (side, upper) in [(&fitted.upper, true), (&fitted.lower, false)] {
        for i in 0..=600 {
            let s = 0.03 + 0.96 * i as f64 / 600.0;
            let want = formula.point(s, upper);
            if want[0] < 0.05 || want[0] > 0.97 {
                continue;
            }
            let (ahead, behind) = (formula.point(s + 1e-6, upper), formula.point(s - 1e-6, upper));
            let wanted = (ahead[1] - behind[1]).atan2(ahead[0] - behind[0]);
            // Where the fitted side is at the same place along the chord: a side runs one way.
            let (mut lo, mut hi) = side.domain();
            for _ in 0..60 {
                let mid = 0.5 * (lo + hi);
                if side.point(mid)[0] < want[0] {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let (point, direction, _) = side.at(0.5 * (lo + hi));
            let got = direction[1].atan2(direction[0]);
            turn = turn.max((got - wanted).to_degrees().abs());
            off = off.max((point[1] - want[1]).abs());
        }
    }
    (turn, off)
}

/// **Both file layouts give the same curves, and a loop run backwards gives them too** (§5.1).
#[test]
fn both_file_layouts_give_the_same_curves() {
    let naca = Naca4 { m: 0.02, p: 0.4, t: 0.12, gap: None };
    let sides = tabled(&naca, 41, 5);
    let looped = loop_file("NACA 2412 tabled", &sides, 5);
    let listed = format!("NACA 2412 tabled\n  41.  41.\n\n{}\n{}", printed(&sides[0], 5), printed(&sides[1], 5));
    let mut backwards: Vec<&str> = looped.lines().skip(1).collect();
    backwards.reverse();
    let backwards = format!("NACA 2412 tabled\n{}\n", backwards.join("\n"));

    let first = from_file(&looped);
    assert_eq!(first.shape.name(&literal), "NACA 2412 tabled", "the title is the row's name");
    let AirfoilShape::Points { points, half_digit, thickness, source, .. } = &first.shape else { panic!("from coordinates") };
    assert_eq!(points.len(), 81, "tail to tail, the nose once");
    assert_eq!(*half_digit, 0.5e-5);
    assert_eq!((thickness, source), (&ParamRef::Literal(100.0), &None), "as drawn, and from no report");
    let want = section_of(&first);
    for (layout, text) in [("two lists", &listed), ("a loop run backwards", &backwards)] {
        let other = from_file(text);
        assert_eq!(other.shape, first.shape, "{layout} reads to the same points");
        assert_eq!(section_of(&other), want, "{layout} draws the same curves");
    }
    // And it is laid as any section is: nose on the frame, tail a chord away along X.
    let drawn = drawn(&first, &world()).expect("it draws");
    // The foremost place of a cambered section is a little above where its chord line starts.
    assert!(drawn.upper[0].coords.norm() < 0.3, "the nose at {:?}", drawn.upper[0]);
    let tail = drawn.upper[drawn.upper.len() - 1];
    assert!((tail.x - 100.0).abs() < 1e-9 && tail.z == 0.0, "the tail at {tail:?}");
    assert!((drawn.thickness_mm - 12.0).abs() < 0.05, "{} mm thick", drawn.thickness_mm);
    assert!((drawn.gap_mm - 0.252).abs() < 0.01, "the file's own tail: {} mm", drawn.gap_mm);
    assert!(drawn.tail.is_some());
}

/// **A rounded table is fitted without a ripple** (§5.2): a 2412 at 103 stations a side and four
/// places stays within 0.3° of the formula's direction from 5 % to 97 % of the chord, and within
/// three ten-thousandths of the chord of its place. **A curve through every point fails it**,
/// which is why the fit is not one.
#[test]
fn a_rounded_table_is_fitted_without_a_ripple() {
    let naca = Naca4 { m: 0.02, p: 0.4, t: 0.12, gap: None };
    let sides = tabled(&naca, 103, 4);
    let within = from_file(&loop_file("NACA 2412", &sides, 4));
    let (turn, off) = worst_against_the_formula(&section_of(&within), &naca);
    assert!(turn < 0.3, "within the rounding the direction is out by {turn}°");
    assert!(off < 3e-4, "and the place by {off} of the chord");

    // The same points taken as exact: the curve passes through every one, and ripples.
    let mut through = within.clone();
    let AirfoilShape::Points { half_digit, .. } = &mut through.shape else { panic!("from coordinates") };
    *half_digit = 0.0;
    let (rippled, _) = worst_against_the_formula(&section_of(&through), &naca);
    assert!(rippled > 0.3 && rippled > turn * 1.5, "through every point it is out by {rippled}°, against {turn}°");

    // Printed to five places there is little rounding to allow for, and both are close.
    let fine = from_file(&loop_file("NACA 2412", &tabled(&naca, 103, 5), 5));
    let (turn, _) = worst_against_the_formula(&section_of(&fine), &naca);
    assert!(turn < 0.15, "at five places the direction is out by {turn}°");
}

/// **The nose of a fitted section is smooth** (§5.2, step 3): cut from one curve, its two sides
/// leave the nose exactly opposite in direction and with the same curvature, at any thickness and
/// with any tail, and with the same number of control points.
#[test]
fn the_nose_of_a_fitted_section_is_smooth() {
    let naca = Naca4 { m: 0.04, p: 0.4, t: 0.15, gap: None };
    let base = from_file(&loop_file("NACA 4415", &tabled(&naca, 61, 5), 5));
    let counts = |s: &AirfoilSection| (s.upper.points.len(), s.lower.points.len());
    let as_drawn = counts(&section_of(&base));
    for (thickness, trailing) in [(100.0, None), (60.0, None), (140.0, None), (100.0, Some(0.0)), (80.0, Some(1.0))] {
        let mut edited = base.clone();
        let AirfoilShape::Points { thickness: scale, .. } = &mut edited.shape else { panic!("from coordinates") };
        *scale = ParamRef::Literal(thickness);
        edited.trailing = trailing.map(ParamRef::Literal);
        let section = section_of(&edited);
        let (pu, du, ddu) = section.upper.at(0.0);
        let (pl, dl, ddl) = section.lower.at(0.0);
        let what = format!("thickness {thickness}, trailing {trailing:?}");
        assert!((pu[0] - pl[0]).hypot(pu[1] - pl[1]) < 1e-12, "{what}: the sides start at one point");
        let turn = (du[0] * dl[1] - du[1] * dl[0]).atan2(-(du[0] * dl[0] + du[1] * dl[1])).to_degrees();
        assert!(turn.abs() < 0.001, "{what}: the sides leave the nose {turn}° apart");
        let curvature = |d: [f64; 2], dd: [f64; 2]| (d[0] * dd[1] - d[1] * dd[0]).abs() / (d[0].hypot(d[1])).powi(3);
        let (ku, kl) = (curvature(du, ddu), curvature(dl, ddl));
        assert!(((ku - kl) / ku).abs() < 1e-3, "{what}: curvature {ku} above the nose and {kl} below");
        assert!(du[0].abs() < 1e-6 * du[1].abs(), "{what}: square to the chord at the nose: {du:?}");
        assert_eq!(counts(&section), as_drawn, "{what}: the same number of control points");
    }
}

/// **Thickness scales a fitted section about the line halfway between its sides, and a trailing
/// edge value opens or closes its tail** (§5.2, step 4). 100 and a blank leave it as it was given.
#[test]
fn thickness_and_tail_reshape_a_fitted_section() {
    let naca = Naca4 { m: 0.02, p: 0.4, t: 0.12, gap: None };
    let base = from_file(&loop_file("NACA 2412", &tabled(&naca, 61, 5), 5));
    let edited = |thickness: f64, trailing: Option<f64>| {
        let mut edited = base.clone();
        let AirfoilShape::Points { thickness: scale, .. } = &mut edited.shape else { panic!("from coordinates") };
        *scale = ParamRef::Literal(thickness);
        edited.trailing = trailing.map(ParamRef::Literal);
        edited
    };
    let own = drawn(&base, &world()).expect("as given");
    assert!((own.thickness_mm - 12.0).abs() < 0.05);

    // Half as thick: half the thickness everywhere, and the middle line where it was.
    let half = drawn(&edited(50.0, None), &world()).expect("half as thick");
    assert!((half.thickness_mm - own.thickness_mm / 2.0).abs() < 1e-6, "{} mm", half.thickness_mm);
    assert!(half.gap_mm < own.gap_mm * 0.6 && half.gap_mm > own.gap_mm * 0.4, "{} mm from {}", half.gap_mm, own.gap_mm);
    let (as_given, halved) = (section_of(&base), section_of(&edited(50.0, None)));
    for x in [0.05, 0.2, 0.4, 0.7, 0.95] {
        let (top, bottom) = (height(&as_given.upper, x), height(&as_given.lower, x));
        let (half_top, half_bottom) = (height(&halved.upper, x), height(&halved.lower, x));
        assert!(((half_top + half_bottom) - (top + bottom)).abs() < 4e-5, "at {x} the middle line moved");
        assert!(((half_top - half_bottom) - 0.5 * (top - bottom)).abs() < 4e-5, "at {x} it is not half as thick");
    }

    // A sharp tail is one point, with no line across it; a number is that gap.
    let sharp = drawn(&edited(100.0, Some(0.0)), &world()).expect("sharp");
    assert_eq!(sharp.gap_mm, 0.0);
    assert!(sharp.tail.is_none());
    assert_eq!(sharp.upper[sharp.upper.len() - 1], sharp.lower[sharp.lower.len() - 1]);
    let open = drawn(&edited(100.0, Some(1.5)), &world()).expect("open");
    assert!((open.gap_mm - 1.5).abs() < 1e-9, "{} mm", open.gap_mm);
    // The tail is reshaped and the nose is not: the foremost tenth is where it was.
    let nose_moved = own.upper.iter().zip(&open.upper).take(4).map(|(a, b)| (a - b).norm()).fold(0.0, f64::max);
    assert!(nose_moved < 1e-4, "the nose moved {nose_moved} mm for a tail opened by 1.25 mm");

    // Out of range, with the range: no thickness, and a tail wider than the section is thick.
    let refused = |a: &Airfoil| drawn(a, &world()).expect_err("out of range").to_string();
    assert_eq!(refused(&edited(0.0, None)), "Thickness is 0; it must be above 0 %");
    let wide = refused(&edited(100.0, Some(13.0)));
    assert!(wide.starts_with("Trailing edge is 13; it must be 0 to 1") && wide.ends_with("the section's greatest thickness"), "{wide}");
    // And points that are no section say so rather than drawing a guess.
    let mut broken = base.clone();
    let AirfoilShape::Points { points, .. } = &mut broken.shape else { panic!("from coordinates") };
    points.truncate(6);
    assert!(refused(&broken).starts_with("These coordinates draw no section: it holds 6 points"), "{}", refused(&broken));
}

/// **A section from coordinates is saved whole and read back the same**: its points are in the
/// document, with no path and no link to where they came from (§5).
#[test]
fn a_section_from_coordinates_round_trips() {
    let naca = Naca4 { m: 0.0, p: 0.0, t: 0.10, gap: Some(0.0) };
    let text = format!("# report: A test report\n# terms: free\n{}", loop_file("SYM-10", &tabled(&naca, 31, 5), 5));
    let read = read_coordinates(&text).expect("it reads");
    let source = read.said("report").map(str::to_string);
    let mut section = airfoil(AirfoilShape::from_coordinates(read, "untitled", source));
    section.trailing = Some(ParamRef::Literal(0.4));
    let json = serde_json::to_string(&section).expect("it writes");
    assert!(json.contains("\"source\":\"A test report\"") && json.contains("\"name\":\"SYM-10\""), "{json}");
    assert!(!json.contains(".dat"), "no path is kept");
    let back: Airfoil = serde_json::from_str(&json).expect("it reads back");
    // To the arithmetic: a number read back from text can differ in its last place.
    assert!(same_section(&section_of(&back), &section_of(&section)));
    // A symmetric section's nose is on a point of the table, and its two sides mirror each other.
    let sides = section_of(&section);
    assert_eq!(sides.upper.points.len(), sides.lower.points.len());
    for (u, l) in sides.upper.points.iter().zip(&sides.lower.points) {
        assert!((u[0] - l[0]).abs() < 1e-9 && (u[1] + l[1]).abs() < 1e-9, "{u:?} over {l:?}");
    }
}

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

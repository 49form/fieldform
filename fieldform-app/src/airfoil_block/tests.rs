// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026 49form
//! The Airfoil block held to its specification, through the application (the airfoil block spec §8).

use super::*;
use crate::app_tests::{frame, headless_app};

/// The last few lines the console said, for a failure to show.
fn said(app: &App) -> String {
    app.console.log.iter().rev().take(6).map(|l| l.text.clone()).collect::<Vec<_>>().join(" | ")
}

/// The one airfoil the document holds.
fn the_airfoil(app: &App) -> (AirfoilId, Airfoil) {
    assert_eq!(app.doc.airfoils.len(), 1, "one airfoil: {}", said(app));
    let (id, airfoil) = app.doc.airfoils.iter().next().expect("counted");
    (*id, airfoil.clone())
}

/// A curve's control points, for comparing a curve with what it was.
fn points(app: &App, curve: CurveId) -> Vec<Point3<f64>> {
    app.doc.curve(curve).map(|c| c.control_points().to_vec()).unwrap_or_default()
}

/// The point blocks of the part: what a joint is.
fn point_blocks(app: &App) -> usize {
    app.part_graph().nodes().filter(|(_, n)| matches!(n, Node::Point { .. })).count()
}

/// **The console's line makes an airfoil: three curves that close a loop, a record beside them,
/// and its row selected.** One undo takes all of it back and one redo brings it back, and neither
/// the making nor the redo gives the loop a joint point: its ends are written from the same
/// numbers and need none (the airfoil block spec §6).
#[test]
fn a_line_makes_an_airfoil_whose_loop_closes_without_joints() {
    let Some(mut app) = headless_app() else { return };
    frame(&mut app, Vec::new());
    app.run_command("airfoil naca=2412 chord=180 origin=25 pitch=3 'root'");
    let (id, airfoil) = the_airfoil(&app);
    assert_eq!(app.airfoil_label(id), "root", "{}", said(&app));
    let names: Vec<String> = airfoil.curves().iter().filter_map(|c| app.doc.curve(*c).map(|c| c.name.clone())).collect();
    assert_eq!(names, ["root upper", "root lower", "root tail"], "the three curves, named for the row");
    assert_eq!(app.resolve(airfoil.chord), 180.0);
    assert_eq!(app.resolve(airfoil.origin), 25.0);
    assert_eq!(app.resolve(airfoil.pitch), 3.0);
    assert_eq!(app.airfoil_shape_name(&airfoil), "NACA 2412");

    frame(&mut app, Vec::new());
    let key = app.curve_ui.profiles.key_of(airfoil.upper).expect("its loop is a profile row");
    assert_eq!(app.curve_ui.profiles.members(key).map(|m| m.len()), Some(3), "one loop of all three");
    assert_eq!(app.selected_block, Some(outputs::BlockRef::Profile(key)), "selected, so E extrudes it");
    assert_eq!(app.profile_label(key), "root");
    assert_eq!(point_blocks(&app), 0, "no joint was made for a loop that needs none: {}", said(&app));

    app.run_command("undo");
    assert!(app.doc.airfoils.is_empty() && app.doc.curves.is_empty(), "one undo takes all of it back");
    app.run_command("redo");
    frame(&mut app, Vec::new());
    frame(&mut app, Vec::new());
    assert_eq!(app.doc.airfoils.len(), 1);
    assert_eq!(app.doc.curves.len(), 3);
    assert_eq!(point_blocks(&app), 0, "nor does a redo, which closes the loop again: {}", said(&app));
}

/// **With no name its row reads as its shape, and two of one shape are told apart.** The default
/// is a NACA 2412 of 100 mm chord (§3); four digits are a way of typing three numbers, so a
/// section that is not whole digits reads *NACA-type* (§3).
#[test]
fn a_row_is_called_by_its_shape_until_it_is_named() {
    let Some(mut app) = headless_app() else { return };
    frame(&mut app, Vec::new());
    app.run_command("airfoil");
    let (first, airfoil) = the_airfoil(&app);
    assert_eq!(app.airfoil_label(first), "NACA 2412", "{}", said(&app));
    assert_eq!(app.resolve(airfoil.chord), 100.0);
    assert!(airfoil.trailing.is_none(), "the tail is left as published");
    app.run_command("airfoil naca=0012");
    app.run_command("airfoil");
    assert_eq!(app.doc.airfoils.len(), 3, "{}", said(&app));
    let mut labels: Vec<String> = app.doc.airfoils.keys().map(|id| app.airfoil_label(*id)).collect();
    labels.sort();
    assert_eq!(labels, ["NACA 0012", "NACA 2412", "NACA 2412 2"]);

    // Changed by name, and the name follows the numbers.
    app.run_command("airfoil block='NACA 0012' camber=2.5 camber_at=40");
    let renamed = app.doc.airfoils.keys().map(|id| app.airfoil_label(*id)).any(|l| l == "NACA-type 2.5 / 40 / 12");
    assert!(renamed, "{}", said(&app));
    // And given a name of its own, which it keeps whatever its numbers become.
    app.run_command("airfoil block='NACA 2412 2' chord=50 'tip'");
    let tip = app.airfoil_named("tip").expect("named");
    assert_eq!(app.resolve(app.doc.airfoils[&tip].chord), 50.0);
    app.run_command("airfoil block=tip naca=4415");
    assert_eq!(app.airfoil_label(tip), "tip");
    assert_eq!(app.airfoil_shape_name(&app.doc.airfoils[&tip]), "NACA 4415");
}

/// **A value outside its range is refused with the range, and a folded section with its own
/// words; either way nothing is made and nothing that stands is moved** (§3, §4.4).
#[test]
fn a_number_outside_its_range_is_refused_and_the_last_curves_stay() {
    let Some(mut app) = headless_app() else { return };
    frame(&mut app, Vec::new());
    for (line, why) in [
        ("airfoil thickness=50", "above 0 and at most 40"),
        ("airfoil camber=12", "0 to 9.5"),
        ("airfoil camber_at=5", "10 to 90"),
        ("airfoil chord=0", "above 0"),
        ("airfoil trailing=40", "greatest thickness"),
        ("airfoil naca=9130", "folds through itself near the nose"),
        ("airfoil naca=24x2", "four digits"),
    ] {
        app.run_command(line);
        assert!(app.doc.airfoils.is_empty() && app.doc.curves.is_empty(), "`{line}` made something");
        assert!(said(&app).contains(why), "`{line}` should say {why:?}: {}", said(&app));
    }
    app.run_command("airfoil naca=2412 'wing'");
    let (id, airfoil) = the_airfoil(&app);
    let before = points(&app, airfoil.upper);
    app.run_command("airfoil block=wing naca=9130");
    assert!(said(&app).contains("folds through itself"), "{}", said(&app));
    assert_eq!(app.doc.airfoils[&id], airfoil, "the record is as it was");
    assert_eq!(points(&app, airfoil.upper), before, "and so are its curves");

    // A variable that drives it out of range is not refused, since the variable is its own edit:
    // the last good curves stay, and the row says why.
    app.run_command("param name=thick value=12");
    app.run_command("airfoil block=wing thickness=thick");
    app.run_command("param name=thick value=15");
    let grown = points(&app, airfoil.upper);
    assert_ne!(grown, before, "the airfoil follows its variable: {}", said(&app));
    app.run_command("param name=thick value=55");
    assert_eq!(points(&app, airfoil.upper), grown, "a value that cannot be used leaves the last good curves");
    assert!(app.curve_ui.airfoil_notes.get(&id).is_some_and(|n| n.contains("at most 40")), "and the row says why");
    app.run_command("param name=thick value=10");
    assert!(app.curve_ui.airfoil_notes.is_empty(), "back in range, the note goes");
    assert_ne!(points(&app, airfoil.upper), grown);
}

/// **The control points belong to the block** (§6): a point set by hand, a change of degree, a
/// curve deleted alone, a relation that would move one and a plane to lie on are each refused,
/// naming the airfoil. *Make editable curves* takes the record away and leaves the curves, as one
/// undo step, and then they are anyone's.
#[test]
fn a_hand_on_its_curves_is_refused_until_they_are_made_editable() {
    let Some(mut app) = headless_app() else { return };
    frame(&mut app, Vec::new());
    app.run_command("airfoil naca=2412 chord=100 'wing'");
    let (_, airfoil) = the_airfoil(&app);
    let upper = points(&app, airfoil.upper);
    app.run_command("set 'wing upper.p3=1,2,3'");
    assert!(said(&app).contains("drawn by the airfoil"), "{}", said(&app));
    assert_eq!(points(&app, airfoil.upper), upper, "the point did not move");
    app.run_command("delete target='wing tail'");
    assert!(said(&app).contains("cannot be deleted on its own"), "{}", said(&app));
    assert_eq!(app.doc.curves.len(), 3);
    // A relation may follow an airfoil's curve, and may not make one follow.
    app.run_command("curve p=0,0,0;-10,5,0;-20,5,0;-30,0,0 'lead'");
    app.run_command("align master=lead end=start slave='wing upper' at=start");
    assert!(app.doc.relations.is_empty(), "an airfoil's curve was made to follow: {}", said(&app));
    assert!(said(&app).contains("the airfoil that draws it"), "{}", said(&app));
    app.run_command("align master='wing upper' end=start slave=lead at=start");
    assert_eq!(app.doc.relations.len(), 1, "a line may follow an airfoil's curve: {}", said(&app));
    app.run_command("undo");
    app.run_command("degree degree=3 target='wing tail'");
    assert_eq!(app.doc.curve(airfoil.tail).map(|c| c.degree()), Some(1), "{}", said(&app));
    assert!(said(&app).contains("drawn by the airfoil"), "{}", said(&app));
    app.run_command("delete target=lead");

    app.run_command("airfoil block=wing -editable");
    assert!(app.doc.airfoils.is_empty(), "the record is gone: {}", said(&app));
    assert_eq!(app.doc.curves.len(), 3, "and the curves are where they were");
    assert_eq!(points(&app, airfoil.upper), upper);
    app.run_command("set 'wing upper.p3=1,2,3'");
    assert_eq!(points(&app, airfoil.upper)[3], Point3::new(1.0, 2.0, 3.0), "plain curves now: {}", said(&app));
    app.run_command("undo");
    app.run_command("undo");
    assert_eq!(app.doc.airfoils.len(), 1, "one undo brings the airfoil back");
    assert_eq!(points(&app, airfoil.upper), upper);
}

/// **Deleting the row deletes the curves and the record together** (§6), as one step that one
/// undo reverses; while a block reads the profile it is refused instead, naming the block.
#[test]
fn deleting_the_row_deletes_the_curves_and_the_record_together() {
    let Some(mut app) = headless_app() else { return };
    frame(&mut app, Vec::new());
    app.run_command("airfoil naca=0012 chord=80 'fin'");
    let (id, _) = the_airfoil(&app);
    app.run_command("extrude profile=fin height=10 'blade'");
    assert!(app.node_named("blade").is_some(), "an extrude reads it by its row's name: {}", said(&app));
    app.run_command("delete target=fin");
    assert!(said(&app).contains("is read by"), "{}", said(&app));
    assert_eq!(app.doc.airfoils.len(), 1);
    app.run_command("delete target=blade");
    app.run_command("delete target=fin");
    assert!(app.doc.airfoils.is_empty() && app.doc.curves.is_empty(), "{}", said(&app));
    app.run_command("undo");
    assert!(app.doc.airfoils.contains_key(&id));
    assert_eq!(app.doc.curves.len(), 3);
}

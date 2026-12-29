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
    // A cut is a copy and a delete of the one curve, and is refused as the delete is.
    app.select_curve(airfoil.lower);
    app.run_command("cut");
    assert!(said(&app).contains("drawn by the airfoil"), "{}", said(&app));
    assert_eq!(app.doc.curves.len(), 3, "nothing was cut");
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

/// Each airfoil as what it draws, by the name its row answers to: its numbers resolved, and the
/// control points of its curves. What two documents holding the same airfoils agree on.
fn drawn_by_label(app: &App) -> Vec<(String, Vec<f64>, bool, Vec<Vec<[i64; 3]>>)> {
    let mut rows: Vec<_> = app
        .doc
        .airfoils
        .iter()
        .filter(|(_, a)| a.stands_in(&app.doc))
        .map(|(id, a)| {
            let numbers = a.params().into_iter().map(|r| app.resolve(*r)).collect::<Vec<f64>>();
            // To a hundredth of a micron: a section replayed from its line is the same numbers
            // through the same formula, and only the last bit of a frame may differ.
            let curves = a
                .curves()
                .iter()
                .map(|c| points(app, *c).iter().map(|p| [p.x, p.y, p.z].map(|v| (v * 1e5).round() as i64)).collect())
                .collect();
            (app.airfoil_label(*id), numbers, a.reverse, curves)
        })
        .collect();
    rows.sort_by(|a, b| a.0.cmp(&b.0));
    rows
}

/// **What the row does is written into the console as the line that does it** (the interaction
/// spec §6): an airfoil made, changed, renamed, made editable and deleted, each as one line, and
/// the lines replayed on an empty document make the same airfoils. Never its curves as curves:
/// they are of many spans, which no `curve` line makes, and they are the block's to draw.
#[test]
fn what_the_row_does_is_echoed_as_lines_that_replay() {
    let Some(mut app) = headless_app() else { return };
    frame(&mut app, Vec::new());
    app.echo_rebase();
    let said_from = app.console.echo_log.len();
    let echoed = |app: &mut App| {
        app.echo_settle();
        app.console.echo_log.clone()
    };

    let first = app.add_airfoil(default_airfoil(Frame::default()), None).expect("made");
    let lines = echoed(&mut app);
    assert_eq!(lines.len(), said_from + 1, "one line for the airfoil and none for its curves: {lines:#?}");
    assert_eq!(lines[said_from], "airfoil naca=2412 chord=100 origin=0 pitch=0 at=0,0,0 axis=0,0,1");

    let mut edited = app.doc.airfoils[&first].clone();
    edited.chord = ParamRef::Literal(150.0);
    edited.trailing = Some(ParamRef::Literal(0.0));
    assert!(app.set_airfoil(first, edited));
    assert_eq!(echoed(&mut app).last().unwrap(), "airfoil \"block=NACA 2412\" chord=150 trailing=0");

    // Renamed, and then changed in shape: the change names the row by its new name.
    let key = app.curve_ui.profiles.key_of(app.doc.airfoils[&first].upper).expect("its row");
    app.rename_profile(key, "root");
    assert_eq!(echoed(&mut app).last().unwrap(), "rename 'NACA 2412' to=root");
    let mut edited = app.doc.airfoils[&first].clone();
    edited.shape = AirfoilShape::from_digits("0012").expect("four digits");
    edited.reverse = true;
    assert!(app.set_airfoil(first, edited));
    assert_eq!(echoed(&mut app).last().unwrap(), "airfoil block=root naca=0012 reverse=true");

    // A second, unnamed, whose shape is not four digits and whose change gives it a new label:
    // the line names it by what it answered to before.
    let mut second = default_airfoil(Frame::default());
    second.shape = AirfoilShape::Naca4 {
        camber: ParamRef::Literal(2.5),
        camber_at: ParamRef::Literal(40.0),
        thickness: ParamRef::Literal(12.0),
    };
    second.pitch = ParamRef::Literal(4.0);
    let second_id = app.add_airfoil(second, None).expect("made");
    assert_eq!(
        echoed(&mut app).last().unwrap(),
        "airfoil camber=2.5 camber_at=40 thickness=12 chord=100 origin=0 pitch=4 at=0,0,0 axis=0,0,1"
    );
    let mut edited = app.doc.airfoils[&second_id].clone();
    edited.shape = AirfoilShape::from_digits("4415").expect("four digits");
    assert!(app.set_airfoil(second_id, edited));
    assert_eq!(echoed(&mut app).last().unwrap(), "airfoil \"block=NACA-type 2.5 / 40 / 12\" naca=4415");

    // The replay makes the same two airfoils.
    let lines = echoed(&mut app)[said_from..].to_vec();
    let Some(mut replayed) = headless_app() else { return };
    frame(&mut replayed, Vec::new());
    for line in &lines {
        replayed.run_command(line);
    }
    assert_eq!(drawn_by_label(&replayed), drawn_by_label(&app), "{lines:#?}\n{}", said(&replayed));

    // Made plain curves, and the other deleted: one line each.
    app.make_airfoil_editable(first);
    assert_eq!(echoed(&mut app).last().unwrap(), "airfoil block=root -editable");
    app.delete_airfoil(second_id);
    assert_eq!(echoed(&mut app).last().unwrap(), "delete \"target=NACA 4415\"");
    let tail = echoed(&mut app)[said_from + lines.len()..].to_vec();
    for line in &tail {
        replayed.run_command(line);
    }
    assert!(replayed.doc.airfoils.values().all(|a| !a.stands_in(&replayed.doc)), "{tail:#?}\n{}", said(&replayed));
    assert_eq!(replayed.doc.curves.len(), app.doc.curves.len(), "{tail:#?}\n{}", said(&replayed));
}

/// **The text form of a document writes an airfoil as its line and rebuilds it** (the MCP server
/// spec §5.6): after the plane it lies on, before the blocks built on it, which name it by its
/// row; and its curves keep the names they have, whatever the row has since been called.
#[test]
fn the_text_form_rebuilds_an_airfoil_on_its_plane_and_what_is_built_on_it() {
    let Some(mut original) = headless_app() else { return };
    frame(&mut original, Vec::new());
    for line in [
        "param name=span value=80",
        "plane origin=0,0,10 'deck'",
        "airfoil naca=4412 chord=120 origin=25 plane=deck",
        "airfoil naca=0010 chord=60 origin=25 pitch=-2 at=0,0,span 'tip'",
        "rename 'NACA 4412' to=root",
        "loft sections=root,tip 'wing'",
        "extrude profile=root height=5 'slab'",
        "pipe curve='NACA 4412 upper' radius=1 'bead'",
    ] {
        original.run_command(line);
    }
    assert_eq!(original.doc.airfoils.len(), 2, "{}", said(&original));
    for block in ["wing", "slab", "bead"] {
        assert!(original.node_named(block).is_some(), "{block} was made: {}", said(&original));
    }
    let script = original.agent_script();
    assert!(script.omitted.is_empty(), "{:?}\n{}", script.omitted, script.text);
    let at = |start: &str| {
        script.text.lines().position(|l| l.starts_with(start)).unwrap_or_else(|| panic!("no {start} line:\n{}", script.text))
    };
    assert!(at("plane ") < at("airfoil naca=4412"), "the plane first:\n{}", script.text);
    assert!(at("airfoil naca=4412") < at("extrude "), "then the airfoil, then what is built on it:\n{}", script.text);
    assert!(at("airfoil naca=4412") < at("loft ") && at("airfoil naca=0010") < at("loft "), "{}", script.text);
    assert!(script.text.contains("profile=root"), "a block names the row:\n{}", script.text);
    assert!(!script.text.lines().any(|l| l.starts_with("curve ")), "no curve of an airfoil is a line:\n{}", script.text);

    let Some(mut rebuilt) = headless_app() else { return };
    frame(&mut rebuilt, Vec::new());
    for line in script.text.lines().filter(|l| !l.starts_with('#')) {
        rebuilt.run_command(line);
    }
    assert_eq!(drawn_by_label(&rebuilt), drawn_by_label(&original), "{}\n{}", script.text, said(&rebuilt));
    let names = |app: &App| {
        let mut names: Vec<String> = app.doc.curves.values().map(|c| c.name.clone()).collect();
        names.sort();
        names
    };
    assert_eq!(names(&rebuilt), names(&original), "{}", script.text);
    for block in ["wing", "slab", "bead"] {
        assert!(rebuilt.node_named(block).is_some(), "{block} was rebuilt: {}\n{}", said(&rebuilt), script.text);
    }
}

/// A folder of a test's own in the temporary directory, emptied first and removed after.
struct Folder(std::path::PathBuf);

impl Folder {
    fn new(tag: &str) -> Self {
        let path = std::env::temp_dir().join(format!("fieldform-airfoil-block-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("a folder in the temporary directory");
        Folder(path)
    }

    /// A file of this folder, written.
    fn file(&self, name: &str, text: &str) -> std::path::PathBuf {
        let path = self.0.join(name);
        std::fs::write(&path, text).expect("written");
        path
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A path as a console line takes it: quoted, with forward slashes.
fn path_word(path: &std::path::Path) -> String {
    quoted(&crate::airfoil_library::slashed(path))
}

/// Whether the console has said something holding `words`, at any time.
fn was_said(app: &App, words: &str) -> bool {
    app.console.log.iter().any(|line| line.text.contains(words))
}

/// What the person's own list holds, in its order.
fn yours(app: &mut App) -> Vec<String> {
    app.airfoil_sections().offered(crate::airfoil_library::YOURS, "").map(|entry| entry.name.clone()).collect()
}

/// **Every field of an airfoil is a key of `airfoil`**, or recorded as one it does not read, with
/// why. A field of its shape is named by its path in the record's file, since the two kinds of
/// shape hold different ones.
#[test]
fn every_field_of_an_airfoil_is_a_key_airfoil_reads_or_a_recorded_gap() {
    use std::collections::BTreeSet;
    // One of each shape, with every field that is left out of a file when it is at rest set.
    let mut naca = default_airfoil(Frame::At {
        origin: [ParamRef::Literal(1.0); 3],
        axis: [ParamRef::Literal(0.0), ParamRef::Literal(1.0), ParamRef::Literal(0.0)],
    });
    naca.trailing = Some(ParamRef::Literal(0.2));
    naca.reverse = true;
    naca.broken = Some("edited".to_string());
    let read = fieldform_scene::airfoil::read_coordinates(&crate::airfoil_library::test_section_file("Wing", 0.06)).expect("a section");
    let mut points = naca.clone();
    points.shape = AirfoilShape::from_coordinates(read, "wing", Some("A report".to_string()));
    let mut fields: BTreeSet<String> = BTreeSet::new();
    for airfoil in [&naca, &points] {
        let json = serde_json::to_value(airfoil).unwrap();
        for (key, value) in json.as_object().unwrap() {
            fields.insert(key.clone());
            if key == "shape" {
                for (kind, inner) in value.as_object().expect("a shape is written under its kind") {
                    fields.insert(format!("shape.{kind}"));
                    fields.extend(inner.as_object().expect("a shape's fields").keys().map(|field| format!("shape.{kind}.{field}")));
                }
            }
        }
    }
    for expected in ["shape.naca4.camber", "shape.points.points", "shape.points.source", "trailing", "reverse", "frame", "broken"] {
        assert!(fields.contains(expected), "the samples leave out {expected}: {fields:?}");
    }
    let verb = console_keys::verb("create.airfoil").expect("airfoil declares its keys");
    let console_keys::Keys::Declared { reads, not_read } = &verb.keys else { panic!("declared") };
    let covered: BTreeSet<&str> =
        reads.iter().flat_map(|k| k.covers.iter().copied()).chain(not_read.iter().map(|(f, _)| *f)).chain(["name"]).collect();
    for field in &fields {
        assert!(covered.contains(field.as_str()), "an airfoil's field {field:?} is reached by no `airfoil` key and not recorded as unread");
    }
    // And nothing is declared that the record does not have: a key that covers a field of no
    // airfoil is a line of the table left behind by a change.
    for field in covered {
        assert!(field == "name" || fields.contains(field), "`airfoil` declares {field:?}, which no airfoil has");
    }
}

/// **`file=` draws a section from a coordinate file and `library=` one from the Shape list**
/// (the airfoil block spec §3, §5.4). The file is used and not added to the list; its points are
/// in the record, at thickness 100, under its title; and the two keys and `naca=` are one choice,
/// so two on a line are refused.
#[test]
fn a_file_and_a_library_name_shape_an_airfoil_from_the_console() {
    let Some(mut app) = headless_app() else { return };
    frame(&mut app, Vec::new());
    let kept = Folder::new("console-yours");
    let from = Folder::new("console-from");
    app.curve_ui.airfoil_folder = Some(kept.0.clone());
    let wing = from.file("my-section.dat", &crate::airfoil_library::test_section_file("My wing", 0.06));
    let bad = from.file("bad.dat", "Bad\n0 0\n1 x\n");

    app.run_command(&format!("airfoil file={} chord=150 trailing=0.5", path_word(&wing)));
    let (id, airfoil) = the_airfoil(&app);
    let AirfoilShape::Points { name, points, thickness, source, .. } = &airfoil.shape else { panic!("coordinates: {}", said(&app)) };
    assert_eq!((name.as_str(), points.len(), *thickness, source), ("My wing", 25, ParamRef::Literal(100.0), &None));
    assert_eq!(app.airfoil_label(id), "My wing", "the row is called by the file's title");
    let [thick, gap] = app.curve_ui.airfoil_readouts[&id];
    assert!((thick - 0.09 * 150.0).abs() < 0.15, "{thick} mm thick: 6 % over the chord and 3 % under it");
    assert!((gap - 0.5).abs() < 1e-6, "a tail opened to the gap asked for: {gap} mm");
    assert!(yours(&mut app).is_empty(), "`file=` uses a file and does not list it");

    // Its thickness is a scale over the section as its file has it, and camber is not its word.
    app.run_command("airfoil block='My wing' thickness=50");
    assert!((app.curve_ui.airfoil_readouts[&id][0] - thick / 2.0).abs() < 0.1, "{}", said(&app));
    app.run_command("airfoil block='My wing' camber=3");
    assert!(said(&app).contains("shape a NACA section"), "{}", said(&app));

    // A bare name is looked for among the person's own.
    std::fs::copy(&wing, kept.0.join("my-section.dat")).unwrap();
    app.run_command("airfoil file=\"my-section.dat\" chord=80 'tip'");
    assert_eq!(app.doc.airfoils.len(), 2, "{}", said(&app));
    let tip = app.airfoil_named("tip").expect("named");
    assert!(matches!(&app.doc.airfoils[&tip].shape, AirfoilShape::Points { name, .. } if name == "My wing"));
    app.run_command("airfoil -sections");
    assert!(was_said(&app, "Yours: My wing") && was_said(&app, "NACA: NACA 0006, NACA 0009"), "{}", said(&app));

    // The Shape list by name, case aside; and back to four digits.
    app.run_command("airfoil block=tip library=\"naca 4415\"");
    assert_eq!(app.doc.airfoils[&tip].shape, AirfoilShape::naca4(4.0, 40.0, 15.0), "{}", said(&app));
    app.run_command("airfoil block=tip library=\"My wing\"");
    assert!(matches!(&app.doc.airfoils[&tip].shape, AirfoilShape::Points { .. }), "one of the person's own, by its name");
    app.run_command("airfoil block=tip naca=0012");
    assert_eq!(app.doc.airfoils[&tip].shape, AirfoilShape::naca4(0.0, 0.0, 12.0), "{}", said(&app));

    // What is refused, and makes or changes nothing.
    let before = app.doc.airfoils.clone();
    app.run_command(&format!("airfoil naca=2412 file={}", path_word(&wing)));
    assert!(said(&app).contains("each say which section it is"), "{}", said(&app));
    app.run_command("airfoil library=\"SC(9)-9999\"");
    assert!(said(&app).contains("No section in the library is called"), "{}", said(&app));
    app.run_command(&format!("airfoil file={}", path_word(&bad)));
    assert!(said(&app).contains("is not a section") && said(&app).contains("line 3"), "{}", said(&app));
    app.run_command(&format!("airfoil file={}", path_word(&from.0.join("nowhere.dat"))));
    assert!(said(&app).contains("could not read"), "{}", said(&app));
    assert_eq!(app.doc.airfoils, before);
}

/// **An imported file shapes the block and is listed after a restart** (§5.4, test 16). Each
/// good file is copied into the person's folder; one bad file among several is named with its
/// reason and does not stop the others; the first good one becomes the block's shape as one undo
/// step, and undo leaves the file listed; and a taken name is never written over.
#[test]
fn an_imported_file_shapes_the_block_and_is_listed_after_a_restart() {
    let Some(mut app) = headless_app() else { return };
    frame(&mut app, Vec::new());
    let home = Folder::new("import-yours");
    let from = Folder::new("import-from");
    let other = Folder::new("import-other");
    let kept = home.0.join("airfoils");
    app.curve_ui.airfoil_folder = Some(kept.clone());
    let bad = from.file("bad.dat", "Bad\n0 0\n1 x\n");
    let wing = from.file("wing.dat", &crate::airfoil_library::test_section_file("My wing", 0.06));
    let tip = from.file("tip.txt", &crate::airfoil_library::test_section_file("My tip", 0.04));

    app.run_command("airfoil chord=120");
    let (id, made) = the_airfoil(&app);
    app.echo_settle();
    app.import_airfoils(id, vec![bad, wing.clone(), tip]);

    let (_, now) = the_airfoil(&app);
    assert!(matches!(&now.shape, AirfoilShape::Points { name, .. } if name == "My wing"), "the first good file: {}", said(&app));
    assert_eq!(now.chord, made.chord, "and nothing else of the block changed");
    assert!(was_said(&app, "bad.dat was not imported") && was_said(&app, "line 3"), "the bad one is named with its reason");
    assert_eq!(yours(&mut app), ["My tip", "My wing"], "and the others went in, listed by file name");
    assert!(kept.join("wing.dat").is_file() && kept.join("tip.txt").is_file() && !kept.join("bad.dat").exists());
    let line = app.console.echo_log.last().cloned().unwrap_or_default();
    assert!(line.starts_with("airfoil block='NACA 2412' file='") && line.ends_with("/airfoils/wing.dat'"), "{line}");
    let said_so_far = app.console.echo_log.len();
    app.echo_settle();
    assert_eq!(app.console.echo_log.len(), said_so_far, "said once: as the line, and not again as the change");

    // One undo gives the shape back, and the file stays listed.
    app.run_command("undo");
    assert_eq!(the_airfoil(&app).1.shape, made.shape, "{}", said(&app));
    assert_eq!(yours(&mut app), ["My tip", "My wing"]);
    app.run_command("redo");
    assert!(matches!(&the_airfoil(&app).1.shape, AirfoilShape::Points { .. }));

    // A taken name is never written over: other contents take the lowest free suffix, and the
    // same contents the file that is there.
    let again = other.file("wing.dat", &crate::airfoil_library::test_section_file("Other wing", 0.08));
    let was = std::fs::read(kept.join("wing.dat")).unwrap();
    app.import_airfoils(id, vec![again.clone()]);
    assert_eq!(std::fs::read(kept.join("wing.dat")).unwrap(), was, "the first is as it was");
    assert!(kept.join("wing 2.dat").is_file(), "{}", said(&app));
    assert!(matches!(&the_airfoil(&app).1.shape, AirfoilShape::Points { name, .. } if name == "Other wing"));
    app.import_airfoils(id, vec![again, wing]);
    assert!(!kept.join("wing 3.dat").exists(), "the same contents are the files that are there");

    // A restart: another application on the same folder lists them.
    let Some(mut later) = headless_app() else { return };
    later.curve_ui.airfoil_folder = Some(kept.clone());
    assert_eq!(yours(&mut later), ["My tip", "Other wing", "My wing"], "by file name: tip.txt, wing 2.dat, wing.dat");

    // Where the copy cannot be written the shape is still used, and the message says it was
    // not kept: the folder's place is taken by a file.
    let blocked = home.file("not-a-folder", "");
    later.curve_ui.airfoil_folder = Some(blocked);
    later.curve_ui.airfoil_library = None;
    frame(&mut later, Vec::new());
    later.run_command("airfoil");
    let (lone, _) = the_airfoil(&later);
    let loose = from.file("loose.dat", &crate::airfoil_library::test_section_file("Loose", 0.05));
    later.import_airfoils(lone, vec![loose]);
    assert!(matches!(&the_airfoil(&later).1.shape, AirfoilShape::Points { name, .. } if name == "Loose"), "{}", said(&later));
    assert!(was_said(&later, "loose.dat is used here and was not kept"), "{}", said(&later));
    assert!(yours(&mut later).is_empty());
}

/// **A document keeps its section when the library loses it** (§6, test 15): the points are in
/// the record, so the file can go from the person's folder and the airfoil still draws, still
/// answers to its numbers, and reads back from a saved file as the same curves.
#[test]
fn a_document_keeps_its_section_when_the_library_loses_it() {
    let Some(mut app) = headless_app() else { return };
    frame(&mut app, Vec::new());
    let home = Folder::new("loses");
    let kept = home.0.join("airfoils");
    app.curve_ui.airfoil_folder = Some(kept.clone());
    let wing = home.file("wing.dat", &crate::airfoil_library::test_section_file("My wing", 0.06));
    app.run_command("airfoil chord=100 'root'");
    let (id, _) = the_airfoil(&app);
    app.import_airfoils(id, vec![wing.clone()]);
    assert_eq!(yours(&mut app), ["My wing"]);
    let drawn = the_airfoil(&app).1.curves().map(|curve| points(&app, curve));

    // The library loses it: the kept copy and the file it came from both go.
    std::fs::remove_file(kept.join("wing.dat")).unwrap();
    std::fs::remove_file(&wing).unwrap();
    app.run_command("airfoil -sections");
    assert!(yours(&mut app).is_empty());
    // It still draws from its own numbers: twice the chord is twice the curve.
    app.run_command("airfoil block=root chord=200");
    assert!(app.curve_ui.airfoil_notes.is_empty(), "{}", said(&app));
    let (_, airfoil) = the_airfoil(&app);
    let doubled = points(&app, airfoil.upper);
    assert_eq!(doubled.len(), drawn[0].len(), "the same control points, further apart");
    assert!((doubled[doubled.len() - 1].coords.norm() - 2.0 * drawn[0][drawn[0].len() - 1].coords.norm()).abs() < 1e-6);
    app.run_command("airfoil block=root chord=100");
    for (curve, was) in airfoil.curves().iter().zip(&drawn) {
        let now = points(&app, *curve);
        assert!(now.iter().zip(was).all(|(a, b)| (a - b).norm() < 1e-9) && now.len() == was.len(), "back where it was");
    }

    // And a saved file holds it whole: opened where there is no such section, it is the same.
    let file = home.0.join("kept.fform");
    app.run_command(&format!("saveas file={}", path_word(&file)));
    let Some(mut later) = headless_app() else { return };
    later.curve_ui.airfoil_folder = Some(kept);
    later.run_command(&format!("open file={}", path_word(&file)));
    let (_, opened) = the_airfoil(&later);
    assert!(opened.broken.is_none(), "its curves are the ones its numbers draw: {}", said(&later));
    assert!(matches!(&opened.shape, AirfoilShape::Points { name, points, .. } if name == "My wing" && points.len() == 25));
    for (curve, was) in opened.curves().iter().zip(&drawn) {
        let now = points(&later, *curve);
        assert!(now.iter().zip(was).all(|(a, b)| (a - b).norm() < 1e-9) && now.len() == was.len(), "the same curves from the file");
    }
    assert_eq!(later.airfoil_label(later.airfoil_named("root").expect("its name came too")), "root");
}

/// The area of a four-digit section from its formula, in chords squared: the outline walked at
/// four thousand stations a side, closed straight across the tail as the block closes it.
fn area_from_the_formula(section: &Naca4) -> f64 {
    let n = 4000;
    let x = |i: usize| 0.5 * (1.0 - (std::f64::consts::PI * i as f64 / n as f64).cos());
    let mut outline: Vec<[f64; 2]> = (0..=n).rev().map(|i| section.point(x(i), true)).collect();
    outline.extend((1..=n).map(|i| section.point(x(i), false)));
    let twice: f64 = outline.iter().zip(outline.iter().cycle().skip(1)).map(|(a, b)| a[0] * b[1] - b[0] * a[1]).sum();
    0.5 * twice.abs()
}

/// What `expect` last said, having passed.
fn passed(app: &App) {
    let record = app.scripting.expect_results.last().expect("an expect ran");
    assert_eq!(record.verdict, crate::expect::Verdict::Pass, "{}", record.said);
}

/// **An extruded airfoil measures its area times its length** (test 7): the solid the kernel
/// builds on the block's curves against the area integrated from the formula, so the curves that
/// reach the kernel are the section and not merely something that looks like one. Sharp and
/// open tails both, since a sharp one is a loop of two curves and an open one of three.
#[test]
fn an_extruded_airfoil_measures_its_area_times_its_length() {
    let Some(mut app) = headless_app() else { return };
    frame(&mut app, Vec::new());
    app.run_command("airfoil naca=2412 chord=100 'root'");
    app.run_command("extrude profile=root height=40 'wing'");
    frame(&mut app, Vec::new());
    let open = area_from_the_formula(&Naca4 { m: 0.02, p: 0.4, t: 0.12, gap: None });
    assert!((open - 0.0822).abs() < 0.0006, "a 2412 is 0.0822 of its chord squared: {open}");
    app.run_command(&format!("expect target=wing volume={:.2} tol=0.5%", open * 100.0 * 100.0 * 40.0));
    passed(&app);

    // Sharp: the tail curve goes, the loop is two curves, and the solid is the smaller section.
    app.run_command("airfoil block=root trailing=0 chord=150");
    frame(&mut app, Vec::new());
    let sharp = area_from_the_formula(&Naca4 { m: 0.02, p: 0.4, t: 0.12, gap: Some(0.0) });
    assert!(sharp < open && sharp > open * 0.97, "closing the tail takes a little off: {sharp} from {open}");
    app.run_command(&format!("expect target=wing volume={:.2} tol=0.5%", sharp * 150.0 * 150.0 * 40.0));
    passed(&app);
}

/// **A dragged chord compiles no shader** (test 8), by the method of
/// `fieldform-gpu/examples/draggable_numbers.rs`: the shader's source is generated before and
/// after the number moves, and is the same text, so the move is a write to a buffer. It holds
/// because an airfoil's curves keep their number of control points whatever its numbers are, a
/// section from coordinates included, whose fit is made once and scaled (§5.2).
#[test]
fn a_dragged_chord_compiles_no_shader() {
    let Some(mut app) = headless_app() else { return };
    frame(&mut app, Vec::new());
    let home = Folder::new("shader");
    let wing = home.file("wing.dat", &crate::airfoil_library::test_section_file("My wing", 0.06));
    app.run_command("airfoil naca=2412 chord=100 'root'");
    app.run_command("extrude profile=root height=40 'wing'");
    app.run_command(&format!("airfoil file={} chord=100 at=0,60,0 'fitted'", path_word(&wing)));
    app.run_command("extrude profile=fitted height=40 'fitted wing'");
    frame(&mut app, Vec::new());
    let source = |app: &App| fieldform_gpu::generate(&app.doc, app.part_graph()).map(|p| p.source).expect("the part generates");
    let before = source(&app);
    for line in [
        "airfoil block=root chord=117",
        "airfoil block=root pitch=4 origin=25",
        "airfoil block=root thickness=14 camber=3 camber_at=35",
        "airfoil block=fitted chord=131 pitch=-2",
        "airfoil block=fitted thickness=80",
    ] {
        let was = points(&app, the_named(&app, line).upper);
        app.run_command(line);
        assert_ne!(points(&app, the_named(&app, line).upper), was, "`{line}` moved the curve: {}", said(&app));
        assert!(source(&app) == before, "`{line}` changed the shader's source, so a drag of it would compile one");
    }
}

/// The airfoil a line of `a_dragged_chord_compiles_no_shader` names with `block=`.
fn the_named(app: &App, line: &str) -> Airfoil {
    let name = line.split("block=").nth(1).and_then(|rest| rest.split_whitespace().next()).expect("a line with block=");
    app.doc.airfoils[&app.airfoil_named(name).expect("an airfoil of that name")].clone()
}

/// **A pasted and an inserted airfoil are still live** (test 11): a duplicate of the row, a
/// paste of a body built on it and an extension that holds one each bring the record with them,
/// under ids of their own, so the copy answers to its numbers and the original does not move.
#[test]
fn a_pasted_and_an_inserted_airfoil_are_still_live() {
    let Some(mut app) = headless_app() else { return };
    frame(&mut app, Vec::new());
    app.run_command("airfoil naca=4412 chord=80 'root'");
    app.run_command("extrude profile=root height=10 'slab'");
    frame(&mut app, Vec::new());
    let (first, original) = the_airfoil(&app);
    let original_points = points(&app, original.upper);

    // Each copy stands on curves of its own, and a change to its chord moves those and no others.
    let live = |app: &mut App, how: &str, known: &[AirfoilId]| -> AirfoilId {
        let fresh: Vec<AirfoilId> = app.doc.airfoils.keys().copied().filter(|id| !known.contains(id)).collect();
        assert_eq!(fresh.len(), 1, "{how} brings one airfoil: {}", said(app));
        let copy = app.doc.airfoils[&fresh[0]].clone();
        assert!(copy.stands_in(&app.doc), "{how}: its curves came with it");
        for curve in copy.curves() {
            assert!(known.iter().all(|id| !app.doc.airfoils[id].owns(curve)), "{how}: a curve shared with another airfoil");
        }
        assert_eq!(copy.shape, app.doc.airfoils[&known[0]].shape, "{how}: the same section");
        let was = points(app, copy.upper);
        let others: Vec<Vec<Point3<f64>>> = known.iter().map(|id| points(app, app.doc.airfoils[id].upper)).collect();
        let line = format!("airfoil block={} chord=120", quoted(&app.airfoil_label(fresh[0])));
        app.run_command(&line);
        let now = points(app, copy.upper);
        assert_eq!(now.len(), was.len());
        assert!((now[now.len() - 1] - now[0]).norm() > (was[was.len() - 1] - was[0]).norm() * 1.4, "{how}: `{line}` — {}", said(app));
        for (id, was) in known.iter().zip(&others) {
            assert_eq!(&points(app, app.doc.airfoils[id].upper), was, "{how}: another airfoil moved with it");
        }
        fresh[0]
    };

    // Duplicate, of the row.
    app.refresh_profiles();
    let key = app.curve_ui.profiles.key_of(original.upper).expect("its row");
    app.select_block(outputs::BlockRef::Profile(key));
    app.run_command("duplicate");
    let second = live(&mut app, "a duplicate", &[first]);

    // Copy and paste, of a body built on it.
    let slab = app.node_named("slab").expect("the extrude");
    app.select_body(Some(slab));
    app.run_command("copy");
    app.run_command("paste");
    let third = live(&mut app, "a paste", &[first, second]);
    assert_eq!(points(&app, original.upper), original_points, "the original is where it was");

    // An extension: the document as a definition, inserted into another.
    let definition = crate::extensions::definition::Definition::of(app.doc.clone()).expect("a document of one part");
    let Some(mut host) = headless_app() else { return };
    frame(&mut host, Vec::new());
    host.run_command("airfoil naca=0012 chord=50 'mine'");
    let (mine, _) = the_airfoil(&host);
    let mut prepared = crate::extensions::insert::prepare(&host.doc, host.active_part, &definition).expect("the insert is worked out");
    prepared.write_geometry(&mut host.doc);
    let commands = std::mem::take(&mut prepared.commands);
    host.stack.execute(&mut host.doc, Box::new(Batch::new("extension.insert", commands))).expect("the insert runs");
    host.after_document_change();
    assert_eq!(host.doc.airfoils.len(), 4, "the three of the file and the host's own");
    for id in [first, second, third] {
        assert!(!host.doc.airfoils.contains_key(&id), "an inserted airfoil has an id of its own");
    }
    let inserted: Vec<AirfoilId> = host.doc.airfoils.keys().copied().filter(|id| *id != mine).collect();
    for id in &inserted {
        let copy = host.doc.airfoils[id].clone();
        assert!(copy.stands_in(&host.doc) && copy.broken.is_none(), "it stands on curves of the host");
        assert!(copy.curves().iter().all(|curve| !app.doc.curves.contains_key(curve)), "under ids the file does not have");
    }
    // Still live: one of them answers to its numbers.
    let label = host.airfoil_label(inserted[0]);
    let was = points(&host, host.doc.airfoils[&inserted[0]].upper);
    host.run_command(&format!("airfoil block={} pitch=10", quoted(&label)));
    assert_ne!(points(&host, host.doc.airfoils[&inserted[0]].upper), was, "{}", said(&host));
    // And one undo takes the whole insert back, the pitch first.
    host.run_command("undo");
    host.run_command("undo");
    assert_eq!(host.doc.airfoils.keys().copied().collect::<Vec<_>>(), vec![mine], "{}", said(&host));
}

/// **A curve edited where the record is not read comes back marked broken and is not moved**
/// (§6, test 12). A build that does not know the record lets a point of the curve be dragged like
/// any other's; on open the curves are checked against the numbers and not rewritten, so the edit
/// is still there, the row says so, and *Rebuild* is what draws the section again.
#[test]
fn a_curve_edited_where_the_record_is_not_read_comes_back_broken_and_is_not_moved() {
    let Some(mut app) = headless_app() else { return };
    frame(&mut app, Vec::new());
    let home = Folder::new("broken");
    app.run_command("airfoil naca=2412 chord=100 'root'");
    let (id, airfoil) = the_airfoil(&app);
    let drawn = points(&app, airfoil.upper);
    // What such a build does: moves a point, and saves.
    let moved = drawn[3] + Vector3::new(0.0, 4.0, 0.0);
    app.doc.curves.get_mut(&airfoil.upper).expect("the upper curve").set_control_point(3, moved);
    let file = home.0.join("edited.fform");
    let archive = fieldform_io::to_archive(&app.doc).expect("the document writes");
    archive.write(&file).expect("the file writes");

    let Some(mut later) = headless_app() else { return };
    later.run_command(&format!("open file={}", path_word(&file)));
    let (opened, record) = the_airfoil(&later);
    assert_eq!(opened, id);
    assert!(record.broken.is_some(), "marked: {}", said(&later));
    assert!(was_said(&later, "no longer matches its curves"), "{}", said(&later));
    let found = points(&later, record.upper);
    assert!((found[3] - moved).norm() < 1e-9, "the edit is as it was found");
    // Nothing moves it: a settle, and a number typed, which is refused while it is broken.
    later.after_document_change();
    later.run_command("airfoil block=root chord=150");
    assert!(said(&later).contains("-rebuild"), "{}", said(&later));
    assert_eq!(points(&later, record.upper), found, "left as found");
    // Rebuild draws it from its numbers again, as one step that undo takes back.
    later.run_command("airfoil block=root -rebuild");
    let (_, mended) = the_airfoil(&later);
    assert!(mended.broken.is_none(), "{}", said(&later));
    let again = points(&later, mended.upper);
    assert!(again.iter().zip(&drawn).all(|(a, b)| (a - b).norm() < 1e-9), "the section its numbers draw");
    later.run_command("undo");
    assert_eq!(points(&later, record.upper), found, "undo brings the edited curve back");
    assert!(the_airfoil(&later).1.broken.is_some());
}

/// **The block is one row of the notebook and one node of the graph** (§7, test 17), called by
/// its shape or its name in both, with the extrude that reads it wired to that node and none of
/// its three curves a row or a node of its own.
#[test]
fn an_airfoil_is_one_row_of_the_notebook_and_one_node_of_the_graph() {
    use crate::graph_view::{model::Kind, CurveRow};
    let Some(mut app) = headless_app() else { return };
    frame(&mut app, Vec::new());
    app.run_command("airfoil naca=2412 chord=100");
    app.run_command("extrude profile='NACA 2412' height=10 'slab'");
    frame(&mut app, Vec::new());
    app.refresh_profiles();
    let (id, airfoil) = the_airfoil(&app);
    // The notebook: one row for the loop, which is the airfoil's, called what the airfoil is.
    let key = app.curve_ui.profiles.key_of(airfoil.upper).expect("its loop is a row");
    assert_eq!(app.curve_ui.profiles.members(key).map(<[_]>::len), Some(3), "upper, lower and tail");
    assert_eq!(app.profile_label(key), "NACA 2412");
    assert_eq!(app.airfoil_of(key), Some(id), "and the row leads to the airfoil's inputs");
    // The graph: one node for it, and the extrude fed by that node.
    let list = app.list_readings();
    let nesting = &list.nesting;
    let curve_row = |c| match app.folded_curve_row(c, nesting) {
        Some(crate::blocks::list::Block::Profile(key)) => CurveRow::Profile(app.curve_ui.profiles.members(key).map_or(0, <[_]>::len)),
        None => app.curve_ui.profiles.key_of(c).map_or(CurveRow::Own, CurveRow::Inside),
        Some(_) => CurveRow::Own,
    };
    let sources = crate::graph_view::sources(
        &app.doc,
        app.part_graph(),
        &list.nesting,
        &list.listed,
        &|id| app.body_name(id).unwrap_or("?").to_string(),
        &|_| None,
        &curve_row,
    );
    let model = crate::graph_view::model::build(&sources);
    let loops: Vec<_> = model.nodes.iter().filter(|n| matches!(n.kind, Kind::Profile(_))).collect();
    assert_eq!(loops.len(), 1, "three curves, one airfoil, one node");
    assert_eq!(loops[0].label, "NACA 2412 \u{b7} airfoil");
    assert!(!model.nodes.iter().any(|n| matches!(n.kind, Kind::Curve(_))), "no curve of it has a node of its own");
    let slab = model.nodes.iter().find(|n| n.label == "slab").expect("the extrude");
    assert!(slab.rows.iter().any(|r| r.from == loops[0].id), "the extrude's row is fed by the airfoil");
    // Named, it is called by its name in both.
    app.rename_profile(key, "root");
    app.refresh_profiles();
    assert_eq!(app.profile_label(key), "root");
    assert_eq!(app.airfoil_label(id), "root");
}

/// **A loft of a sharp tail and an open one says so** (§7): the panel's note, which is a reading
/// and never a refusal, and is silent when the tails are alike.
#[test]
fn a_loft_of_a_sharp_tail_and_an_open_one_says_so() {
    let Some(mut app) = headless_app() else { return };
    frame(&mut app, Vec::new());
    app.run_command("airfoil naca=2412 chord=180 'root'");
    app.run_command("airfoil naca=0010 chord=90 at=0,0,300 'tip'");
    app.run_command("loft sections=root,tip 'wing'");
    frame(&mut app, Vec::new());
    let sections = |app: &App| -> Vec<fieldform_scene::Outline> {
        let wing = app.node_named("wing").expect("the loft");
        match app.part_graph().node(wing) {
            Some(Node::Loft { sections, .. }) => sections.to_vec(),
            other => panic!("a loft: {other:?}"),
        }
    };
    assert_eq!(app.mixed_tails(&sections(&app)), None, "two open tails line up: {}", said(&app));
    app.run_command("airfoil block=tip trailing=0");
    assert_eq!(app.mixed_tails(&sections(&app)), Some("One tail is sharp and one is open, so their edges will not line up."));
    app.run_command("airfoil block=root trailing=0");
    assert_eq!(app.mixed_tails(&sections(&app)), None, "two sharp tails line up");
}

/// **The row's inputs draw, for both kinds of shape, and the Shape list is searched and typed
/// into** (§7): what is typed narrows the list by name; one to four digits offer the section they
/// stand for, and Enter takes the first line shown, so `4415` and Enter is the whole of choosing
/// one. One of the person's own is taken by its file, and the import button is at the foot.
#[test]
fn the_shape_list_is_searched_and_takes_four_digits() {
    let Some(mut app) = headless_app() else { return };
    frame(&mut app, Vec::new());
    let home = Folder::new("list");
    app.curve_ui.airfoil_folder = Some(home.0.clone());
    let wing = home.file("wing.dat", &crate::airfoil_library::test_section_file("My wing", 0.06));
    app.run_command("airfoil naca=2412 chord=100 'root'");
    app.run_command(&format!("airfoil file={} at=0,60,0 'fitted'", path_word(&wing)));
    let ids: Vec<AirfoilId> = app.doc.airfoils.keys().copied().collect();
    let ctx = app.egui_ctx.clone();
    let screen = || egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(600.0, 900.0))),
        ..Default::default()
    };

    // The inputs of each, as the notebook draws them at the head of its row: nothing changes for
    // being drawn.
    let before = app.doc.airfoils.clone();
    for _ in 0..2 {
        let _ = ctx.run_ui(screen(), |ui| {
            for id in &ids {
                app.airfoil_controls(ui, *id);
            }
        });
    }
    assert_eq!(app.doc.airfoils, before, "drawing the rows changed nothing: {}", said(&app));

    // The list, drawn as its menu draws it, with these events in a frame's input.
    let library = app.airfoil_sections().clone();
    let shape = app.doc.airfoils[&app.airfoil_named("root").unwrap()].shape.clone();
    let key = egui::Id::new("the list under test");
    let list = |events: Vec<egui::Event>| -> Option<ShapeChoice> {
        let mut choice = None;
        let _ = ctx.run_ui(egui::RawInput { events, ..screen() }, |ui| choice = shape_list(ui, &library, &shape, key));
        choice
    };
    assert_eq!(list(Vec::new()), None, "shown, and nothing chosen");
    // Typed digits are the section they stand for, and Enter takes it.
    assert_eq!(list(vec![egui::Event::Text("4415".to_string())]), None);
    assert_eq!(list(vec![crate::app_tests::key(egui::Key::Enter)]), Some(ShapeChoice::Shape(AirfoilShape::naca4(4.0, 40.0, 15.0))));
    // A name narrows it to the person's own file, which is taken by where it is.
    assert_eq!(list(vec![egui::Event::Text("my w".to_string())]), None, "the field is clear after a choice");
    assert_eq!(list(vec![crate::app_tests::key(egui::Key::Enter)]), Some(ShapeChoice::File(home.0.join("wing.dat"))));
    // Nothing matches: Enter chooses nothing.
    assert_eq!(list(vec![egui::Event::Text("zzzz".to_string())]), None);
    assert_eq!(list(vec![crate::app_tests::key(egui::Key::Enter)]), None);
}

/// **A section the application carries is drawn by its name, on any machine** (§5.3, §7): the
/// spec's own line, `airfoil library="SC(2)-0610" chord=150`. Its points are the report's table,
/// the row says which report and table, each group of the list is offered, the text form writes
/// it as `library=` and that line draws the same section again, and the list finds it by a part
/// of its name.
#[test]
fn a_section_of_the_library_is_drawn_by_its_name() {
    let Some(mut app) = headless_app() else { return };
    frame(&mut app, Vec::new());
    app.curve_ui.airfoil_folder = Some(Folder::new("library-yours").0.clone());
    app.run_command("airfoil library=\"SC(2)-0610\" chord=150");
    let (id, airfoil) = the_airfoil(&app);
    let AirfoilShape::Points { name, points, source, .. } = &airfoil.shape else { panic!("coordinates: {}", said(&app)) };
    assert_eq!((name.as_str(), points.len()), ("SC(2)-0610", 205), "the table's 103 stations, over and under");
    let source = source.as_deref().expect("a section of a report says which");
    assert!(source.contains("NASA TP-2969") && source.contains("table XII"), "{source}");
    assert_eq!(app.airfoil_label(id), "SC(2)-0610");
    let [thick, _] = app.curve_ui.airfoil_readouts[&id];
    assert!((thick - 15.0).abs() < 0.1, "a ten per cent section on a chord of 150 is {thick} mm thick");

    // Its thickness is a scale over the section as the report has it.
    app.run_command("airfoil block='SC(2)-0610' thickness=50");
    assert!((app.curve_ui.airfoil_readouts[&id][0] - thick / 2.0).abs() < 0.05, "{}", said(&app));
    app.run_command("airfoil block='SC(2)-0610' thickness=100");

    // Every group of the list, in the reports' own order.
    app.run_command("airfoil -sections");
    assert!(was_said(&app, "General aviation: LS(1)-0413, LS(1)-0413 Mod, MS(1)-0313, MS(1)-0317"), "{}", said(&app));
    assert!(was_said(&app, "Laminar flow: NLF(1)-0215F, NLF(1)-0416"), "{}", said(&app));
    assert!(was_said(&app, "Supercritical: SC(2)-0402, SC(2)-0403, SC(2)-0503") && was_said(&app, "SC(2)-0714, SC(2)-0518"), "{}", said(&app));

    // The text form names it, and the name draws it again to the point.
    let script = app.agent_script();
    assert!(script.omitted.is_empty(), "{:?}\n{}", script.omitted, script.text);
    assert!(script.text.lines().any(|l| l.starts_with("airfoil ") && l.contains("library=") && l.contains("SC(2)-0610")), "{}", script.text);
    let Some(mut rebuilt) = headless_app() else { return };
    frame(&mut rebuilt, Vec::new());
    for line in script.text.lines().filter(|l| !l.starts_with('#')) {
        rebuilt.run_command(line);
    }
    assert_eq!(the_airfoil(&rebuilt).1.shape, airfoil.shape, "{}\n{}", script.text, said(&rebuilt));
    assert_eq!(drawn_by_label(&rebuilt), drawn_by_label(&app), "{}", script.text);

    // The list finds a section by a part of its name, and Enter takes the first shown.
    let library = app.airfoil_sections().clone();
    let ctx = app.egui_ctx.clone();
    let key = egui::Id::new("the library's list under test");
    let list = |events: Vec<egui::Event>| -> Option<ShapeChoice> {
        let mut choice = None;
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(600.0, 900.0))),
            events,
            ..Default::default()
        };
        let _ = ctx.run_ui(input, |ui| choice = shape_list(ui, &library, &airfoil.shape, key));
        choice
    };
    assert_eq!(list(Vec::new()), None);
    assert_eq!(list(vec![egui::Event::Text("nlf".to_string())]), None);
    let Some(ShapeChoice::Shape(AirfoilShape::Points { name, points, .. })) = list(vec![crate::app_tests::key(egui::Key::Enter)]) else {
        panic!("Enter takes the first laminar-flow section")
    };
    assert_eq!((name.as_str(), points.len()), ("NLF(1)-0215F", 61));
}

/// **Adding one selects it, so Extrude is the next key** (§7): the new airfoil's row is the
/// block in hand, and the extrude made straight after reads its loop with nothing picked.
#[test]
fn a_new_airfoil_is_in_hand_so_extrude_takes_it() {
    let Some(mut app) = headless_app() else { return };
    frame(&mut app, Vec::new());
    app.run_command("airfoil naca=4412 chord=80");
    let (id, airfoil) = the_airfoil(&app);
    assert_eq!(app.airfoil_in_hand(), Some(id), "the new airfoil is the block in hand");
    // The key itself, as the window reports it.
    frame(&mut app, vec![crate::app_tests::key(egui::Key::E)]);
    frame(&mut app, Vec::new());
    app.commit_session();
    let reads_it = app.part_graph().nodes().any(|(_, node)| match node {
        Node::Extrude { outline, .. } => outline.curve().is_some_and(|curve| airfoil.owns(curve)),
        _ => false,
    });
    assert!(reads_it, "E made an extrude of the airfoil's loop: {}", said(&app));
}

// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026 49form
//! Planes partway along a curve through a real `App` (backlog item 85): the plane placement
//! instructions' acceptance, run as lines -- spread along a curve, sketched on, slid, fixed, and
//! the one loop it can close.

use super::*;
use crate::app_tests::{frame, headless_app};
use crate::plane_on_curve::on_curve_of;
use fieldform_scene::Frame;

/// Where plane `id` stands and the way it faces, in the world.
fn plane_frame(app: &App, id: NodeId) -> (Point3<f64>, nalgebra::Rotation3<f64>) {
    let numbers = |r: &ParamRef| Some(app.resolve(*r));
    let (origin, rotation) = fieldform_field::resolve_frame(&app.doc, app.part_graph(), &Frame::From { node: id }, &numbers)
        .expect("a plane is a frame");
    (Point3::from(origin), rotation)
}

/// Every plane standing on a curve, with how far along, nearest the start first.
fn planes_on_curves(app: &App) -> Vec<(NodeId, f64)> {
    let mut out: Vec<(NodeId, f64)> = app
        .part_graph()
        .nodes()
        .filter_map(|(id, n)| on_curve_of(n).map(|(_, at)| (id, app.resolve(at))))
        .collect();
    out.sort_by(|a, b| a.1.total_cmp(&b.1));
    out
}

fn points(app: &App, name: &str) -> Vec<Point3<f64>> {
    let id = app.curve_named(name).unwrap_or_else(|| panic!("no curve is called {name}"));
    app.doc.curve(id).expect("the curve").control_points().to_vec()
}

/// **Five planes along a curve stand evenly by its length, square to it and untwisted, and go in
/// one step.** The plane placement spec §8 test 13 and the acceptance's first line: `plane
/// on=Curve1 count=5`.
#[test]
fn planes_spread_along_a_curve_stand_evenly_by_its_length_and_undo_in_one_step() {
    let Some(mut app) = headless_app() else { return };
    frame(&mut app, Vec::new());
    app.run_command("curve p=0,0,0;20,40,0;60,-10,10;80,20,0 'path'");
    frame(&mut app, Vec::new());
    let path = app.curve_named("path").expect("made");
    let before = app.part_graph().nodes().count();
    app.run_command("plane on=path count=5");
    frame(&mut app, Vec::new());
    let planes = planes_on_curves(&app);
    assert_eq!(planes.iter().map(|p| p.1).collect::<Vec<_>>(), vec![0.0, 0.25, 0.5, 0.75, 1.0]);
    let curve = app.doc.curve(path).expect("the curve").clone();
    let (start, end) = curve.ends();
    let mut last_x: Option<Vector3<f64>> = None;
    for (id, at) in &planes {
        let (origin, rotation) = plane_frame(&app, *id);
        assert!((fieldform_field::fraction_along(&curve, origin) - at).abs() < 1e-9, "the plane at {at} stands at {origin}");
        let x = rotation * Vector3::x();
        if let Some(previous) = last_x {
            let turned = previous.angle(&x).to_degrees();
            assert!(turned < 60.0, "the plane at {at} rolled {turned:.1} degrees from the one before");
        }
        last_x = Some(x);
    }
    assert!((plane_frame(&app, planes[0].0).0 - start).norm() < 1e-9 && (plane_frame(&app, planes[4].0).0 - end).norm() < 1e-9, "the ends are planes");
    app.run_command("undo");
    frame(&mut app, Vec::new());
    assert_eq!(app.part_graph().nodes().count(), before, "one undo takes all five");
}

/// **A plane on a curve is said as it is typed, slides by `set`, takes a named number, and Fix
/// here lets go of the curve without moving.**
#[test]
fn a_plane_on_a_curve_echoes_as_typed_slides_by_set_and_fixes_where_it_stands() {
    let Some(mut app) = headless_app() else { return };
    frame(&mut app, Vec::new());
    app.run_command("curve p=0,0,0;20,40,0;60,-10,10;80,20,0 'path'");
    app.run_command("plane on=path at=0.3 'p'");
    frame(&mut app, Vec::new());
    let p = app.node_named("p").expect("made");
    let lines = echo::create_lines(&app.doc, app.part_graph(), p).expect("echoed");
    assert!(lines.iter().any(|l| l.starts_with("plane on=path at=0.3")), "{lines:?}");
    app.run_command("set p.at=0.6");
    frame(&mut app, Vec::new());
    assert_eq!(on_curve_of(app.part_graph().node(p).unwrap()).map(|(_, at)| app.resolve(at)), Some(0.6));
    app.run_command("param name=along value=0.25");
    app.run_command("set p.at=along");
    frame(&mut app, Vec::new());
    let along = app.doc.parameter_named("along").expect("along");
    assert_eq!(on_curve_of(app.part_graph().node(p).unwrap()).map(|(_, at)| at), Some(ParamRef::Named(along)), "a named number drives it");

    let (origin, rotation) = plane_frame(&app, p);
    let (place, turn) = app.fixed_plane(p).expect("a plane stands somewhere");
    app.replace_node(p, Node::Plane { origin: place, flipped: false, turn });
    frame(&mut app, Vec::new());
    assert!(on_curve_of(app.part_graph().node(p).unwrap()).is_none(), "it no longer reads the curve");
    let (fixed_origin, fixed_rotation) = plane_frame(&app, p);
    assert!((fixed_origin - origin).norm() < 1e-9 && fixed_rotation.angle_to(&rotation) < 1e-6, "and nothing moved");
    app.run_command("set path.p1=20,60,0");
    frame(&mut app, Vec::new());
    assert!((plane_frame(&app, p).0 - origin).norm() < 1e-9, "editing the curve no longer moves it");
}

/// **What is sketched on a plane on a curve goes with it; a plane stood on its own sketch lets the
/// sketch go** -- the owner's rule for a loop (the sketcher spec §6.5), reached through the curve
/// a plane stands on.
#[test]
fn a_sketch_goes_with_its_plane_along_a_curve_and_a_plane_on_its_own_sketch_lets_it_go() {
    let Some(mut app) = headless_app() else { return };
    frame(&mut app, Vec::new());
    app.run_command("curve p=0,0,0;20,40,0;60,-10,10;80,20,0 'path'");
    app.run_command("plane on=path at=0.2 'p'");
    frame(&mut app, Vec::new());
    app.run_command("line on=p p0=-3,0 p1=3,0 'rib'");
    frame(&mut app, Vec::new());
    let p = app.node_named("p").expect("made");
    let rib = app.curve_named("rib").expect("made");
    assert!(app.doc.sketches.get(&rib).is_some_and(|s| s.live && s.plane == p), "a sketch on the plane");
    app.run_command("set p.at=0.8");
    frame(&mut app, Vec::new());
    frame(&mut app, Vec::new());
    let (origin, rotation) = plane_frame(&app, p);
    let moved = points(&app, "rib");
    let middle = Point3::from((moved[0].coords + moved[1].coords) * 0.5);
    assert!((middle - origin).norm() < 1e-6, "the rib's middle is where the plane now stands: {middle} against {origin}");
    assert!(((moved[1] - moved[0]).dot(&(rotation * Vector3::z()))).abs() < 1e-6, "and it lies in the plane");

    // The loop: the plane put on its own sketch. The sketch is let go, and says so; nothing runs.
    let said = app.console.log.len();
    app.run_command("set p.on=rib");
    for _ in 0..4 {
        frame(&mut app, Vec::new());
    }
    assert!(app.doc.sketches.get(&rib).is_some_and(|s| !s.live), "the sketch is fixed");
    assert!(app.console.log[said..].iter().any(|l| l.text.contains("built on it")), "and the console says why");
    let still = points(&app, "rib");
    for _ in 0..3 {
        frame(&mut app, Vec::new());
    }
    assert_eq!(points(&app, "rib"), still, "three more rebuilds move nothing");
}

/// **With a curve selected, Plane stands on it at its start; the curve then cannot be deleted from
/// under it.** The instructions §2.1, and the refusal a plane standing at a curve's start already
/// gets.
#[test]
fn with_a_curve_selected_a_plane_stands_on_it_and_the_curve_is_not_deleted_from_under_it() {
    let Some(mut app) = headless_app() else { return };
    frame(&mut app, Vec::new());
    app.run_command("curve p=0,0,0;20,40,0;60,-10,10;80,20,0 'path'");
    frame(&mut app, Vec::new());
    let path = app.curve_named("path").expect("made");
    app.selected_curve = Some(path);
    app.dispatch("create.plane", &Args::new());
    frame(&mut app, Vec::new());
    let planes = planes_on_curves(&app);
    assert_eq!(planes.len(), 1, "one plane, on the curve");
    let (start, _) = app.doc.curve(path).expect("the curve").ends();
    assert!((plane_frame(&app, planes[0].0).0 - start).norm() < 1e-9, "at its start");
    let said = app.console.log.len();
    app.delete_curve(path);
    assert!(app.doc.curve(path).is_some(), "the curve stays");
    assert!(app.console.log[said..].iter().any(|l| l.text.contains("stands on")), "and the console says what stands on it");
}

/// **The plane's panel as it is drawn**, written where `FIELDFORM_PLANE_IMAGE` names a folder: a
/// plane on a curve with its row open, showing what it stands on, Along and Fix here. Skipped when
/// the variable is unset.
#[test]
fn the_plane_on_a_curve_panel_drawn_to_an_image_when_asked() {
    let Some(out) = std::env::var_os("FIELDFORM_PLANE_IMAGE").map(std::path::PathBuf::from) else { return };
    let Some(mut app) = headless_app() else { return };
    const SIZE: (u32, u32) = (1400, 900);
    let tick = |app: &mut App| {
        let _ = crate::family_tests::run_frame(app, SIZE);
    };
    tick(&mut app);
    for line in ["curve p=0,0,0;30,50,0;80,-20,20;120,30,10 'path'", "plane on=path count=5", "plane on=path at=0.4 'p'"] {
        app.run_command(line);
        tick(&mut app);
    }
    let p = app.node_named("p").expect("made");
    app.select_body(Some(p));
    app.notebook.reveal = Some(crate::blocks::list::Reveal {
        target: RowKey::Node(p),
        open: [RowKey::Node(p)].into_iter().collect(),
        left: 30,
        reached: false,
    });
    for _ in 0..6 {
        tick(&mut app);
    }
    std::fs::create_dir_all(&out).expect("the output folder");
    crate::family_tests::interface_image(&mut app, SIZE).save(out.join("plane-on-curve-panel.png")).expect("written");
}

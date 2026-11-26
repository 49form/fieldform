// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! Whether a sweep whose section follows a law is one surface across the joints of its path.
//!
//! The first landing read a point against the section at its nearest place on the path, slid
//! along that place's tangent onto the section's plane. On the inside of a bend the nearest
//! place changes hands across each joint's bisector plane, and the two sides were then read
//! from two places some millimetres of path apart. A section that is the same all the way along
//! does not care; one that turns or scales on the way is a different section at each of the
//! two, so the solid stepped there: by up to 2.1 mm on the scene below, turned a right angle.
//!
//! **A section held square under a law, one held parallel and one started flush are landed on
//! the plane that contains the point, and print no step.** So is a loft, since 2026-11-25: it
//! made the first landing before, and stepped at 18 of the 61 joints below, 0.271 mm at worst.
//!
//! This measures that step directly, on the field alone: for every joint inside the law's
//! window, points on the joint's bisector plane are read a hair either side of it, and wherever
//! the nearest place changes hands *and* one side reads outside while the other reads inside,
//! the surface is in two places. The step is given as the field reads it and in millimetres --
//! the reading over the gradient just outside, since a sweep's reading is divided.
//!
//! Three sweeps of one square along one path -- turned, scaled, and neither, which is the arm
//! that should show nothing -- each with its path flattened coarsely and finely.
//!
//! The scan goes half a millimetre at a time along each ray, so a step narrower than that is
//! caught only where a sample falls in it: the counts and the worst are at least what is printed.
//!
//! Run with: `cargo run --release -p fieldform-field --example sweep_joint_steps`, and with
//! `-- flush` or `-- parallel` after it for a section held that way instead of square to the
//! path. A parallel section takes no twist, so that arm is left out for it.
//!
//! **And `-- loft` for a loft along the same path**, which reads where a point is along its
//! path the way a sweep does and whose section changes along it by definition: a round section
//! lofted to one a third its size, and to itself, which is the arm that should show nothing.
//! Round and drawn square to the path, so that the second arm really is one section all the
//! way: a section drawn flat meets the path at a different angle at each station, and a square
//! would have to be turned to match a frame this example cannot see. A loft flattens its own
//! path, one way, so there is one row for each.

use fieldform_field::{GraphField, ScalarField, Spine};
use fieldform_scene::{Curve, CurveId, Document, Graph, LoftSmooth, Node, Outline, ParamRef, Section, SweepLaw};
use nalgebra::{Point3, Vector3};

/// Half the square's side, in millimetres: its corners are 141 mm from the path.
const HALF: f64 = 100.0;

fn square(doc: &mut Document, centre: Point3<f64>, half: f64) -> CurveId {
    let id = CurveId::new();
    doc.curves.insert(
        id,
        Curve::polyline(
            id,
            "Section",
            vec![
                centre + Vector3::new(-half, -half, 0.0),
                centre + Vector3::new(half, -half, 0.0),
                centre + Vector3::new(half, half, 0.0),
                centre + Vector3::new(-half, half, 0.0),
            ],
            true,
        )
        .expect("closed"),
    );
    id
}

/// A smooth path bending in two planes, tight enough that the square's inner corner comes
/// within reach of the bend: where the nearest place changes hands at every joint.
fn path(doc: &mut Document) -> CurveId {
    let id = CurveId::new();
    doc.curves.insert(
        id,
        Curve::new(
            id,
            "Path",
            3,
            vec![
                Point3::new(0.0, 0.0, -300.0),
                Point3::new(-150.0, -150.0, 50.0),
                Point3::new(150.0, 100.0, 100.0),
                Point3::new(350.0, 300.0, 350.0),
            ],
            vec![1.0; 4],
            vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            false,
        )
        .expect("a single-span cubic"),
    );
    id
}

fn scene(law: SweepLaw, section: &Section) -> (Document, Graph, CurveId, CurveId) {
    let mut doc = Document::new();
    let profile = square(&mut doc, Point3::origin(), HALF);
    let path = path(&mut doc);
    let mut graph = Graph::empty();
    graph.add(Node::Sweep {
        rims: Default::default(),
        outline: Outline::closed(profile),
        spine: path.into(),
        section: *section,
        law,
    });
    (doc, graph, profile, path)
}

/// One joint's worst step: as the field reads it, in millimetres, and how far from the path.
struct Step {
    arc: f64,
    turn_degrees: f64,
    reading: f64,
    millimetres: f64,
    rho: f64,
}

/// Every joint of `points` between two arcs, scanned across its bisector plane.
fn scan(field: &GraphField, points: &[Point3<f64>], from: f64, to: f64) -> (usize, Vec<Step>) {
    let spine = Spine::new(points.to_vec());
    let mut cumulative = vec![0.0f64];
    for w in points.windows(2) {
        cumulative.push(cumulative.last().unwrap() + (w[1] - w[0]).norm());
    }
    let gradient = |p: Point3<f64>| {
        let h = 1e-4;
        Vector3::new(
            field.distance(p + Vector3::x() * h) - field.distance(p - Vector3::x() * h),
            field.distance(p + Vector3::y() * h) - field.distance(p - Vector3::y() * h),
            field.distance(p + Vector3::z() * h) - field.distance(p - Vector3::z() * h),
        )
        .norm()
            / (2.0 * h)
    };
    let mut found = Vec::new();
    let mut joints = 0;
    for j in 1..points.len() - 1 {
        let arc = cumulative[j];
        if arc < from || arc > to {
            continue;
        }
        joints += 1;
        let before = (points[j] - points[j - 1]).normalize();
        let after = (points[j + 1] - points[j]).normalize();
        // The bisector plane's normal, and two directions in it.
        let n = (before + after).normalize();
        let e1 = n.cross(&Vector3::z()).normalize();
        let e2 = n.cross(&e1);
        let mut worst = (0.0f64, Point3::origin(), 0.0f64);
        for degrees in (0..360).step_by(2) {
            let phi = f64::from(degrees).to_radians();
            let dir = e1 * phi.cos() + e2 * phi.sin();
            let mut rho = 20.0;
            while rho <= 145.0 {
                let p = points[j] + dir * rho;
                let (front, back) = (p + n * 1e-5, p - n * 1e-5);
                let hands = spine.nearest(front).unwrap().arc - spine.nearest(back).unwrap().arc;
                if hands.abs() > 0.05 {
                    let (vf, vb) = (field.distance(front), field.distance(back));
                    if (vf > 0.0) != (vb > 0.0) && (vf - vb).abs() > worst.0 {
                        worst = ((vf - vb).abs(), if vf > 0.0 { front + n * 0.05 } else { back - n * 0.05 }, rho);
                    }
                }
                rho += 0.5;
            }
        }
        if worst.0 > 0.0 {
            found.push(Step {
                arc,
                turn_degrees: before.dot(&after).clamp(-1.0, 1.0).acos().to_degrees(),
                reading: worst.0,
                millimetres: worst.0 / gradient(worst.1),
                rho: worst.2,
            });
        }
    }
    (joints, found)
}

fn steps(law: &SweepLaw, section: &Section, window: (f64, f64), tolerance: f64) -> (usize, Vec<Step>) {
    let (doc, graph, profile, path) = scene(law.clone(), section);
    let field = GraphField::compile_graph(&doc, &graph, tolerance).expect("the sweep compiles");
    let offset = fieldform_field::sweep_offset(&doc, &Outline::closed(profile), path).expect("an offset");
    let points: Vec<Point3<f64>> =
        Spine::of_curve(&doc.curves[&path], tolerance).points().iter().map(|p| p + offset).collect();
    let total = Spine::new(points.clone()).length();
    scan(&field, &points, window.0 * total, window.1 * total)
}

/// A round section of `radius`, of sixty-four sides, centred on `path` at parameter `t` and
/// drawn square to it there.
fn round(doc: &mut Document, path: CurveId, t: f64, radius: f64) -> (CurveId, Point3<f64>) {
    let curve = &doc.curves[&path];
    let centre = curve.evaluate(t);
    let along = (curve.evaluate(t + 1e-4) - curve.evaluate(t - 1e-4)).normalize();
    let u = along.cross(&Vector3::z()).normalize();
    let v = along.cross(&u);
    let points = (0..64)
        .map(|i| {
            let a = std::f64::consts::TAU * f64::from(i) / 64.0;
            centre + (u * a.cos() + v * a.sin()) * radius
        })
        .collect();
    let id = CurveId::new();
    doc.curves.insert(id, Curve::polyline(id, "Section", points, true).expect("closed"));
    (id, centre)
}

/// A round section of 120 mm lofted along the same path to one `ends_at` times its size.
fn loft_steps(ends_at: f64) -> (usize, Vec<Step>) {
    let mut doc = Document::new();
    let path = path(&mut doc);
    let (a, first) = round(&mut doc, path, 0.3, 120.0);
    let (b, last) = round(&mut doc, path, 0.7, 120.0 * ends_at);
    let sections = vec![Outline::closed(a), Outline::closed(b)];
    let mut graph = Graph::empty();
    graph.add(Node::Loft {
        rims: Default::default(),
        sections: sections.clone(),
        spine: Some(path),
        smooth: LoftSmooth::G0,
    });
    let field = GraphField::compile_graph(&doc, &graph, 0.01).expect("the loft compiles");
    let built = fieldform_field::loft_built(&doc, &sections, Some(path), LoftSmooth::G0).expect("and builds");
    let points = built.spine.points().to_vec();
    let spine = Spine::new(points.clone());
    // Clear of the two ends, where a cap and not a joint is what a point is nearest.
    let from = spine.nearest(first).unwrap().arc + 10.0;
    let to = spine.nearest(last).unwrap().arc - 10.0;
    scan(&field, &points, from, to)
}

fn report(name: &str, flattened: &str, joints: usize, found: &[Step], list: bool) {
    let worst = found.iter().fold(None::<&Step>, |w, s| match w {
        Some(w) if w.millimetres >= s.millimetres => Some(w),
        _ => Some(s),
    });
    let mean = if found.is_empty() {
        0.0
    } else {
        found.iter().map(|s| s.millimetres).sum::<f64>() / found.len() as f64
    };
    println!(
        "{name:<38} {flattened:>9} {joints:>7} {:>10} {:>11.4} {:>11.3} {mean:>9.3}",
        found.len(),
        worst.map_or(0.0, |s| s.reading),
        worst.map_or(0.0, |s| s.millimetres),
    );
    if list && !found.is_empty() {
        println!("    joint by joint: arc mm, the path's turn there, the step in mm, mm from the path");
        for s in found {
            println!("    {:>8.2} {:>6.2} deg {:>7.3} mm {:>7.1}", s.arc, s.turn_degrees, s.millimetres, s.rho);
        }
    }
}

fn main() {
    let arg = std::env::args().nth(1);
    let header = || {
        println!("A step is counted where the nearest place on the path changes hands across a joint's");
        println!("bisector and the field reads outside on one side of it and inside on the other.\n");
        println!(
            "{:<38} {:>9} {:>7} {:>10} {:>11} {:>11} {:>9}",
            "section", "flattened", "joints", "with step", "worst read", "worst mm", "mean mm"
        );
    };
    if arg.as_deref() == Some("loft") {
        println!("A round section of 120 mm lofted along a cubic bending in two planes, from 30% to 70% of it.");
        header();
        for (name, ends_at) in [("lofted to one a third its size", 0.34), ("lofted to itself", 1.0)] {
            let (joints, found) = loft_steps(ends_at);
            report(name, "its own", joints, &found, false);
        }
        return;
    }
    let (section, held) = match arg.as_deref() {
        Some("flush") => (Section::Skewed, "started flush with its own plane"),
        Some("parallel") => (Section::Parallel, "held parallel throughout"),
        _ => (Section::Square, "held square to the path"),
    };
    let lit = ParamRef::Literal;
    let window = [lit(20.0), lit(75.0)];
    let laws = [
        (
            "turned a right angle over the window",
            SweepLaw { twist: lit(90.0), extent: window, ..Default::default() },
        ),
        (
            "scaled to a third over the window",
            SweepLaw {
                taper: fieldform_scene::Taper::Scale(lit(0.34)),
                extent: window,
                ..Default::default()
            },
        ),
        ("neither: the section as drawn", SweepLaw { extent: window, ..Default::default() }),
    ];
    println!("A 200 mm square swept along a cubic bending in two planes, over 20% to 75% of it,");
    println!("{held}.");
    header();
    for (name, law) in &laws {
        if section == Section::Parallel && name.starts_with("turned") {
            continue;
        }
        for tolerance in [0.25, 0.01] {
            let (joints, found) = steps(law, &section, (0.20, 0.75), tolerance);
            report(name, &format!("{tolerance:.2} mm"), joints, &found, tolerance == 0.25);
        }
    }
}

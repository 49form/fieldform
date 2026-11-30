// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
use super::*;
use crate::{tessellate, Cancel, FieldMesh, MeshTolerance, Progress, Sphere};

fn ball() -> Sphere {
    Sphere { centre: Point3::origin(), radius: 10.0 }
}

fn bounds() -> (Point3<f64>, Point3<f64>) {
    (Point3::new(-10.0, -10.0, -10.0), Point3::new(10.0, 10.0, 10.0))
}

const CHORD: f64 = 0.02;

fn meshed(field: &(dyn ScalarField + Sync), bounds: (Point3<f64>, Point3<f64>)) -> FieldMesh {
    let tolerance =
        MeshTolerance { chord_mm: CHORD, angle_deg: 20.0, max_edge_mm: 0.0, min_cell_mm: 0.1 };
    tessellate(field, bounds, &tolerance, true, false, &Cancel::new(), &Progress::default())
        .expect("not cancelled")
        .mesh
}

fn judged(field: &(dyn ScalarField + Sync), mesh: &FieldMesh) -> MeshJudgement {
    judge_mesh(field, bounds(), &mesh.positions, &mesh.triangles, CHORD)
}

/// The control: what the exporter makes of a ball passes every reading, and its volume is the
/// ball's to within what its distance allows.
#[test]
fn a_tessellated_ball_is_closed_outward_and_within_its_chord() {
    let mesh = meshed(&ball(), bounds());
    let j = judged(&ball(), &mesh);
    assert!(j.is_closed() && j.is_outward() && j.is_settled(), "{j:#?}");
    assert_eq!(j.shells, 1);
    assert!(j.hausdorff() <= CHORD, "{j:#?}");
    let exact = 4.0 / 3.0 * std::f64::consts::PI * 1000.0;
    assert!((j.volume_mm3 - exact).abs() <= j.volume_slack(), "{} against {exact}", j.volume_mm3);
}

/// Every triangle wound the other way: no edge disagrees with its neighbour, so only the shell's
/// volume and the field's gradient can tell -- and both do.
#[test]
fn a_ball_wound_the_wrong_way_reads_inside_out_though_every_edge_agrees() {
    let mut mesh = meshed(&ball(), bounds());
    for t in &mut mesh.triangles {
        t.swap(1, 2);
    }
    let j = judged(&ball(), &mesh);
    assert!(j.is_closed());
    assert_eq!(j.misoriented_edges, 0);
    assert_eq!(j.inward_shells, 1);
    assert_eq!(j.facing_in, j.facing_checked);
    assert!(j.volume_mm3 < 0.0);
}

/// One triangle flipped among thousands: its three edges disagree with their neighbours, and it
/// is the one triangle that faces in.
#[test]
fn one_flipped_triangle_is_three_misoriented_edges_and_one_facing_in() {
    let mut mesh = meshed(&ball(), bounds());
    mesh.triangles[0].swap(1, 2);
    let j = judged(&ball(), &mesh);
    assert_eq!(j.misoriented_edges, 3, "{j:#?}");
    assert_eq!(j.facing_in, 1, "{j:#?}");
    assert_eq!(j.inward_shells, 0);
}

/// A triangle taken out leaves its three edges with one triangle each.
#[test]
fn a_missing_triangle_is_a_tear_of_three_edges() {
    let mut mesh = meshed(&ball(), bounds());
    mesh.triangles.remove(0);
    let j = judged(&ball(), &mesh);
    assert_eq!(j.open_edges, 3);
    assert!(!j.is_closed());
}

/// A body the mesh left out has no triangles to be off the surface, so only the distance from
/// the field to the mesh can find it -- and it reads as far as the missing body is.
#[test]
fn a_body_left_out_of_the_mesh_is_found_from_the_field_side() {
    struct TwoBalls;
    impl ScalarField for TwoBalls {
        fn distance(&self, p: Point3<f64>) -> f64 {
            ((p - Point3::new(0.0, 0.0, 0.0)).norm() - 10.0)
                .min((p - Point3::new(40.0, 0.0, 0.0)).norm() - 5.0)
        }
    }
    let mesh = meshed(&ball(), bounds());
    let both = (Point3::new(-10.0, -10.0, -10.0), Point3::new(45.0, 10.0, 10.0));
    let j = judge_mesh(&TwoBalls, both, &mesh.positions, &mesh.triangles, CHORD);
    assert!(j.is_closed() && j.is_outward());
    assert!(j.off_surface.worst < 1.0, "the mesh is of the ball it has: {j:#?}");
    // The far side of the small ball is 45 from the origin, so 35 from the big one's surface.
    assert!((j.uncovered.worst - 35.0).abs() < 0.5, "{j:#?}");
}

/// Two tetrahedra touching at one corner have no open edge and are still not one closed
/// surface: the corner is two fans.
#[test]
fn two_solids_touching_at_a_corner_are_pinched_there() {
    let tetra = |o: Vector3<f64>, s: f64| {
        [Vector3::zeros(), Vector3::x() * s, Vector3::y() * s, Vector3::z() * s]
            .map(|v| Point3::from(o + v))
    };
    let mut positions: Vec<Point3<f64>> = tetra(Vector3::zeros(), 1.0).to_vec();
    // The second shares vertex 0 and points the other way.
    positions.extend(tetra(Vector3::zeros(), -1.0)[1..].iter());
    let faces = |o: u32, a: u32, b: u32, c: u32| [[o, b, a], [o, c, b], [o, a, c], [a, b, c]];
    let mut triangles = faces(0, 1, 2, 3).to_vec();
    triangles.extend(faces(0, 4, 5, 6).iter().map(|t| [t[0], t[2], t[1]]));
    let t = topology(&positions, &triangles);
    assert_eq!(t.open, 0);
    assert_eq!(t.overloaded, 0);
    assert_eq!(t.misoriented, 0);
    assert_eq!(t.pinched, 1);
    assert_eq!(t.shells, 1, "joined at the corner, so one piece by vertices");
}

/// A closed form, its box, and its volume on paper.
type Closed = (&'static str, Box<dyn ScalarField + Sync>, Vector3<f64>, f64);

fn closed_forms() -> Vec<Closed> {
    use std::f64::consts::PI;
    struct Sdf<F: Fn(Point3<f64>) -> f64 + Send + Sync>(F);
    impl<F: Fn(Point3<f64>) -> f64 + Send + Sync> ScalarField for Sdf<F> {
        fn distance(&self, p: Point3<f64>) -> f64 {
            (self.0)(p)
        }
    }
    let sphere = |c: Point3<f64>, r: f64| move |p: Point3<f64>| (p - c).norm() - r;
    let (ra, rb) = (sphere(Point3::new(-5.0, 0.0, 0.0), 10.0), sphere(Point3::new(5.0, 0.0, 0.0), 10.0));
    let half_box = Vector3::new(10.0, 15.0, 20.0);
    let (a, b, c, d) = (20.0, 30.0, 40.0, 3.0);
    let cuboid = move |p: Point3<f64>| {
        let q = p.coords.abs() - half_box;
        q.sup(&Vector3::zeros()).norm() + q.max().min(0.0)
    };
    vec![
        ("ball", Box::new(Sdf(sphere(Point3::origin(), 10.0))), Vector3::repeat(10.0), 4.0 / 3.0 * PI * 1000.0),
        ("box", Box::new(Sdf(cuboid)), half_box, a * b * c),
        (
            "box grown 3",
            Box::new(Sdf(move |p| cuboid(p) - d)),
            half_box.add_scalar(d),
            a * b * c + 2.0 * d * (a * b + b * c + c * a) + PI * d * d * (a + b + c) + 4.0 / 3.0 * PI * d.powi(3),
        ),
        ("lens", Box::new(Sdf(move |p| ra(p).max(rb(p)))), Vector3::new(5.0, 8.7, 8.7), PI * 50.0 * 100.0 / 12.0),
        (
            "bicylinder",
            Box::new(Sdf(|p: Point3<f64>| p.y.hypot(p.z).max(p.x.hypot(p.z)) - 10.0)),
            Vector3::repeat(10.0),
            16.0 * 1000.0 / 3.0,
        ),
        (
            "torus",
            Box::new(Sdf(|p: Point3<f64>| (p.x.hypot(p.y) - 30.0).hypot(p.z) - 5.0)),
            Vector3::new(35.0, 35.0, 5.0),
            2.0 * PI * PI * 30.0 * 25.0,
        ),
    ]
}

/// What the exporter makes of `field` at `detail`, shaped as it is by default and reduced as well
/// when asked, with its judgement and the chord it was asked to keep.
fn exported(
    field: &(dyn ScalarField + Sync),
    half: Vector3<f64>,
    detail: fieldform_scene::MeshDetail,
    improve: bool,
    reduce: bool,
) -> (MeshJudgement, f64) {
    let bounds = (Point3::from(-half), Point3::from(half));
    let tolerance = detail.tolerance(2.0 * half.max());
    let mesh = tessellate(field, bounds, &tolerance, improve, reduce, &Cancel::new(), &Progress::default())
        .expect("not cancelled")
        .mesh;
    (judge_mesh(field, bounds, &mesh.positions, &mesh.triangles, tolerance.chord_mm), tolerance.chord_mm)
}

/// **The gate on the mesher (backlog item 152): every closed form, at Coarse and Normal, shaped
/// and reduced, is one closed shell facing out, within three chords of its field both ways, with
/// its volume the closed form's to within what that distance allows.** The judge had unit tests
/// and two examples that print; nothing failed when a mesh got worse. The worst reading these
/// shapes give is 2.2 chords (the bicylinder's crossing at Normal), so three leaves room for a
/// tree that settles differently and none for a fault. `examples/mesh_export_judged.rs` prints the
/// table, Full among it.
#[test]
fn every_closed_form_exports_closed_outward_and_within_three_chords() {
    use fieldform_scene::MeshDetail;
    let mut faults = Vec::new();
    for (name, field, half, volume) in closed_forms() {
        for detail in [MeshDetail::Coarse, MeshDetail::Normal] {
            for (passes, reduce) in [("shaped", false), ("reduced", true)] {
                let (j, chord) = exported(field.as_ref(), half, detail, true, reduce);
                let at = format!("{name} at {} {passes}", detail.label());
                if !j.is_closed() || j.shells != 1 {
                    faults.push(format!(
                        "{at}: not one closed shell ({} open, {} overloaded, {} pinched, {} degenerate, {} shells)",
                        j.open_edges, j.overloaded_edges, j.pinched_vertices, j.degenerate, j.shells
                    ));
                }
                if !j.is_outward() {
                    faults.push(format!(
                        "{at}: not outward ({} misoriented, {} inward shells, {} facing in at {:?})",
                        j.misoriented_edges, j.inward_shells, j.facing_in, j.facing_in_at
                    ));
                }
                if !j.is_settled() || j.hausdorff() > 3.0 * chord {
                    faults.push(format!("{at}: {:.2} chords from its field", j.hausdorff() / chord));
                }
                if (j.volume_mm3 - volume).abs() > j.volume_slack() {
                    faults.push(format!(
                        "{at}: volume {:.4} against {volume:.4}, more than the {:.4} its distance allows",
                        j.volume_mm3,
                        j.volume_slack()
                    ));
                }
            }
        }
    }
    assert!(faults.is_empty(), "{}", faults.join("\n"));
}

/// **The slivers a coarse cell leaves are turned the right way out** (backlog item 149). Where a
/// coarse leaf meets finer ones the contouring's ring names the coarse cell twice and collapses to
/// one triangle whose corners it cannot choose; beside a coarse cell that triangle is tens of
/// chords long, and on a torus at Normal sixteen of them are wound inside out though every corner
/// sits on the surface. The shape pass's flip across the long edge mends each, and was refused
/// them for their length alone. The first half holds that the case is still made, so the second
/// still tests something: if the mesher stops making them, it is the first half that goes.
#[test]
fn the_slivers_a_coarse_cell_leaves_are_turned_the_right_way_out() {
    let (_, torus, half, _) = closed_forms().pop().expect("the torus is last");
    let (as_meshed, _) = exported(torus.as_ref(), half, fieldform_scene::MeshDetail::Normal, false, false);
    assert!(as_meshed.facing_in > 0, "the mesher no longer leaves a folded sliver here; this test's first half can go");
    let (shaped, _) = exported(torus.as_ref(), half, fieldform_scene::MeshDetail::Normal, true, false);
    assert_eq!(shaped.facing_in, 0, "facing in at {:?}", shaped.facing_in_at);
    assert!(shaped.is_closed() && shaped.is_outward());
}

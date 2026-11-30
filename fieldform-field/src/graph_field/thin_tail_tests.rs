// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! Tests of an inward draft's reading behind the edges it leaves, through the whole graph: the
//! two walls' edge where the draft has eaten a section between them (`thin_walls`).
    use super::*;
    use fieldform_scene::{Curve, CurveId, Document, Graph, Node, Outline, ParamRef, Sides, Sweep};
    use nalgebra::{Point3, Vector3};

    fn lit(v: f64) -> ParamRef {
        ParamRef::Literal(v)
    }

    /// A long thin tail to the left of a blunt head: flat walls closing at 6.9 degrees.
    fn kite() -> Vec<(f64, f64)> {
        vec![(-100.0, 0.0), (0.0, -6.0), (20.0, 0.0), (0.0, 6.0)]
    }

    /// A section like a wing's, two hundred long, its tail at the left: the upper wall leaves
    /// the tail flat and hollow, a cusp, and the lower one is bowed out all the way.
    fn cusped() -> Vec<(f64, f64)> {
        let n = 80;
        let upper = (0..=n).map(|k| {
            let t = k as f64 / n as f64;
            (-100.0 + 200.0 * t, 60.0 * t * t * (1.0 - t))
        });
        let lower = (1..n).rev().map(|k| {
            let t = k as f64 / n as f64;
            (-100.0 + 200.0 * t, -25.0 * t * (1.0 - t))
        });
        upper.chain(lower).collect()
    }

    /// Two blocks twenty square joined by a neck two thick and thirty long.
    fn necked() -> Vec<(f64, f64)> {
        vec![
            (-35.0, -10.0),
            (-15.0, -10.0),
            (-15.0, -1.0),
            (15.0, -1.0),
            (15.0, -10.0),
            (35.0, -10.0),
            (35.0, 10.0),
            (15.0, 10.0),
            (15.0, 1.0),
            (-15.0, 1.0),
            (-15.0, 10.0),
            (-35.0, 10.0),
        ]
    }

    /// A back with four teeth three wide and twelve long, three apart.
    fn combed() -> Vec<(f64, f64)> {
        let mut points = vec![(-2.0, -10.0), (26.0, -10.0), (26.0, 0.0)];
        for tooth in (0..4).rev() {
            let x = tooth as f64 * 6.0;
            points.extend([(x + 3.0, 0.0), (x + 3.0, 12.0), (x, 12.0), (x, 0.0)]);
        }
        points.push((-2.0, 0.0));
        points
    }

    fn extruded(outline: &[(f64, f64)], sweep: Sweep, height: f64, draft: f64, sides: Sides) -> GraphField {
        let mut doc = Document::new();
        let id = CurveId::new();
        let points = outline.iter().map(|&(x, y)| Point3::new(x, y, 0.0)).collect();
        doc.curves.insert(id, Curve::polyline(id, "section", points, true).expect("closed"));
        let mut graph = Graph::empty();
        graph.add(Node::Extrude {
            rims: Default::default(),
            outline: Outline::closed(id),
            sweep,
            start: lit(0.0),
            height: lit(height),
            draft: lit(draft),
            sides,
            corners: Default::default(),
        });
        GraphField::compile_graph(&doc, &graph, 1e-4).expect("compiles")
    }

    /// Points all about a section's box and through the solid's height, off every grid line.
    fn probes(lo: (f64, f64), hi: (f64, f64), z: (f64, f64)) -> Vec<Point3<f64>> {
        let mut out = Vec::new();
        let (nx, ny, nz) = (23, 13, 7);
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    let f = |n: usize, m: usize, from: f64, to: f64, jitter: f64| {
                        from + (to - from) * (n as f64 + 0.31 + jitter) / m as f64
                    };
                    out.push(Point3::new(
                        f(i, nx, lo.0, hi.0, 0.07 * k as f64),
                        f(j, ny, lo.1, hi.1, 0.05 * i as f64 % 0.4),
                        f(k, nz, z.0, z.1, 0.03 * j as f64),
                    ));
                }
            }
        }
        out
    }

    /// **Behind the edge a draft leaves of a flat-walled tail, the reading is the distance to
    /// that edge.** The kite's two long walls close at a half-angle whose sine is
    /// `6 / hypot(100, 6)`, so at a height where the draft has moved them in by `i` the tail
    /// ends `i / sine` short of where it was drawn, and the edge runs up the solid at that
    /// slope. The plain reading there is the distance to the walls' planes: a seventeenth of
    /// it.
    #[test]
    fn behind_a_drafted_tail_the_reading_is_the_distance_to_the_edge_it_leaves() {
        let draft: f64 = -2.0;
        let solid = extruded(&kite(), Sweep::Normal, 60.0, draft, Sides::One);
        let sine = 6.0 / 100.0f64.hypot(6.0);
        let run = draft.to_radians().tan().abs() / sine;
        for z in [10.0, 30.0, 50.0] {
            let tip = -100.0 + z * run;
            for behind in [0.5, 3.0, 12.0] {
                let read = solid.distance(Point3::new(tip - behind, 0.0, z));
                // The edge is the line x = -100 + z * run in the plane y = 0.
                let truth = behind / (1.0 + run * run).sqrt();
                assert!(
                    (read - truth).abs() < 1e-3 * truth.max(1.0),
                    "{behind} behind the edge at height {z}: {read} against {truth}"
                );
            }
        }
        // And along a line straight back from the edge it rises as a distance does.
        let (z, tip) = (30.0, -100.0 + 30.0 * run);
        let mut last = solid.distance(Point3::new(tip, 0.3, z));
        for k in 1..400 {
            let read = solid.distance(Point3::new(tip - k as f64 * 0.1, 0.3, z));
            assert!((read - last).abs() <= 0.15, "{last} then {read}, {} behind", k as f64 * 0.1);
            last = read;
        }
    }

    /// **And no reading claims more room than there is**, on a flat tail, a hollow one, a neck
    /// between two bodies and a comb, upright and leaning, drafted one side, half each way and
    /// two sides. Marched: from every point outside, no direction reaches the solid sooner
    /// than the point read.
    #[test]
    fn a_draft_that_eats_a_section_between_two_walls_never_overstates() {
        let leaning = || Sweep::Toward { xyz: [lit(0.4), lit(0.2), lit(1.0)] };
        let two = |height: f64, draft: f64| Sides::Two { height: lit(height), draft: lit(draft) };
        let shapes: [(&str, Vec<(f64, f64)>, f64, f64); 4] = [
            ("kite", kite(), 60.0, -2.0),
            ("cusped", cusped(), 60.0, -3.0),
            ("necked", necked(), 40.0, -4.0),
            ("combed", combed(), 20.0, -3.0),
        ];
        let mut raised = 0;
        for (what, outline, height, draft) in &shapes {
            let lo = outline.iter().fold((f64::MAX, f64::MAX), |a, p| (a.0.min(p.0), a.1.min(p.1)));
            let hi = outline.iter().fold((f64::MIN, f64::MIN), |a, p| (a.0.max(p.0), a.1.max(p.1)));
            let pad = 0.2 * (hi.0 - lo.0);
            for (how, sweep, sides, below) in [
                ("upright", Sweep::Normal, Sides::One, 0.0),
                ("leaning", leaning(), Sides::One, 0.0),
                ("half each way", Sweep::Normal, Sides::Symmetric, -0.5),
                ("two sides", leaning(), two(height * 0.5, *draft), -0.5),
            ] {
                let solid = extruded(outline, sweep, *height, *draft, sides);
                let points = probes(
                    (lo.0 - pad, lo.1 - pad),
                    (hi.0 + pad, hi.1 + pad),
                    (below * height - 4.0, height + 4.0),
                );
                let over = crate::overstatement(&solid, &points, &crate::probe_directions(), 0.05, 1.2);
                assert!(over < 1e-6, "{what}, {how}: claimed {over} mm more room than there was");
                assert!(points.iter().any(|p| solid.distance(*p) < 0.0), "{what}, {how}: nothing inside");
                raised += 1;
            }
        }
        assert_eq!(raised, 16);
    }

    /// **A hollow wall is still read against, short by what it bulges.** Behind the cusped
    /// tail the upper wall stands outside its own tangent further along, so the edge is read
    /// nearer than two flat walls would put it -- and several times further than the planes of
    /// the two walls are, which is what was read before.
    #[test]
    fn behind_a_hollow_tail_the_reading_is_most_of_the_way_to_the_edge() {
        let solid = extruded(&cusped(), Sweep::Normal, 60.0, -3.0, Sides::One);
        let direct = |p: Point3<f64>| {
            // The nearest of the solid, by a fine search of the points about `p`.
            let mut nearest = f64::MAX;
            let n = 60;
            for i in -n..=n {
                for j in -n..=n {
                    for k in -n..=n {
                        let d = Vector3::new(i as f64, j as f64, k as f64) * (12.0 / n as f64);
                        if d.norm() < nearest && solid.distance(p + d) <= 0.0 {
                            nearest = d.norm();
                        }
                    }
                }
            }
            nearest
        };
        // Halfway up, the draft has moved the walls in 1.57 mm, and the tail is gone for some
        // way forward of where it was drawn. Stand a little behind where it now ends.
        let z = 30.0;
        let mut x = -100.0;
        while solid.distance(Point3::new(x, 0.0, z)) > 0.0 {
            x += 0.05;
        }
        for behind in [2.0, 5.0] {
            let p = Point3::new(x - behind, 0.0, z);
            let (read, truth) = (solid.distance(p), direct(p));
            assert!(read <= truth + 0.3, "{behind} behind: {read} against {truth} found");
            assert!(read >= 0.6 * truth, "{behind} behind: only {read} of {truth}");
        }
    }

    /// **Inside the solid the pairs change nothing, and outside they only raise a reading.** They
    /// are read wherever the draft has moved a wall in, inside its drafted wall as well as out,
    /// because a pair's reach is above nought only outside the solid -- which is what lets them
    /// mend a bake that runs a tail on past its tip. So against the walked section, which reads
    /// the inside exactly, a reading at or below nought is the plain one to the bit, and none
    /// changes sign. Upright and leaning, on the flat tail and the hollow one.
    #[test]
    fn inside_the_solid_the_pairs_change_nothing() {
        let shapes = [(kite(), 60.0, -2.0), (cusped(), 60.0, -3.0)];
        let mut inside = 0;
        for (outline, height, draft) in shapes {
            let profile = crate::Profile::new(outline.iter().map(|&(x, y)| nalgebra::Point2::new(x, y)).collect())
                .expect("a closed section");
            let tangent = f64::to_radians(draft).tan();
            let deepest = (height * tangent).abs();
            let solid = |footprint: crate::Profile, direction: Option<Vector3<f64>>| -> Box<dyn ScalarField> {
                match direction {
                    None => Box::new(crate::Extrusion {
                        footprint: footprint.into(),
                        start: 0.0,
                        height,
                        depth: crate::Depth::One,
                        draft_tangent: tangent,
                        corners: Default::default(),
                        rims: Default::default(),
                    }),
                    Some(direction) => Box::new(crate::SkewExtrusion {
                        footprint: footprint.into(),
                        start: 0.0,
                        height,
                        depth: crate::Depth::One,
                        direction,
                        draft_tangent: tangent,
                        corners: Default::default(),
                        rims: Default::default(),
                    }),
                }
            };
            for direction in [None, Some(Vector3::new(0.4, 0.2, 1.0).normalize())] {
                let plain = solid(profile.clone(), direction);
                let thinned = solid(profile.clone().thinned(deepest, -tangent), direction);
                let lo = outline.iter().fold((f64::MAX, f64::MAX), |a, p| (a.0.min(p.0), a.1.min(p.1)));
                let hi = outline.iter().fold((f64::MIN, f64::MIN), |a, p| (a.0.max(p.0), a.1.max(p.1)));
                for p in probes((lo.0 - 5.0, lo.1 - 5.0), (hi.0 + 5.0, hi.1 + 5.0), (-4.0, height + 4.0)) {
                    let (was, is) = (plain.distance(p), thinned.distance(p));
                    if was <= 0.0 {
                        assert_eq!(is, was, "changed inside at {p:?}");
                        inside += 1;
                    } else {
                        assert!(is >= was, "lowered outside at {p:?}: {was} to {is}");
                    }
                }
            }
        }
        assert!(inside > 100, "only {inside} probes inside");
    }

    /// **Which blocks are read so is one reading**, for the compile, the shader's bake and the
    /// generator: an extrude of a closed profile whose draft moves a wall in and rounds its
    /// corners.
    #[test]
    fn only_a_rounded_inward_draft_is_read_against_its_walls_edges() {
        let doc = Document::new();
        let extrude = |draft: f64, sides: Sides, corners: fieldform_scene::Corners| Node::Extrude {
            rims: Default::default(),
            outline: Outline::closed(CurveId::new()),
            sweep: Sweep::Normal,
            start: lit(0.0),
            height: lit(40.0),
            draft: lit(draft),
            sides,
            corners,
        };
        let round = fieldform_scene::Corners::Round;
        let inset = |node: &Node| crate::extrude_thin_inset(&doc, node);
        let (deepest, slope) = inset(&extrude(-2.0, Sides::One, round)).expect("an inward draft");
        assert!((deepest - 40.0 * 2f64.to_radians().tan()).abs() < 1e-12 && (slope - 2f64.to_radians().tan()).abs() < 1e-12);
        let (half, _) = inset(&extrude(-2.0, Sides::Symmetric, round)).expect("an inward draft");
        assert!((half - 20.0 * 2f64.to_radians().tan()).abs() < 1e-12);
        assert!(inset(&extrude(0.0, Sides::One, round)).is_none(), "no draft");
        assert!(inset(&extrude(2.0, Sides::One, round)).is_none(), "an outward draft");
        assert!(inset(&extrude(-2.0, Sides::One, fieldform_scene::Corners::Sharp)).is_none(), "mitred corners");
        let two = Sides::Two { height: lit(10.0), draft: lit(-5.0) };
        let (second, steeper) = inset(&extrude(2.0, two, round)).expect("the second side moves in");
        assert!((second - 10.0 * 5f64.to_radians().tan()).abs() < 1e-12 && (steeper - 5f64.to_radians().tan()).abs() < 1e-12);
    }

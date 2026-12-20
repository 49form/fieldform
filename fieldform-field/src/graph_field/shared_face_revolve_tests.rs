// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! A joined mirror of a revolve that touches its plane, built as one revolve (backlog item 113).
    use super::*;
    use fieldform_scene::{
        AngleSides, BooleanOp, Curve, CurveId, Document, Frame, Graph, Node, Outline, ParamRef,
        RimEnds, Rims,
    };
    use nalgebra::Point3;

    fn lit(v: f64) -> ParamRef {
        ParamRef::Literal(v)
    }

    /// A 6 x 6 rectangle in the half-plane `y = 0`, `x > 0`, from 2 to 8 out and 0 to 6 up: its
    /// bottom edge lies on `z = 0`, so a mirror square to the axis there shares a face with it.
    fn rectangle(doc: &mut Document) -> CurveId {
        let id = CurveId::new();
        let points = vec![
            Point3::new(2.0, 0.0, 0.0),
            Point3::new(8.0, 0.0, 0.0),
            Point3::new(8.0, 0.0, 6.0),
            Point3::new(2.0, 0.0, 6.0),
        ];
        doc.curves.insert(id, Curve::polyline(id, "Profile".to_string(), points, true).unwrap());
        id
    }

    /// The rectangle revolved about the world's Z, mirrored in the plane through the origin square
    /// to `normal` -- with its original (`joined`), or as its reflection beside it under a union,
    /// which is the reference: the same body, built the way that buries the face.
    fn mirrored(
        profile: CurveId,
        angle: ParamRef,
        sides: AngleSides,
        rims: Rims,
        normal: [f64; 3],
        joined: bool,
    ) -> Graph {
        let mut graph = Graph::empty();
        let revolve = graph.add(Node::Revolve {
            outline: Outline::closed(profile),
            frame: Frame::default(),
            angle,
            sides,
            rims,
        });
        let frame = Frame::At { origin: [lit(0.0); 3], axis: normal.map(lit) };
        if joined {
            graph.add(Node::Mirror { input: revolve.into(), frame, join: true });
        } else {
            let reflection = graph.add(Node::Mirror { input: revolve.into(), frame, join: false });
            graph.add(Node::Boolean {
                op: BooleanOp::Union,
                inputs: vec![revolve.into(), reflection.into()],
            });
        }
        graph
    }

    fn field(doc: &Document, graph: &Graph) -> GraphField {
        GraphField::compile_graph(doc, graph, 1e-4).expect("compiles")
    }

    /// The merged revolve `graph` was rewritten to.
    fn merged_node(doc: &Document, graph: &Graph) -> Node {
        let (_, rewritten) = crate::with_shared_faces_merged(doc, graph).expect("it merges");
        let roots = rewritten.roots();
        assert_eq!(roots.len(), 1, "one body, the half it reflected removed");
        rewritten.node(roots[0]).expect("the body").clone()
    }

    /// The merge and the union it replaces are one body: the same side of the surface everywhere,
    /// and outside, where a union is exact, the same reading. Points nearer `y = 0` than `seam`
    /// are not held, for a rim the merge takes away there on purpose.
    fn same_body(doc: &Document, merged: &Graph, union: &Graph, exact_outside: bool, seam: f64) {
        assert!(crate::with_shared_faces_merged(doc, union).is_none(), "the reference does not merge");
        let (one, two) = (field(doc, merged), field(doc, union));
        let mut checked = 0;
        for xi in -9..=9 {
            for yi in -9..=9 {
                for zi in -8..=8 {
                    let q = Point3::new(xi as f64 * 1.1 + 0.13, yi as f64 * 1.1 + 0.07, zi as f64 * 1.05 + 0.11);
                    if q.y.abs() < seam {
                        continue;
                    }
                    let (a, b) = (one.distance(q), two.distance(q));
                    if b > 1e-6 {
                        assert!(a > 0.0, "at {q:?}: empty in the union ({b}), solid merged ({a})");
                        if exact_outside {
                            assert!((a - b).abs() < 1e-6, "at {q:?}: merged {a}, union {b}");
                        }
                    } else if b < -1e-6 {
                        assert!(a < 0.0, "at {q:?}: solid in the union ({b}), not merged ({a})");
                    }
                    checked += 1;
                }
            }
        }
        assert!(checked > 5000);
    }

    /// **A wedge mirrored in the half-plane it starts from reads its true depth there** (backlog
    /// item 113, a revolve's form of it).
    ///
    /// The defect, measured: the union buries the two start caps, and 3 mm deep at the plane the
    /// field read nought. Built as one revolve turned as far back as it turns on, the plane is
    /// inside the material and the depth is the section's.
    #[test]
    fn a_wedge_mirrored_in_its_starting_plane_reads_its_true_depth_there() {
        let mut doc = Document::new();
        let profile = rectangle(&mut doc);
        let inside = Point3::new(5.0, 0.0, 3.0);
        let union = mirrored(profile, lit(90.0), AngleSides::One, Rims::hard(), [0.0, 1.0, 0.0], false);
        let before = field(&doc, &union).distance(inside);
        assert!(before.abs() < 1e-6, "the defect, as measured: the union read {before} at the plane");
        let merged = mirrored(profile, lit(90.0), AngleSides::One, Rims::hard(), [0.0, 1.0, 0.0], true);
        let after = field(&doc, &merged).distance(inside);
        assert!((after + 3.0).abs() < 1e-6, "merged, 3 mm deep at the plane read {after}");
        same_body(&doc, &merged, &union, true, 0.0);
    }

    /// **Mirrored in the half-plane it ends at, the wedge is one turned twice as far**, and the
    /// same body as the union; and the wedge reads its depth where the end caps were.
    #[test]
    fn a_wedge_mirrored_in_its_ending_plane_is_one_wedge_turned_twice_as_far() {
        let mut doc = Document::new();
        let profile = rectangle(&mut doc);
        let merged = mirrored(profile, lit(90.0), AngleSides::One, Rims::hard(), [1.0, 0.0, 0.0], true);
        let Node::Revolve { angle, sides, .. } = merged_node(&doc, &merged) else { panic!("a revolve") };
        assert_eq!((angle, sides), (lit(180.0), AngleSides::One));
        let d = field(&doc, &merged).distance(Point3::new(0.0, 5.0, 3.0));
        assert!((d + 3.0).abs() < 1e-6, "3 mm deep where the end caps met: read {d}");
        let union = mirrored(profile, lit(90.0), AngleSides::One, Rims::hard(), [1.0, 0.0, 0.0], false);
        same_body(&doc, &merged, &union, true, 0.0);
    }

    /// **A plane through the middle of a wedge merges too**: the halves overlap, the union of
    /// them is one wedge, and its caps are read where they really are.
    #[test]
    fn a_plane_through_a_wedge_merges_the_overlap_into_one_wedge() {
        let mut doc = Document::new();
        let profile = rectangle(&mut doc);
        let merged = mirrored(profile, lit(120.0), AngleSides::One, Rims::hard(), [1.0, 0.0, 0.0], true);
        let Node::Revolve { angle, sides, .. } = merged_node(&doc, &merged) else { panic!("a revolve") };
        assert_eq!((angle, sides), (lit(180.0), AngleSides::One));
        let union = mirrored(profile, lit(120.0), AngleSides::One, Rims::hard(), [1.0, 0.0, 0.0], false);
        same_body(&doc, &merged, &union, true, 0.0);
    }

    /// **A wedge whose reflection closes the circle is the whole revolve**, which has no caps at
    /// all, and a wedge whose reflection stands apart from it is left as the union it is.
    #[test]
    fn a_wedge_that_closes_the_circle_is_whole_and_one_apart_is_left_alone() {
        let mut doc = Document::new();
        let profile = rectangle(&mut doc);
        let merged = mirrored(profile, lit(270.0), AngleSides::One, Rims::hard(), [0.0, 1.0, 0.0], true);
        let Node::Revolve { angle, .. } = merged_node(&doc, &merged) else { panic!("a revolve") };
        assert_eq!(angle, lit(360.0));
        let union = mirrored(profile, lit(270.0), AngleSides::One, Rims::hard(), [0.0, 1.0, 0.0], false);
        same_body(&doc, &merged, &union, true, 0.0);
        // The plane through 135 degrees reflects the quarter from 0 to 90 onto 180 to 270.
        let apart = mirrored(
            profile,
            lit(90.0),
            AngleSides::One,
            Rims::hard(),
            [std::f64::consts::FRAC_1_SQRT_2, std::f64::consts::FRAC_1_SQRT_2, 0.0],
            true,
        );
        assert!(crate::with_shared_faces_merged(&doc, &apart).is_none(), "no shared face, no rewrite");
    }

    /// **A driven angle merges where the answer cannot depend on it, and only there.** Mirrored
    /// in the half-plane it starts from, the wedge is turned the same angle back, whatever the
    /// angle; mirrored where it ends, the joined angle would have to be worked out from a value an
    /// edit changes without regenerating the shader, so it stays a union.
    #[test]
    fn a_driven_angle_merges_only_in_the_plane_it_starts_from() {
        let mut doc = Document::new();
        let profile = rectangle(&mut doc);
        let turn = ParamRef::Named(doc.add_parameter("turn", 90.0));
        let merged = mirrored(profile, turn, AngleSides::One, Rims::hard(), [0.0, 1.0, 0.0], true);
        let Node::Revolve { angle, sides, .. } = merged_node(&doc, &merged) else { panic!("a revolve") };
        assert_eq!((angle, sides), (turn, AngleSides::Two { angle: turn }));
        let d = field(&doc, &merged).distance(Point3::new(5.0, 0.0, 3.0));
        assert!((d + 3.0).abs() < 1e-6, "3 mm deep at the plane: read {d}");
        let at_the_end = mirrored(profile, turn, AngleSides::One, Rims::hard(), [1.0, 0.0, 0.0], true);
        assert!(crate::with_shared_faces_merged(&doc, &at_the_end).is_none(), "worked out from a value");
    }

    /// **The cap on the plane loses its rim and the other is rounded at both ends of the merge**,
    /// the rule an extrude's merge keeps: a rim on the far cap alone is a rim on both of the
    /// merged wedge's caps, one on the cap the plane holds is no rim at all.
    ///
    /// **The seam is the one place the two differ, on purpose.** The union of halves rounded on the
    /// cap they share has a groove round that cap, 0.23 mm deep 0.3 mm from the inner corner; the
    /// merge has none, because a mirror asked to join its halves is asked not to leave one.
    #[test]
    fn a_rounded_wedge_keeps_the_rim_of_the_cap_off_the_plane() {
        let mut doc = Document::new();
        let profile = rectangle(&mut doc);
        let rounded = |at| Rims { radius: lit(1.0), at, ..Rims::hard() };
        for (at, kept) in [(RimEnds::End, true), (RimEnds::Start, false), (RimEnds::Both, true)] {
            let merged = mirrored(profile, lit(90.0), AngleSides::One, rounded(at), [0.0, 1.0, 0.0], true);
            let Node::Revolve { rims, .. } = merged_node(&doc, &merged) else { panic!("a revolve") };
            let want = if kept { rounded(RimEnds::Both) } else { Rims::hard() };
            assert_eq!(rims, want, "a rim at {at:?}");
            let union = mirrored(profile, lit(90.0), AngleSides::One, rounded(at), [0.0, 1.0, 0.0], false);
            // A rim on the cap the plane holds rounds a groove into the union along the seam, which
            // is what a mirror asked to join takes away; elsewhere the two are one body.
            same_body(&doc, &merged, &union, false, 1.5);
        }
    }

    /// **A section touching a plane square to the axis is merged with its reflection**, as an
    /// extrude's section is, for a whole revolve and a wedge alike: the face on the plane read
    /// nought 3 mm deep in the union and reads the section's depth merged.
    #[test]
    fn a_revolve_mirrored_square_to_its_axis_reads_its_true_depth_at_the_plane() {
        let mut doc = Document::new();
        let profile = rectangle(&mut doc);
        for (angle, inside) in [
            (360.0, Point3::new(5.0, 0.0, 0.0)),
            (90.0, Point3::new(5.0 * 0.5_f64.sqrt(), 5.0 * 0.5_f64.sqrt(), 0.0)),
        ] {
            let union = mirrored(profile, lit(angle), AngleSides::One, Rims::hard(), [0.0, 0.0, 1.0], false);
            let before = field(&doc, &union).distance(inside);
            assert!(before.abs() < 1e-6, "{angle} degrees: the union read {before} at the plane");
            let merged = mirrored(profile, lit(angle), AngleSides::One, Rims::hard(), [0.0, 0.0, 1.0], true);
            assert!(matches!(merged_node(&doc, &merged), Node::Revolve { .. }));
            let after = field(&doc, &merged).distance(inside);
            assert!((after + 3.0).abs() < 1e-6, "{angle} degrees: merged, read {after}");
            same_body(&doc, &merged, &union, true, 0.0);
        }
    }

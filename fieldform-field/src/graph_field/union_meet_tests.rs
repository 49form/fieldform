// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! A union whose operands meet is a bound, not a distance (backlog item 113, option 3).
    use super::*;
    use crate::{Extent, Normalization, ScalarField};
    use fieldform_scene::{
        BooleanOp, Continuity, Document, Fillet, Graph, Node, NodeId, ParamRef, PatternKind,
    };
    use nalgebra::Point3;

    fn lit(v: f64) -> ParamRef {
        ParamRef::Literal(v)
    }

    /// A 10 mm cube whose least x is `x`, centred on the x axis.
    fn cube(graph: &mut Graph, x: f64) -> NodeId {
        graph.add(Node::Cuboid {
            edge: Default::default(),
            centre: fieldform_scene::Place::At([lit(x + 5.0), lit(0.0), lit(0.0)]),
            size: [lit(10.0); 3],
            turn: fieldform_scene::no_turn(),
        })
    }

    /// Two cubes along x, the second starting `gap` past the first's far face (a negative gap
    /// overlaps them), joined by `join`.
    fn pair(gap: f64, join: impl FnOnce(&mut Graph, NodeId, NodeId) -> NodeId) -> (Graph, NodeId) {
        let mut graph = Graph::empty();
        let a = cube(&mut graph, 0.0);
        let b = cube(&mut graph, 10.0 + gap);
        let joined = join(&mut graph, a, b);
        (graph, joined)
    }

    fn boolean(op: BooleanOp) -> impl FnOnce(&mut Graph, NodeId, NodeId) -> NodeId {
        move |graph, a, b| graph.add(Node::Boolean { op, inputs: vec![a.into(), b.into()] })
    }

    /// What the panel's walk says and what the compiler says, which must agree.
    fn claims(doc: &Document, graph: &Graph, id: NodeId) -> (bool, Normalization) {
        let walk = crate::carries_true_distance(doc, graph, id);
        let compiled = GraphField::compile_graph(doc, graph, 1e-4).expect("compiles");
        let normalization = compiled.normalization();
        assert_eq!(
            walk,
            normalization == Normalization::Distance,
            "the walk and the compiler part: walk {walk}, compiled {normalization:?}",
        );
        (walk, normalization)
    }

    /// The case itself: two cubes sharing a face read nought at that face, 5 mm inside the solid.
    #[test]
    fn a_union_of_cubes_sharing_a_face_reads_nought_inside_and_is_called_a_bound() {
        let doc = Document::new();
        let (graph, union) = pair(0.0, boolean(BooleanOp::Union));
        let field = GraphField::compile_graph(&doc, &graph, 1e-4).expect("compiles");
        let buried = field.distance(Point3::new(10.0, 0.0, 0.0));
        assert!(buried.abs() < 1e-9, "the shared face is buried: {buried}, 5 mm from every wall");
        assert_eq!(claims(&doc, &graph, union), (false, Normalization::LowerBound));
    }

    /// A gap proves the operands apart, and a union of solids apart is exact inside and out.
    /// Overlapping ones meet, as touching ones do.
    #[test]
    fn a_union_proved_apart_keeps_its_exact_claim_and_one_overlapping_gives_it_up() {
        let doc = Document::new();
        let (apart, union) = pair(1.0, boolean(BooleanOp::Union));
        assert_eq!(claims(&doc, &apart, union), (true, Normalization::Distance));
        let (overlapping, union) = pair(-3.0, boolean(BooleanOp::Union));
        assert_eq!(claims(&doc, &overlapping, union), (false, Normalization::LowerBound));
    }

    /// An intersection or a difference reads the nearer of two boundaries with `max`, and no face
    /// is buried by it, so meeting operands leave their claim alone.
    #[test]
    fn an_intersection_or_a_difference_of_operands_that_meet_keeps_its_claim() {
        let doc = Document::new();
        for op in [BooleanOp::Intersection, BooleanOp::Difference] {
            let (graph, id) = pair(-3.0, boolean(op));
            assert_eq!(claims(&doc, &graph, id), (true, Normalization::Distance), "{op:?}");
        }
    }

    /// A blend of radius nought is a hard union, and answers as the boolean does.
    #[test]
    fn a_hard_blend_union_answers_as_a_boolean_union_does() {
        let doc = Document::new();
        let hard = |graph: &mut Graph, a: NodeId, b: NodeId| {
            graph.add(Node::Blend {
                op: BooleanOp::Union,
                inputs: vec![a.into(), b.into()],
                fillet: Fillet { radius: lit(0.0), continuity: Continuity::G1, second: None },
            })
        };
        let (graph, id) = pair(0.0, hard);
        assert_eq!(claims(&doc, &graph, id), (false, Normalization::LowerBound));
        let (graph, id) = pair(1.0, hard);
        assert_eq!(claims(&doc, &graph, id), (true, Normalization::Distance));
    }

    /// What the rule is for: a fillet against a union whose operands meet is named, so the panel
    /// marks it `≈ approximate` where its radius is typed. Against a union proved apart it is not.
    #[test]
    fn a_fillet_against_a_union_that_meets_is_listed_approximate() {
        let doc = Document::new();
        for (gap, listed) in [(0.0, true), (1.0, false)] {
            let (mut graph, union) = pair(gap, boolean(BooleanOp::Union));
            let ball = graph.add(Node::Sphere {
                centre: fieldform_scene::Place::At([lit(10.0), lit(0.0), lit(8.0)]),
                radius: lit(5.0),
            });
            let blend = graph.add(Node::Blend {
                op: BooleanOp::Union,
                inputs: vec![union.into(), ball.into()],
                fillet: Fillet { radius: lit(2.0), continuity: Continuity::G1, second: None },
            });
            assert_eq!(
                crate::approximate_blends(&doc, &graph).contains(&blend),
                listed,
                "a gap of {gap} mm",
            );
        }
    }

    /// A hard pattern is a union of copies: a row stepped by the body's own width shares a face
    /// between each pair, and one stepped wider does not.
    #[test]
    fn a_row_of_copies_that_touch_is_a_bound_and_one_spaced_apart_is_not() {
        let doc = Document::new();
        for (step, exact) in [(10.0, false), (12.0, true)] {
            let mut graph = Graph::empty();
            let body = cube(&mut graph, 0.0);
            let row = graph.add(Node::Pattern {
                options: Default::default(),
                input: body.into(),
                count: lit(3.0),
                kind: PatternKind::Linear { step: [lit(step), lit(0.0), lit(0.0)] },
                join: true,
                fillet: Fillet::hard(),
            });
            let (walk, _) = claims(&doc, &graph, row);
            assert_eq!(walk, exact, "a step of {step} mm");
        }
    }

    /// A part's bodies are folded by a union of their own, and the part's field says what that
    /// union is: two bodies that share a face are a bound, two apart a distance.
    #[test]
    fn a_part_of_two_bodies_that_meet_says_it_is_a_bound() {
        let doc = Document::new();
        for (gap, expected) in [(0.0, Normalization::LowerBound), (1.0, Normalization::Distance)] {
            let mut graph = Graph::empty();
            cube(&mut graph, 0.0);
            cube(&mut graph, 10.0 + gap);
            assert_eq!(graph.roots().len(), 2, "two bodies, no block joining them");
            let field = GraphField::compile_graph(&doc, &graph, 1e-4).expect("compiles");
            assert_eq!(field.normalization(), expected, "a gap of {gap} mm");
        }
    }

    #[test]
    fn boxes_meet_when_they_touch_and_not_across_a_gap() {
        let at = |lo: [f64; 3], hi: [f64; 3]| Extent::Bounded {
            lo: Point3::from(lo),
            hi: Point3::from(hi),
        };
        let unit = at([0.0; 3], [1.0; 3]);
        let meet = |list: Vec<Extent>| super::resolve::boxes_may_meet(list);
        assert!(meet(vec![unit, at([1.0, 0.0, 0.0], [2.0, 1.0, 1.0])]), "a shared face");
        assert!(meet(vec![unit, at([1.0, 1.0, 1.0], [2.0, 2.0, 2.0])]), "a shared corner");
        assert!(!meet(vec![unit, at([1.001, 0.0, 0.0], [2.0, 1.0, 1.0])]), "a gap along x");
        assert!(!meet(vec![unit, at([0.0, 0.0, 1.5], [1.0, 1.0, 2.0])]), "a gap along z alone");
        // Sorted along x, the far box is reached past one that ends early.
        assert!(meet(vec![
            at([0.0, 0.0, 0.0], [10.0, 1.0, 1.0]),
            at([2.0, 5.0, 0.0], [3.0, 6.0, 1.0]),
            at([9.0, 0.0, 0.0], [11.0, 1.0, 1.0]),
        ]));
        assert!(!meet(vec![Extent::Unbounded]), "one solid alone meets nothing");
        assert!(meet(vec![Extent::Unbounded, unit]), "an unbounded solid proves no gap");
        assert!(!meet(vec![Extent::Empty, unit, Extent::Empty]), "nothing meets nothing");
        assert!(
            meet(vec![unit, at([f64::NAN, 5.0, 5.0], [6.0, 6.0, 6.0])]),
            "a box that is not a number proves nothing apart",
        );
    }

    /// The buried face is inside the solid, so outside it a union that meets still reads its
    /// distance, and a box guard keeps it. A union that meets is the only thing the two answers
    /// differ on.
    #[test]
    fn a_union_that_meets_is_still_a_distance_outside_its_solid() {
        let doc = Document::new();
        let (graph, union) = pair(0.0, boolean(BooleanOp::Union));
        assert!(!crate::carries_true_distance(&doc, &graph, union));
        assert!(crate::carries_true_distance_outside(&doc, &graph, union));
        let field = GraphField::compile_graph(&doc, &graph, 1e-4).expect("compiles");
        // Outside, every reading is the distance to the nearer cube, which is the union's.
        for p in [[10.0, 0.0, 8.0], [-3.0, 0.0, 0.0], [23.0, 4.0, 0.0], [10.0, 9.0, 9.0]] {
            let p: Point3<f64> = Point3::from(p);
            let nearest = [0.0_f64, 10.0]
                .iter()
                .map(|x0| {
                    let q = Point3::new(p.x.clamp(*x0, x0 + 10.0), p.y.clamp(-5.0, 5.0), p.z.clamp(-5.0, 5.0));
                    (p - q).norm()
                })
                .fold(f64::INFINITY, f64::min);
            assert!((field.distance(p) - nearest).abs() < 1e-9, "at {p:?}");
        }
    }

    /// Which sentence a fillet's note says. A union that meets buries a face, wherever it is in
    /// what the operand is made of; a sphere does not, and neither does a union proved apart.
    #[test]
    fn a_buried_face_is_named_wherever_it_lies_below() {
        let doc = Document::new();
        let (mut graph, union) = pair(0.0, boolean(BooleanOp::Union));
        let moved = graph.add(Node::Offset { input: union.into(), distance: lit(1.0) });
        assert!(crate::buries_a_face(&doc, &graph, union));
        assert!(crate::buries_a_face(&doc, &graph, moved), "under an offset as well");
        let (apart, union) = pair(1.0, boolean(BooleanOp::Union));
        assert!(!crate::buries_a_face(&doc, &apart, union));
        // A rounding join fills the face it would have buried.
        let rounded = |graph: &mut Graph, a: NodeId, b: NodeId| {
            graph.add(Node::Blend {
                op: BooleanOp::Union,
                inputs: vec![a.into(), b.into()],
                fillet: Fillet { radius: lit(1.0), continuity: Continuity::G1, second: None },
            })
        };
        let (graph, blend) = pair(0.0, rounded);
        assert!(!crate::buries_a_face(&doc, &graph, blend));
        assert!(!crate::union_operands_meet(&doc, &graph, blend));
    }

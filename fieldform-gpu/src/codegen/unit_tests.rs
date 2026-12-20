// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! A part cut into units: what the cut is, that each unit's text is its own, and that the least
//! of the units' fields is the part's.

use super::*;
use fieldform_scene::{Curve, CurveId, Document, LoftSmooth, Outline, ParamRef, Place};
use nalgebra::Point3;

fn lit(v: f64) -> ParamRef {
    ParamRef::Literal(v)
}

/// A document and a graph to add bodies to, each stamped as it is made so the fold's order is
/// the order they were added in.
struct Part {
    doc: Document,
    graph: Graph,
    made: u64,
}

impl Part {
    fn new() -> Self {
        Self { doc: Document::new(), graph: Graph::empty(), made: 0 }
    }

    fn stamp(&mut self, id: NodeId) -> NodeId {
        self.made += 1;
        self.doc.created.insert(id, 1_700_000_000_000_000 + self.made);
        id
    }

    fn square(&mut self, at: Point3<f64>, half: f64, z: f64) -> CurveId {
        let id = CurveId::new();
        let points = [[-half, -half], [half, -half], [half, half], [-half, half]]
            .iter()
            .map(|o| Point3::new(at.x + o[0], at.y + o[1], at.z + z))
            .collect();
        self.doc.curves.insert(id, Curve::polyline(id, "a square", points, true).expect("a polyline"));
        id
    }

    /// A square below and a smaller one above, joined: a heavy body.
    fn loft(&mut self, x: f64, top: f64) -> NodeId {
        let at = Point3::new(x, 0.0, 0.0);
        let (below, above) = (self.square(at, 4.0, -5.0), self.square(at, top, 5.0));
        let id = self.graph.add(Node::Loft {
            rims: Default::default(),
            sections: vec![Outline::closed(below), Outline::closed(above)],
            spine: None,
            smooth: LoftSmooth::G1,
        });
        self.stamp(id)
    }

    /// A ball: a light body, and four side by side a run.
    fn ball(&mut self, x: f64) -> NodeId {
        let id = self.graph.add(Node::Sphere { centre: Place::At([lit(x), lit(30.0), lit(0.0)]), radius: lit(5.0) });
        self.stamp(id)
    }

    /// A torus: a light body that is no ball, so it ends a run of them.
    fn ring(&mut self, x: f64) -> NodeId {
        let id = self.graph.add(Node::Torus {
            centre: Place::At([lit(x), lit(-30.0), lit(0.0)]),
            major_radius: lit(6.0),
            minor_radius: lit(1.5),
            turn: fieldform_scene::no_turn(),
        });
        self.stamp(id)
    }

    fn units(&self) -> Vec<Unit> {
        units_of(&self.doc, &self.graph)
    }
}

/// **A part with nothing to do side by side is one unit, and its program is the part's one
/// shader to the byte.** Light bodies only, or one heavy body among a few light ones: the cut
/// leaves these alone, which is most documents.
#[test]
fn a_part_with_nothing_to_do_side_by_side_is_one_unit_and_its_one_shader() {
    let mut light = Part::new();
    for k in 0..3 {
        light.ball(k as f64 * 20.0);
        light.ring(k as f64 * 20.0);
    }
    let mut one_heavy = Part::new();
    one_heavy.ball(0.0);
    one_heavy.loft(20.0, 2.0);
    one_heavy.ring(40.0);
    for part in [&light, &one_heavy] {
        let units = part.units();
        assert_eq!(units.len(), 1, "one unit");
        assert_eq!(units[0].bodies, part.doc.folded_bodies(&part.graph), "every body, in the fold's order");
        let programs = generate_units(&part.doc, &part.graph, &[]).expect("generates");
        let whole = generate(&part.doc, &part.graph).expect("generates");
        assert_eq!(programs.len(), 1);
        assert_eq!(programs[0].program.source, whole.source, "the part's own shader");
    }
}

/// **A heavy body is a unit of its own and the light ones between two are gathered**, each unit
/// a stretch of the fold and the units in order the fold in order.
#[test]
fn heavy_bodies_are_units_of_their_own_and_the_light_ones_between_are_gathered() {
    let mut part = Part::new();
    let a = part.ball(0.0);
    let first = part.loft(20.0, 2.0);
    let b = part.ring(40.0);
    let c = part.ball(60.0);
    let second = part.loft(80.0, 2.5);
    let d = part.ring(100.0);
    let units = part.units();
    let bodies: Vec<Vec<NodeId>> = units.iter().map(|unit| unit.bodies.clone()).collect();
    assert_eq!(bodies, vec![vec![a], vec![first], vec![b, c], vec![second], vec![d]]);
    let in_order: Vec<NodeId> = bodies.into_iter().flatten().collect();
    assert_eq!(in_order, part.doc.folded_bodies(&part.graph), "the units in order are the fold in order");
    assert!(units[1].estimate_s > units[0].estimate_s, "a loft is weighed above a ball");
}

/// **Alike bodies side by side are one item however many there are**: a run is one walk, weighed
/// as one of its members, so twelve balls beside two lofts are one gathering and not twelve.
#[test]
fn a_run_of_alike_bodies_is_weighed_as_one() {
    let mut part = Part::new();
    part.loft(0.0, 2.0);
    let balls: Vec<NodeId> = (0..12).map(|k| part.ball(20.0 + k as f64 * 12.0)).collect();
    part.loft(200.0, 2.5);
    let units = part.units();
    assert_eq!(units.len(), 3, "a loft, the balls, a loft");
    assert_eq!(units[1].bodies, balls);
    assert!(units[1].estimate_s < PROGRAM_S + 0.1, "twelve balls in one walk weigh what one does");
}

/// **A part with a surface marked critical is one unit.** A fillet anywhere in it tapers toward
/// that surface, which every program of the part would have to read.
#[test]
fn a_part_with_a_critical_surface_is_one_unit() {
    let mut part = Part::new();
    let first = part.loft(0.0, 2.0);
    part.loft(20.0, 2.5);
    part.loft(40.0, 3.0);
    assert_eq!(part.units().len(), 3);
    assert!(part.graph.mark_critical(fieldform_scene::Critical::new(first)));
    assert_eq!(part.units().len(), 1);
}

/// **A unit's text is the unit's.** It is the text the generator gives its bodies as a part of
/// their own, so nothing in it counts from the start of the part it is cut from; and a body
/// added to the part, which goes last in the fold, leaves every unit before it byte for byte.
/// With the control that must show no difference: the same part generated twice.
#[test]
fn a_units_text_is_the_text_of_its_bodies_alone_and_a_body_added_changes_no_other() {
    let mut part = Part::new();
    let lofts: Vec<NodeId> = (0..3).map(|k| part.loft(k as f64 * 20.0, 2.0 + 0.3 * k as f64)).collect();
    let before = generate_units(&part.doc, &part.graph, &[]).expect("generates");
    assert_eq!(before.len(), 3);
    let again = generate_units(&part.doc, &part.graph, &[]).expect("generates");
    for (a, b) in before.iter().zip(&again) {
        assert_eq!(a.program.source, b.program.source, "the same part generated twice is the same text");
    }
    for (unit, loft) in before.iter().zip(&lofts) {
        let alone = part.graph.subtree(*loft).expect("the loft is in the part");
        let as_a_part = generate(&part.doc, &alone).expect("generates");
        assert_eq!(unit.program.source, as_a_part.source, "a unit's text is its body's as a part of its own");
        assert_eq!(unit.program.params.len(), as_a_part.params.len(), "and its slots are counted from its own start");
    }

    part.loft(60.0, 3.2);
    part.ball(80.0);
    let after = generate_units(&part.doc, &part.graph, &[]).expect("generates");
    assert_eq!(after.len(), 5, "the loft added and the ball after it are units more");
    for (was, is) in before.iter().zip(&after) {
        assert_eq!(was.unit.bodies, is.unit.bodies);
        assert_eq!(was.program.source, is.program.source, "a body added leaves the units before it as they were");
    }
}

/// **The least of the units' fields is the part's field.** Read on the processor, where the
/// part's field is the kernel's own: at points through and about the bodies, the least of every
/// unit's reading is the part's reading, to the bit, since a least is exact and a unit's graph
/// is its bodies' and nothing else.
#[test]
fn the_least_of_the_units_fields_is_the_parts_field() {
    use fieldform_field::{GraphField, ScalarField};

    let mut part = Part::new();
    part.ball(0.0);
    part.loft(0.0, 2.0);
    part.ring(12.0);
    part.ball(12.0);
    part.loft(12.0, 2.5);
    part.loft(24.0, 3.0);
    let units = part.units();
    assert!(units.len() >= 4, "cut into several");
    let whole = GraphField::compile_graph(&part.doc, &part.graph, 1e-3).expect("the part compiles");
    let fields: Vec<GraphField> = units
        .iter()
        .map(|unit| GraphField::compile_graph(&part.doc, &unit_graph(&part.graph, unit), 1e-3).expect("a unit compiles"))
        .collect();
    let mut inside = 0;
    for i in 0..9 {
        for j in 0..9 {
            for k in 0..7 {
                let p = Point3::new(-8.0 + i as f64 * 5.1, -36.0 + j as f64 * 9.3, -7.0 + k as f64 * 2.3);
                let least = fields.iter().map(|field| field.distance(p)).fold(f64::INFINITY, f64::min);
                assert_eq!(least.to_bits(), whole.distance(p).to_bits(), "at {p:?}");
                inside += usize::from(least < 0.0);
            }
        }
    }
    assert!(inside > 10, "some of the points are inside a body: {inside}");
}

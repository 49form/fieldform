// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! **A shelled ring that reads its join is drawn where its field is, outside and in the hollow**
//! (backlog item 223). Six bars about an axis, rounded into each other, with a wall stood in
//! them by a shell and the top cut off so the hollow shows. Outside the ring the shader marches
//! the distance to the join, which is the longer reading; the wall's inner face is a thickness
//! inside the ring, where the reading is the form it always was. Every hit, on the outer face
//! and on the inner, lies on the surface of the kernel's own field, which keeps the form.

use fieldform_field::{GraphField, ScalarField};
use fieldform_gpu::{generate, Camera, RenderError, Renderer};
use fieldform_scene::{BooleanOp, Continuity, Document, Fillet, Graph, Node, NodeId, ParamRef, PatternKind, Place};
use nalgebra::{Point3, Vector3};

const SIZE: u32 = 320;
const WALL: f64 = 1.0;

fn slab(graph: &mut Graph, centre: [f64; 3], size: [f64; 3]) -> NodeId {
    let lit = ParamRef::Literal;
    graph.add(Node::Cuboid {
        edge: Default::default(),
        centre: Place::At(centre.map(lit)),
        size: size.map(lit),
        turn: fieldform_scene::no_turn(),
    })
}

/// Six bars about the Z axis, rounded into each other.
fn ring(graph: &mut Graph) -> NodeId {
    let lit = ParamRef::Literal;
    let bar = slab(graph, [20.0, 0.0, 0.0], [40.0, 12.0, 30.0]);
    graph.add(Node::Pattern {
        options: Default::default(),
        input: bar.into(),
        count: lit(6.0),
        kind: PatternKind::Radial { frame: Default::default() },
        join: true,
        fillet: Fillet { radius: lit(3.0), continuity: Continuity::G1, second: None },
    })
}

/// The ring, and the open cup made of it: the ring's node and the graph.
fn cup() -> (Graph, NodeId) {
    let mut graph = Graph::empty();
    let ring = ring(&mut graph);
    let walled = graph.add(Node::Shell { input: ring.into(), thickness: ParamRef::Literal(WALL) });
    // The top taken off, so the hollow is seen into.
    let lid = slab(&mut graph, [0.0, 0.0, 40.0], [200.0, 200.0, 62.0]);
    graph.add(Node::Boolean { op: BooleanOp::Difference, inputs: vec![walled.into(), lid.into()] });
    (graph, ring)
}

#[test]
fn a_shelled_ring_is_drawn_where_its_field_is() {
    let doc = Document::new();
    let (graph, ring) = cup();
    let layout = fieldform_field::PatternLayout::of(&doc, &graph, ring).expect("a layout");
    assert!(
        fieldform_field::pattern_reads_its_join(&doc, &graph, ring, &layout, 3.0),
        "the premise: under the shell, the ring reads its join"
    );
    let field = GraphField::compile_graph(&doc, &graph, 1e-3).expect("compiles");
    // The ring alone, which says how deep in it a hit is.
    let mut alone = Graph::empty();
    self::ring(&mut alone);
    let ring_alone = GraphField::compile_graph(&doc, &alone, 1e-3).expect("compiles");

    let program = generate(&doc, &graph).expect("generates");
    let renderer = match pollster::block_on(Renderer::new(&program, &[], &[], &[], 32, 1.0)) {
        Ok(renderer) => renderer,
        // No adapter: nothing to say about a shader that cannot run.
        Err(RenderError::NoAdapter) => return,
        Err(e) => panic!("the renderer would not build: {e}"),
    };
    let values: Vec<f32> = program
        .params
        .iter()
        .map(|p| match p {
            ParamRef::Literal(v) => *v as f32,
            _ => unreachable!("literals only"),
        })
        .collect();
    renderer.set_params(&values);

    let (mut outer, mut inner, mut worst) = (0usize, 0usize, 0.0f64);
    // Down into the hollow, and from the side and below, where only the outer face shows.
    for eye in [Point3::new(40.0, 30.0, 120.0), Point3::new(110.0, 60.0, -40.0)] {
        let camera = Camera::looking_at(eye, Point3::origin(), Vector3::z(), (Point3::origin(), 50.0), 40.0, 1.0);
        let hits = renderer.render(&camera, SIZE, SIZE, 8192).expect("renders");
        for (i, hit) in hits.iter().enumerate().filter(|(_, hit)| hit.is_hit()) {
            let (px, py) = ((i as u32 % SIZE) as f64 + 0.5, (i as u32 / SIZE) as f64 + 0.5);
            let u = (px / f64::from(SIZE) * 2.0 - 1.0) * camera.half_height * camera.aspect;
            let v = (1.0 - py / f64::from(SIZE) * 2.0) * camera.half_height;
            let at = camera.eye + (camera.forward + camera.right * u + camera.up * v).normalize() * hit.depth;
            let reading = field.distance(at);
            worst = worst.max(reading.abs());
            assert!(reading.abs() < 0.03, "the hit at {at:?} reads {reading} mm");
            // A wall's thickness inside the ring is the inner face; at the ring's own, the outer.
            let depth = ring_alone.distance(at);
            if depth < -0.5 * WALL {
                inner += 1;
            } else if depth.abs() < 0.1 {
                outer += 1;
            }
        }
    }
    assert!(outer > 15_000, "the outer face fills much of the pictures: {outer} hits, the worst {worst} mm off");
    assert!(inner > 4_000, "and the hollow is seen into: {inner} hits on the inner face");
}

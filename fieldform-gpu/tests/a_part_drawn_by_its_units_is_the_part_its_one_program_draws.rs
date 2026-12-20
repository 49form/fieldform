// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! A part cut into units is drawn by a program a unit into one set of targets, a pixel keeping
//! the nearest hit (`render_units`). What that leaves has to be what the part's one program
//! leaves: the same surface at every pixel, owned by the same body, with the same normal.
//!
//! The bodies here stand in front of one another from where the camera is, which is the case
//! the union is taken in: a body drawn by a later program has to take the pixels it is nearer
//! at from an earlier one, and leave the rest. And a unit left out leaves its bodies out and
//! nothing else, their numbers still theirs, which is how a part is drawn while it opens.

use std::io::Write;

use fieldform_gpu::{generate, render_units, unit_graph, Camera, DrawnUnit, Hit, RenderError, Renderer, Unit};
use fieldform_scene::{BooleanOp, Continuity, Document, Ends, Fillet, Graph, Node, NodeId, ParamRef, Place};
use nalgebra::Point3;

const WIDTH: u32 = 320;
const HEIGHT: u32 = 200;
const BUDGET: u32 = 1024;

fn lit(v: f64) -> ParamRef {
    ParamRef::Literal(v)
}

fn at(x: f64, y: f64, z: f64) -> Place {
    Place::At([lit(x), lit(y), lit(z)])
}

/// Six bodies close enough to hide parts of one another: balls, a ring, a block, a bar, and a
/// ball blended with a bar, which is a body of more than one block.
fn part() -> (Document, Graph, Vec<NodeId>) {
    let mut doc = Document::new();
    let mut graph = Graph::empty();
    let mut bodies = Vec::new();
    let mut add = |graph: &mut Graph, doc: &mut Document, node: Node| {
        let id = graph.add(node);
        doc.created.insert(id, 1_700_000_000_000_000 + bodies.len() as u64 + 1);
        bodies.push(id);
    };
    add(&mut graph, &mut doc, Node::Sphere { centre: at(0.0, 0.0, 0.0), radius: lit(9.0) });
    add(
        &mut graph,
        &mut doc,
        Node::Torus { centre: at(6.0, 4.0, 3.0), major_radius: lit(11.0), minor_radius: lit(2.5), turn: fieldform_scene::no_turn() },
    );
    add(
        &mut graph,
        &mut doc,
        Node::Cuboid { edge: Default::default(), centre: at(-8.0, 6.0, -4.0), size: [lit(10.0), lit(8.0), lit(14.0)], turn: fieldform_scene::no_turn() },
    );
    add(
        &mut graph,
        &mut doc,
        Node::Capsule { ends: Ends::between(at(-14.0, -10.0, -6.0), at(14.0, -6.0, 8.0)), start_radius: lit(3.0), end_radius: lit(2.0) },
    );
    add(&mut graph, &mut doc, Node::Sphere { centre: at(10.0, -8.0, 6.0), radius: lit(6.0) });
    let ball = graph.add(Node::Sphere { centre: at(-4.0, -4.0, 10.0), radius: lit(5.0) });
    let bar = graph.add(Node::Capsule {
        ends: Ends::between(at(-4.0, -4.0, 10.0), at(8.0, 8.0, 14.0)),
        start_radius: lit(2.0),
        end_radius: lit(2.0),
    });
    add(
        &mut graph,
        &mut doc,
        Node::Blend {
            op: BooleanOp::Union,
            inputs: vec![ball.into(), bar.into()],
            fillet: Fillet { radius: lit(2.0), continuity: Continuity::G1, second: None },
        },
    );
    (doc, graph, bodies)
}

fn renderer_on(device: &wgpu::Device, queue: &wgpu::Queue, doc: &Document, graph: &Graph) -> Renderer {
    let program = generate(doc, graph).expect("the graph generates");
    let renderer = Renderer::with_device(device.clone(), queue.clone(), &program, &[], &[], &[]).expect("the renderer builds");
    let values: Vec<f32> = program.params.iter().map(|p| if let ParamRef::Literal(v) = p { *v as f32 } else { 0.0 }).collect();
    renderer.set_params(&values);
    renderer
}

/// How far two readings of one frame stand apart: pixels both hit, and of those how many differ
/// in depth by more than a thousandth, in owner, and in normal by more than two degrees; and how
/// many hit in one and not in the other.
fn apart(a: &[Hit], b: &[Hit]) -> (usize, usize, usize, usize, usize) {
    let (mut both, mut depth, mut owner, mut normal, mut one) = (0, 0, 0, 0, 0);
    for (p, q) in a.iter().zip(b) {
        match (p.depth >= 0.0, q.depth >= 0.0) {
            (true, true) => {
                both += 1;
                depth += usize::from((p.depth - q.depth).abs() > 1e-3 * p.depth.max(1.0));
                owner += usize::from(p.body != q.body);
                normal += usize::from(p.normal.dot(&q.normal) < (2.0f64).to_radians().cos());
            }
            (false, false) => {}
            _ => one += 1,
        }
    }
    (both, depth, owner, normal, one)
}

#[test]
fn a_part_drawn_by_its_units_is_the_part_its_one_program_draws() {
    let (doc, graph, bodies) = part();
    let program = generate(&doc, &graph).expect("the part generates");
    let whole = match pollster::block_on(Renderer::new(&program, &[], &[], &[], 32, 1.0)) {
        Ok(r) => r,
        Err(RenderError::NoAdapter) => {
            let _ = writeln!(
                std::io::stderr(),
                "SKIPPED a_part_drawn_by_its_units_is_the_part_its_one_program_draws: no GPU adapter on \
                 this machine, so a part's units were not drawn"
            );
            return;
        }
        Err(e) => panic!("the renderer would not start on an adapter that exists: {e}"),
    };
    let values: Vec<f32> = program.params.iter().map(|p| if let ParamRef::Literal(v) = p { *v as f32 } else { 0.0 }).collect();
    whole.set_params(&values);
    let (device, queue) = (whole.device().clone(), whole.queue().clone());

    let bounds = (Point3::new(-22.0, -18.0, -14.0), Point3::new(22.0, 18.0, 18.0));
    let camera = Camera::framing(bounds, f64::from(WIDTH) / f64::from(HEIGHT));
    let as_one = whole.render(&camera, WIDTH, HEIGHT, BUDGET).expect("the part reads back");
    let hits = as_one.iter().filter(|hit| hit.depth >= 0.0).count();
    assert!(hits > 3000, "the part fills some of the frame: {hits} pixels");
    let seen: std::collections::HashSet<u32> = as_one.iter().filter(|hit| hit.depth >= 0.0).map(|hit| hit.body).collect();
    assert_eq!(seen.len(), bodies.len(), "every body is seen from here, some in front of others");

    // Two cuts: a body a unit, and the fold in three stretches of two, one of them with no box
    // of its own, which marches the whole frame.
    let cuts: [Vec<Vec<NodeId>>; 2] = [
        bodies.iter().map(|body| vec![*body]).collect(),
        bodies.chunks(2).map(<[NodeId]>::to_vec).collect(),
    ];
    for (which, cut) in cuts.iter().enumerate() {
        let made: Vec<(Renderer, u32, Option<(Point3<f64>, Point3<f64>)>)> = cut
            .iter()
            .enumerate()
            .map(|(k, members)| {
                let own = unit_graph(&graph, &Unit { bodies: members.clone(), estimate_s: 0.0 });
                let boxed = match fieldform_field::part_extent(&doc, &own) {
                    fieldform_field::Extent::Bounded { lo, hi } if !(which == 1 && k == 1) => Some((lo, hi)),
                    _ => None,
                };
                (renderer_on(&device, &queue, &doc, &own), members.len() as u32, boxed)
            })
            .collect();
        let units: Vec<DrawnUnit> = made
            .iter()
            .scan(0, |first, (renderer, bodies, bounds)| {
                let first_body = *first;
                *first += *bodies;
                Some(DrawnUnit { renderer, first_body, bodies: *bodies, bounds: *bounds })
            })
            .collect();
        let as_units = render_units(&units, &camera, WIDTH, HEIGHT, BUDGET).expect("the units read back");
        let (both, depth, owner, normal, one) = apart(&as_one, &as_units);
        assert!(both * 100 >= hits * 99, "cut {which}: {both} of {hits} pixels hit both ways");
        // The same surface, to within what two marches toward it differ by: a pixel on a
        // silhouette, where one ray stops in the surface's shell and the other passes it, and
        // one on the line where two bodies meet, which either may own.
        assert!(depth * 500 <= both, "cut {which}: {depth} of {both} depths apart");
        assert!(owner * 500 <= both, "cut {which}: {owner} of {both} owners apart");
        assert!(normal * 100 <= both, "cut {which}: {normal} of {both} normals apart");
        assert!(one * 100 <= both, "cut {which}: {one} pixels hit one way and not the other");

        // A unit left out leaves its bodies out and nothing else, the rest numbered as they
        // were: each unit says where its own bodies begin among the part's.
        let without_first = &units[1..];
        let left = render_units(without_first, &camera, WIDTH, HEIGHT, BUDGET).expect("the rest read back");
        let gone = units[0].bodies;
        let kept: usize = left.iter().filter(|hit| hit.depth >= 0.0).count();
        assert!(kept > 0 && kept < hits, "cut {which}: the rest are drawn and the first is not");
        for (k, hit) in left.iter().enumerate() {
            if hit.depth >= 0.0 {
                let numbered = hit.body;
                assert!(numbered >= gone, "cut {which}: pixel {k} is owned by a body of the unit left out");
                assert!((numbered as usize) < bodies.len(), "cut {which}: pixel {k} names a body the part has");
                if as_one[k].depth >= 0.0 && as_one[k].body >= gone {
                    assert!(
                        (hit.depth - as_one[k].depth).abs() <= 1e-3 * hit.depth.max(1.0) || numbered != as_one[k].body,
                        "cut {which}: pixel {k} of a body still drawn has moved"
                    );
                }
            }
        }
    }
}

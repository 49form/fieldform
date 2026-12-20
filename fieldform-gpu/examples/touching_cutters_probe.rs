// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! Whether two cutters that touch leave a membrane across the hole they cut (backlog item 189).
//!
//! A 30 mm block less two 5 x 10 mm bars through it along z that share the face x = 0. Inside the
//! hole the difference reads `max(a, -c1, -c2)`, which is nought on the shared face: a sheet of
//! nought with the field rising on both sides. Rays are marched down through the hole by the CPU
//! copy of the shader's march, at many tilts across the sheet, and a hit within the hole's walls
//! is a membrane. Then the part is meshed, uniformly and as an export tessellates it, and a
//! triangle whose middle is inside the hole's walls is a membrane too. One cutter cutting the
//! same hole is the control: it has no shared face, and should show nothing in either.
use fieldform_field::{GraphField, ScalarField};
use fieldform_gpu::cpu_march::{march, Arm, Hop, V3};
use fieldform_scene::{BooleanOp, Document, Graph, Node, NodeId, ParamRef, Place};
use nalgebra::Point3;

fn cuboid(graph: &mut Graph, centre: [f64; 3], size: [f64; 3]) -> NodeId {
    graph.add(Node::Cuboid {
        edge: Default::default(),
        centre: Place::At(centre.map(ParamRef::Literal)),
        size: size.map(ParamRef::Literal),
        turn: fieldform_scene::no_turn(),
    })
}

fn main() {
    let doc = Document::new();
    for (name, touching) in [("two touching cutters", true), ("one cutter of the same hole", false)] {
        let mut graph = Graph::empty();
        let block = cuboid(&mut graph, [0.0; 3], [30.0; 3]);
        let cutters: Vec<NodeId> = if touching {
            vec![
                cuboid(&mut graph, [-2.5, 0.0, 0.0], [5.0, 10.0, 40.0]),
                cuboid(&mut graph, [2.5, 0.0, 0.0], [5.0, 10.0, 40.0]),
            ]
        } else {
            vec![cuboid(&mut graph, [0.0, 0.0, 0.0], [10.0, 10.0, 40.0])]
        };
        let inputs = std::iter::once(block).chain(cutters).map(Into::into).collect();
        graph.add(Node::Boolean { op: BooleanOp::Difference, inputs });
        let field = GraphField::compile_graph(&doc, &graph, 1e-4).expect("compiles");
        println!("{name}: field at the shared face's middle (0, 0, 0) = {:.6}", field.distance(Point3::origin()));
        // The mesher counts a reading of nought as inside, so a grid node on the shared face is
        // a sign change against its neighbours. A triangle with its middle inside the hole's walls
        // is a membrane.
        let in_hole = |m: &fieldform_field::FieldMesh| {
            m.triangles
                .iter()
                .filter(|tri| {
                    let c = tri.iter().fold(Point3::origin(), |s: Point3<f64>, &i| s + m.positions[i as usize].coords / 3.0);
                    c.x.abs() < 4.5 && c.y.abs() < 4.5 && c.z.abs() < 14.5
                })
                .count()
        };
        for resolution in [32usize, 33, 64] {
            let m = fieldform_field::mesh_field(&field, (Point3::new(-16.0, -16.0, -16.0), Point3::new(16.0, 16.0, 16.0)), resolution);
            println!("  uniform mesh at {resolution}: {} triangles, {} in the hole", m.triangles.len(), in_hole(&m));
        }
        for (chord, min_cell) in [(0.05, 0.25), (0.01, 0.1)] {
            let tol = fieldform_field::MeshTolerance { chord_mm: chord, angle_deg: 15.0, max_edge_mm: 0.0, min_cell_mm: min_cell };
            let t = fieldform_field::tessellate(
                &field,
                (Point3::new(-15.0, -15.0, -15.0), Point3::new(15.0, 15.0, 15.0)),
                &tol,
                false,
                false,
                &fieldform_field::Cancel::new(),
                &fieldform_field::Progress::new(),
            )
            .expect("not cancelled");
            println!("  tessellated at chord {chord}, cell {min_cell}: {} triangles, {} in the hole", t.mesh.triangles.len(), in_hole(&t.mesh));
        }
        let f32_field = |p: V3| field.distance(Point3::new(f64::from(p.x), f64::from(p.y), f64::from(p.z))) as f32;
        for epsilon in [1e-4f32, 1e-3, 1e-2] {
            for settles in [false, true] {
                let arm = Arm { field: &f32_field, grid: None, relax: 1.4, hop: Hop::Vouched, settles, exact: None };
                let (mut rays, mut membranes, mut walls, mut through) = (0, 0, 0, 0);
                let mut worst = None;
                // From 60 mm above, aimed at points on the far side of x = 0 low in the hole, so
                // every ray crosses the shared face inside the block.
                for i in 0..41 {
                    for j in 0..21 {
                        let x0 = -4.9 + 9.8 * f64::from(i) / 40.0;
                        let y = -4.5 + 9.0 * f64::from(j) / 20.0;
                        let origin = V3::new(x0 as f32, y as f32, 60.0);
                        let target = V3::new((-x0 * 0.9) as f32, y as f32, -10.0);
                        let dir = (target - origin).normalize();
                        let o = march(&arm, origin, dir, 0.0, 200.0, epsilon, 4096, false);
                        rays += 1;
                        match o.hit {
                            None => through += 1,
                            Some(t) => {
                                let p = origin + dir * t;
                                // Inside the hole's walls there is nothing to hit, at any height.
                                let on_wall = p.x.abs() > 4.9 || p.y.abs() > 4.9;
                                if on_wall {
                                    walls += 1;
                                } else {
                                    membranes += 1;
                                    worst.get_or_insert((x0, y, p));
                                }
                            }
                        }
                    }
                }
                println!(
                    "  epsilon {epsilon:.0e}, settles {settles:5}: {rays} rays, {membranes} membrane hits, \
                     {walls} on a wall, {through} through{}",
                    worst.map_or(String::new(), |(x0, y, p)| format!("; first membrane from x0 {x0:.3}, y {y:.3} at {p:?}"))
                );
            }
        }
    }
}

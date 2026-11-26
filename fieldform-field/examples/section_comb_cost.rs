// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! What a curvature comb on a section's outline costs to trace, on bodies from simple to dense.
//!
//! The application traces again whenever the document moves -- every frame of a drag on a number
//! the body reads -- so this is the figure that says whether that is affordable. Each body is cut
//! through its middle by a plane square to Z, compiled at the tolerance the application uses
//! (a millionth of the body's diagonal), and traced at the teeth a new comb gets and at four times
//! that. The time is the trace alone, the median of five; the compile is reported apart, since the
//! application keeps compiled leaves between traces.
//!
//! ```text
//! cargo run -p fieldform-field --example section_comb_cost
//! ```

use fieldform_field::{section_outline, CutPlane, GraphField};
use fieldform_scene::{
    BooleanOp, CellMap, Continuity, Document, Fillet, Graph, LatticeCell, LatticePhase, Node, ParamRef, Place,
};
use nalgebra::{Point3, Vector3};
use std::time::Instant;

fn lit(v: f64) -> ParamRef {
    ParamRef::Literal(v)
}

fn rounded_box() -> Graph {
    let mut g = Graph::empty();
    g.add(Node::Cuboid {
        centre: Place::At([lit(0.0); 3]),
        size: [lit(44.0); 3],
        turn: fieldform_scene::no_turn(),
        edge: Fillet { radius: lit(12.0), continuity: Continuity::G2, second: None },
    });
    g
}

fn blended() -> Graph {
    let mut g = Graph::empty();
    let s = g.add(Node::Sphere { centre: Place::At([lit(12.0), lit(0.0), lit(0.0)]), radius: lit(18.0) });
    let c = g.add(Node::Cuboid {
        centre: Place::At([lit(-10.0), lit(0.0), lit(0.0)]),
        size: [lit(40.0), lit(30.0), lit(30.0)],
        turn: fieldform_scene::no_turn(),
        edge: Default::default(),
    });
    g.add(Node::Blend {
        op: BooleanOp::Union,
        inputs: vec![s.into(), c.into()],
        fillet: Fillet { radius: lit(6.0), continuity: Continuity::G2, second: None },
    });
    g
}

fn gyroid_block() -> Graph {
    let mut g = Graph::empty();
    let cube = g.add(Node::Cuboid {
        centre: Place::At([lit(0.0); 3]),
        size: [lit(100.0); 3],
        turn: fieldform_scene::no_turn(),
        edge: Default::default(),
    });
    let lattice = g.add(Node::Lattice {
        frame: fieldform_scene::Frame::default(),
        cell: LatticeCell::Gyroid,
        map: CellMap::Rectangular { cell: lit(20.0) },
        phase: LatticePhase::sheet(lit(2.0)),
    });
    g.add(Node::Boolean { op: BooleanOp::Intersection, inputs: vec![cube.into(), lattice.into()] });
    g
}

fn main() {
    let doc = Document::new();
    println!(
        "  {:<28} {:>9} {:>6} {:>6} {:>8} {:>8} {:>7} {:>10}",
        "body", "compile", "teeth", "loops", "samples", "crease", "sharp", "trace"
    );
    for (name, graph) in [("G2 rounded box 44/12", rounded_box()), ("G2 blend, ball and box", blended()), ("gyroid in a 100 mm box", gyroid_block())] {
        let root = graph.roots()[0];
        let (lo, hi) = fieldform_field::graph_extent(&doc, &graph, root).as_box().expect("bounded");
        let started = Instant::now();
        let field = GraphField::compile_graph(&doc, &graph, ((hi - lo).norm() * 1e-6).max(1e-7)).expect("compiles");
        let compile = started.elapsed().as_secs_f64() * 1e3;
        let plane = CutPlane { origin: Point3::new(0.0, 0.0, 0.3), normal: Vector3::z() };
        for teeth in [96u32, 384] {
            let mut times = Vec::new();
            let mut runs = Vec::new();
            for _ in 0..5 {
                let t = Instant::now();
                runs = section_outline(&field, plane, (lo, hi), teeth);
                times.push(t.elapsed().as_secs_f64() * 1e3);
            }
            times.sort_by(f64::total_cmp);
            let samples: usize = runs.iter().map(|r| r.samples.len()).sum();
            let crease = runs.iter().flat_map(|r| &r.samples).filter(|p| p.curvature.is_none()).count();
            let sharp = fieldform_scene::read_outline_comb(&runs, 1.0, false).joints.len();
            println!(
                "  {name:<28} {compile:>7.1}ms {teeth:>6} {:>6} {samples:>8} {crease:>8} {sharp:>7} {:>8.1}ms",
                runs.len(),
                times[2]
            );
        }
    }
}

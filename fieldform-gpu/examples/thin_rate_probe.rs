// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! How fast a drafted wing's field changes about its trailing edge, against the same wing
//! undrafted: whether reading the edge its walls leave keeps the field moving no faster than a
//! distance does.
//!
//! `cargo run --release -p fieldform-gpu --example thin_rate_probe -- <document.fform>`
//!
//! For the blended wing `blend_step_probe` reads: the part's blend and revolve are taken out and
//! the wing compiled alone, drafted as it stands and with its draft at nought. 400,000 points
//! behind and about the trailing edge, each read against one a quarter of a millimetre off in a
//! random direction; the rate is how far the reading moved over how far the point did.
//!
//! | 2026-11-28 | median | 99.9 % | worst | over 1.05 |
//! |---|---|---|---|---|
//! | undrafted | 0.446 | 0.995 | 1.000 | 0 |
//! | drafted, its reach found by bracketing | 0.331 | 1.220 | 15.8 | 1331 |
//! | drafted, its reach the odd iterates | 0.309 | 1.107 | 1.43 | 863 |
//!
//! The bracketed reach jumped between iterates; what is left is the four nodes' mixture, where
//! neighbours name pairs that read differently (`thin_walls` in `fieldform-field` says more).

use fieldform_field::{GraphField, ScalarField};
use fieldform_scene::{Graph, Node, NodeId, ParamRef};
use nalgebra::{Point3, Vector3};

fn of(graph: &Graph, what: &dyn Fn(&Node) -> bool) -> NodeId {
    graph.nodes().find(|(_, n)| what(n)).map(|(id, _)| id).expect("the document has one")
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (doc, _archive) = fieldform_io::open(std::path::Path::new(&args[1])).expect("the document opens");
    let (_, part) = doc.parts.iter().next().expect("a part");
    let graph = part.graph.clone();
    let mut wing = graph.clone();
    wing.remove(of(&wing, &|n| matches!(n, Node::Blend { .. })));
    wing.remove(of(&wing, &|n| matches!(n, Node::Revolve { .. })));
    let extrude = of(&wing, &|n| matches!(n, Node::Extrude { .. }));
    let mut flat = wing.clone();
    if let Some(Node::Extrude { draft, .. }) = flat.node_mut(extrude) {
        *draft = ParamRef::Literal(0.0);
    }
    for (what, graph) in [("drafted", &wing), ("undrafted", &flat)] {
        let field = GraphField::compile_graph(&doc, graph, 0.05).expect("compiles");
        let mut rates = Vec::new();
        let mut worst = (0.0f64, Point3::origin());
        let mut seed = 12345u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 11) as f64) / ((1u64 << 53) as f64)
        };
        for _ in 0..400_000 {
            let y = 60.0 + 380.0 * next();
            let x = -150.0 - y * 0.98 + 80.0 * (next() - 0.6);
            let z = -15.0 + 30.0 * next();
            let a = Point3::new(x, y, z);
            let d = Vector3::new(next() - 0.5, next() - 0.5, next() - 0.5);
            let Some(d) = d.try_normalize(1e-9) else { continue };
            let b = a + d * 0.25;
            let (fa, fb) = (field.distance(a), field.distance(b));
            if fa <= 0.0 && fb <= 0.0 {
                continue;
            }
            let rate = (fa - fb).abs() / 0.25;
            if rate > worst.0 {
                worst = (rate, a);
            }
            rates.push(rate);
        }
        rates.sort_by(f64::total_cmp);
        let at = |q: f64| rates[((rates.len() - 1) as f64 * q) as usize];
        println!(
            "{what}: {} pairs, rate median {:.3}, 99.9% {:.3}, worst {:.3} at {:.1?}; over 1.05: {}",
            rates.len(),
            at(0.5),
            at(0.999),
            worst.0,
            worst.1.coords.as_slice(),
            rates.iter().filter(|r| **r > 1.05).count()
        );
    }
}

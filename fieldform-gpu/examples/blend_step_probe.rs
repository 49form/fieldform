// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! Where a blended wing's trailing edge stands beside the wing's own, station by station.
//!
//! `cargo run --release -p fieldform-gpu --example blend_step_probe -- <document.fform>`
//!
//! For a document that blends a revolve with a mirrored, twisted, drafted extrude. Read from the
//! kernel's own field, nothing drawn: the part, the wing by itself and the fuselage by itself are
//! each compiled, and at stations out along the span the aftmost point of each is found.
//!
//! **What it was written to find** (2026-11-28): a step on a wing's trailing edge where a G2 blend
//! of reach 36.5 mm to a fuselage ends. An aerofoil 250 mm in chord, extruded 460 mm along a line
//! swept 45 degrees and drafted one degree inward. The step is in the field and is the draft's:
//!
//! | span | fuselage off the wing's edge | part's edge aft of the wing's, drafted | undrafted | drafted, read against its walls' edge |
//! |---|---|---|---|---|
//! | 72 mm | 5 mm | 15.6 mm | 12.8 mm | 13.4 mm |
//! | 80 | 13 | 8.5 | 4.3 | 4.18 |
//! | 84 | 18 | 7.9 | 2.3 | 3.10 |
//! | 88 | 22 | 6.5 | 1.0 | 1.12 |
//! | 92 | 26 | 4.2 | 0.3 | 1.31 |
//! | 96 | 30 | 0.6 | 0.05 | 0.20 |
//! | 100 | 35 | 0.02 | 0.00 | 0.02 |
//!
//! Undrafted the fillet's last sliver fades out. Drafted it holds 4 to 8 mm of ledge out to 26 mm
//! from the fuselage and is gone 4 mm of span later. The cause is the second table, what the
//! wing's own field reads at points straight behind its edge:
//!
//! | behind the edge by | drafted, span 100 | drafted, span 200 | undrafted | read against the walls' edge, 100 / 200 |
//! |---|---|---|---|---|
//! | 1 mm | 0.098 mm | 0.074 mm | 0.701 mm | 0.126 / 0.236 mm |
//! | 5 | 0.50 | 0.37 | 3.51 | 3.11 / 3.17 |
//! | 10 | 1.02 | 0.76 | 7.0 | 6.98 / 7.24 |
//! | 20 | 7.74 | 1.58 | 14.03 | 13.2 / 14.9 |
//! | 80 | 49.3 | 35.5 | 56.1 | 49.3 / 36.6 |
//!
//! The undrafted reading is the distance to the edge, the sine of the sweep a millimetre. The
//! drafted one is a seventh to a tenth of it for as far back as the undrafted section's tail
//! reaches, 12 mm at span 100 and 25 at 200: a drafted wall is the section's distance plus the
//! inset, and behind a tail the inset has eaten that is the distance to the planes of the two
//! faces, which meet at a thin angle, not to the edge they meet in. A blend mixes by the reading,
//! so where the wing reads a tenth of the distance the fillet reaches ten times as far.
//!
//! **The last column of each is the drafted wing read against the edge its two walls make**
//! (`ThinGrid` in `fieldform-field`), the same day. The ledge is the undrafted wing's to within a
//! millimetre from 80 mm of span out, and gone by the same place. The first millimetres behind
//! the edge still read short, an eighth of the distance at 1 mm: a pair counts only as far as the
//! nodes about a point name it, and where that was looked at, at span 300, three of the four
//! nodes about such a point named none. That is the millimetre of ledge left at 92 mm, where the
//! undrafted wing has a third of one.

use fieldform_field::{GraphField, ScalarField};
use fieldform_scene::{Document, Graph, Node, NodeId, ParamRef};
use nalgebra::Point3;

const TOLERANCE_MM: f64 = 0.05;

fn of(graph: &Graph, what: &dyn Fn(&Node) -> bool) -> NodeId {
    graph.nodes().find(|(_, n)| what(n)).map(|(id, _)| id).expect("the document has one")
}

/// The aftmost point of `field` at span `y`: the least x at which any z of the scan is inside,
/// and that z. `None` where the scan finds nothing.
fn aftmost(field: &GraphField, y: f64, around: f64) -> Option<(f64, f64)> {
    let mut best: Option<(f64, f64)> = None;
    let mut z = -8.0;
    while z <= 6.0 {
        let inside = |x: f64| field.distance(Point3::new(x, y, z)) < 0.0;
        let mut x = around - 90.0;
        while x <= around + 120.0 {
            if inside(x) {
                // Between the last point outside and this one, to a hundredth.
                let (mut out, mut inn) = (x - 0.5, x);
                for _ in 0..8 {
                    let mid = 0.5 * (out + inn);
                    if inside(mid) {
                        inn = mid;
                    } else {
                        out = mid;
                    }
                }
                if best.is_none_or(|(b, _)| inn < b) {
                    best = Some((inn, z));
                }
                break;
            }
            x += 0.5;
        }
        z += 0.25;
    }
    best
}

fn fields(doc: &Document, graph: &Graph) -> (GraphField, GraphField, GraphField) {
    let blend = of(graph, &|n| matches!(n, Node::Blend { .. }));
    let revolve = of(graph, &|n| matches!(n, Node::Revolve { .. }));
    let whole = GraphField::compile_graph(doc, graph, TOLERANCE_MM).expect("the part compiles");
    let mut wing = graph.clone();
    wing.remove(blend);
    wing.remove(revolve);
    let wing = GraphField::compile_graph(doc, &wing, TOLERANCE_MM).expect("the wing compiles");
    let mut fuselage = graph.clone();
    fuselage.remove(blend);
    for kind in ["mirror", "twist", "extrude"] {
        let id = of(&fuselage, &|n| {
            matches!(
                (kind, n),
                ("mirror", Node::Mirror { .. }) | ("twist", Node::Twist { .. }) | ("extrude", Node::Extrude { .. })
            )
        });
        fuselage.remove(id);
    }
    let fuselage = GraphField::compile_graph(doc, &fuselage, TOLERANCE_MM).expect("the fuselage compiles");
    (whole, wing, fuselage)
}

fn table(doc: &Document, graph: &Graph, title: &str) {
    let (whole, wing, fuselage) = fields(doc, graph);
    println!("\n{title}\n");
    println!("| span y | wing's edge x | part's edge x | part stands aft by | fuselage is off the wing's edge by |");
    println!("|---|---|---|---|---|");
    // Close together where the fillet ends, which is where the edge steps.
    let stations = (0..3).map(|i| 40.0 + 10.0 * f64::from(i)).chain((0..13).map(|i| 64.0 + 4.0 * f64::from(i))).chain(
        (0..5).map(|i| 120.0 + 20.0 * f64::from(i)),
    );
    for y in stations {
        // The edge runs back at about a millimetre a millimetre of span; the scan is wide about it.
        let around = -150.0 - y;
        let w = aftmost(&wing, y, around);
        let p = aftmost(&whole, y, around);
        match (w, p) {
            (Some((wx, wz)), Some((px, _))) => {
                let off = fuselage.distance(Point3::new(wx, y, wz));
                println!("| {y:.0} | {wx:.2} | {px:.2} | {:.2} | {off:.1} |", wx - px);
            }
            _ => println!("| {y:.0} | {w:?} | {p:?} | | |"),
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (doc, _archive) = fieldform_io::open(std::path::Path::new(&args[1])).expect("the document opens");
    let (_, part) = doc.parts.iter().next().expect("a part");
    let graph = part.graph.clone();
    let extrude = of(&graph, &|n| matches!(n, Node::Extrude { .. }));

    table(&doc, &graph, "As the document stands.");

    // What the wing's own field reads behind its edge, against how far behind it the point is.
    let (_, wing, _) = fields(&doc, &graph);
    for y in [100.0, 200.0, 300.0] {
        if let Some((x, z)) = aftmost(&wing, y, -150.0 - y) {
            println!("\nBehind the wing's edge at span {y:.0} (x {x:.2}, z {z:.2}), the wing's field reads:");
            println!("| behind by | reads | reads / behind |");
            println!("|---|---|---|");
            for back in [1.0, 2.0, 5.0, 10.0, 20.0, 40.0, 80.0] {
                let d = wing.distance(Point3::new(x - back, y, z));
                println!("| {back:.0} mm | {d:.3} mm | {:.3} |", d / back);
            }
        }
    }

    let mut undrafted = graph.clone();
    if let Some(Node::Extrude { draft, .. }) = undrafted.node_mut(extrude) {
        *draft = ParamRef::Literal(0.0);
    }
    table(&doc, &undrafted, "The same with the extrude's draft at nought.");
    let (_, wing, _) = fields(&doc, &undrafted);
    if let Some((x, z)) = aftmost(&wing, 200.0, -350.0) {
        println!("\nUndrafted, behind the wing's edge at span 200 (x {x:.2}, z {z:.2}):");
        for back in [1.0, 5.0, 20.0, 80.0] {
            let d = wing.distance(Point3::new(x - back, 200.0, z));
            println!("  {back:.0} mm behind reads {d:.3} mm ({:.3})", d / back);
        }
    }
}

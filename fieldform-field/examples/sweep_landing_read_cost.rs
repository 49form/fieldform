// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! What a sweep costs the kernel to compile and to read, by how its section is held.
//!
//! The nine sweeps of `fieldform-gpu`'s `sweep_landing_cost`, compiled at 0.01 mm (the least of
//! five) and read at the same 100,000 points spread over the box round the path and 100,000
//! about the path itself, in nanoseconds a reading, the least of three passes. The points come
//! from a fixed generator and never from a field, so two trees read the same points; the sums
//! printed beside them say whether the two read the same field. `FIELDFORM_LABEL` names the rows.
//!
//! `cargo run --release -p fieldform-field --example sweep_landing_read_cost`
use fieldform_field::{GraphField, ScalarField};
use fieldform_scene::{Curve, CurveId, Document, Graph, Node, Outline, ParamRef, Section, SweepLaw, Taper};
use nalgebra::{Point3, Vector3};

const PATH: [(f64, f64, f64); 4] = [(0.0, 0.0, -300.0), (-150.0, -150.0, 50.0), (150.0, 100.0, 100.0), (350.0, 300.0, 350.0)];

fn swept(section: Section, law: SweepLaw, half: f64) -> (Document, Graph) {
    let mut doc = Document::new();
    let profile = CurveId::new();
    doc.curves.insert(
        profile,
        Curve::polyline(
            profile,
            "Section",
            vec![
                Point3::new(-half, -half, 0.0),
                Point3::new(half, -half, 0.0),
                Point3::new(half, half, 0.0),
                Point3::new(-half, half, 0.0),
            ],
            true,
        )
        .expect("closed"),
    );
    let path = CurveId::new();
    doc.curves.insert(
        path,
        Curve::new(
            path,
            "Path",
            3,
            PATH.iter().map(|&(x, y, z)| Point3::new(x, y, z)).collect(),
            vec![1.0; 4],
            vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            false,
        )
        .expect("a cubic"),
    );
    let mut graph = Graph::empty();
    graph.add(Node::Sweep { rims: Default::default(), outline: Outline::closed(profile), spine: path.into(), section, law });
    (doc, graph)
}

fn bezier(t: f64) -> Point3<f64> {
    let p: Vec<Vector3<f64>> = PATH.iter().map(|&(x, y, z)| Vector3::new(x, y, z)).collect();
    let u = 1.0 - t;
    Point3::from(p[0] * u * u * u + p[1] * 3.0 * u * u * t + p[2] * 3.0 * u * t * t + p[3] * t * t * t)
}

/// The same points on every build: a fixed generator, never the field's own reading.
fn points(half: f64) -> (Vec<Point3<f64>>, Vec<Point3<f64>>) {
    let mut s: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    let (lo, hi) = (Vector3::new(-300.0, -300.0, -450.0), Vector3::new(500.0, 450.0, 500.0));
    let boxed = (0..100_000).map(|_| Point3::from(lo + (hi - lo).component_mul(&Vector3::new(next(), next(), next())))).collect();
    let near = (0..100_000)
        .map(|_| {
            let c = bezier(next());
            let d = Vector3::new(next() - 0.5, next() - 0.5, next() - 0.5) * (3.0 * half);
            c + d
        })
        .collect();
    (boxed, near)
}

fn main() {
    let lit = ParamRef::Literal;
    let window = [lit(20.0), lit(75.0)];
    let turned = SweepLaw { twist: lit(90.0), extent: window, ..Default::default() };
    let scaled = SweepLaw { taper: Taper::Scale(lit(0.34)), extent: window, ..Default::default() };
    let scenes: Vec<(&str, Section, SweepLaw, f64)> = vec![
        ("square 200, no law (control)", Section::Square, SweepLaw::default(), 100.0),
        ("square 200, turned", Section::Square, turned.clone(), 100.0),
        ("square 200, scaled", Section::Square, scaled.clone(), 100.0),
        ("parallel 200, no law", Section::Parallel, SweepLaw::default(), 100.0),
        ("parallel 200, scaled", Section::Parallel, scaled.clone(), 100.0),
        ("flush 200, no law", Section::Skewed, SweepLaw::default(), 100.0),
        ("flush 60, no law", Section::Skewed, SweepLaw::default(), 30.0),
        ("flush 60, turned a right angle", Section::Skewed, turned.clone(), 30.0),
        ("square 60, no law (control)", Section::Square, SweepLaw::default(), 30.0),
    ];
    let label = std::env::var("FIELDFORM_LABEL").unwrap_or_else(|_| "?".into());
    for (name, section, law, half) in scenes {
        let (doc, graph) = swept(section, law, half);
        let mut compile_ms = f64::INFINITY;
        let mut field = None;
        for _ in 0..5 {
            let start = std::time::Instant::now();
            let f = GraphField::compile_graph(&doc, &graph, 0.01);
            compile_ms = compile_ms.min(start.elapsed().as_secs_f64() * 1000.0);
            field = Some(f);
        }
        let field = match field.unwrap() {
            Ok(f) => f,
            Err(e) => {
                println!("CPU {label} | {name} | not compiled: {e:?}");
                continue;
            }
        };
        let (boxed, near) = points(half);
        let read = |set: &[Point3<f64>]| {
            let mut best = f64::INFINITY;
            let mut sum = 0.0;
            for _ in 0..3 {
                let start = std::time::Instant::now();
                let mut acc = 0.0;
                for p in set {
                    acc += field.distance(*p);
                }
                best = best.min(start.elapsed().as_secs_f64() * 1e9 / set.len() as f64);
                sum = acc;
            }
            (best, sum)
        };
        let (box_ns, box_sum) = read(&boxed);
        let (near_ns, near_sum) = read(&near);
        println!(
            "CPU {label} | {name} | compile {compile_ms:.2} ms | box {box_ns:.0} ns | near {near_ns:.0} ns | sums {box_sum:.3e} {near_sum:.3e}"
        );
    }
}

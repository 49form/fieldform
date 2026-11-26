// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! Whether a section held parallel is carried along its path, or only nearly.
//!
//! A parallel section never turns: at every place along the path it is the profile, moved there.
//! That solid can be written down with no reference to how the field reads it. Along one segment
//! of the flattened path it is the profile slid along that segment, and its planes are all
//! parallel, so a point belongs to the one segment whose two ends stand either side of the
//! point's own height along the section's normal, and it is inside if it is inside the profile
//! about the place on that segment at the same height.
//!
//! This asks how far the field's surface stands from that solid's. Rays go out from the path,
//! square to it, every three millimetres of arc and every fifteen degrees round; along each the
//! field's first surface is found, and the definition's, and the distance between them is the
//! drift. A straight path reads nought, and so does every path since a parallel section was
//! landed on the plane at the point's own height. The landing before that slid the point along
//! its nearest place's tangent, which on a bend ends beside the path, and read a mean 2.7 mm and
//! at most 14 mm here, at either flattening.
//!
//! Run with: `cargo run --release -p fieldform-field --example sweep_parallel_drift`

use fieldform_field::{GraphField, ScalarField, Spine};
use fieldform_scene::{Curve, CurveId, Document, Graph, Node, Outline, ParamRef, Section, SweepLaw, Taper};
use nalgebra::{Point3, Vector3};

/// Half the square's side, in millimetres.
const HALF: f64 = 100.0;
/// The window the sweep runs over, as fractions of the path.
const WINDOW: (f64, f64) = (0.20, 0.75);

fn scene(law: SweepLaw) -> (Document, Graph, CurveId, CurveId) {
    let mut doc = Document::new();
    let profile = CurveId::new();
    doc.curves.insert(
        profile,
        Curve::polyline(
            profile,
            "Section",
            vec![
                Point3::new(-HALF, -HALF, 0.0),
                Point3::new(HALF, -HALF, 0.0),
                Point3::new(HALF, HALF, 0.0),
                Point3::new(-HALF, HALF, 0.0),
            ],
            true,
        )
        .expect("closed"),
    );
    // The path of `sweep_joint_steps`: a cubic bending in two planes, climbing all the way, so
    // every plane of the section crosses it once.
    let path = CurveId::new();
    doc.curves.insert(
        path,
        Curve::new(
            path,
            "Path",
            3,
            vec![
                Point3::new(0.0, 0.0, -300.0),
                Point3::new(-150.0, -150.0, 50.0),
                Point3::new(150.0, 100.0, 100.0),
                Point3::new(350.0, 300.0, 350.0),
            ],
            vec![1.0; 4],
            vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            false,
        )
        .expect("a single-span cubic"),
    );
    let mut graph = Graph::empty();
    graph.add(Node::Sweep {
        rims: Default::default(),
        outline: Outline::closed(profile),
        spine: path.into(),
        section: Section::Parallel,
        law,
    });
    (doc, graph, profile, path)
}

/// The first place along `at`, from 20 mm out to 150, where it goes from true to false.
fn leaves(at: impl Fn(f64) -> bool) -> Option<f64> {
    let mut rho = 20.0;
    while rho < 150.0 {
        if at(rho) && !at(rho + 0.5) {
            let (mut lo, mut hi) = (rho, rho + 0.5);
            for _ in 0..40 {
                let mid = 0.5 * (lo + hi);
                if at(mid) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            return Some(0.5 * (lo + hi));
        }
        rho += 0.5;
    }
    None
}

fn main() {
    let lit = ParamRef::Literal;
    let window = [lit(WINDOW.0 * 100.0), lit(WINDOW.1 * 100.0)];
    // The scale each arm ends at; one for the section as drawn.
    let arms = [
        ("the section as drawn", SweepLaw { extent: window, ..Default::default() }, 1.0),
        (
            "scaled to a third on the way",
            SweepLaw { taper: Taper::Scale(lit(0.34)), extent: window, ..Default::default() },
            0.34,
        ),
    ];
    println!("A 200 mm square held parallel along a cubic bending in two planes, over 20% to 75% of it.");
    println!("How far the field's surface stands from the surface of the square carried along the path,");
    println!("in millimetres, along rays out from the path.\n");
    println!(
        "{:<30} {:>9} {:>6} {:>8} {:>8} {:>8} {:>8} {:>10}",
        "section", "flattened", "rays", "mean", "median", "95th", "furthest", "over 0.05"
    );
    for (name, law, ends_at) in &arms {
        for tolerance in [0.25, 0.01] {
            let (doc, graph, profile, path) = scene(law.clone());
            let field = GraphField::compile_graph(&doc, &graph, tolerance).expect("the sweep compiles");
            let offset =
                fieldform_field::sweep_offset(&doc, &Outline::closed(profile), path).expect("an offset");
            // The definition stands on the path as the field flattened it.
            let cut: Vec<Point3<f64>> =
                Spine::of_curve(&doc.curves[&path], tolerance).points().iter().map(|p| p + offset).collect();
            let mut arcs = vec![0.0f64];
            for w in cut.windows(2) {
                arcs.push(arcs.last().unwrap() + (w[1] - w[0]).norm());
            }
            let whole = *arcs.last().unwrap();
            let (a0, a1) = (WINDOW.0 * whole, WINDOW.1 * whole);
            let carried = |x: Point3<f64>| {
                cut.windows(2).enumerate().any(|(i, w)| {
                    let e = w[1] - w[0];
                    let f = (x.z - w[0].z) / e.z;
                    let at = arcs[i] + e.norm() * f;
                    let scale = 1.0 + (ends_at - 1.0) * ((at - a0) / (a1 - a0)).clamp(0.0, 1.0);
                    let r = x - (w[0] + e * f);
                    (0.0..=1.0).contains(&f)
                        && (a0..=a1).contains(&at)
                        && r.x.abs() <= HALF * scale
                        && r.y.abs() <= HALF * scale
                })
            };
            // The rays stand on the path cut finely, the same for both flattenings.
            let fine: Vec<Point3<f64>> =
                Spine::of_curve(&doc.curves[&path], 0.001).points().iter().map(|p| p + offset).collect();
            let mut along = vec![0.0f64];
            for w in fine.windows(2) {
                along.push(along.last().unwrap() + (w[1] - w[0]).norm());
            }
            let length = *along.last().unwrap();
            let mut drift = Vec::new();
            let mut next = 0.27 * length;
            for j in 1..fine.len() - 1 {
                if along[j] < next || along[j] > 0.70 * length {
                    continue;
                }
                next = along[j] + 3.0;
                let e = (fine[j + 1] - fine[j - 1]).normalize();
                let e1 = e.cross(&Vector3::z()).normalize();
                let e2 = e.cross(&e1);
                for degrees in (0..360).step_by(15) {
                    let phi = f64::from(degrees).to_radians();
                    let dir = e1 * phi.cos() + e2 * phi.sin();
                    let read = leaves(|rho| field.distance(fine[j] + dir * rho) <= 0.0);
                    let defined = leaves(|rho| carried(fine[j] + dir * rho));
                    if let (Some(read), Some(defined)) = (read, defined) {
                        drift.push((read - defined).abs());
                    }
                }
            }
            drift.sort_by(f64::total_cmp);
            let n = drift.len();
            if n == 0 {
                println!("{name:<30} {tolerance:>6.2} mm      0");
                continue;
            }
            println!(
                "{name:<30} {tolerance:>6.2} mm {n:>6} {:>8.3} {:>8.3} {:>8.3} {:>8.3} {:>10}",
                drift.iter().sum::<f64>() / n as f64,
                drift[n / 2],
                drift[n * 95 / 100],
                drift[n - 1],
                drift.iter().filter(|d| **d > 0.05).count(),
            );
        }
    }
}

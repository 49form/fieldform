// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! What one exact foot point on a patch costs, by degree and by how far the query is.
//!
//! The patch sheet takes its field from an exact closest point -- branch and bound over the
//! control net, finished by Newton -- rather than a baked band, so this is the number every
//! decision about where that solve may run (export, a bake, a shader) starts from. Each row is
//! the mean over the same probes, three runs, so a reader can see the spread.
//!
//! ```text
//! cargo run -p fieldform-field --example patch_sheet_cost --release
//! ```

use fieldform_field::closest_point;
use fieldform_scene::Patch;
use nalgebra::{Point3, Vector3};
use std::time::Instant;

/// Curved both ways, 100 mm by 80 mm, at the given degrees.
fn wavy(p: usize, q: usize) -> Patch {
    let rows = (0..=p)
        .map(|i| {
            (0..=q)
                .map(|j| {
                    let (s, t) = (i as f64 / p as f64, j as f64 / q as f64);
                    Point3::new(
                        100.0 * s + 2.0 * (7.0 * t).sin(),
                        80.0 * t + 1.5 * (6.0 * s).cos(),
                        12.0 * (4.0 * s).sin() * (2.4 * t).cos(),
                    )
                })
                .collect()
        })
        .collect();
    Patch::from_rows(rows).unwrap()
}

/// Points at a distance in `[near, far]` from the patch, spread over it and past its edges.
fn probes(patch: &Patch, near: f64, far: f64, n: usize) -> Vec<Point3<f64>> {
    let mut s: u64 = 0x5eed;
    let mut next = move || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..n)
        .map(|_| {
            let (u, v) = (-0.1 + 1.2 * next(), -0.1 + 1.2 * next());
            let d = patch.derivatives(u.clamp(0.0, 1.0), v.clamp(0.0, 1.0));
            let normal = d.unit_normal().unwrap_or(Vector3::z());
            let side = if next() < 0.5 { -1.0 } else { 1.0 };
            let off = Vector3::new(next() - 0.5, next() - 0.5, next() - 0.5) * (0.5 * far);
            d.position + normal * (side * (near + (far - near) * next())) + off * 0.2
        })
        .collect()
}

fn main() {
    let n = 2000;
    println!("| degree | query distance | µs per foot (3 runs) |");
    println!("|---|---|---|");
    for (p, q) in [(3, 3), (5, 5), (7, 4), (9, 9)] {
        let patch = wavy(p, q);
        for (label, near, far) in [("0-1 mm", 0.0, 1.0), ("5-20 mm", 5.0, 20.0), ("50-200 mm", 50.0, 200.0)] {
            let points = probes(&patch, near, far, n);
            let runs: Vec<String> = (0..3)
                .map(|_| {
                    let start = Instant::now();
                    let mut sink = 0.0;
                    for &x in &points {
                        sink += closest_point(&patch, x).distance;
                    }
                    std::hint::black_box(sink);
                    format!("{:.2}", start.elapsed().as_secs_f64() * 1e6 / n as f64)
                })
                .collect();
            println!("| ({p}, {q}) | {label} | {} |", runs.join(", "));
        }
    }
}

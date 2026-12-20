// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! What the Expression block's measured divisor finds, against a reading at every node of a
//! fine lattice, and what the measurement costs.
//!
//! A written field is divided by the steepest its text rises over its region, and that number
//! is measured (`fieldform_field::steepest_slope`): a coarse lattice that reaches the region's
//! faces, places scattered through it, and a climb from the steepest few. This holds the search
//! to the slope read at every node of a lattice `FIELDFORM_DENSE` a side (160 unless said), over
//! texts chosen to be hard for it: a slope steepest in a corner, in a thin flank, at one place
//! of every period, and in a bump a few millimetres across.
//!
//! ```text
//! cargo run --release -p fieldform-field --example written_divisor_probe
//! RAYON_NUM_THREADS=1 cargo run --release -p fieldform-field --example written_divisor_probe
//! ```
//!
//! `found / dense` under one is a slope the search read low, and is what the margin on a
//! measured divisor (`SLOPE_MARGIN`) has to cover; over one, the lattice stood between the
//! places where the text is steepest and the climb reached them.

use fieldform_field::{SLOPE_MARGIN, divisor_for_slope, steepest_slope};
use fieldform_scene::{Expression, ParamId};
use nalgebra::Vector3;
use rayon::prelude::*;
use std::collections::HashMap;
use std::time::Instant;

struct Case {
    name: &'static str,
    text: &'static str,
    size: [f64; 3],
    params: &'static [(&'static str, f64)],
}

const TETRAHEDRON: &str = "max(max((-(x + y + z + s) - (1 - hollow)*max(min(min((x - y - z + s), (-x + y - z + s)), (-x - y + z + s)), 0) - hollow*max(min(min((x - y - z + s), (-x + y - z + s)), (-x - y + z + s)), 0)*max(min(min((x - y - z + s), (-x + y - z + s)), (-x - y + z + s)), 0)/(2*s)), (-(x - y - z + s) - (1 - hollow)*max(min(min((x + y + z + s), (-x + y - z + s)), (-x - y + z + s)), 0) - hollow*max(min(min((x + y + z + s), (-x + y - z + s)), (-x - y + z + s)), 0)*max(min(min((x + y + z + s), (-x + y - z + s)), (-x - y + z + s)), 0)/(2*s))), max((-(-x + y - z + s) - (1 - hollow)*max(min(min((x + y + z + s), (x - y - z + s)), (-x - y + z + s)), 0) - hollow*max(min(min((x + y + z + s), (x - y - z + s)), (-x - y + z + s)), 0)*max(min(min((x + y + z + s), (x - y - z + s)), (-x - y + z + s)), 0)/(2*s)), (-(-x - y + z + s) - (1 - hollow)*max(min(min((x + y + z + s), (x - y - z + s)), (-x + y - z + s)), 0) - hollow*max(min(min((x + y + z + s), (x - y - z + s)), (-x + y - z + s)), 0)*max(min(min((x + y + z + s), (x - y - z + s)), (-x + y - z + s)), 0)/(2*s))))";

const CASES: &[Case] = &[
    Case { name: "a sphere, as a distance", text: "sqrt(x*x + y*y + z*z) - 25", size: [60.0; 3], params: &[] },
    Case { name: "an octahedron", text: "abs(x) + abs(y) + abs(z) - 20", size: [60.0; 3], params: &[] },
    Case { name: "a cube, by max", text: "max(max(abs(x), abs(y)), abs(z)) - 20", size: [60.0; 3], params: &[] },
    Case {
        name: "a dented octahedron",
        text: "abs(x) + abs(y) + abs(z) - spike + dent*max(0, -x*y*z)/(spike*spike)",
        size: [140.0; 3],
        params: &[("spike", 60.0), ("dent", 14.0)],
    },
    Case { name: "a spiked tetrahedron", text: TETRAHEDRON, size: [100.0; 3], params: &[("s", 40.0), ("hollow", 1.0)] },
    Case {
        name: "crossed sails",
        text: "max((abs(x*y) - k*k)/(2*k), min(max(max(0.866*abs(x) + 0.5*z - h, -z - h), abs(y) - abs(x)), max(max(0.866*abs(y) - 0.5*z - h, z - h), abs(x) - abs(y))))",
        size: [180.0, 180.0, 190.0],
        params: &[("h", 40.0), ("k", 38.0)],
    },
    Case {
        name: "a gyroid, 10 mm cells",
        text: "sin(x * 36) * cos(y * 36) + sin(y * 36) * cos(z * 36) + sin(z * 36) * cos(x * 36)",
        size: [60.0; 3],
        params: &[],
    },
    Case {
        name: "a gyroid, 2 mm cells",
        text: "sin(x * 180) * cos(y * 180) + sin(y * 180) * cos(z * 180) + sin(z * 180) * cos(x * 180)",
        size: [60.0; 3],
        params: &[],
    },
    Case {
        name: "a heart, a sextic",
        text: "(x*x/400 + 2.25*y*y/400 + z*z/400 - 1)^3 - x*x*z*z*z/8000/400 - 0.1125*y*y*z*z*z/8000/400",
        size: [60.0; 3],
        params: &[],
    },
    Case { name: "a product, steepest in a corner", text: "x*y*z/900 - 5", size: [80.0; 3], params: &[] },
    Case {
        name: "a torus, as a distance",
        text: "sqrt((sqrt(x*x + y*y) - 20)^2 + z*z) - 6",
        size: [70.0, 70.0, 30.0],
        params: &[],
    },
    Case {
        name: "a plane with a bump 2 mm across",
        text: "z + 6*exp(-((x - 3.3)^2 + (y + 7.1)^2 + (z - 1.7)^2)/2)",
        size: [60.0; 3],
        params: &[],
    },
    Case {
        name: "a plane with a bump 0.6 mm across",
        text: "z + 2*exp(-((x - 3.3)^2 + (y + 7.1)^2 + (z - 1.7)^2)/0.18)",
        size: [60.0; 3],
        params: &[],
    },
    Case { name: "a root, steep without limit", text: "sqrt(abs(x)) + abs(y) - 3", size: [40.0; 3], params: &[] },
    Case {
        name: "an octahedron stepped across x = 0",
        text: "abs(x) + abs(y) + abs(z) - 20 + 10 * max(sign(x), 0)",
        size: [60.0; 3],
        params: &[],
    },
];

fn main() {
    let dense: usize = std::env::var("FIELDFORM_DENSE").ok().and_then(|v| v.parse().ok()).unwrap_or(160);
    println!("threads {}, the dense lattice {dense} a side, the margin {SLOPE_MARGIN}\n", rayon::current_num_threads());
    println!("{:<34} {:>10} {:>10} {:>8} {:>9} {:>9}", "text", "found", "dense", "found/d", "divisor", "ms");
    for case in CASES {
        let ids: HashMap<&str, ParamId> = case.params.iter().map(|(n, _)| (*n, ParamId::new())).collect();
        let expression = Expression::parse_field(case.text, &|n| ids.get(n).copied()).expect("the text parses");
        let values: HashMap<ParamId, f64> = case.params.iter().map(|(n, v)| (ids[n], *v)).collect();
        let size = Vector3::from(case.size);

        // The least of five, each a measurement from nothing: the search keeps nothing itself.
        let mut found = None;
        let mut ms = f64::MAX;
        for _ in 0..5 {
            let started = Instant::now();
            found = steepest_slope(&expression, &values, size).slope.map(|(slope, _)| slope);
            ms = ms.min(started.elapsed().as_secs_f64() * 1e3);
        }

        let half = size * 0.5;
        let h = (size.max() * 1e-6).max(1e-9);
        let raw = |p: [f64; 3]| expression.evaluate_at(&|id| values.get(&id).copied(), p).ok().filter(|v| v.is_finite());
        let reference = (0..dense * dense * dense)
            .into_par_iter()
            .filter_map(|i| {
                let at = |k: usize, axis: usize| half[axis] * (-1.0 + 2.0 * k as f64 / (dense - 1) as f64);
                let p = [at(i % dense, 0), at(i / dense % dense, 1), at(i / (dense * dense), 2)];
                let mut g = [0.0; 3];
                for axis in 0..3 {
                    let (mut a, mut b) = (p, p);
                    a[axis] += h;
                    b[axis] -= h;
                    g[axis] = (raw(a)? - raw(b)?) / (2.0 * h);
                }
                let slope = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
                slope.is_finite().then_some(slope)
            })
            .reduce_with(f64::max);

        let show = |v: Option<f64>| v.map_or("none".to_string(), |v| format!("{v:.5}"));
        let ratio = match (found, reference) {
            (Some(f), Some(d)) if d > 0.0 => format!("{:.4}", f / d),
            _ => "-".to_string(),
        };
        println!(
            "{:<34} {:>10} {:>10} {:>8} {:>9.4} {:>9.2}",
            case.name,
            show(found),
            show(reference),
            ratio,
            divisor_for_slope(found),
            ms
        );
    }
}

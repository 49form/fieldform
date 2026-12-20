// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! What the exporter makes of real documents, judged against their fields.
//!
//! The application's own path, step for step: the part's graph with its reference bodies left
//! out, the box its bodies reach, the detail preset's tolerances for that box, the field compiled
//! at half the floor, and the shape pass on. Each mesh is then judged by `judge_mesh`, and its
//! volume compared with the field's own anchored measurement.
//!
//! `cargo run --release -p fieldform-io --example reference_meshes_judged -- <file.fform> ...`
//!
//! `DETAILS=Coarse,Normal` keeps only the presets named; `WHERE=1` prints where each worst
//! reading was; `CLUSTERS=1` groups the vertices more than three chords off by 10 mm box and
//! lists the mesh's connected pieces with their volumes; `COMPILE=<k>` compiles the field at `k`
//! chords instead of the application's half floor, which is how the outward bias of a baked
//! profile was told apart from the mesher's own error.
//!
//! `TRUTH=1` judges against the part compiled at a hundredth of the chord instead of the field
//! the mesh was made from. `AS_MESHED=1` leaves out the shape pass, which is how a fault the mesher makes is told apart
//! from one a pass after it makes; `FOLDS=1` counts every triangle facing into the part, not the
//! judge's sample, and groups them by 10 mm box with the thinnest and longest of each;
//! `FOLD_DETAIL=1` adds each one's corners' and middle's readings in chords and its normal against
//! the field's gradient there, and `NEAR=x,y,z,r` lists every triangle with a corner within `r` of
//! the point. `WHERE=1` also prints the box the part is meshed in, and `CLUSTERS=1` each vertex
//! more than three chords off.

use std::time::Instant;

use fieldform_field::{judge_mesh, tessellate, Anchored, Cancel, GraphField, MassProperties, Progress};
use fieldform_scene::MeshDetail;
use nalgebra::Point3;

fn main() {
    let files: Vec<String> = std::env::args().skip(1).collect();
    if files.is_empty() {
        eprintln!("usage: reference_meshes_judged <file.fform> ...");
        std::process::exit(2);
    }
    println!(
        "{:<14} {:<7} {:>8} {:>8} {:>6} {:>6} {:>6} {:>6} {:>9} {:>8} {:>6}  faults",
        "file", "detail", "tris", "chord", "off", "off99", "unc", "unc99", "vol diff", "slack", "time"
    );
    for path in files {
        let name = std::path::Path::new(&path).file_stem().unwrap().to_string_lossy().to_string();
        let (doc, _archive) = fieldform_io::open(std::path::Path::new(&path)).expect("opens");
        for part in doc.parts.values() {
            let graph = &part.graph;
            let mut lo = Point3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
            let mut hi = -lo;
            for r in graph.roots() {
                if let Some((a, b)) = fieldform_field::graph_extent(&doc, graph, r).as_box() {
                    lo = lo.inf(&a);
                    hi = hi.sup(&b);
                }
            }
            let e = hi - lo;
            let longest = e.x.max(e.y).max(e.z);
            if !longest.is_finite() {
                continue;
            }
            let measured = {
                let field = GraphField::compile_graph(&doc, graph, 1e-4).expect("compiles");
                let mut h = (longest / 512.0).max(1.0 / 64.0);
                loop {
                    match MassProperties::anchored(&field, (lo, hi), h) {
                        Anchored::Measured(m) => break m.props.volume_mm3,
                        Anchored::TooFine { .. } => h *= 2.0,
                        Anchored::Empty => break f64::NAN,
                    }
                }
            };
            if std::env::var_os("WHERE").is_some() {
                println!("    box {:?} to {:?}", lo.coords.as_slice(), hi.coords.as_slice());
            }
            let only = std::env::var("DETAILS").unwrap_or_default();
            for detail in [MeshDetail::Coarse, MeshDetail::Normal, MeshDetail::Full] {
                if !only.is_empty() && !only.contains(detail.label()) {
                    continue;
                }
                let tolerance = detail.tolerance(longest);
                let compile = match std::env::var("COMPILE").as_deref() {
                    Ok(f) if f.parse::<f64>().is_ok() => tolerance.chord_mm * f.parse::<f64>().unwrap(),
                    _ => (tolerance.min_cell_mm * 0.5).max(1e-4),
                };
                let field = GraphField::compile_graph_for_output(&doc, graph, compile).expect("compiles");
                let started = Instant::now();
                let Some(done) =
                    tessellate(&field, (lo, hi), &tolerance, std::env::var_os("AS_MESHED").is_none(), false, &Cancel::new(), &Progress::default())
                else {
                    continue;
                };
                let took = started.elapsed().as_secs_f64();
                let mesh = done.mesh;
                let grown = nalgebra::Vector3::repeat(tolerance.min_cell_mm * 4.0);
                // `TRUTH=1` judges against the part compiled a hundred times finer than the chord
                // rather than against the field the mesh was made from, which is how far the export
                // stands from the part as drawn and not only from the part as compiled.
                let truth = std::env::var_os("TRUTH")
                    .map(|_| GraphField::compile_graph(&doc, graph, (tolerance.chord_mm * 1e-2).max(1e-4)).expect("compiles"));
                let judged_against = truth.as_ref().unwrap_or(&field);
                if let Some(truth) = &truth
                    && std::env::var_os("SIGNS").is_some()
                {
                    // Where the field meshed and the part as drawn disagree on which side a point
                    // is, beyond a chord of the surface.
                    let steps = 120;
                    let (mut found, mut worst) = (0usize, (0.0f64, Point3::origin(), 0.0, 0.0));
                    for a in 0..=steps {
                        for b in 0..=steps {
                            for c in 0..=steps {
                                let f = |i: usize, l: f64, h: f64| l + (h - l) * i as f64 / steps as f64;
                                let p = Point3::new(f(a, lo.x, hi.x), f(b, lo.y, hi.y), f(c, lo.z, hi.z));
                                let (got, want) = (fieldform_field::ScalarField::distance(&field, p), fieldform_field::ScalarField::distance(truth, p));
                                if (got < 0.0) != (want < 0.0) && want.abs() > tolerance.chord_mm {
                                    found += 1;
                                    if want.abs() > worst.0 {
                                        worst = (want.abs(), p, got, want);
                                    }
                                }
                            }
                        }
                    }
                    println!("    {found} points read the wrong side; the deepest at {:?}: meshed {:.4}, drawn {:.4}", worst.1, worst.2, worst.3);
                }
                let j = judge_mesh(judged_against, (lo - grown, hi + grown), &mesh.positions, &mesh.triangles, tolerance.chord_mm);
                let chord = tolerance.chord_mm;
                let mut faults = Vec::new();
                for (n, what) in [
                    (j.open_edges, "open"),
                    (j.overloaded_edges, "overloaded"),
                    (j.pinched_vertices, "pinched"),
                    (j.degenerate, "degenerate"),
                    (j.misoriented_edges, "misoriented"),
                    (j.inward_shells, "inward shells"),
                    (j.facing_in, "facing in"),
                    (j.off_surface.unsettled + j.uncovered.unsettled, "unsettled"),
                ] {
                    if n > 0 {
                        faults.push(format!("{n} {what}"));
                    }
                }
                println!(
                    "{:<14} {:<7} {:>8} {:>8.4} {:>6.2} {:>6.2} {:>6.2} {:>6.2} {:>+8.3}% {:>7.3}% {:>5.1}s  {}",
                    name,
                    detail.label(),
                    j.triangles,
                    chord,
                    j.off_surface.worst / chord,
                    j.off_surface.p99 / chord,
                    j.uncovered.worst / chord,
                    j.uncovered.p99 / chord,
                    (j.volume_mm3 - measured) / measured * 100.0,
                    j.volume_slack() / measured * 100.0,
                    took,
                    faults.join(", "),
                );
                if std::env::var_os("WHERE").is_some() {
                    println!("    off at {:?}, uncovered at {:?}, facing in at {:?}", j.off_surface.at, j.uncovered.at, j.facing_in_at);
                }
                if std::env::var_os("FOLDS").is_some() {
                    // Every triangle facing into the part, by the judge's own test over all of
                    // them rather than its sample: its aspect (twice its area over its longest
                    // edge squared, a sliver near nought), its longest edge in chords, and how far
                    // its corners' own normals turn from the field's at its middle.
                    let step = chord * 1e-2;
                    let gradient = |p: Point3<f64>| {
                        let d = |o: nalgebra::Vector3<f64>| {
                            fieldform_field::ScalarField::distance(&field, p + o)
                                - fieldform_field::ScalarField::distance(&field, p - o)
                        };
                        nalgebra::Vector3::new(
                            d(nalgebra::Vector3::x() * step),
                            d(nalgebra::Vector3::y() * step),
                            d(nalgebra::Vector3::z() * step),
                        )
                        .normalize()
                    };
                    let mut folds = Vec::new();
                    for t in &mesh.triangles {
                        let [a, b, c] = t.map(|i| mesh.positions[i as usize]);
                        let n = (b - a).cross(&(c - a));
                        if n.norm() == 0.0 {
                            continue;
                        }
                        let middle = Point3::from((a.coords + b.coords + c.coords) / 3.0);
                        let g = gradient(middle);
                        if n.dot(&g) < 0.0 {
                            let longest = (b - a).norm().max((c - b).norm()).max((a - c).norm());
                            let corners =
                                t.map(|i| mesh.normals[i as usize].dot(&g)).into_iter().fold(1.0_f64, f64::min);
                            folds.push((n.norm() / (longest * longest), longest / chord, corners, middle));
                            if std::env::var_os("FOLD_DETAIL").is_some() {
                                let d = |p: Point3<f64>| fieldform_field::ScalarField::distance(&field, p) / chord;
                                let un = n.normalize();
                                println!(
                                    "      at {:?}: corners read {:+.2} {:+.2} {:+.2}, middle {:+.2}; normal·grad at corners {:+.2} {:+.2} {:+.2}, middle {:+.2}; edges {:.1} {:.1} {:.1}",
                                    middle.coords.map(|v| (v * 100.0).round() / 100.0).as_slice(),
                                    d(a), d(b), d(c), d(middle),
                                    un.dot(&gradient(a)), un.dot(&gradient(b)), un.dot(&gradient(c)), un.dot(&g),
                                    (b - a).norm() / chord, (c - b).norm() / chord, (a - c).norm() / chord,
                                );
                            }
                        }
                    }
                    println!("    {} facing in over every triangle", folds.len());
                    // `NEAR=x,y,z,r`: every triangle with a corner within `r` of the point, its
                    // corners and its unit normal, for drawing a fold by hand.
                    if let Ok(near) = std::env::var("NEAR") {
                        let v: Vec<f64> = near.split(',').map(|s| s.parse().unwrap()).collect();
                        let (c, r) = (Point3::new(v[0], v[1], v[2]), v[3]);
                        for t in &mesh.triangles {
                            let ps = t.map(|i| mesh.positions[i as usize]);
                            if ps.iter().any(|p| (p - c).norm() < r) {
                                let n = (ps[1] - ps[0]).cross(&(ps[2] - ps[0])).normalize();
                                let rel = ps.map(|p| (p - c).map(|x| (x * 1000.0).round() / 1000.0));
                                println!(
                                    "      tri {:?} {:?} {:?} n {:+.2} {:+.2} {:+.2}",
                                    t, rel[0].as_slice(), rel[1].as_slice(), n.x, n.y, n.z
                                );
                                let _ = rel[2];
                                println!("        third {:?}", rel[2].as_slice());
                            }
                        }
                    }
                    let mut boxes: std::collections::BTreeMap<[i64; 3], (usize, f64, f64, f64)> = Default::default();
                    for (aspect, long, corners, at) in &folds {
                        let k = [(at.x / 10.0).floor() as i64, (at.y / 10.0).floor() as i64, (at.z / 10.0).floor() as i64];
                        let e = boxes.entry(k).or_insert((0, 1.0, 0.0, 1.0));
                        e.0 += 1;
                        e.1 = e.1.min(*aspect);
                        e.2 = e.2.max(*long);
                        e.3 = e.3.min(*corners);
                    }
                    let mut boxes: Vec<_> = boxes.into_iter().collect();
                    boxes.sort_by_key(|(_, e)| std::cmp::Reverse(e.0));
                    for (k, (n, aspect, long, corners)) in boxes.iter().take(12) {
                        println!(
                            "    box {k:?}0 mm: {n} facing in, thinnest aspect {aspect:.4}, longest {long:.1} chords, corners' worst {corners:+.3}"
                        );
                    }
                }
                if std::env::var_os("CLUSTERS").is_some() {
                    // Where the vertices more than three chords off the field gather, by 10 mm
                    // box, with which side of the surface they sit on.
                    let mut boxes: std::collections::HashMap<[i64; 3], (usize, usize, f64)> = Default::default();
                    for p in &mesh.positions {
                        let p = *p;
                        let d = fieldform_field::ScalarField::distance(&field, p);
                        if d.abs() > 3.0 * chord {
                            println!("    vertex {:?} reads {:+.4} mm", p.coords.as_slice(), d);
                            let k = [(p.x / 10.0).floor() as i64, (p.y / 10.0).floor() as i64, (p.z / 10.0).floor() as i64];
                            let e = boxes.entry(k).or_default();
                            if d < 0.0 { e.0 += 1 } else { e.1 += 1 }
                            e.2 = e.2.max(d.abs());
                        }
                    }
                    let mut boxes: Vec<_> = boxes.into_iter().collect();
                    boxes.sort_by_key(|(_, (a, b, _))| std::cmp::Reverse(a + b));
                    for (k, (inside, outside, worst)) in boxes.iter().take(12) {
                        println!("    box {:?}0 mm: {inside} in, {outside} out, worst {worst:.3}", k);
                    }
                    // Each connected piece's signed volume and box.
                    let mut parent: Vec<usize> = (0..mesh.positions.len()).collect();
                    fn find(parent: &mut [usize], mut i: usize) -> usize {
                        while parent[i] != i {
                            parent[i] = parent[parent[i]];
                            i = parent[i];
                        }
                        i
                    }
                    for t in &mesh.triangles {
                        for k in 1..3 {
                            let (a, b) = (find(&mut parent, t[0] as usize), find(&mut parent, t[k] as usize));
                            parent[a] = b;
                        }
                    }
                    let mut pieces: std::collections::HashMap<usize, (f64, usize, Point3<f64>, Point3<f64>)> = Default::default();
                    for t in &mesh.triangles {
                        let r = find(&mut parent, t[0] as usize);
                        let [a, b, c] = t.map(|i| mesh.positions[i as usize]);
                        let e = pieces.entry(r).or_insert((0.0, 0, a, a));
                        e.0 += a.coords.dot(&b.coords.cross(&c.coords)) / 6.0;
                        e.1 += 1;
                        for p in [a, b, c] {
                            e.2 = e.2.inf(&p);
                            e.3 = e.3.sup(&p);
                        }
                    }
                    let mut pieces: Vec<_> = pieces.into_values().collect();
                    pieces.sort_by(|a, b| b.0.abs().total_cmp(&a.0.abs()));
                    for (v, n, lo, hi) in pieces.iter().take(8) {
                        println!("    piece {v:.1} mm3, {n} tris, {:?} to {:?}", lo.coords.as_slice(), hi.coords.as_slice());
                    }
                    println!("    field volume {measured:.1} mm3");
                }
            }
        }
    }
}

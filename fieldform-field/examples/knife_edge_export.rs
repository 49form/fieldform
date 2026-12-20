// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! What the export makes of a solid that tapers to nothing.
//!
//! Three knives, each meshed as the export meshes at Coarse, Normal and Full -- as meshed, with the
//! shape pass, and reduced as well -- and judged against its field:
//!
//! - **crescent**: a rod with a rod internally tangent to it taken out, so the wall thins to nought
//!   along a line, which is a knife with no angle at all;
//! - **wedge**: two planes four degrees apart, cut to a block;
//! - **gyroid**: a gyroid sheet inside a ball, whose walls meet the ball's skin at every angle and
//!   at some of them tangentially.
//!
//! Each row reads the judge's counts and the shape of the triangles: how many have a smallest
//! angle under 20 degrees, how many are slivers (twice the area over the longest edge squared under
//! 0.05; an equilateral triangle reads 0.87), and how far the worst sliver stands off the surface.
//! `nonman` is the judge's overloaded edges and pinched vertices together.
//!
//! `KNIFE=crescent` (or `wedge`, `gyroid`) runs one and `DETAIL=Coarse` (or `Normal`, `Full`) one
//! level; `OPEN=1` prints where open edges are. `WHERE=1` then bins the crescent's triangles by how
//! thick the wall is where they lie, as meshed and shaped, and judges each against the sheet its
//! corners are on as well as against the field's gradient at its middle -- which, where the wall is
//! thinner than a triangle sags, reads the other sheet. `DUMP=<prefix>` writes those meshes as OBJ.
//! `THIN=1` prints instead what a tessellation reports of its surface on walls thinner than its
//! smallest cell, for each knife and a ball, and what the report costs beside the meshing.
//!
//! `cargo run --release -p fieldform-field --example knife_edge_export`

use fieldform_field::{judge_mesh, tessellate, Cancel, Progress, ScalarField};
use fieldform_scene::MeshDetail;
use nalgebra::{Point3, Vector3};

struct Sdf<F: Fn(Point3<f64>) -> f64 + Send + Sync>(F, f64);

impl<F: Fn(Point3<f64>) -> f64 + Send + Sync> ScalarField for Sdf<F> {
    fn distance(&self, p: Point3<f64>) -> f64 {
        (self.0)(p)
    }
    fn lipschitz(&self) -> f64 {
        self.1
    }
}

fn boxed(half: Vector3<f64>) -> impl Fn(Point3<f64>) -> f64 + Send + Sync {
    move |p: Point3<f64>| {
        let q = p.coords.abs() - half;
        q.sup(&Vector3::zeros()).norm() + q.max().min(0.0)
    }
}

fn knife(name: &str) -> (Box<dyn ScalarField + Sync>, Vector3<f64>) {
    match name {
        "crescent" => {
            // A rod of radius 10 along z, less a rod of radius 7 touching it inside at x = 10.
            let cap = boxed(Vector3::new(11.0, 11.0, 10.0));
            let f = move |p: Point3<f64>| {
                let outer = p.x.hypot(p.y) - 10.0;
                let inner = (p.x - 3.0).hypot(p.y) - 7.0;
                outer.max(-inner).max(cap(p))
            };
            (Box::new(Sdf(f, 1.0)), Vector3::new(10.0, 10.0, 10.0))
        }
        "wedge" => {
            // Two planes through the y axis four degrees apart, closed by a block.
            let half = 2.0_f64.to_radians();
            let (s, c) = half.sin_cos();
            let cap = boxed(Vector3::new(30.0, 10.0, 10.0));
            let f = move |p: Point3<f64>| {
                let x = p.x + 25.0;
                let top = p.z * c - x * s;
                let bottom = -p.z * c - x * s;
                top.max(bottom).max(cap(p))
            };
            (Box::new(Sdf(f, 1.0)), Vector3::new(30.0, 10.0, 10.0))
        }
        "ball" => {
            // No knife at all: the control, which must report no thin surface.
            (Box::new(Sdf(|p: Point3<f64>| p.coords.norm() - 10.0, 1.0)), Vector3::repeat(10.0))
        }
        _ => {
            // A sheet a millimetre thick of a 10 mm gyroid, inside a ball of radius 15. The sheet's
            // reading divided by its gradient's bound is a lower bound, as a lattice's is.
            let k = std::f64::consts::TAU / 10.0;
            let f = move |p: Point3<f64>| {
                let (x, y, z) = (p.x * k, p.y * k, p.z * k);
                let g = x.sin() * y.cos() + y.sin() * z.cos() + z.sin() * x.cos();
                let sheet = g.abs() / (k * 3.0_f64.sqrt()) - 0.5;
                sheet.max(p.coords.norm() - 15.0)
            };
            (Box::new(Sdf(f, 1.0)), Vector3::repeat(15.0))
        }
    }
}

/// What a tessellation reports of its surface on walls thinner than its smallest cell, and what
/// asking costs beside the meshing: each knife and a ball, as meshed, every detail. The report's
/// time is taken again on the finished mesh, three times, and the least kept.
fn thin_report() {
    println!(
        "{:>9} {:>7} {:>8} {:>8} {:>9} {:>10} {:>9} {:>9}",
        "knife", "detail", "tris", "floor", "thin %", "thinnest", "mesh s", "report s"
    );
    for name in ["crescent", "wedge", "gyroid", "ball"] {
        if std::env::var("KNIFE").is_ok_and(|o| o != name) {
            continue;
        }
        let (field, half) = knife(name);
        let bounds = (Point3::from(-half), Point3::from(half));
        for detail in [MeshDetail::Coarse, MeshDetail::Normal, MeshDetail::Full] {
            if std::env::var("DETAIL").is_ok_and(|d| d != detail.label()) {
                continue;
            }
            let tolerance = detail.tolerance(2.0 * half.max());
            let started = std::time::Instant::now();
            let done = tessellate(field.as_ref(), bounds, &tolerance, false, false, &Cancel::new(), &Progress::default())
                .expect("meshes");
            let whole = started.elapsed().as_secs_f64();
            let floor = fieldform_field::floor_cell_mm(&tolerance);
            let report = (0..3)
                .map(|_| {
                    let t = std::time::Instant::now();
                    let _ = fieldform_field::thin_surface(field.as_ref(), &done.mesh, floor);
                    t.elapsed().as_secs_f64()
                })
                .fold(f64::INFINITY, f64::min);
            let thin = done.thin.expect("a mesh with triangles reports");
            println!(
                "{:>9} {:>7} {:>8} {:>8.3} {:>8.3}% {:>10.4} {:>9.3} {:>9.3}",
                name,
                detail.label(),
                done.mesh.triangles.len(),
                floor,
                thin.fraction() * 100.0,
                thin.thinnest_mm,
                whole - report,
                report,
            );
        }
    }
}

fn smallest_angle(a: Point3<f64>, b: Point3<f64>, c: Point3<f64>) -> f64 {
    let mut w = std::f64::consts::PI;
    for (p, q, r) in [(a, b, c), (b, c, a), (c, a, b)] {
        let (u, v) = (q - p, r - p);
        if u.norm() == 0.0 || v.norm() == 0.0 {
            return 0.0;
        }
        w = w.min(u.normalize().dot(&v.normalize()).clamp(-1.0, 1.0).acos());
    }
    w.to_degrees()
}

fn main() {
    if std::env::var_os("THIN").is_some() {
        thin_report();
        return;
    }
    let only = std::env::var("KNIFE").ok();
    println!(
        "{:>9} {:>7} {:>8} {:>8} {:>6} {:>6} {:>5} {:>6} {:>7} {:>8} {:>8} {:>9} {:>7}",
        "knife", "detail", "pass", "tris", "in", "degen", "open", "nonman", "<20deg", "slivers", "off p99", "off worst", "s off"
    );
    for name in ["crescent", "wedge", "gyroid"] {
        if only.as_deref().is_some_and(|o| o != name) {
            continue;
        }
        let (field, half) = knife(name);
        let bounds = (Point3::from(-half), Point3::from(half));
        for detail in [MeshDetail::Coarse, MeshDetail::Normal, MeshDetail::Full] {
            if std::env::var("DETAIL").is_ok_and(|d| d != detail.label()) {
                continue;
            }
            let tolerance = detail.tolerance(2.0 * half.max());
            let chord = tolerance.chord_mm;
            for (pass, improve, reduce) in [("meshed", false, false), ("shaped", true, false), ("reduced", true, true)] {
                let mesh = tessellate(field.as_ref(), bounds, &tolerance, improve, reduce, &Cancel::new(), &Progress::default())
                    .expect("meshes")
                    .mesh;
                let grown = Vector3::repeat(chord * 4.0);
                let j = judge_mesh(field.as_ref(), (bounds.0 - grown, bounds.1 + grown), &mesh.positions, &mesh.triangles, chord);
                if std::env::var_os("OPEN").is_some() && j.open_edges > 0 {
                    let mut users: std::collections::HashMap<(u32, u32), u32> = Default::default();
                    for t in &mesh.triangles {
                        for k in 0..3 {
                            let (a, b) = (t[k], t[(k + 1) % 3]);
                            *users.entry((a.min(b), a.max(b))).or_default() += 1;
                        }
                    }
                    let mut shown = 0;
                    for ((a, b), n) in users {
                        if n != 1 || shown >= 12 {
                            continue;
                        }
                        shown += 1;
                        let (p, q) = (mesh.positions[a as usize], mesh.positions[b as usize]);
                        let m = Point3::from((p.coords + q.coords) / 2.0);
                        println!(
                            "    open edge {a}-{b} at ({:.3}, {:.3}, {:.3}), {:.2} chords long, field {:+.3} chords, |p| {:.3}",
                            m.x,
                            m.y,
                            m.z,
                            (p - q).norm() / chord,
                            field.distance(m) / chord,
                            m.coords.norm()
                        );
                    }
                }
                let mut under = 0usize;
                let mut slivers = 0usize;
                let mut sliver_off = 0.0_f64;
                for t in &mesh.triangles {
                    let [a, b, c] = t.map(|i| mesh.positions[i as usize]);
                    if smallest_angle(a, b, c) < 20.0 {
                        under += 1;
                    }
                    let longest = (b - a).norm().max((c - b).norm()).max((a - c).norm());
                    let aspect = (b - a).cross(&(c - a)).norm() / (longest * longest).max(1e-300);
                    if aspect < 0.05 {
                        slivers += 1;
                        let m = Point3::from((a.coords + b.coords + c.coords) / 3.0);
                        sliver_off = sliver_off.max(field.distance(m).abs());
                    }
                }
                println!(
                    "{:>9} {:>7} {:>8} {:>8} {:>6} {:>6} {:>5} {:>6} {:>6.2}% {:>8} {:>8.2} {:>9.2} {:>7.2}",
                    name,
                    detail.label(),
                    pass,
                    j.triangles,
                    j.facing_in,
                    j.degenerate,
                    j.open_edges,
                    j.overloaded_edges + j.pinched_vertices,
                    100.0 * under as f64 / j.triangles.max(1) as f64,
                    slivers,
                    j.off_surface.p99 / chord,
                    j.off_surface.worst / chord,
                    sliver_off / chord,
                );
            }
        }
    }
    println!("\noff p99, off worst and s off (the worst sliver's middle off the surface) are in chords.");
    if std::env::var_os("WHERE").is_some() {
        crescent_where();
    }
}

/// The crescent's triangles by how thick the wall is where they are, each judged against the
/// sheet its corners lie on rather than the field's gradient at its middle -- which, where the wall
/// is thinner than a triangle sags, can be nearer the other sheet.
fn crescent_where() {
    let (field, half) = knife("crescent");
    let bounds = (Point3::from(-half), Point3::from(half));
    for (detail, shaped) in [MeshDetail::Coarse, MeshDetail::Normal].into_iter().flat_map(|d| [(d, false), (d, true)]) {
        let tolerance = detail.tolerance(2.0 * half.max());
        let chord = tolerance.chord_mm;
        let mesh = tessellate(field.as_ref(), bounds, &tolerance, shaped, false, &Cancel::new(), &Progress::default())
            .expect("meshes")
            .mesh;
        if let Some(path) = std::env::var_os("DUMP") {
            let mut out = String::new();
            for p in &mesh.positions {
                out += &format!("v {} {} {}\n", p.x, p.y, p.z);
            }
            for t in &mesh.triangles {
                out += &format!("f {} {} {}\n", t[0] + 1, t[1] + 1, t[2] + 1);
            }
            let path = format!("{}-{}-{}.obj", path.to_string_lossy(), detail.label(), if shaped { "shaped" } else { "meshed" });
            std::fs::write(&path, out).expect("writes");
        }
        // Thickness of the wall at the angle round the rod, measured from the tangent point.
        let thick = |th: f64| 10.0 - (3.0 * th.cos() + (49.0 - 9.0 * th.sin().powi(2)).sqrt());
        let outer_n = |p: Point3<f64>| Vector3::new(p.x, p.y, 0.0).normalize();
        let inner_n = |p: Point3<f64>| -Vector3::new(p.x - 3.0, p.y, 0.0).normalize();
        let sheet = |p: Point3<f64>| {
            let o = (p.x.hypot(p.y) - 10.0).abs();
            let i = ((p.x - 3.0).hypot(p.y) - 7.0).abs();
            let cap = (p.z.abs() - 10.0).abs();
            if cap < o.min(i) {
                2
            } else if o <= i {
                0
            } else {
                1
            }
        };
        println!(
            "\ncrescent at {}, {} (chord {chord:.4} mm, cell {:.4} mm): rows by wall thickness in chords",
            detail.label(),
            if shaped { "shaped" } else { "as meshed" },
            tolerance.min_cell_mm
        );
        println!("{:>12} {:>7} {:>9} {:>9} {:>9} {:>9} {:>9}", "thickness", "tris", "judge in", "own in", "mixed", "off p50", "off max");
        let edges = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 1e9];
        let mut rows = vec![(0usize, 0usize, 0usize, 0usize, Vec::<f64>::new()); edges.len() - 1];
        for t in &mesh.triangles {
            let [a, b, c] = t.map(|i| mesh.positions[i as usize]);
            let m = Point3::from((a.coords + b.coords + c.coords) / 3.0);
            if m.z.abs() > 9.0 {
                continue;
            }
            let n = (b - a).cross(&(c - a));
            if n.norm() == 0.0 {
                continue;
            }
            let w = thick(m.y.atan2(m.x)) / chord;
            let k = edges.windows(2).position(|e| w >= e[0] && w < e[1]).unwrap_or(rows.len() - 1);
            let h = chord * 1e-2;
            let g = Vector3::new(
                field.distance(m + Vector3::x() * h) - field.distance(m - Vector3::x() * h),
                field.distance(m + Vector3::y() * h) - field.distance(m - Vector3::y() * h),
                field.distance(m + Vector3::z() * h) - field.distance(m - Vector3::z() * h),
            );
            let s = [a, b, c].map(sheet);
            let row = &mut rows[k];
            row.0 += 1;
            if n.dot(&g) < 0.0 {
                row.1 += 1;
            }
            if s[0] == s[1] && s[1] == s[2] && s[0] < 2 {
                let own = if s[0] == 0 { outer_n(m) } else { inner_n(m) };
                if n.dot(&own) < 0.0 {
                    row.2 += 1;
                }
            } else {
                row.3 += 1;
            }
            row.4.push(field.distance(m).abs() / chord);
        }
        for (k, r) in rows.iter_mut().enumerate() {
            r.4.sort_by(f64::total_cmp);
            let p50 = r.4.get(r.4.len() / 2).copied().unwrap_or(0.0);
            let max = r.4.last().copied().unwrap_or(0.0);
            println!(
                "{:>5.1}-{:<6.1} {:>7} {:>9} {:>9} {:>9} {:>9.2} {:>9.2}",
                edges[k],
                edges[k + 1].min(999.0),
                r.0,
                r.1,
                r.2,
                r.3,
                p50,
                max
            );
        }
    }
}

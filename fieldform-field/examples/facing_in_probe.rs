// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! Where a mesh's triangles face into the part, and what shape they are.
//!
//! Every triangle of a closed form's mesh, as meshed (no shape pass), is asked whether its normal
//! opposes the field's gradient at its middle -- the judge's own test, over every triangle rather
//! than its sample. Each one that does is printed with its aspect (twice its area over its longest
//! edge squared: an equilateral triangle reads 0.87, a sliver nought), the cosine its normal makes
//! with the gradient, and the worst cosine any of its corners' own normals makes with it.
//!
//! `cargo run --release -p fieldform-field --example facing_in_probe [shape] [detail]`

use fieldform_field::{tessellate, Cancel, Progress, ScalarField};
use fieldform_scene::MeshDetail;
use nalgebra::{Point3, Vector3};

struct Sdf<F: Fn(Point3<f64>) -> f64 + Send + Sync>(F);

impl<F: Fn(Point3<f64>) -> f64 + Send + Sync> ScalarField for Sdf<F> {
    fn distance(&self, p: Point3<f64>) -> f64 {
        (self.0)(p)
    }
}

fn gradient(field: &dyn ScalarField, p: Point3<f64>, h: f64) -> Vector3<f64> {
    let d = |o: Vector3<f64>| field.distance(p + o) - field.distance(p - o);
    Vector3::new(d(Vector3::x() * h), d(Vector3::y() * h), d(Vector3::z() * h)).normalize()
}

fn main() {
    let shape = std::env::args().nth(1).unwrap_or_else(|| "torus".into());
    let detail = match std::env::args().nth(2).as_deref() {
        Some("Coarse") => MeshDetail::Coarse,
        Some("Full") => MeshDetail::Full,
        _ => MeshDetail::Normal,
    };
    let sphere = |c: Point3<f64>, r: f64| move |p: Point3<f64>| (p - c).norm() - r;
    let (ra, rb) = (sphere(Point3::new(-5.0, 0.0, 0.0), 10.0), sphere(Point3::new(5.0, 0.0, 0.0), 10.0));
    let (field, half): (Box<dyn ScalarField + Sync>, Vector3<f64>) = match shape.as_str() {
        "ball" => (Box::new(Sdf(sphere(Point3::origin(), 10.0))), Vector3::repeat(10.0)),
        "lens" => (Box::new(Sdf(move |p| ra(p).max(rb(p)))), Vector3::new(5.0, 8.7, 8.7)),
        "grown" => {
            let half_box = Vector3::new(10.0, 15.0, 20.0);
            let f = move |p: Point3<f64>| {
                let q = p.coords.abs() - half_box;
                q.sup(&Vector3::zeros()).norm() + q.max().min(0.0) - 3.0
            };
            (Box::new(Sdf(f)), half_box.add_scalar(3.0))
        }
        _ => (
            Box::new(Sdf(|p: Point3<f64>| (p.x.hypot(p.y) - 30.0).hypot(p.z) - 5.0)),
            Vector3::new(35.0, 35.0, 5.0),
        ),
    };
    let bounds = (Point3::from(-half), Point3::from(half));
    let tolerance = detail.tolerance(2.0 * half.max());
    let improve = std::env::var_os("SHAPED").is_some();
    let reduce = std::env::var_os("REDUCED").is_some();
    let done = tessellate(field.as_ref(), bounds, &tolerance, improve || reduce, reduce, &Cancel::new(), &Progress::default())
        .expect("meshes");
    let mesh = done.mesh;
    let step = tolerance.chord_mm * 1e-2;
    let mut inward = Vec::new();
    for t in &mesh.triangles {
        let [a, b, c] = t.map(|i| mesh.positions[i as usize]);
        let n = (b - a).cross(&(c - a));
        if n.norm() == 0.0 {
            continue;
        }
        let middle = Point3::from((a.coords + b.coords + c.coords) / 3.0);
        let g = gradient(field.as_ref(), middle, step);
        let cos = n.normalize().dot(&g);
        if cos < 0.0 {
            let longest = (b - a).norm().max((c - b).norm()).max((a - c).norm());
            let aspect = n.norm() / (longest * longest);
            let corners = t.map(|i| mesh.normals[i as usize].dot(&g)).into_iter().fold(1.0_f64, f64::min);
            inward.push((aspect, cos, corners, longest / tolerance.chord_mm, middle));
        }
    }
    println!(
        "{shape} at {}: {} triangles, {} facing in (chord {:.4} mm)",
        detail.label(),
        mesh.triangles.len(),
        inward.len(),
        tolerance.chord_mm
    );
    // For each folded triangle, the flip across each of its edges, judged as the shape pass judges
    // it: the smallest angle before and after, whether the new edge exists, and whether both new
    // triangles face out.
    let angle = |a: Point3<f64>, b: Point3<f64>, c: Point3<f64>| {
        let mut w = std::f64::consts::PI;
        for (p, q, r) in [(a, b, c), (b, c, a), (c, a, b)] {
            w = w.min((q - p).normalize().dot(&(r - p).normalize()).clamp(-1.0, 1.0).acos());
        }
        w.to_degrees()
    };
    let mut by_edge: std::collections::HashMap<(u32, u32), Vec<usize>> = Default::default();
    for (i, t) in mesh.triangles.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            by_edge.entry((a.min(b), a.max(b))).or_default().push(i);
        }
    }
    let outward = |t: [u32; 3]| {
        let [a, b, c] = t.map(|i| mesh.positions[i as usize]);
        let n = (b - a).cross(&(c - a));
        let m = Point3::from((a.coords + b.coords + c.coords) / 3.0);
        n.dot(&gradient(field.as_ref(), m, step)) > 0.0
    };
    let mut shown = 0;
    for (i, t) in mesh.triangles.iter().enumerate() {
        if outward(*t) || shown >= 4 {
            continue;
        }
        shown += 1;
        let p = |v: u32| mesh.positions[v as usize];
        println!("  folded {:?}: angle {:.3} deg", t, angle(p(t[0]), p(t[1]), p(t[2])));
        for k in 0..3 {
            let (a, c, b) = (t[k], t[(k + 1) % 3], t[(k + 2) % 3]);
            let users = &by_edge[&(a.min(c), a.max(c))];
            let Some(&j) = users.iter().find(|&&j| j != i) else { continue };
            let other = mesh.triangles[j];
            let d = other.iter().copied().find(|v| *v != a && *v != c).unwrap();
            let before = angle(p(a), p(b), p(c)).min(angle(p(a), p(c), p(d)));
            let (one, two) = ([b, a, d], [b, d, c]);
            let after = angle(p(one[0]), p(one[1]), p(one[2])).min(angle(p(two[0]), p(two[1]), p(two[2])));
            let exists = by_edge.contains_key(&(b.min(d), b.max(d)));
            println!(
                "    across {a}-{c} ({} users, edge {:.2} chords): neighbour faces out {}, before {before:.3}, after {after:.3}, new edge exists {exists}, new pair faces out {} {}",
                users.len(),
                (p(a) - p(c)).norm() / tolerance.chord_mm,
                outward(other),
                outward(one),
                outward(two),
            );
        }
    }
    inward.sort_by(|x, y| x.0.total_cmp(&y.0));
    for (aspect, cos, corners, long, at) in &inward {
        println!(
            "  aspect {aspect:.4}  cos {cos:+.3}  corners' worst {corners:+.3}  longest {long:.2} chords  at ({:.3}, {:.3}, {:.3})",
            at.x, at.y, at.z
        );
    }
}

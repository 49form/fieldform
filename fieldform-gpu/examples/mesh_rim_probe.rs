// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! How far an imported mesh's bake stands from the mesh, and a picture of it traced on the CPU.
//!
//! Points spread over the mesh by area, which the bake should read nought at: how far off it
//! reads them, in the cells beside a crease and in the rest, and a quarter of a cell either side
//! of the mesh how far it is from the mesh's own distance and how often on the wrong side. The
//! bake is made as the viewport makes an import's (`leaf_field` in the application), and read
//! through `BakedField::sample`, which is the shader's read (`gpu_matches_cpu`).
//!
//! On an import of NIST's FTC-07 (27,038 triangles, 312 mm long) at 256 cells, 1.376 mm each,
//! on the mesh in millimetres:
//!
//! ```text
//!                                          mean     p99     p99.9   max     wrong side at -/+ a quarter cell
//! every plane's largest, values blended    0.0045   0.1112  0.3067  0.8523  85, 314 of 400,000
//! sides read apart, slopes in the blend    0.0012   0.0270  0.1084  0.3183  0, 0
//! ```
//!
//! The first is what drew every small hole's rim in scallops. What is left in the second is a
//! fillet smaller than a cell, which no crease marks, and a corner where a convex edge meets a
//! concave one.
//!
//! `cargo run --release -p fieldform-gpu --example mesh_rim_probe -- <file.fform> [cells] [out.png] [eye] [target]`

use fieldform_field::{MeshField, ScalarField};
use fieldform_gpu::{BakedField, BakedFieldSource};
use nalgebra::{Point3, Vector3};
use rayon::prelude::*;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

fn marked(b: &BakedField, p: Point3<f64>) -> bool {
    let g = [
        ((p.x - b.lo.x) / b.cell.x).clamp(0.0, (b.dims[0] - 1) as f64),
        ((p.y - b.lo.y) / b.cell.y).clamp(0.0, (b.dims[1] - 1) as f64),
        ((p.z - b.lo.z) / b.cell.z).clamp(0.0, (b.dims[2] - 1) as f64),
    ];
    let base = [g[0].floor() as usize, g[1].floor() as usize, g[2].floor() as usize];
    for c in 0..8 {
        let i = (base[0] + (c & 1)).min(b.dims[0] - 1);
        let j = (base[1] + ((c >> 1) & 1)).min(b.dims[1] - 1);
        let k = (base[2] + ((c >> 2) & 1)).min(b.dims[2] - 1);
        let n = b.normals[(k * b.dims[1] + j) * b.dims[0] + i];
        if n[0] * n[0] + n[1] * n[1] + n[2] * n[2] > 2.0 {
            return true;
        }
    }
    false
}

fn stats(label: &str, mut v: Vec<f64>, cell: f64) {
    if v.is_empty() {
        println!("{label}: none");
        return;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let at = |q: f64| v[((v.len() - 1) as f64 * q) as usize];
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    println!(
        "{label}: n {:>7}  mean {:.4}  p50 {:.4}  p90 {:.4}  p99 {:.4}  p99.9 {:.4}  max {:.4} mm  (max {:.2} cells)",
        v.len(),
        mean,
        at(0.5),
        at(0.9),
        at(0.99),
        at(0.999),
        at(1.0),
        at(1.0) / cell
    );
}

fn point(s: &str) -> Point3<f64> {
    let v: Vec<f64> = s.split(',').map(|n| n.trim().parse().expect("a number")).collect();
    Point3::new(v[0], v[1], v[2])
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("a document");
    let cells: usize = args.get(2).map(|s| s.parse().expect("cells")).unwrap_or(256);
    let (doc, _archive) = fieldform_io::open(std::path::Path::new(path)).expect("the document opens");
    let data = doc.meshes.values().next().expect("a mesh in the document");
    let positions: Vec<Point3<f64>> = data.positions.iter().map(|p| Point3::new(p[0], p[1], p[2])).collect();
    let triangles = data.triangles.clone();
    let field = MeshField::from_mesh(positions.clone(), triangles.clone()).expect("a closed mesh");
    let (lo, hi) = data.bounds().expect("bounds");
    let (lo, hi) = (Point3::new(lo[0], lo[1], lo[2]), Point3::new(hi[0], hi[1], hi[2]));
    let margin = (hi - lo).norm() * 0.05;
    let m = Vector3::repeat(margin);
    let bounds = (lo - m, hi + m);
    let band = (bounds.1 - bounds.0).norm() * 0.15;
    let started = std::time::Instant::now();
    let baked = BakedField::new(&field, bounds, cells, band);
    let cell = baked.cell.x;
    println!(
        "{} triangles, {cells} cells, cell {:.4} mm, dims {:?}, {} MB, baked in {:.2} s",
        triangles.len(),
        cell,
        baked.dims,
        baked.size_bytes() >> 20,
        started.elapsed().as_secs_f64()
    );

    // Points on the mesh, by area.
    let areas: Vec<f64> = triangles
        .iter()
        .map(|t| {
            let (a, b, c) = (positions[t[0] as usize], positions[t[1] as usize], positions[t[2] as usize]);
            (b - a).cross(&(c - a)).norm() * 0.5
        })
        .collect();
    let total: f64 = areas.iter().sum();
    let mut cumulative = Vec::with_capacity(areas.len());
    let mut run = 0.0;
    for a in &areas {
        run += a;
        cumulative.push(run);
    }
    let n = 400_000usize;
    let mut rng = Lcg(0x9E3779B97F4A7C15);
    let probes: Vec<(Point3<f64>, Vector3<f64>)> = (0..n)
        .map(|_| {
            let r = rng.next() * total;
            let i = cumulative.partition_point(|c| *c < r).min(triangles.len() - 1);
            let t = triangles[i];
            let (a, b, c) = (positions[t[0] as usize], positions[t[1] as usize], positions[t[2] as usize]);
            let (mut u, mut v) = (rng.next(), rng.next());
            if u + v > 1.0 {
                u = 1.0 - u;
                v = 1.0 - v;
            }
            let p = a + (b - a) * u + (c - a) * v;
            let normal = (b - a).cross(&(c - a)).normalize();
            (p, normal)
        })
        .collect();

    let reads: Vec<(f64, bool)> = probes.par_iter().map(|(p, _)| (baked.sample(*p).abs(), marked(&baked, *p))).collect();
    stats("on the mesh, every point      ", reads.iter().map(|r| r.0).collect(), cell);
    stats("on the mesh, in a crease cell ", reads.iter().filter(|r| r.1).map(|r| r.0).collect(), cell);
    stats("on the mesh, in a plain cell  ", reads.iter().filter(|r| !r.1).map(|r| r.0).collect(), cell);

    // A quarter of a cell either side of the mesh: how far the bake is from the mesh's own
    // distance there, and how often it has the wrong sign.
    for side in [-0.25, 0.25] {
        let off: Vec<(f64, bool, bool)> = probes
            .par_iter()
            .map(|(p, normal)| {
                let q = p + normal * (side * cell);
                let truth = field.distance(q);
                let read = baked.sample(q);
                (
                    (read - truth).abs(),
                    truth.abs() > 0.15 * cell && (read > 0.0) != (truth > 0.0),
                    marked(&baked, q),
                )
            })
            .collect();
        let wrong = off.iter().filter(|o| o.1).count();
        let wrong_crease = off.iter().filter(|o| o.1 && o.2).count();
        let crease = off.iter().filter(|o| o.2).count();
        println!(
            "{side:+.2} cell off the mesh: wrong side at {wrong} of {n} ({wrong_crease} of {crease} in crease cells)"
        );
        stats("    error, every point        ", off.iter().map(|o| o.0).collect(), cell);
        stats("    error, in a crease cell   ", off.iter().filter(|o| o.2).map(|o| o.0).collect(), cell);
    }

    // A picture, traced on the CPU through the read the shader makes.
    let Some(out) = args.get(3) else { return };
    let eye = args.get(4).map(|s| point(s)).unwrap_or(Point3::new(108.0, -84.0, 94.0));
    let target = args.get(5).map(|s| point(s)).unwrap_or(Point3::new(114.3, -104.14, 82.0));
    let (w, h) = (1024u32, 817u32);
    let forward = (target - eye).normalize();
    let right = forward.cross(&Vector3::y()).normalize();
    let up = right.cross(&forward);
    let half = (45.0f64.to_radians() * 0.5).tan();
    let source = BakedFieldSource(baked.clone());
    let eps = 2e-3;
    let pixels: Vec<[u8; 3]> = (0..w * h)
        .into_par_iter()
        .map(|i| {
            let (x, y) = (i % w, i / w);
            let u = ((x as f64 + 0.5) / w as f64 * 2.0 - 1.0) * half * w as f64 / h as f64;
            let v = (1.0 - (y as f64 + 0.5) / h as f64 * 2.0) * half;
            let dir = (forward + right * u + up * v).normalize();
            let mut t = 0.0;
            for _ in 0..400 {
                let p = eye + dir * t;
                let d = source.distance(p);
                if d < eps {
                    let n = baked.sample_normal(p);
                    let lit = (0.25 + 0.75 * n.dot(&-dir).max(0.0)).min(1.0);
                    let c = (lit * 255.0) as u8;
                    return [c, (c as f64 * 0.8) as u8, (c as f64 * 0.7) as u8];
                }
                t += d.max(eps) * 0.9;
                if t > 400.0 {
                    break;
                }
            }
            [40, 44, 52]
        })
        .collect();
    let mut image = image::RgbImage::new(w, h);
    for (i, px) in pixels.iter().enumerate() {
        image.put_pixel(i as u32 % w, i as u32 / w, image::Rgb(*px));
    }
    image.save(out).expect("the picture saves");
    println!("wrote {out}");
}

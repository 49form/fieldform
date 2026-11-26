// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! Whether a sweep's divisor holds its reading: how fast the reading rises before it is divided,
//! against the number it is divided by.
//!
//! A sweep under a law or over a window reads its whole value divided by one number, the
//! stretch, and the contract is that what is left rises no faster than one a millimetre. So the
//! reading's own rate, which is the field's gradient times the stretch, must nowhere exceed the
//! stretch. Two places are asked, on paths cut evenly and unevenly:
//!
//! - **the walls**, a hair either side of the surface along rays out from the path;
//! - **just inside a cap**, where the reading is the slab and the slab reads the arc, with the
//!   window's start walked along the path so the cap sits in one segment after another.
//!
//! **The corner past a window's cap is not asked here**, though it was. A compiled sweep reads
//! its section from a baked grid, whose own interpolation rises up to two in a hundred near the
//! section's corners while its value stays short of the distance by the bake's margin, so a
//! gradient taken there reads the bake and not the corner. The field's own test,
//! `past_a_windows_cap_the_reading_claims_no_more_room_than_there_is`, asks it of a section
//! read exactly: 1.017 with the corner taken as a hypotenuse, under one since it was not.
//!
//! `has` is the divisor the sweep has. `expects` is worked out here, apart from it: the bend
//! read within each leg, as the rate the section planes turn at between one joint and the next,
//! with the frame's lean off the leg. A section landed on its own plane is divided by that, so
//! the two columns agree but for the frame's twist, which `expects` leaves out. While the bend
//! was read at the joints they parted on an uneven cut, and a cap's reading rose past the first:
//! 2.78 where it was divided by 1.85 with every third point out. A reading across a step is a
//! difference over nothing and is left out above fifty.
//!
//! Run with: `cargo run --release -p fieldform-field --example sweep_divisor_probe`

use fieldform_field::{GraphField, ScalarField, Spine};
use fieldform_scene::{Curve, CurveId, Document, Graph, Node, Outline, ParamRef, Section, SweepLaw, Taper};
use nalgebra::{Point3, Vector3};

/// The cubic of `sweep_joint_steps`, flattened as the field flattens it.
fn cubic() -> Vec<Point3<f64>> {
    let id = CurveId::new();
    let curve = Curve::new(
        id,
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
    .expect("a cubic");
    Spine::of_curve(&curve, 0.01).points().to_vec()
}

/// A square of half-side `half` swept square to a polyline, with the field, its divisor, and
/// the path where the solid stands.
struct Swept {
    field: GraphField,
    has: f64,
    spine: Vec<Point3<f64>>,
    arcs: Vec<f64>,
}

impl Swept {
    fn new(points: &[Point3<f64>], half: f64, law: &SweepLaw) -> Option<Self> {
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
        doc.curves.insert(path, Curve::polyline(path, "Path", points.to_vec(), false).expect("a path"));
        let mut graph = Graph::empty();
        graph.add(Node::Sweep {
            rims: Default::default(),
            outline: Outline::closed(profile),
            spine: path.into(),
            section: Section::Square,
            law: law.clone(),
        });
        let field = GraphField::compile_graph(&doc, &graph, 0.01).ok()?;
        let outline = Outline::closed(profile);
        let has = fieldform_field::sweep_stretch(&doc, &outline, path, &Section::Square, law);
        let offset = fieldform_field::sweep_offset(&doc, &outline, path)?;
        let spine: Vec<Point3<f64>> = points.iter().map(|p| p + offset).collect();
        let mut arcs = vec![0.0f64];
        for w in spine.windows(2) {
            arcs.push(arcs.last().unwrap() + (w[1] - w[0]).norm());
        }
        Some(Self { field, has, spine, arcs })
    }

    fn length(&self) -> f64 {
        *self.arcs.last().unwrap()
    }

    /// The place on the path at an arc, and the direction of the leg it is on.
    fn at(&self, arc: f64) -> (Point3<f64>, Vector3<f64>) {
        let i = (self.arcs.partition_point(|a| *a <= arc).max(1) - 1).min(self.spine.len() - 2);
        let e = (self.spine[i + 1] - self.spine[i]).normalize();
        (self.spine[i] + e * (arc - self.arcs[i]), e)
    }

    /// The field's gradient by central differences `h` apart.
    fn gradient(&self, p: Point3<f64>, h: f64) -> Vector3<f64> {
        let d = |v: Vector3<f64>| self.field.distance(p + v * h) - self.field.distance(p - v * h);
        Vector3::new(d(Vector3::x()), d(Vector3::y()), d(Vector3::z())) / (2.0 * h)
    }
}

/// A path to ask: its name, its points, half the square's side, the window in percent, and how
/// far apart the rays stand along it.
type Case<'a> = (&'a str, Vec<Point3<f64>>, f64, (f64, f64), f64);

/// Two directions square to `e`, for rays out from the path.
fn across(e: Vector3<f64>) -> (Vector3<f64>, Vector3<f64>) {
    let e1 = e.cross(&Vector3::new(0.3, 0.5, 0.8).normalize()).normalize();
    (e1, e.cross(&e1))
}

/// The bend read at the joints, as the divisor reads it; the bend within a segment; and the
/// least cosine between a leg and the frame's tangent at either of its ends.
fn bend_of(pts: &[Point3<f64>]) -> (f64, f64, f64) {
    let n = pts.len();
    let dir = |i: usize| (pts[i + 1] - pts[i]).normalize();
    let len = |i: usize| (pts[i + 1] - pts[i]).norm();
    let tangent = |i: usize| -> Vector3<f64> {
        if i == 0 {
            dir(0)
        } else if i == n - 1 {
            dir(n - 2)
        } else {
            (dir(i - 1) + dir(i)).normalize()
        }
    };
    let mut at_joints: f64 = 0.0;
    for i in 1..n - 1 {
        let turn = dir(i - 1).dot(&dir(i)).clamp(-1.0, 1.0).acos();
        at_joints = at_joints.max(turn / (0.5 * (len(i - 1) + len(i))));
    }
    let (mut within, mut cos_least) = (0.0f64, 1.0f64);
    for i in 0..n - 1 {
        let (t0, t1) = (tangent(i), tangent(i + 1));
        // The mix of the two is shortest half way, where it is their mean.
        within = within.max((t1 - t0).norm() / (len(i) * ((t0 + t1) * 0.5).norm()));
        cos_least = cos_least.min(dir(i).dot(&t0)).min(dir(i).dot(&t1));
    }
    (at_joints, within, cos_least)
}

fn main() {
    let lit = ParamRef::Literal;
    let fine = cubic();
    let uneven: Vec<Point3<f64>> = fine.iter().enumerate().filter(|(i, _)| i % 3 != 1).map(|(_, p)| *p).collect();
    // Every path sets off upward from the origin, which is the middle of the square as drawn:
    // a path that set off from beside it would carry the section on an arm, and the reach the
    // bend is measured against would be the arm's.
    let a = 5f64.to_radians();
    let short = vec![
        Point3::origin(),
        Point3::new(0.0, 0.0, 10.0),
        Point3::new(a.sin(), 0.0, 10.0 + a.cos()),
        Point3::new(a.sin() + 10.0 * (2.0 * a).sin(), 0.0, 10.0 + a.cos() + 10.0 * (2.0 * a).cos()),
    ];
    let paths: Vec<Case> = vec![
        ("the cubic as the field cuts it, 200 mm square", fine.clone(), 100.0, (20.0, 75.0), 1.0),
        ("the cubic as the field cuts it, 120 mm square", fine, 60.0, (20.0, 75.0), 1.0),
        ("every third point out, 120 mm square", uneven, 60.0, (20.0, 75.0), 1.0),
        ("a 1 mm leg between 10 mm legs, 10 mm square", short, 5.0, (10.0, 90.0), 0.05),
    ];

    println!("The walls: the reading's rate a hair either side of the surface.\n");
    println!(
        "{:<46} {:<8} {:>9} {:>9} {:>7} {:>7} {:>9} {:>7}",
        "path", "law", "1/joints", "1/within", "has", "rises", "over has", "rays"
    );
    for (name, points, half, window, apart) in &paths {
        let (at_joints, within, _) = bend_of(points);
        let extent = [lit(window.0), lit(window.1)];
        let laws = [
            ("turned", SweepLaw { twist: lit(90.0), extent, ..Default::default() }),
            ("scaled", SweepLaw { taper: Taper::Scale(lit(0.34)), extent, ..Default::default() }),
            ("neither", SweepLaw { extent, ..Default::default() }),
        ];
        for (law_name, law) in &laws {
            let Some(swept) = Swept::new(points, *half, law) else {
                println!("{name:<46} {law_name:<8} refused");
                continue;
            };
            let has = swept.has;
            let (mut rises, mut over, mut rays) = (0.0f64, 0usize, 0usize);
            let total = swept.length();
            let mut arc = (window.0 / 100.0 + 0.05) * total;
            while arc < (window.1 / 100.0 - 0.05) * total {
                let (origin, e) = swept.at(arc);
                let (e1, e2) = across(e);
                for degrees in (0..360).step_by(5) {
                    let phi = f64::from(degrees).to_radians();
                    let dir = e1 * phi.cos() + e2 * phi.sin();
                    let inside = |rho: f64| swept.field.distance(origin + dir * rho) <= 0.0;
                    let step = half * 0.005;
                    let mut rho = half * 0.2;
                    while rho < half * 1.6 {
                        if inside(rho) && !inside(rho + step) {
                            let (mut lo, mut hi) = (rho, rho + step);
                            for _ in 0..40 {
                                let mid = 0.5 * (lo + hi);
                                if inside(mid) {
                                    lo = mid;
                                } else {
                                    hi = mid;
                                }
                            }
                            for side in [-1.0, 1.0] {
                                let p = origin + dir * (0.5 * (lo + hi) + side * half * 5e-4);
                                let rate = swept.gradient(p, half * 1e-5).norm() * has;
                                if rate < 50.0 {
                                    rises = rises.max(rate);
                                    over += usize::from(rate > has);
                                }
                            }
                            rays += 1;
                            break;
                        }
                        rho += step;
                    }
                }
                arc += apart;
            }
            println!(
                "{name:<46} {law_name:<8} {:>9.1} {:>9.1} {has:>7.3} {rises:>7.3} {over:>9} {rays:>7}",
                1.0 / at_joints,
                1.0 / within,
            );
        }
    }

    println!("\nJust inside the start cap, the window's start walked from 20% to 60% of the path.\n");
    println!("{:<46} {:>7} {:>8} {:>7} {:>9}", "path", "has", "expects", "rises", "start at");
    for (name, points, half, _, _) in &paths {
        let (_, within, cos_least) = bend_of(points);
        let reach = half * 2f64.sqrt();
        let d = cos_least - within * reach;
        let expects = if d > 0.0 { 1.0 / d } else { f64::INFINITY };
        let (mut rises, mut rises_at, mut has) = (0.0f64, 0.0f64, 0.0f64);
        let mut start = 20.0;
        while start <= 60.0 {
            let law = SweepLaw { extent: [lit(start), lit(90.0)], ..Default::default() };
            if let Some(swept) = Swept::new(points, *half, &law) {
                has = swept.has;
                let (origin, e) = swept.at(start / 100.0 * swept.length() + half * 0.004);
                let (e1, e2) = across(e);
                for degrees in (0..360).step_by(3) {
                    let phi = f64::from(degrees).to_radians();
                    let dir = e1 * phi.cos() + e2 * phi.sin();
                    for k in 1..=60 {
                        let p = origin + dir * (reach * f64::from(k) / 60.0);
                        if swept.field.distance(p) >= 0.0 {
                            continue;
                        }
                        let g = swept.gradient(p, half * 1e-5);
                        // Only where the reading is the cap's own: its gradient runs along the path.
                        let rate = g.norm() * has;
                        if g.norm() > 1e-9 && g.normalize().dot(&e).abs() > 0.95 && rate < 50.0 && rate > rises {
                            rises = rate;
                            rises_at = start;
                        }
                    }
                }
            }
            start += 0.5;
        }
        println!("{name:<46} {has:>7.3} {expects:>8.3} {rises:>7.3} {rises_at:>8.1}%");
    }
}

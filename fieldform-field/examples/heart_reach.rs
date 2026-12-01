// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! **How far the bundled Taubin heart's field reads off its surface** (backlog item 185, found by
//! the flat-reading check item 171 gave Verify: the heart drew nearly black).
//!
//! The same question `cyclide_reach.rs` asks of the cyclide, of a surface with no closed-form
//! distance: the heart is sampled instead. Every edge of a fine grid over its box whose ends differ
//! in sign of `(x² + 9/4 y² + z² − 1)³ − x² z³ − 9/80 y² z³` is bisected to the surface, and a
//! point's distance is its nearest such point's -- a hair long, by the grid's spacing, so this
//! reads how much of the distance a field gives and is **not** the check that it is a bound:
//! Verify's own march is, and the bundled extensions' test runs it at every extreme of the size.
//!
//! It also fits the enclosing ellipsoid the fix reads: its centre and axes from the heart's
//! extents, scaled out until every sampled point is inside, and a little more. Its
//! `(|D (p − c)| − σ) · least axis` is one-Lipschitz and nought or less on the heart, so it never
//! reads more than the distance, and it grows.
//!
//! `cargo run --release -p fieldform-field --example heart_reach`

use fieldform_field::{ScalarField, WrittenField};
use fieldform_scene::{Expression, ParamId, WrittenClaim};
use nalgebra::{Point3, Vector3};
use std::collections::HashMap;

/// The heart in its own unit: positive outside.
fn heart(p: Vector3<f64>) -> f64 {
    let q = p.x * p.x + 2.25 * p.y * p.y + p.z * p.z - 1.0;
    q * q * q - p.x * p.x * p.z.powi(3) - 0.1125 * p.y * p.y * p.z.powi(3)
}

/// The field as it shipped until 2026-12-01: the polynomial over a bound on its gradient, held
/// between two band terms that stand in where the polynomial is flat to third order.
const SHIPPED: &str = "clamp(2 * ((x*x + 2.25*y*y + z*z - unit_sq)^3 - unit * z^3 * (x*x + 0.1125*y*y)) / (max(sqrt((x * (6 * (x*x + 2.25*y*y + z*z - unit_sq)^2 - 2 * unit * z^3))^2 + (y * (13.5 * (x*x + 2.25*y*y + z*z - unit_sq)^2 - 0.225 * unit * z^3))^2 + (z * (6 * (x*x + 2.25*y*y + z*z - unit_sq)^2 - 3 * unit * z * (x*x + 0.1125*y*y)))^2) + sqrt((x * (6 * (x*x + 2.25*y*y + z*z - unit_sq)^2 - 2 * unit * z^3))^2 + (y * (13.5 * (x*x + 2.25*y*y + z*z - unit_sq)^2 - 0.225 * unit * z^3))^2 + (z * (6 * (x*x + 2.25*y*y + z*z - unit_sq)^2 - 3 * unit * z * (x*x + 0.1125*y*y)))^2 + 2 * (6 * abs((x*x + 2.25*y*y + z*z - unit_sq)) * (4*x*x + 20.25*y*y + 4*z*z) + 13.5 * (x*x + 2.25*y*y + z*z - unit_sq)^2 + unit * abs(z) * (2.02 * z*z + 18 * (x*x + 0.1125*y*y)) + (6 * (4*x*x + 20.25*y*y + 4*z*z)^1.5 + 81 * abs((x*x + 2.25*y*y + z*z - unit_sq)) * sqrt((4*x*x + 20.25*y*y + 4*z*z)) + 40 * unit^3) * (6 * abs((x*x + 2.25*y*y + z*z - unit_sq)^3 - unit * z^3 * (x*x + 0.1125*y*y)) / (6 * (4*x*x + 20.25*y*y + 4*z*z)^1.5 + 81 * abs((x*x + 2.25*y*y + z*z - unit_sq)) * sqrt((4*x*x + 20.25*y*y + 4*z*z)) + 40 * unit^3))^(1/3) / 3) * abs((x*x + 2.25*y*y + z*z - unit_sq)^3 - unit * z^3 * (x*x + 0.1125*y*y))), 0.000001)), clamp(((x*x + 2.25*y*y + z*z - unit_sq) - z * (unit * (x*x + 0.1125*y*y))^(1/3)) / unit, -band, band) * (x*x + 0.1125*y*y)^(2/3) / ((x*x + 0.1125*y*y)^(2/3) + fade) / 2.6 - far + far * sign(((x*x + 2.25*y*y + z*z - unit_sq) - z * (unit * (x*x + 0.1125*y*y))^(1/3))), clamp(((x*x + 2.25*y*y + z*z - unit_sq) - z * (unit * (x*x + 0.1125*y*y))^(1/3)) / unit, -band, band) * (x*x + 0.1125*y*y)^(2/3) / ((x*x + 0.1125*y*y)^(2/3) + fade) / 2.6 + far + far * sign(((x*x + 2.25*y*y + z*z - unit_sq) - z * (unit * (x*x + 0.1125*y*y))^(1/3))))";

/// The text the script writes now, so a later edit to it is measured by the same run.
fn scripted() -> String {
    let script = include_str!("../../tools/extensions/algebraic-surfaces/taubin-heart.ffc");
    let line = script.lines().find(|l| l.starts_with("expression text=\"")).expect("the script writes an expression");
    let rest = &line["expression text=\"".len()..];
    rest[..rest.find('"').expect("the text is quoted")].to_string()
}

/// The surface, sampled: every grid edge whose ends differ in sign, bisected. Unit coordinates.
fn surface(n: usize) -> Vec<Vector3<f64>> {
    let lo = Vector3::new(-1.3, -0.8, -1.35);
    let hi = -lo;
    let step = (hi - lo) / n as f64;
    let at = |i: usize, j: usize, k: usize| lo + Vector3::new(i as f64 * step.x, j as f64 * step.y, k as f64 * step.z);
    let mut points = Vec::new();
    for i in 0..=n {
        for j in 0..=n {
            for k in 0..=n {
                let p = at(i, j, k);
                let fp = heart(p);
                for (di, dj, dk) in [(1, 0, 0), (0, 1, 0), (0, 0, 1)] {
                    if i + di > n || j + dj > n || k + dk > n {
                        continue;
                    }
                    let q = at(i + di, j + dj, k + dk);
                    if (fp > 0.0) == (heart(q) > 0.0) {
                        continue;
                    }
                    let (mut a, mut b) = (p, q);
                    for _ in 0..40 {
                        let m = (a + b) * 0.5;
                        if (heart(m) > 0.0) == (fp > 0.0) { a = m } else { b = m }
                    }
                    points.push((a + b) * 0.5);
                }
            }
        }
    }
    points
}

/// The least ellipsoid about the heart's extents' centre, with axes in proportion to the
/// extents, that holds every sampled point: centre, axes (unit coordinates), and the scale.
fn fit(points: &[Vector3<f64>]) -> (Vector3<f64>, Vector3<f64>) {
    let mut lo = Vector3::repeat(f64::INFINITY);
    let mut hi = Vector3::repeat(f64::NEG_INFINITY);
    for p in points {
        lo = lo.inf(p);
        hi = hi.sup(p);
    }
    let centre = (lo + hi) * 0.5;
    let half = (hi - lo) * 0.5;
    let scale = points.iter().map(|p| (p - centre).component_div(&half).norm()).fold(0.0, f64::max);
    println!(
        "extents x {:.4}..{:.4}, y {:.4}..{:.4}, z {:.4}..{:.4}; the ellipsoid through them holds the heart scaled by {scale:.4}",
        lo.x, hi.x, lo.y, hi.y, lo.z, hi.z
    );
    (centre, half * scale)
}

/// **The heart's convex hull, as the most of its supporting planes.** Each plane's
/// `n · p − h(n)` is never more than the distance, since the heart lies behind it, and along its
/// own normal it is the distance to the hull. The heart is its mirror in `x` and in `y`, so
/// `h(±nx, ±ny, nz)` is one number and the four planes read as one in `|x|` and `|y|`: only the
/// quarter of a spiral of `n` directions with `nx, ny ≥ 0` is written. `h` is the furthest
/// sampled point along `n`, or the tips on the axis, `(0, 0, ±1)`, which a grid only nears; and a
/// little more, for what lies between the samples of a smooth surface.
fn planes(points: &[Vector3<f64>], n: usize) -> Vec<(Vector3<f64>, f64)> {
    let golden = std::f64::consts::PI * (3.0 - 5f64.sqrt());
    (0..n)
        .map(|i| {
            let z = 1.0 - 2.0 * (i as f64 + 0.5) / n as f64;
            let r = (1.0 - z * z).sqrt();
            let a = golden * i as f64;
            Vector3::new(r * a.cos(), r * a.sin(), z)
        })
        .filter(|d| d.x >= 0.0 && d.y >= 0.0)
        .map(|d| {
            let tips = [Vector3::new(0.0, 0.0, 1.0), Vector3::new(0.0, 0.0, -1.0)];
            let h = points.iter().chain(tips.iter()).map(|q| d.dot(q)).fold(f64::NEG_INFINITY, f64::max);
            (d, h + 2e-4)
        })
        .collect()
}

/// The planes as the script reads them, in millimetres through `unit`.
fn planes_text(planes: &[(Vector3<f64>, f64)]) -> String {
    let terms: Vec<String> = planes
        .iter()
        .map(|(d, h)| format!("{:.4} * abs(x) + {:.4} * abs(y) + {:.4} * z - {:.4} * unit", d.x, d.y, d.z, (h * 1e4).ceil() / 1e4))
        .collect();
    nest(&terms)
}

/// **The band term without its clamp.** The shipped field reads the cube-root form
/// `Q − z (unit · w)^(1/3)`, which has no third-order flatness at the equator, only within a band
/// of the surface, because its gradient grows with `|p|` as `Q`'s does; here it is read everywhere
/// with a divisor that grows the same way past the heart's own size, `2.6 · max(1, s · |p|_E / unit)`,
/// faded near the axis as the band is, where `w^(−2/3)` makes its gradient unbounded.
fn unclamped(s: &str) -> String {
    format!(
        "((x*x + 2.25*y*y + z*z - unit_sq) - z * (unit * (x*x + 0.1125*y*y))^(1/3)) / unit * (x*x + 0.1125*y*y)^(2/3) / ((x*x + 0.1125*y*y)^(2/3) + fade) / (2.6 * max(1, {s} * sqrt(x*x + 2.25*y*y + z*z) / unit))"
    )
}

/// `max(a, max(b, ...))`, two at a time.
fn nest(terms: &[String]) -> String {
    match terms {
        [one] => one.clone(),
        [first, rest @ ..] => format!("max({first}, {})", nest(rest)),
        [] => unreachable!(),
    }
}

fn main() {
    let points = surface(320);
    println!("{} points on the heart's surface", points.len());
    let (centre, axes) = fit(&points);
    // A thousandth again, for what lies between the samples.
    let axes = axes * 1.001;
    println!(
        "ellipsoid: centre z {:.4}, axes {:.4} {:.4} {:.4} (in units of `unit`)",
        centre.z, axes.x, axes.y, axes.z
    );
    // Down, not up: a longer least axis would read past the distance.
    let least = (axes.x.min(axes.y).min(axes.z) * 1e4).floor() / 1e4;
    let ellipsoid = format!(
        "(sqrt((x / ({ax} * unit))^2 + (y / ({ay} * unit))^2 + ((z - {cz} * unit) / ({az} * unit))^2) - 1) * {least:.4} * unit",
        ax = round(axes.x),
        ay = round(axes.y),
        az = round(axes.z),
        cz = round(centre.z),
    );
    println!("the enclosing bound as the script reads it:\n  {ellipsoid}\n");
    let hulls: Vec<(usize, String)> = [64, 128, 256, 512].iter().map(|&n| {
        let p = planes(&points, n);
        (p.len(), planes_text(&p))
    }).collect();
    for (count, hull) in &hulls {
        println!("the hull of {count} planes as the script reads it:
{hull}
");
    }
    let mut variants: Vec<(String, String)> = vec![
        ("as shipped until 2026-12-01".into(), SHIPPED.to_string()),
        ("shipped, or the enclosing ellipsoid".into(), format!("max({SHIPPED}, {ellipsoid})")),
        ("as the script writes it now".into(), scripted()),
    ];
    for (count, hull) in &hulls {
        variants.push((format!("shipped, or {count} hull planes"), format!("max({SHIPPED}, {hull})")));
    }
    for s in ["0.6", "0.8", "1.0", "1.2"] {
        variants.push((format!("shipped, or the band unclamped, {s}"), format!("max({SHIPPED}, {})", unclamped(s))));
    }
    let divisor = 1.15;
    for size in [10.0, 60.0, 200.0] {
        let unit = size / 2.2764;
        let names = [
            ("held_size", size),
            ("unit", unit),
            ("unit_sq", unit * unit),
            ("band", 0.1 * unit),
            ("fade", 0.1 * f64::powf(unit, 4.0 / 3.0)),
            ("far", 4.0 * size),
        ];
        let ids: Vec<(&str, ParamId, f64)> = names.iter().map(|(n, v)| (*n, ParamId::new(), *v)).collect();
        let surface_mm: Vec<Point3<f64>> = points.iter().map(|p| Point3::from(p * unit)).collect();
        let half = Vector3::new(1.3, 0.8, 1.35) * unit;
        let scene = half.norm() * 1.05;
        let occlusion = 0.06 * scene;
        println!("size {size}: scene radius {scene:.1} mm, occlusion reads to {occlusion:.2} mm");
        // Probes outside: through twice the box, and as many again through the box itself.
        let mut probes: Vec<(Point3<f64>, f64)> = Vec::new();
        let mut i = 0u64;
        while probes.len() < 1500 {
            i += 1;
            let u = |k: f64| (i as f64 * k + 0.37).fract() * 2.0 - 1.0;
            let mut p = Vector3::new(u(0.618_034) * half.x, u(0.754_878) * half.y, u(0.569_840) * half.z);
            if !i.is_multiple_of(2) {
                p *= 2.0;
            }
            if heart(p / unit) <= 0.0 {
                continue;
            }
            let p = Point3::from(p);
            let d = surface_mm.iter().map(|q| (p - q).norm_squared()).fold(f64::INFINITY, f64::min).sqrt();
            if d > 0.02 * unit {
                probes.push((p, d));
            }
        }
        println!("  {:<38} {:>9} {:>9} {:>11} {:>11} {:>11} {:>11}", "", "most/near", "rate", "near least", "near 10%", "near median", "far least");
        for (name, text) in &variants {
            let expression = Expression::parse_field(text, &|n| ids.iter().find(|(m, ..)| *m == n).map(|(_, id, _)| *id))
                .unwrap_or_else(|e| panic!("{name}: {e:?}"));
            let values = ids.iter().map(|(_, id, v)| (*id, *v)).collect::<HashMap<_, _>>();
            let field = WrittenField::new(expression, values, divisor, Vector3::repeat(1e5), WrittenClaim::LowerBound).unwrap();
            let read = |p: Point3<f64>| field.raw(p).unwrap_or(f64::NAN);
            let (mut most, mut rate, mut far) = (0.0f64, 0.0f64, f64::INFINITY);
            let mut near = Vec::new();
            let h = 1e-4 * unit;
            for &(p, d) in &probes {
                let v = read(p);
                most = most.max(field.distance(p) / d);
                let grad = Vector3::new(
                    read(p + Vector3::x() * h) - read(p - Vector3::x() * h),
                    read(p + Vector3::y() * h) - read(p - Vector3::y() * h),
                    read(p + Vector3::z() * h) - read(p - Vector3::z() * h),
                ) / (2.0 * h);
                rate = rate.max(grad.norm());
                if d <= occlusion {
                    near.push(v / d);
                } else {
                    far = far.min(v / d);
                }
            }
            near.sort_by(f64::total_cmp);
            let pick = |f: f64| near.get(((near.len() as f64 - 1.0) * f) as usize).copied().unwrap_or(f64::NAN);
            println!(
                "  {name:<38} {most:>9.3} {rate:>9.3} {:>11.3} {:>11.3} {:>11.3} {far:>11.3}",
                pick(0.0),
                pick(0.1),
                pick(0.5)
            );
        }
    }
}

/// Four decimals, rounded up in the last place so a rounded axis never shrinks the ellipsoid.
fn round(v: f64) -> String {
    format!("{:.4}", (v * 1e4).ceil() / 1e4)
}

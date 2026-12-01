// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! **How far the bundled Dupin cyclide's field reads off its surface, against the exact
//! distance** (backlog item 171: "the ambient occlusion literally overshadows everything").
//!
//! The extension writes the cyclide as its quartic `F` over a normaliser `G` that is the
//! gradient's size on the surface, saturated by a cap: `F / sqrt(G² + (F/R)²)`, which never reads
//! more than `R`. The occlusion asks the field a few millimetres off every surface and the soft
//! shadow far further, and read past `R` either takes the cap for material close by. So what this
//! prints, for each way of writing the cap, is the two things that decide it:
//!
//! - **Is it still a bound** -- the largest reading over the divisor against the true distance
//!   (must not pass 1), and the largest rate of the reading (must not pass the divisor).
//! - **How much of the distance it reads** where the occlusion and the shadow look: the reading
//!   (the divisor put back, as the shading does) over the true distance, between 0.5 mm and the
//!   occlusion's reach, and from there to the scene's size.
//!
//! The true distance is exact, not sampled from a mesh: the solid is the union of the balls
//! centred on the ellipse `(a cos t, b sin t, 0)` with radius `μ − c cos t`, so outside it the
//! distance is `min over t of |p − C(t)| − r(t)`, read here on 4096 parameters and refined by a
//! golden-section search about the least few.
//!
//! **What it found, 2026-11-30.** As shipped the field was a bound and read, at a ring of 60 with
//! a tube of 5, a sixth of the distance at worst where the occlusion looks and under a hundredth
//! beyond: the still drew it black. Lifting the cap outside the solid is *not* a bound -- the
//! quartic over its normaliser overstates off the thin side, three times over at that ring -- so
//! the cap stays, and three readings that grow are taken beside it: the annulus every tube centre
//! lies in, the same with the tube's radius graded along it, and the torus the cyclide is the
//! inversion of. Their most is still a bound (rate at most 1.11 under a divisor of 1.3) and reads
//! half the distance at worst near the surface and four fifths of it beyond, at that ring; the
//! extension ships it.
//!
//! `cargo run --release -p fieldform-field --example cyclide_reach`

use fieldform_field::{ScalarField, WrittenField};
use fieldform_scene::{Expression, ParamId, WrittenClaim};
use nalgebra::{Point3, Vector3};
use std::collections::HashMap;

/// The extension's own numbers, held as its script holds them.
struct Cyclide {
    ring: f64,
    tube: f64,
    swell: f64,
}

impl Cyclide {
    fn held(ring: f64, tube: f64, swell: f64) -> Self {
        let ring = ring.clamp(12.0, 60.0);
        let tube = tube.clamp(5.0, 18f64.min(0.85 * ring));
        let swell = swell.clamp(0.0, 8f64.min(0.85 * tube));
        Self { ring, tube, swell }
    }

    fn b(&self) -> f64 {
        (self.ring * self.ring - self.swell * self.swell).sqrt()
    }

    /// The names the script declares, with their values.
    fn names(&self) -> Vec<(&'static str, f64)> {
        let (a, m, c) = (self.ring, self.tube, self.swell);
        let b_sq = a * a - c * c;
        vec![
            ("held_ring", a),
            ("held_tube", m),
            ("held_swell", c),
            ("b_sq", b_sq),
            ("b_axis", b_sq.sqrt()),
            ("shift", a * c / m),
            ("gap", (m * m - c * c) * (a * a - m * m) / (m * m)),
            ("reach", (m - c).min(a - m)),
            ("fat", m + c),
            ("hole", a - m),
            ("inv_o", self.inversion().0),
            ("inv_m", self.inversion().1),
            ("inv_big", self.inversion().2),
            ("inv_far", self.inversion().3),
            ("inv_k2", self.inversion().4),
        ]
    }

    /// **The torus this cyclide inverts to.** Inverted about `O = (o, 0, 0)` with `k² = λ`, the balls
    /// along the ellipse become balls of radius one along a circle -- a torus -- where `o` makes
    /// `|C(t) − O|² − r(t)²` a constant multiple `λ` of `r(t)`. Returns `o`, the torus's centre
    /// along x from `O`, its spine's radius, and the furthest any of it lies from `O`.
    fn inversion(&self) -> (f64, f64, f64, f64, f64) {
        let (a, b, m, c) = (self.ring, self.b(), self.tube, self.swell);
        let s = (m * m - c * c).sqrt();
        let o = c * (m * m + b * b) / (a * m + b * s);
        let lambda = 2.0 * b * (a * b - m * s) / (a * m + b * s);
        // The images of the balls at t = 0 and t = π, which are the spine's two ends on x.
        let near = (a - o) / (m - c);
        let far = -(a + o) / (m + c);
        let centre = 0.5 * (near + far);
        let spine = 0.5 * (near - far);
        // Every ball's image, not only the two ends, is on that circle with radius one: what makes
        // the inverse a torus, checked rather than trusted.
        for i in 0..64 {
            let t = i as f64 * std::f64::consts::TAU / 64.0;
            let (cx, cy, r) = (a * t.cos() - o, b * t.sin(), m - c * t.cos());
            let d = cx * cx + cy * cy - r * r;
            let (ix, iy) = (lambda * cx / d, lambda * cy / d);
            let off = ((ix - centre).hypot(iy) - spine).abs().max((lambda * r / d - 1.0).abs());
            assert!(off < 1e-9 * spine.max(1.0), "t {t}: the image is {off} off the torus");
        }
        (o, centre, spine, centre.abs() + spine + 1.0, lambda)
    }

    /// The exact distance from a point outside the solid to it.
    fn outside_distance(&self, p: Point3<f64>) -> f64 {
        let (a, b, m, c) = (self.ring, self.b(), self.tube, self.swell);
        let g = |t: f64| {
            let centre = Vector3::new(a * t.cos(), b * t.sin(), 0.0);
            (p.coords - centre).norm() - (m - c * t.cos())
        };
        const N: usize = 4096;
        let step = std::f64::consts::TAU / N as f64;
        let mut best: Vec<(f64, f64)> = (0..N).map(|i| (g(i as f64 * step), i as f64 * step)).collect();
        best.sort_by(|x, y| x.0.total_cmp(&y.0));
        best.iter()
            .take(4)
            .map(|&(_, t0)| {
                let (mut lo, mut hi) = (t0 - step, t0 + step);
                for _ in 0..60 {
                    let m1 = lo + (hi - lo) * 0.381_966;
                    let m2 = hi - (hi - lo) * 0.381_966;
                    if g(m1) < g(m2) { hi = m2 } else { lo = m1 }
                }
                g(0.5 * (lo + hi))
            })
            .fold(f64::INFINITY, f64::min)
    }

    fn written(&self, text: &str, divisor: f64) -> WrittenField {
        let names = self.names();
        let ids: Vec<(&str, ParamId, f64)> = names.iter().map(|(n, v)| (*n, ParamId::new(), *v)).collect();
        let expression = Expression::parse_field(text, &|name| ids.iter().find(|(n, ..)| *n == name).map(|(_, id, _)| *id))
            .unwrap_or_else(|e| panic!("{text}: {e:?}"));
        let values = ids.iter().map(|(_, id, v)| (*id, *v)).collect::<HashMap<_, _>>();
        WrittenField::new(expression, values, divisor, Vector3::repeat(1e5), WrittenClaim::LowerBound).unwrap()
    }
}

const F: &str = "((x*x + y*y + z*z + b_sq - held_tube*held_tube)^2 - 4 * (held_ring * x - held_swell * held_tube)^2 - 4 * b_sq * y*y)";
const G: &str = "(4 * held_tube * ((x - shift)^2 + y*y + z*z + gap))";

fn main() {
    let capped = format!("{F} / sqrt({G}^2 + ({F} / reach)^2)");
    // The cap where it is needed and nowhere else: inside, the thin side's core, where `F` has its
    // least and `F / G` reads deepest; outside, the hole.
    let split = |out: &str| format!("{F} / sqrt({G}^2 + (min({F}, 0) / reach)^2 + (max({F}, 0) / ({out}))^2)");
    let annulus = "sqrt(max(b_axis - sqrt(x*x + y*y), sqrt(x*x + y*y) - held_ring, 0)^2 + z*z) - fat";
    // The annulus again, the tube's radius graded along it: `r(t) = μ − (c/a)·C_x` and
    // `C_x ≥ x − |p − C|` make `|p − C| − r(t) ≥ (1 − c/a)·|p − C| + (c/a)·x − μ`, and every centre
    // lies in the annulus. Its rate is `(1 − c/a) + c/a`, one.
    let graded = "(1 - held_swell / held_ring) * sqrt(max(b_axis - sqrt(x*x + y*y), sqrt(x*x + y*y) - held_ring, 0)^2 + z*z) + held_swell / held_ring * x - held_tube";
    // Read in the torus the cyclide inverts to: `|p − O| · d_T(p′) / max |q′ − O|` never
    // overstates, since inversion scales every length by `k² / (|p − O| |q − O|)`.
    let inverted = "sqrt((x - inv_o)^2 + y*y + z*z) * (sqrt((sqrt((inv_k2 * (x - inv_o) / ((x - inv_o)^2 + y*y + z*z) - inv_m)^2 + (inv_k2 * y / ((x - inv_o)^2 + y*y + z*z))^2) - inv_big)^2 + (inv_k2 * z / ((x - inv_o)^2 + y*y + z*z))^2) - 1) / inv_far";
    let variants: Vec<(String, String)> = vec![
        ("as shipped: capped at reach".into(), capped.clone()),
        ("capped, or the annulus".into(), format!("max({capped}, {annulus})")),
        ("capped, the annulus or the inverted torus".into(), format!("max({capped}, {annulus}, {inverted})")),
        ("capped or the graded annulus".into(), format!("max({capped}, {graded})")),
        ("capped, graded annulus or inverted torus".into(), format!("max({capped}, {graded}, {inverted})")),
        ("capped, both annuli or the inverted torus".into(), format!("max({capped}, {annulus}, {graded}, {inverted})")),
        ("the inverted torus alone".into(), inverted.to_string()),
        ("outside capped at the hole".into(), split("hole")),
        ("outside capped at the hole, or the annulus".into(), format!("max({}, {annulus})", split("hole"))),
        ("outside capped at twice the hole".into(), split("2 * hole")),
        ("outside capped at the ring".into(), split("held_ring")),
    ];
    let shapes = [(22.0, 9.0, 4.0), (22.0, 6.0, 4.0), (60.0, 5.0, 4.0), (12.0, 10.0, 8.0), (40.0, 18.0, 0.0), (30.0, 12.0, 8.0)];
    let divisor = 1.3;
    for (ring, tube, swell) in shapes {
        let cyc = Cyclide::held(ring, tube, swell);
        let (a, m, c) = (cyc.ring, cyc.tube, cyc.swell);
        let half = Vector3::new(a + m + c + 2.0, cyc.b() + m + c + 2.0, m + c + 2.0);
        // The shading's own reaches: the occlusion at 0.06 of the scene's radius, the shadow to
        // three times it.
        let scene = half.norm() * 1.05;
        let occlusion = 0.06 * scene;
        println!(
            "\nring {a}, tube {m}, swell {c}: thinnest tube {:.1} mm, scene radius {scene:.0} mm, occlusion reads to {occlusion:.1} mm",
            m - c
        );
        // Probes outside the solid: scattered through twice the box, kept where the true distance
        // is over nought.
        let mut probes: Vec<(Point3<f64>, f64)> = Vec::new();
        let mut i = 0u64;
        while probes.len() < 3000 {
            i += 1;
            let u = |k: f64| (i as f64 * k + 0.37).fract() * 2.0 - 1.0;
            let p = Point3::new(u(0.618_034) * half.x * 2.0, u(0.754_878) * half.y * 2.0, u(0.569_840) * half.z * 2.0);
            // And as many again close to the surface, where the occlusion reads.
            let p = if i.is_multiple_of(2) { Point3::from(p.coords * 0.5) } else { p };
            let d = cyc.outside_distance(p);
            if d > 0.05 {
                probes.push((p, d));
            }
        }
        println!("  {:<46} {:>9} {:>9} {:>14} {:>14} {:>14}", "", "most/true", "rate", "near: least", "near: median", "far: least");
        for (name, text) in &variants {
            let field = cyc.written(text, divisor);
            let read = |p: Point3<f64>| field.raw(p).unwrap_or(f64::NAN);
            let mut most = 0.0f64;
            let mut rate = 0.0f64;
            let mut near: Vec<f64> = Vec::new();
            let mut far = f64::INFINITY;
            let h = 1e-4;
            for &(p, d) in &probes {
                let v = read(p);
                most = most.max(field.distance(p) / d);
                let grad = Vector3::new(
                    read(p + Vector3::x() * h) - read(p - Vector3::x() * h),
                    read(p + Vector3::y() * h) - read(p - Vector3::y() * h),
                    read(p + Vector3::z() * h) - read(p - Vector3::z() * h),
                ) / (2.0 * h);
                rate = rate.max(grad.norm());
                if (0.5..=occlusion).contains(&d) {
                    near.push(v / d);
                } else if d > occlusion {
                    far = far.min(v / d);
                }
            }
            near.sort_by(f64::total_cmp);
            let least = near.first().copied().unwrap_or(f64::NAN);
            let median = near.get(near.len() / 2).copied().unwrap_or(f64::NAN);
            let flag = if most > 1.0 + 1e-6 || rate > divisor * (1.0 + 1e-3) { "  NOT A BOUND" } else { "" };
            println!("  {name:<46} {most:>9.3} {rate:>9.3} {least:>14.3} {median:>14.3} {far:>14.3}{flag}");
        }
    }
}

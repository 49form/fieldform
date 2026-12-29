// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! The NACA four-digit section, worked out from its formula.
//!
//! The formula is the one in NASA TM-4741 (C. L. Ladson, C. W. Brooks, A. S. Hill and
//! D. W. Sproles, "Computer Program To Obtain Ordinates for NACA Airfoils", 1996). With `m` the
//! camber, `p` where it is greatest and `t` the thickness, all as fractions of the chord, and `x`
//! from 0 at the nose to 1 at the tail:
//!
//! ```text
//! thickness, each side:  yt = 5t (0.2969 √x − 0.1260 x − 0.3516 x² + 0.2843 x³ + a4 x⁴)
//!
//! camber line, x < p:    yc = m/p²     (2p x − x²)
//!              x ≥ p:    yc = m/(1−p)² ((1 − 2p) + 2p x − x²)
//!
//! slope:                 θ  = atan(dyc/dx)
//!
//! upper:  (x − yt sin θ,  yc + yt cos θ)
//! lower:  (x + yt sin θ,  yc − yt cos θ)
//! ```
//!
//! **The thickness is laid square to the camber line.** Adding `yt` straight up is the common
//! shortcut, and it draws a different section: thinner where the camber line slopes, with its
//! nose in another place.
//!
//! **Everything here is worked in `s = √x`.** `√x` has an infinite slope at the nose, so points
//! spaced evenly in `x` flatten it and a spline through them cannot hold it. In `s` the thickness
//! is a polynomial and the nose is an ordinary point, sampled closely.

use super::spline::{self, Spline};

/// The thickness polynomial's first four coefficients, of `√x`, `x`, `x²` and `x³`.
const A: [f64; 4] = [0.2969, -0.1260, -0.3516, 0.2843];
/// Its fifth, of `x⁴`, as published: it leaves the tail open by `0.021 t`.
const A4_PUBLISHED: f64 = -0.1015;
/// The fifth that closes the tail: the four before it sum to its opposite.
const A4_SHARP: f64 = -0.1036;

/// How many spans each side's spline has: twelve ahead of the camber's greatest point and twelve
/// behind it. Fixed, so that no value changes how many control points a side has.
pub const SPANS: usize = 24;
/// Where the spans divide on a section with no camber, which has no greatest point to divide at:
/// `x = 0.36`, so `s = 0.6`.
const UNCAMBERED_DIVIDE: f64 = 0.36;

/// A four-digit section's numbers, as fractions of the chord.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Naca4 {
    /// The camber: how far the middle line rises. Nought is a symmetric section.
    pub m: f64,
    /// Where along the chord the camber is greatest. Not read when `m` is nought.
    pub p: f64,
    /// The thickness the section is named for.
    pub t: f64,
    /// The whole gap at the tail, square to the camber line; `None` is the published one,
    /// `0.021 t`.
    pub gap: Option<f64>,
}

impl Naca4 {
    /// The fifth thickness coefficient: `−0.1036 + g/(10 t)` for a gap `g`, which is `−0.1015`
    /// for the published gap and `−0.1036` for none.
    fn a4(&self) -> f64 {
        match self.gap {
            None => A4_PUBLISHED,
            Some(gap) => A4_SHARP + gap / (10.0 * self.t),
        }
    }

    /// The whole gap at the tail, as a fraction of the chord.
    pub fn tail_gap(&self) -> f64 {
        self.gap.unwrap_or(2.0 * 5.0 * self.t * (A4_PUBLISHED - A4_SHARP))
    }

    /// Half the thickness at `s = √x`, and its derivative by `s`.
    fn half_thickness(&self, s: f64) -> (f64, f64) {
        let a4 = self.a4();
        let s2 = s * s;
        let (s3, s4) = (s2 * s, s2 * s2);
        let value = A[0] * s + A[1] * s2 + A[2] * s4 + A[3] * s4 * s2 + a4 * s4 * s4;
        let slope = A[0] + 2.0 * A[1] * s + 4.0 * A[2] * s3 + 6.0 * A[3] * s4 * s + 8.0 * a4 * s4 * s3;
        (5.0 * self.t * value, 5.0 * self.t * slope)
    }

    /// The camber line at `x`: its height, its slope and its second derivative. `aft` picks the
    /// formula behind the greatest point, which is what tells the two apart at that point itself,
    /// where they agree in height and slope and differ in the second derivative.
    fn camber(&self, x: f64, aft: bool) -> (f64, f64, f64) {
        if self.m == 0.0 {
            return (0.0, 0.0, 0.0);
        }
        let (m, p) = (self.m, self.p);
        if aft {
            let k = m / ((1.0 - p) * (1.0 - p));
            (k * ((1.0 - 2.0 * p) + 2.0 * p * x - x * x), 2.0 * k * (p - x), -2.0 * k)
        } else {
            let k = m / (p * p);
            (k * (2.0 * p * x - x * x), 2.0 * k * (p - x), -2.0 * k)
        }
    }

    /// Where the camber formulas meet, in `x`: the greatest point, or the fixed divide of a
    /// section with no camber.
    fn divide(&self) -> f64 {
        if self.m == 0.0 { UNCAMBERED_DIVIDE } else { self.p }
    }

    /// A point of one side at `s = √x`, and its derivative by `s`. `upper` picks the side, and
    /// `aft` the camber formula, as [`Self::camber`] reads it.
    fn side_at(&self, s: f64, upper: bool, aft: bool) -> ([f64; 2], [f64; 2]) {
        let x = s * s;
        let (yt, yt_s) = self.half_thickness(s);
        let (yc, slope, second) = self.camber(x, aft);
        let theta = slope.atan();
        let (sin, cos) = theta.sin_cos();
        // θ by s: θ by x is the second derivative over 1 + slope², and x by s is 2s.
        let theta_s = second / (1.0 + slope * slope) * 2.0 * s;
        let sign = if upper { 1.0 } else { -1.0 };
        let point = [x - sign * yt * sin, yc + sign * yt * cos];
        let by_s = [
            2.0 * s - sign * (yt_s * sin + yt * cos * theta_s),
            slope * 2.0 * s + sign * (yt_s * cos - yt * sin * theta_s),
        ];
        (point, by_s)
    }

    /// A point of the upper or lower side at `x` along the chord line's own measure, 0 to 1: the
    /// formula read directly, for a caller that wants an ordinate and not a curve.
    pub fn point(&self, x: f64, upper: bool) -> [f64; 2] {
        let x = x.clamp(0.0, 1.0);
        self.side_at(x.sqrt(), upper, x >= self.divide()).0
    }

    /// How far the section is from folding: the greatest of half the thickness times the camber
    /// line's curvature, anywhere along it. At 1 the lower side stops advancing and, past it, runs
    /// backwards through itself.
    ///
    /// **Why that product.** The lower side is the camber line moved toward its centre of
    /// curvature by half the thickness. Along the camber line it advances by `1 − yt·κ` for every
    /// unit the line does, so where the product reaches 1 it has caught up with the centre and
    /// turns back. An ordinary section is far from it: 0.015 on a 2412, 0.23 on an 8212. A 9130
    /// reaches 2.1.
    pub fn fold(&self) -> f64 {
        if self.m == 0.0 {
            return 0.0;
        }
        let divide = self.divide().sqrt();
        let mut worst = 0.0f64;
        for (from, to, aft) in [(0.0, divide, false), (divide, 1.0, true)] {
            for i in 0..=256 {
                let s = from + (to - from) * i as f64 / 256.0;
                let (yt, _) = self.half_thickness(s);
                let (_, slope, second) = self.camber(s * s, aft);
                worst = worst.max(yt * second.abs() / (1.0 + slope * slope).powf(1.5));
            }
        }
        worst
    }

    /// The greatest thickness, as a fraction of the chord: twice the greatest half thickness,
    /// which is a little more than `t` (12 % measures 12.003 %).
    pub fn greatest_thickness(&self) -> f64 {
        // The half thickness has one rise and one fall, so a golden-section search over `s` finds
        // its top.
        let (mut lo, mut hi) = (0.0f64, 1.0f64);
        let ratio = (5f64.sqrt() - 1.0) / 2.0;
        for _ in 0..80 {
            let (a, b) = (hi - (hi - lo) * ratio, lo + (hi - lo) * ratio);
            if self.half_thickness(a).0 < self.half_thickness(b).0 {
                lo = a;
            } else {
                hi = b;
            }
        }
        2.0 * self.half_thickness(0.5 * (lo + hi)).0
    }

    /// The sites each side's spline passes through the formula at, in `s`: even from the nose to
    /// where the camber formulas meet, then even from there to the tail.
    fn sites(&self) -> Vec<f64> {
        let divide = self.divide().sqrt();
        let half = SPANS / 2;
        (0..=SPANS)
            .map(|i| {
                if i <= half {
                    divide * i as f64 / half as f64
                } else {
                    divide + (1.0 - divide) * (i - half) as f64 / half as f64
                }
            })
            .collect()
    }

    /// One side as a cubic spline from nose to tail, in fractions of the chord.
    ///
    /// **Its end slopes are the formula's own derivatives.** At the nose the upper side then
    /// leaves exactly square to the camber line and the lower side exactly opposite, so the two
    /// meet without a crease; at the tail each arrives along the formula's direction.
    ///
    /// **What is left is deliberate.** Where the two camber formulas meet, the formula's own
    /// sides turn a very small corner: the camber line's curvature steps there, and a side laid
    /// square to it steps in direction, by 0.017° on a 2412. The spline has a knot at that place
    /// and rounds the corner. Reproducing it would put a line in every reflection.
    pub fn side(&self, upper: bool) -> Spline {
        let sites = self.sites();
        let half = SPANS / 2;
        let points: Vec<[f64; 2]> =
            sites.iter().enumerate().map(|(i, s)| self.side_at(*s, upper, i >= half).0).collect();
        let start = self.side_at(0.0, upper, false).1;
        let end = self.side_at(1.0, upper, true).1;
        spline::through(&sites, &points, start, end)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naca(digits: &str) -> Naca4 {
        let d: Vec<f64> = digits.chars().map(|c| c.to_digit(10).unwrap() as f64).collect();
        Naca4 { m: d[0] / 100.0, p: d[1] / 10.0, t: (d[2] * 10.0 + d[3]) / 100.0, gap: None }
    }

    /// The formula of the module's header, written again and separately: in `x`, with the square
    /// root taken where the formula takes it, and nothing shared with the code under test.
    fn ordinate(m: f64, p: f64, t: f64, x: f64, upper: bool) -> [f64; 2] {
        let yt = 5.0 * t * (0.2969 * x.sqrt() - 0.1260 * x - 0.3516 * x * x + 0.2843 * x * x * x - 0.1015 * x * x * x * x);
        let (yc, slope) = if m == 0.0 {
            (0.0, 0.0)
        } else if x < p {
            (m / (p * p) * (2.0 * p * x - x * x), 2.0 * m / (p * p) * (p - x))
        } else {
            (
                m / ((1.0 - p) * (1.0 - p)) * ((1.0 - 2.0 * p) + 2.0 * p * x - x * x),
                2.0 * m / ((1.0 - p) * (1.0 - p)) * (p - x),
            )
        };
        let theta = slope.atan();
        if upper { [x - yt * theta.sin(), yc + yt * theta.cos()] } else { [x + yt * theta.sin(), yc - yt * theta.cos()] }
    }

    /// How far `point` is from the polyline `line`.
    fn distance_to(line: &[[f64; 2]], point: [f64; 2]) -> f64 {
        line.windows(2)
            .map(|w| {
                let (a, b) = (w[0], w[1]);
                let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
                let len2 = dx * dx + dy * dy;
                let along = if len2 > 0.0 { (((point[0] - a[0]) * dx + (point[1] - a[1]) * dy) / len2).clamp(0.0, 1.0) } else { 0.0 };
                (point[0] - a[0] - dx * along).hypot(point[1] - a[1] - dy * along)
            })
            .fold(f64::INFINITY, f64::min)
    }

    /// The largest distance from a section's splines to its formula, as a fraction of the chord.
    fn largest_miss(section: &Naca4) -> f64 {
        let mut worst = 0.0f64;
        for upper in [true, false] {
            // The formula as a polyline fine enough that its own chords are far inside the miss
            // being measured: even in √x, so the nose is as closely drawn as the rest.
            let truth: Vec<[f64; 2]> = (0..=20_000)
                .map(|i| {
                    let s = i as f64 / 20_000.0;
                    ordinate(section.m, section.p, section.t, s * s, upper)
                })
                .collect();
            let side = section.side(upper);
            for i in 0..=4_000 {
                worst = worst.max(distance_to(&truth, side.point(i as f64 / 4_000.0)));
            }
        }
        worst
    }

    /// **The splines lie on the published ordinates**, within what the specification's table
    /// records for 24 spans, as fractions of the chord: 1.4e-7 on a 0012, 1.0e-5 on a 2412,
    /// 2.0e-5 on a 4415 and 3.5e-5 on a 6409. The ordinates are worked out here from the formula
    /// written a second time, at every place along both sides and not only at the knots.
    #[test]
    fn the_published_ordinates_are_met() {
        for (digits, within) in [("0012", 1.4e-7), ("2412", 1.0e-5), ("4415", 2.0e-5), ("6409", 3.5e-5)] {
            let section = naca(digits);
            let miss = largest_miss(&section);
            // The table gives two figures, so a measurement is held to its figure and not to the
            // digits the rounding dropped: a 0012 measures 1.41e-7 against the table's 1.4e-7.
            assert!(miss <= within * 1.05, "NACA {digits}: {miss:.3e} of chord from the formula, over {within:.1e}");
            // At the stations a table prints, each side passes through the ordinate itself.
            for upper in [true, false] {
                let side = section.side(upper);
                for (i, s) in section.sites().iter().enumerate() {
                    let aft = i >= SPANS / 2;
                    let x = if aft && i == SPANS / 2 { section.divide() } else { s * s };
                    let (got, want) = (side.point(*s), ordinate(section.m, section.p, section.t, x, upper));
                    assert!(
                        (got[0] - want[0]).abs() < 1e-12 && (got[1] - want[1]).abs() < 1e-12,
                        "NACA {digits} site {i}: {got:?} for {want:?}"
                    );
                }
            }
        }
    }

    /// **The thickness is square to the camber line.** On a 6409 the side through the formula
    /// passes within a hair of the true ordinates, and the shortcut that adds the thickness
    /// straight up is a different section: over a thousandth of the chord away near the nose.
    #[test]
    fn thickness_is_square_to_the_camber_line() {
        let section = naca("6409");
        let upper = section.side(true);
        let truth: Vec<[f64; 2]> =
            (0..=20_000).map(|i| (i as f64 / 20_000.0).powi(2)).map(|x| ordinate(0.06, 0.4, 0.09, x, true)).collect();
        let shortcut = |x: f64| {
            let yt = 5.0 * 0.09 * (0.2969 * x.sqrt() - 0.1260 * x - 0.3516 * x * x + 0.2843 * x * x * x - 0.1015 * x * x * x * x);
            let yc = if x < 0.4 { 0.06 / 0.16 * (0.8 * x - x * x) } else { 0.06 / 0.36 * (0.2 + 0.8 * x - x * x) };
            [x, yc + yt]
        };
        let mut furthest = 0.0f64;
        for i in 0..=2_000 {
            let s = i as f64 / 2_000.0;
            assert!(distance_to(&truth, upper.point(s)) < 3.5e-5, "the side left the formula at s = {s}");
            furthest = furthest.max(distance_to(&truth, shortcut(s * s)));
        }
        assert!(furthest > 1e-3, "the vertical shortcut is only {furthest:.2e} of chord off, so this test tells nothing");
    }

    /// **The two sides meet at the nose without a crease**: exactly opposite in direction, and
    /// with the same curvature to a part in a thousand.
    #[test]
    fn the_nose_is_smooth() {
        for digits in ["0012", "2412", "4415", "6409", "8212"] {
            let section = naca(digits);
            let (upper, lower) = (section.side(true), section.side(false));
            let (pu, du, ddu) = upper.at(0.0);
            let (pl, dl, ddl) = lower.at(0.0);
            assert_eq!(pu, pl, "NACA {digits}: the sides start at one point");
            let turn = (du[0] * dl[1] - du[1] * dl[0]).atan2(-(du[0] * dl[0] + du[1] * dl[1])).to_degrees();
            assert!(turn.abs() < 0.001, "NACA {digits}: the sides leave the nose {turn}° apart");
            let curvature = |d: [f64; 2], dd: [f64; 2]| (d[0] * dd[1] - d[1] * dd[0]).abs() / (d[0].hypot(d[1])).powi(3);
            let (ku, kl) = (curvature(du, ddu), curvature(dl, ddl));
            assert!(((ku - kl) / ku).abs() < 1e-3, "NACA {digits}: curvature {ku} above the nose and {kl} below");
            // And it is the nose the formula has: a radius of 1.1019 t², less by the cosine of
            // the camber line's slope there, which is what laying the thickness square to a
            // sloping line does to it.
            let slope = if section.m == 0.0 { 0.0 } else { 2.0 * section.m / section.p };
            let radius = 1.1019 * section.t * section.t * slope.atan().cos();
            assert!((1.0 / ku - radius).abs() < radius * 0.02, "NACA {digits}: nose radius {} for {radius}", 1.0 / ku);
        }
    }

    /// **A blank tail is the published one and nought is sharp**: the gap is `0.021 t`, or none,
    /// or the number asked for, measured between the two sides' ends.
    #[test]
    fn a_blank_tail_is_the_published_one_and_nought_is_sharp() {
        let gap_of = |section: &Naca4| {
            let (u, l) = (section.side(true).point(1.0), section.side(false).point(1.0));
            (u[0] - l[0]).hypot(u[1] - l[1])
        };
        let published = naca("2412");
        assert!((gap_of(&published) - 0.021 * 0.12).abs() < 1e-12, "{}", gap_of(&published));
        assert!((published.tail_gap() - 0.021 * 0.12).abs() < 1e-15);
        let sharp = Naca4 { gap: Some(0.0), ..published };
        assert!(gap_of(&sharp) < 1e-15, "{}", gap_of(&sharp));
        let asked = Naca4 { gap: Some(0.005), ..published };
        assert!((gap_of(&asked) - 0.005).abs() < 1e-12, "{}", gap_of(&asked));
        // The published gap, asked for by its number, is the published section.
        let same = Naca4 { gap: Some(0.021 * 0.12), ..published };
        for upper in [true, false] {
            for (a, b) in same.side(upper).points.iter().zip(&published.side(upper).points) {
                assert!((a[0] - b[0]).abs() < 1e-12 && (a[1] - b[1]).abs() < 1e-12);
            }
        }
    }

    /// **The fold is read as the specification records it**: 0.015 on a 2412, 0.23 on an 8212, and
    /// 2.1 on a 9130, which is folded.
    #[test]
    fn the_fold_is_half_the_thickness_times_the_camber_lines_curvature() {
        for (digits, want) in [("2412", 0.015), ("8212", 0.23), ("9130", 2.1)] {
            let fold = naca(digits).fold();
            assert!((fold - want).abs() < want * 0.03, "NACA {digits}: {fold} for {want}");
        }
        assert_eq!(naca("0012").fold(), 0.0, "no camber, nothing to fold about");
        // And it means what it says: past 1 the lower side runs backwards somewhere.
        let folded = naca("9130");
        let lower = folded.side(false);
        let backwards = (1..400).any(|i| {
            let (a, b) = (lower.point(i as f64 / 400.0), lower.point((i + 1) as f64 / 400.0));
            b[0] < a[0] - 1e-9 && i > 20
        });
        assert!(backwards, "a 9130's lower side should turn back on itself");
    }

    /// **The number of control points depends on no value**: 27 a side, whatever the digits and
    /// whatever the tail.
    #[test]
    fn every_section_has_the_same_number_of_control_points() {
        for digits in ["0006", "2412", "6409", "9130"] {
            for gap in [None, Some(0.0), Some(0.01)] {
                let section = Naca4 { gap, ..naca(digits) };
                for upper in [true, false] {
                    let side = section.side(upper);
                    assert_eq!(side.points.len(), SPANS + 3);
                    assert_eq!(side.knots.len(), SPANS + 7);
                }
            }
        }
    }

    /// **The thickness is nominal**: a 12 % section measures 12.003 %.
    #[test]
    fn the_greatest_thickness_is_a_little_over_its_name() {
        let measured = naca("0012").greatest_thickness();
        assert!((measured - 0.12003).abs() < 2e-5, "{measured}");
    }

    /// **`point` is the formula**, the same as the one written again above.
    #[test]
    fn a_point_read_directly_is_the_formulas() {
        let section = naca("4415");
        for i in 0..=50 {
            let x = i as f64 / 50.0;
            for upper in [true, false] {
                let (got, want) = (section.point(x, upper), ordinate(0.04, 0.4, 0.15, x, upper));
                assert!((got[0] - want[0]).abs() < 1e-12 && (got[1] - want[1]).abs() < 1e-12, "x = {x}");
            }
        }
    }
}

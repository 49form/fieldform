// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! A cubic B-spline in the plane of a section, and the one through given points.
//!
//! **Two dimensions and no weights, because that is all a section is.** [`crate::Curve`] is the
//! document's curve: three coordinates, weights, an id and a name. A section is worked out in its
//! own plane, in fractions of the chord, before any of that exists, and what it needs of a spline
//! is to be built through points, read back, and cut in two. The result is laid into the document
//! as an ordinary curve with the same control points and knots.

/// The degree of every spline here.
pub(crate) const DEGREE: usize = 3;

/// A cubic B-spline in a plane: its control points and its clamped knots.
#[derive(Debug, Clone, PartialEq)]
pub struct Spline {
    /// The control points, in order.
    pub points: Vec<[f64; 2]>,
    /// The knots: four more than the control points, never decreasing, four alike at each end.
    pub knots: Vec<f64>,
}

impl Spline {
    /// The parameter range, start and end.
    pub fn domain(&self) -> (f64, f64) {
        (self.knots[DEGREE], self.knots[self.points.len()])
    }

    /// The span holding `u`: the index `k` with `knots[k] <= u < knots[k + 1]`, and the last span
    /// with any width for the domain's own end.
    fn span(&self, u: f64) -> usize {
        let n = self.points.len();
        if u >= self.knots[n] {
            let mut k = n - 1;
            while k > DEGREE && self.knots[k] >= self.knots[n] {
                k -= 1;
            }
            return k;
        }
        let (mut lo, mut hi) = (DEGREE, n);
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if u < self.knots[mid] {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        lo
    }

    /// The point at `u`, and the first and second derivatives there, with `u` held to the domain.
    pub fn at(&self, u: f64) -> ([f64; 2], [f64; 2], [f64; 2]) {
        let (lo, hi) = self.domain();
        let u = u.clamp(lo, hi);
        let span = self.span(u);
        let ders = basis_derivatives(&self.knots, span, u);
        let mut out = [[0.0; 2]; 3];
        for (order, row) in ders.iter().enumerate() {
            for (i, b) in row.iter().enumerate() {
                let p = self.points[span - DEGREE + i];
                out[order][0] += p[0] * b;
                out[order][1] += p[1] * b;
            }
        }
        (out[0], out[1], out[2])
    }

    /// The point at `u`.
    pub fn point(&self, u: f64) -> [f64; 2] {
        self.at(u).0
    }

    /// The same spline run the other way, over the same range.
    pub fn reversed(&self) -> Spline {
        let (lo, hi) = (self.knots[0], self.knots[self.knots.len() - 1]);
        Spline {
            points: self.points.iter().rev().copied().collect(),
            knots: self.knots.iter().rev().map(|k| lo + hi - k).collect(),
        }
    }

    /// The spline with a knot added at `u` until it is there three times, and the index of the
    /// control point that then lies on the curve at `u`. The curve does not move: the same curve
    /// with more control points, which is what lets it be cut there.
    fn with_full_knot(&self, u: f64) -> (Spline, usize) {
        let mut spline = self.clone();
        loop {
            let present = spline.knots.iter().filter(|k| **k == u).count();
            if present >= DEGREE {
                break;
            }
            // Boehm's knot insertion: with `u` in span `k`, the points `k-2..=k` are each replaced
            // by a blend of themselves and the one before.
            let k = spline.span(u);
            let mut points = Vec::with_capacity(spline.points.len() + 1);
            for i in 0..=spline.points.len() {
                let point = if i + DEGREE <= k {
                    spline.points[i]
                } else if i > k {
                    spline.points[i - 1]
                } else {
                    let a = (u - spline.knots[i]) / (spline.knots[i + DEGREE] - spline.knots[i]);
                    let (p, q) = (spline.points[i - 1], spline.points[i]);
                    [p[0] * (1.0 - a) + q[0] * a, p[1] * (1.0 - a) + q[1] * a]
                };
                points.push(point);
            }
            spline.knots.insert(k + 1, u);
            spline.points = points;
        }
        let first = spline.knots.iter().position(|k| *k == u).expect("the knot was just put there");
        (spline, first - 1)
    }

    /// The spline cut in two at `u`, strictly inside its range: the part before, ending at the
    /// cut, and the part after, starting there. Each is the same curve as the whole over its own
    /// range, so where they meet they agree in direction and curvature as the whole did.
    pub fn split(&self, u: f64) -> (Spline, Spline) {
        let (whole, at) = self.with_full_knot(u);
        let before = Spline {
            points: whole.points[..=at].to_vec(),
            knots: whole.knots[..at + DEGREE + 1].iter().copied().chain(std::iter::once(u)).collect(),
        };
        let after = Spline {
            points: whole.points[at..].to_vec(),
            knots: std::iter::once(u).chain(whole.knots[at + 1..].iter().copied()).collect(),
        };
        (before, after)
    }

    /// The parameter range moved and scaled to run from 0 to 1. The curve is the same.
    pub fn over_unit_range(mut self) -> Spline {
        let (lo, hi) = (self.knots[0], self.knots[self.knots.len() - 1]);
        let width = hi - lo;
        for k in &mut self.knots {
            *k = (*k - lo) / width;
        }
        self
    }
}

/// The four cubic basis functions that are not nought on span `span`, at `u`, and their first and
/// second derivatives: `[order][i]` belongs to control point `span - 3 + i`.
///
/// The NURBS Book's algorithm A2.3, written out for a cubic.
pub(crate) fn basis_derivatives(knots: &[f64], span: usize, u: f64) -> [[f64; 4]; 3] {
    const P: usize = DEGREE;
    let mut ndu = [[0.0f64; P + 1]; P + 1];
    let mut left = [0.0f64; P + 1];
    let mut right = [0.0f64; P + 1];
    ndu[0][0] = 1.0;
    for j in 1..=P {
        left[j] = u - knots[span + 1 - j];
        right[j] = knots[span + j] - u;
        let mut saved = 0.0;
        for r in 0..j {
            ndu[j][r] = right[r + 1] + left[j - r];
            let temp = if ndu[j][r] != 0.0 { ndu[r][j - 1] / ndu[j][r] } else { 0.0 };
            ndu[r][j] = saved + right[r + 1] * temp;
            saved = left[j - r] * temp;
        }
        ndu[j][j] = saved;
    }
    let mut ders = [[0.0f64; P + 1]; 3];
    for j in 0..=P {
        ders[0][j] = ndu[j][P];
    }
    let divided = |num: f64, den: f64| if den != 0.0 { num / den } else { 0.0 };
    for r in 0..=P {
        let mut a = [[0.0f64; P + 1]; 2];
        let (mut s1, mut s2) = (0usize, 1usize);
        a[0][0] = 1.0;
        for k in 1..=2usize {
            let mut d = 0.0;
            let rk = r as isize - k as isize;
            let pk = P - k;
            if r >= k {
                a[s2][0] = divided(a[s1][0], ndu[pk + 1][rk as usize]);
                d = a[s2][0] * ndu[rk as usize][pk];
            }
            let j1 = if rk >= -1 { 1 } else { (-rk) as usize };
            let j2 = if r as isize - 1 <= pk as isize { k - 1 } else { P - r };
            for j in j1..=j2 {
                let col = (rk + j as isize) as usize;
                a[s2][j] = divided(a[s1][j] - a[s1][j - 1], ndu[pk + 1][col]);
                d += a[s2][j] * ndu[col][pk];
            }
            if r <= pk {
                a[s2][k] = divided(-a[s1][k - 1], ndu[pk + 1][r]);
                d += a[s2][k] * ndu[r][pk];
            }
            ders[k][r] = d;
            std::mem::swap(&mut s1, &mut s2);
        }
    }
    let mut factor = P as f64;
    for k in 1..=2usize {
        for j in 0..=P {
            ders[k][j] *= factor;
        }
        factor *= (P - k) as f64;
    }
    ders
}

/// The cubic spline through `through`, reaching each at the matching one of `sites`, that leaves
/// the first with derivative `start` and arrives at the last with derivative `end`.
///
/// **The end derivatives are given, not estimated from the points.** Left to the points, a spline
/// takes whatever slope its last few of them imply, and two splines that meet then meet at two
/// slightly different angles: a crease. Given the slope the shape really has there, each one
/// leaves exactly along it.
///
/// `sites` rises strictly and there are at least two. The result has two more control points than
/// there are sites, a knot at every site and continuous curvature throughout.
pub fn through(sites: &[f64], through: &[[f64; 2]], start: [f64; 2], end: [f64; 2]) -> Spline {
    let n = sites.len() - 1;
    debug_assert!(n >= 1 && through.len() == sites.len());
    let mut knots = Vec::with_capacity(n + 7);
    knots.extend(std::iter::repeat_n(sites[0], DEGREE));
    knots.extend_from_slice(sites);
    knots.extend(std::iter::repeat_n(sites[n], DEGREE));

    let mut points = vec![[0.0f64; 2]; n + 3];
    points[0] = through[0];
    points[n + 2] = through[n];
    // A clamped cubic leaves its first control point toward its second, at three times their
    // distance over the first span.
    let (first, last) = ((sites[1] - sites[0]) / 3.0, (sites[n] - sites[n - 1]) / 3.0);
    points[1] = [through[0][0] + start[0] * first, through[0][1] + start[1] * first];
    points[n + 1] = [through[n][0] - end[0] * last, through[n][1] - end[1] * last];
    if n == 1 {
        return Spline { points, knots };
    }

    // At an inner site three basis functions are not nought, so the unknown points 2..=n solve a
    // system with three entries a row: forward elimination, then back substitution.
    let rows = n - 1;
    let (mut lower, mut diag, mut upper) = (vec![0.0; rows], vec![0.0; rows], vec![0.0; rows]);
    let mut rhs = vec![[0.0f64; 2]; rows];
    for i in 1..n {
        let b = basis_derivatives(&knots, i + DEGREE, sites[i])[0];
        let row = i - 1;
        (lower[row], diag[row], upper[row]) = (b[0], b[1], b[2]);
        rhs[row] = through[i];
    }
    for axis in 0..2 {
        rhs[0][axis] -= lower[0] * points[1][axis];
        rhs[rows - 1][axis] -= upper[rows - 1] * points[n + 1][axis];
    }
    for row in 1..rows {
        let m = lower[row] / diag[row - 1];
        diag[row] -= m * upper[row - 1];
        for axis in 0..2 {
            rhs[row][axis] -= m * rhs[row - 1][axis];
        }
    }
    for row in (0..rows).rev() {
        for axis in 0..2 {
            let after = if row + 1 < rows { upper[row] * points[row + 3][axis] } else { 0.0 };
            points[row + 2][axis] = (rhs[row][axis] - after) / diag[row];
        }
    }
    Spline { points, knots }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wave(u: f64) -> ([f64; 2], [f64; 2]) {
        ([u * 3.0, (u * 2.0).sin()], [3.0, 2.0 * (u * 2.0).cos()])
    }

    fn sampled(count: usize) -> Spline {
        let sites: Vec<f64> = (0..=count).map(|i| i as f64 / count as f64).collect();
        let points: Vec<[f64; 2]> = sites.iter().map(|u| wave(*u).0).collect();
        through(&sites, &points, wave(0.0).1, wave(1.0).1)
    }

    /// **It passes through every point it was given, and leaves and arrives along the slopes it
    /// was given.**
    #[test]
    fn the_spline_meets_its_points_and_its_end_slopes() {
        let spline = sampled(9);
        assert_eq!(spline.points.len(), 12, "two more control points than sites");
        assert_eq!(spline.knots.len(), 16);
        for i in 0..=9 {
            let u = i as f64 / 9.0;
            let (p, _, _) = spline.at(u);
            let want = wave(u).0;
            assert!((p[0] - want[0]).abs() < 1e-12 && (p[1] - want[1]).abs() < 1e-12, "site {i}: {p:?} for {want:?}");
        }
        for (u, want) in [(0.0, wave(0.0).1), (1.0, wave(1.0).1)] {
            let (_, d, _) = spline.at(u);
            assert!((d[0] - want[0]).abs() < 1e-12 && (d[1] - want[1]).abs() < 1e-12, "slope at {u}: {d:?} for {want:?}");
        }
    }

    /// **Between its points it converges on the shape**: twice the sites, about a sixteenth of the
    /// miss, which is what a cubic through a smooth shape owes.
    #[test]
    fn more_sites_bring_the_spline_closer() {
        let miss = |count: usize| {
            let spline = sampled(count);
            (0..=400)
                .map(|i| {
                    let u = i as f64 / 400.0;
                    let (p, want) = (spline.point(u), wave(u).0);
                    (p[0] - want[0]).hypot(p[1] - want[1])
                })
                .fold(0.0f64, f64::max)
        };
        let (coarse, fine) = (miss(8), miss(16));
        assert!(fine < coarse / 10.0 && fine < 1e-5, "{coarse} then {fine}");
    }

    /// **The derivatives are the spline's own**, held against differences of its points.
    #[test]
    fn the_derivatives_match_differences() {
        let spline = sampled(7);
        let h = 1e-5;
        for u in [0.05, 0.31, 0.5, 0.77, 0.93] {
            let (_, d1, d2) = spline.at(u);
            let (a, b, c) = (spline.point(u - h), spline.point(u), spline.point(u + h));
            for axis in 0..2 {
                let first = (c[axis] - a[axis]) / (2.0 * h);
                let second = (c[axis] - 2.0 * b[axis] + a[axis]) / (h * h);
                assert!((d1[axis] - first).abs() < 1e-7, "first at {u}: {} for {first}", d1[axis]);
                assert!((d2[axis] - second).abs() < 1e-3, "second at {u}: {} for {second}", d2[axis]);
            }
        }
    }

    /// **A cut leaves the curve where it was**, on a knot or between two, and the two parts agree
    /// in direction and curvature where they meet.
    #[test]
    fn a_split_spline_is_the_same_curve_in_two_parts() {
        let spline = sampled(8);
        for cut in [0.5, 0.4321] {
            let (before, after) = spline.split(cut);
            assert_eq!(before.knots.len(), before.points.len() + 4);
            assert_eq!(after.knots.len(), after.points.len() + 4);
            assert_eq!(before.domain(), (0.0, cut));
            assert_eq!(after.domain(), (cut, 1.0));
            for i in 0..=200 {
                let u = i as f64 / 200.0;
                let part = if u <= cut { &before } else { &after };
                let (p, want) = (part.point(u), spline.point(u));
                assert!((p[0] - want[0]).abs() < 1e-12 && (p[1] - want[1]).abs() < 1e-12, "cut {cut}, at {u}");
            }
            let (end, e1, e2) = before.at(cut);
            let (start, s1, s2) = after.at(cut);
            for axis in 0..2 {
                assert!((end[axis] - start[axis]).abs() < 1e-12);
                assert!((e1[axis] - s1[axis]).abs() < 1e-9, "direction across the cut at {cut}");
                assert!((e2[axis] - s2[axis]).abs() < 1e-7, "curvature across the cut at {cut}");
            }
        }
    }

    /// **Run the other way it is the same curve**, start for end.
    #[test]
    fn a_reversed_spline_is_the_same_curve_backwards() {
        let spline = sampled(6);
        let back = spline.reversed();
        for i in 0..=50 {
            let u = i as f64 / 50.0;
            let (p, q) = (spline.point(u), back.point(1.0 - u));
            assert!((p[0] - q[0]).abs() < 1e-12 && (p[1] - q[1]).abs() < 1e-12);
        }
        let unit = spline.split(0.25).1.over_unit_range();
        assert_eq!(unit.domain(), (0.0, 1.0));
        let (p, q) = (unit.point(0.0), spline.point(0.25));
        assert!((p[0] - q[0]).abs() < 1e-12 && (p[1] - q[1]).abs() < 1e-12);
    }
}

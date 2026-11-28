// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! The outline a plane cuts from a body, traced from its field, with the outline's curvature read
//! off the field at even steps along it: what a curvature comb on a section reads.
//!
//! **Traced, then read exactly.** A grid of the field's values over the plane finds every loop
//! (marching squares), and has only to be right about where the loops are and how they join. Each
//! sample is then walked onto the surface within the plane, and its curvature taken from the
//! field's own derivatives there, so neither the grid's spacing nor its straight segments reach a
//! tooth.
//!
//! **The curvature of a level set needs no distance.** For `f` over the plane's coordinates the
//! zero set's curvature is `(f_uu f_v² − 2 f_uv f_u f_v + f_vv f_u²) / |∇f|³`, which is the same for
//! every field with the same zero set and a gradient that does not vanish on it. So a blend's lower
//! bound, or a lattice's understated measure, reads its outline's curvature as exactly as a true
//! distance does.

use crate::ScalarField;
use fieldform_scene::{OutlineRun, OutlineSample};
use nalgebra::{Point3, Vector2, Vector3};
use rayon::prelude::*;
use std::collections::HashMap;

/// Grid cells across the longer side of the region traced. A loop smaller than a cell or two can
/// be missed, and two walls nearer than one can be joined wrongly; nothing else depends on it.
pub const OUTLINE_CELLS: u32 = 256;

/// A plane to cut with: a point on it and its normal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CutPlane {
    /// A point the plane passes through.
    pub origin: Point3<f64>,
    /// The way the plane faces. Need not be unit; a normal of no length cuts nothing.
    pub normal: Vector3<f64>,
}

/// The plane's own coordinates: `origin + a·u + b·v`.
struct Frame {
    origin: Point3<f64>,
    u: Vector3<f64>,
    v: Vector3<f64>,
    normal: Vector3<f64>,
}

impl Frame {
    fn at(&self, q: Vector2<f64>) -> Point3<f64> {
        self.origin + self.u * q.x + self.v * q.y
    }
}

/// The field over the plane, and the steps its derivatives are taken at.
struct OnPlane<'a> {
    field: &'a dyn ScalarField,
    frame: Frame,
    cell: f64,
}

impl OnPlane<'_> {
    fn f(&self, q: Vector2<f64>) -> f64 {
        self.field.distance(self.frame.at(q))
    }

    fn gradient(&self, q: Vector2<f64>, h: f64) -> Vector2<f64> {
        let (x, y) = (Vector2::new(h, 0.0), Vector2::new(0.0, h));
        Vector2::new(self.f(q + x) - self.f(q - x), self.f(q + y) - self.f(q - y)) / (2.0 * h)
    }

    /// The outline's signed curvature at `q` from central differences at step `h`, with the
    /// in-plane gradient it was read against; `None` where the gradient vanishes.
    fn curvature(&self, q: Vector2<f64>, h: f64) -> Option<(f64, Vector2<f64>)> {
        let (x, y) = (Vector2::new(h, 0.0), Vector2::new(0.0, h));
        let f0 = self.f(q);
        let (fpu, fmu, fpv, fmv) = (self.f(q + x), self.f(q - x), self.f(q + y), self.f(q - y));
        let (fpp, fpm, fmp, fmm) = (self.f(q + x + y), self.f(q + x - y), self.f(q - x + y), self.f(q - x - y));
        let (fu, fv) = ((fpu - fmu) / (2.0 * h), (fpv - fmv) / (2.0 * h));
        let fuu = (fpu - 2.0 * f0 + fmu) / (h * h);
        let fvv = (fpv - 2.0 * f0 + fmv) / (h * h);
        let fuv = (fpp - fpm - fmp + fmm) / (4.0 * h * h);
        let g2 = fu * fu + fv * fv;
        if !(g2 > 1e-24) {
            return None;
        }
        let k = (fuu * fv * fv - 2.0 * fuv * fu * fv + fvv * fu * fu) / (g2 * g2.sqrt());
        k.is_finite().then_some((k, Vector2::new(fu, fv)))
    }

    /// `q` walked onto the surface within the plane by Newton's method on the field, or `None`
    /// where it does not settle.
    fn settle(&self, mut q: Vector2<f64>) -> Option<Vector2<f64>> {
        let tolerance = self.cell * 1e-7;
        let h = self.cell * 1e-3;
        for _ in 0..24 {
            let f = self.f(q);
            if f.abs() <= tolerance {
                return Some(q);
            }
            let g = self.gradient(q, h);
            let g2 = g.norm_squared();
            if !(g2 > 1e-24) {
                return None;
            }
            // Never further than a cell in one step: a step that long has left the loop it was on.
            let step = g * (f / g2);
            let reach = step.norm();
            q -= if reach > self.cell { step * (self.cell / reach) } else { step };
        }
        (self.f(q).abs() <= self.cell * 1e-4).then_some(q)
    }

    /// One sample of the outline at `q`, travelling along `travel`.
    ///
    /// **Read at two steps, and refused where they disagree.** On a smooth stretch the two
    /// differences agree to the square of the step; across a crease the smaller step reads about
    /// twice the larger, both of them a fiction of the step. A seam that keeps its tangent but not
    /// its curvature gives a value between the two sides, which is kept: it is the step in the
    /// comb that such a seam is.
    fn sample(&self, q: Vector2<f64>, travel: Vector2<f64>, s: f64) -> Option<OutlineSample> {
        let q = self.settle(q)?;
        let h = self.cell * 0.05;
        let (k, g) = self.curvature(q, h)?;
        let curvature = self.curvature(q, 2.0 * h).and_then(|(k2, _)| {
            ((k - k2).abs() <= 0.05 * k.abs().max(k2.abs()) + 0.02 / self.cell).then_some(k)
        });
        let n = g.normalize();
        let normal = self.frame.u * n.x + self.frame.v * n.y;
        let mut tangent = self.frame.normal.cross(&normal);
        if tangent.dot(&(self.frame.u * travel.x + self.frame.v * travel.y)) < 0.0 {
            tangent = -tangent;
        }
        Some(OutlineSample { at: self.frame.at(q), normal, tangent, curvature, s })
    }
}

/// Which grid edge a crossing lies on: `2·(j·(na + 1) + i)` for the edge from `(i, j)` along the
/// first axis, one more for the edge along the second.
type EdgeKey = u64;

/// The outline `plane` cuts from the surface of `field` inside `bounds`, each run of it sampled
/// `teeth` times at even steps of distance along it.
///
/// `bounds` is the box the body is in; it only limits the trace. A run that leaves it is returned
/// open. A plane that misses the box cuts nothing.
pub fn section_outline(
    field: &dyn ScalarField,
    plane: CutPlane,
    bounds: (Point3<f64>, Point3<f64>),
    teeth: u32,
) -> Vec<OutlineRun> {
    let Some(normal) = plane.normal.try_normalize(1e-12) else { return Vec::new() };
    let helper = if normal.x.abs() < 0.9 { Vector3::x() } else { Vector3::y() };
    let u = normal.cross(&helper).normalize();
    let v = normal.cross(&u);
    let frame = Frame { origin: plane.origin, u, v, normal };

    // The box, grown so a surface lying on it is not cut off, laid onto the plane.
    let (lo, hi) = bounds;
    let grow = Vector3::repeat((hi - lo).norm() * 0.02 + 1e-3);
    let (lo, hi) = (lo - grow, hi + grow);
    let corners: Vec<Point3<f64>> = (0..8)
        .map(|c| {
            Point3::new(
                if c & 1 == 0 { lo.x } else { hi.x },
                if c & 2 == 0 { lo.y } else { hi.y },
                if c & 4 == 0 { lo.z } else { hi.z },
            )
        })
        .collect();
    let heights: Vec<f64> = corners.iter().map(|c| (c - frame.origin).dot(&normal)).collect();
    if heights.iter().all(|h| *h > 0.0) || heights.iter().all(|h| *h < 0.0) {
        return Vec::new();
    }
    let along = |c: &Point3<f64>| Vector2::new((c - frame.origin).dot(&u), (c - frame.origin).dot(&v));
    let (mut min, mut max) = (Vector2::repeat(f64::INFINITY), Vector2::repeat(f64::NEG_INFINITY));
    for c in &corners {
        let q = along(c);
        min = min.inf(&q);
        max = max.sup(&q);
    }
    let side = (max.x - min.x).max(max.y - min.y);
    if !(side > 0.0 && side.is_finite()) {
        return Vec::new();
    }
    let cell = side / f64::from(OUTLINE_CELLS);
    let na = ((max.x - min.x) / cell).ceil().max(1.0) as usize;
    let nb = ((max.y - min.y) / cell).ceil().max(1.0) as usize;
    let on = OnPlane { field, frame, cell };
    let grid = |i: usize, j: usize| min + Vector2::new(i as f64, j as f64) * cell;

    // The field at every grid point, a row at a time in parallel.
    let rows: Vec<Vec<f64>> =
        (0..=nb).into_par_iter().map(|j| (0..=na).map(|i| on.f(grid(i, j))).collect()).collect();
    let value = |i: usize, j: usize| rows[j][i];
    let inside = |i: usize, j: usize| value(i, j) < 0.0;
    let key = |i: usize, j: usize, second: bool| (2 * (j * (na + 1) + i) + usize::from(second)) as EdgeKey;

    // Marching squares: a segment between two crossed edges in each cell the outline passes, two
    // in a saddle, which the value at the cell's middle decides between.
    let mut segments: Vec<(EdgeKey, EdgeKey)> = Vec::new();
    for j in 0..nb {
        for i in 0..na {
            let corner = [inside(i, j), inside(i + 1, j), inside(i + 1, j + 1), inside(i, j + 1)];
            // Each edge with the corners it runs between: 0-1, 1-2, 3-2, 0-3.
            let edges = [key(i, j, false), key(i + 1, j, true), key(i, j + 1, false), key(i, j, true)];
            let crossed = [
                corner[0] != corner[1],
                corner[1] != corner[2],
                corner[3] != corner[2],
                corner[0] != corner[3],
            ];
            let hits: Vec<usize> = (0..4).filter(|e| crossed[*e]).collect();
            match hits.len() {
                2 => segments.push((edges[hits[0]], edges[hits[1]])),
                4 => {
                    let middle = (value(i, j) + value(i + 1, j) + value(i + 1, j + 1) + value(i, j + 1)) * 0.25 < 0.0;
                    // Cut off corners 1 and 3, or corners 0 and 2: whichever pair the inside
                    // does not join through the middle.
                    if corner[0] == middle {
                        segments.push((edges[0], edges[1]));
                        segments.push((edges[2], edges[3]));
                    } else {
                        segments.push((edges[3], edges[0]));
                        segments.push((edges[1], edges[2]));
                    }
                }
                _ => {}
            }
        }
    }
    let crossing = |k: EdgeKey| -> Vector2<f64> {
        let k = k as usize;
        let second = k % 2 == 1;
        let flat = k / 2;
        let (i, j) = (flat % (na + 1), flat / (na + 1));
        let (i1, j1) = if second { (i, j + 1) } else { (i + 1, j) };
        let (v0, v1) = (value(i, j), value(i1, j1));
        let t = if v0 == v1 { 0.5 } else { (v0 / (v0 - v1)).clamp(0.0, 1.0) };
        grid(i, j) + (grid(i1, j1) - grid(i, j)) * t
    };

    // Segments joined into runs through the edges they share.
    let mut touching: HashMap<EdgeKey, Vec<usize>> = HashMap::new();
    for (s, (a, b)) in segments.iter().enumerate() {
        touching.entry(*a).or_default().push(s);
        touching.entry(*b).or_default().push(s);
    }
    let mut used = vec![false; segments.len()];
    let mut chains: Vec<(Vec<EdgeKey>, bool)> = Vec::new();
    for start in 0..segments.len() {
        if used[start] {
            continue;
        }
        used[start] = true;
        let (a, b) = segments[start];
        let mut chain = vec![a, b];
        let mut closed = false;
        // Forward from `b`, then backward from `a` if it did not come round.
        for backward in [false, true] {
            if closed {
                break;
            }
            loop {
                let end = if backward { chain[0] } else { *chain.last().expect("two keys") };
                let next = touching.get(&end).and_then(|list| list.iter().copied().find(|s| !used[*s]));
                let Some(s) = next else { break };
                used[s] = true;
                let (p, q) = segments[s];
                let other = if p == end { q } else { p };
                if other == chain[if backward { chain.len() - 1 } else { 0 }] {
                    closed = true;
                    break;
                }
                if backward {
                    chain.insert(0, other);
                } else {
                    chain.push(other);
                }
            }
        }
        chains.push((chain, closed));
    }

    chains
        .into_iter()
        .filter(|(chain, closed)| chain.len() >= if *closed { 3 } else { 2 })
        .map(|(chain, closed)| {
            let points: Vec<Vector2<f64>> = chain.iter().map(|k| crossing(*k)).collect();
            OutlineRun { samples: resample(&on, &points, closed, teeth), closed }
        })
        .filter(|run| !run.samples.is_empty())
        .collect()
}

/// `teeth` samples at even steps of distance along a polyline -- round it, with none doubled, if
/// it closes; end to end if not -- each walked onto the surface and read.
fn resample(on: &OnPlane, points: &[Vector2<f64>], closed: bool, teeth: u32) -> Vec<OutlineSample> {
    let n = points.len();
    let legs = if closed { n } else { n - 1 };
    let mut at = Vec::with_capacity(legs + 1);
    let mut length = 0.0;
    at.push(0.0);
    for i in 0..legs {
        length += (points[(i + 1) % n] - points[i]).norm();
        at.push(length);
    }
    if !(length > 0.0) {
        return Vec::new();
    }
    let teeth = teeth.max(2) as usize;
    let step = if closed { length / teeth as f64 } else { length / (teeth - 1) as f64 };
    let wanted: Vec<(f64, Vector2<f64>, Vector2<f64>)> = (0..teeth)
        .map(|k| {
            let s = (k as f64 * step).min(length);
            let leg = at.partition_point(|d| *d <= s).saturating_sub(1).min(legs - 1);
            let (a, b) = (points[leg], points[(leg + 1) % n]);
            let span = at[leg + 1] - at[leg];
            let t = if span > 0.0 { (s - at[leg]) / span } else { 0.0 };
            (s, a + (b - a) * t, b - a)
        })
        .collect();
    wanted.into_par_iter().filter_map(|(s, q, travel)| on.sample(q, travel, s)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Cuboid, Sphere};

    fn plane(z: f64) -> CutPlane {
        CutPlane { origin: Point3::new(0.0, 0.0, z), normal: Vector3::z() }
    }

    fn cube(lo: f64, hi: f64) -> (Point3<f64>, Point3<f64>) {
        (Point3::new(lo, lo, lo), Point3::new(hi, hi, hi))
    }

    /// A ball of 20 cut 8 above its middle is a circle of `√(20² − 8²)`: one loop, every sample on
    /// the ball and on the plane, its normal pointing out from the axis, and its curvature one over
    /// that radius to a part in a million.
    #[test]
    fn a_sphere_cut_off_centre_is_one_circle_of_the_radius_its_chord_says() {
        let ball = Sphere { centre: Point3::origin(), radius: 20.0 };
        let runs = section_outline(&ball, plane(8.0), cube(-20.0, 20.0), 64);
        assert_eq!(runs.len(), 1);
        assert!(runs[0].closed);
        assert_eq!(runs[0].samples.len(), 64);
        let r = (400.0f64 - 64.0).sqrt();
        for p in &runs[0].samples {
            assert!((p.at.coords.norm() - 20.0).abs() < 1e-6, "on the ball: {:?}", p.at);
            assert!((p.at.z - 8.0).abs() < 1e-9, "on the plane");
            let radial = Vector3::new(p.at.x, p.at.y, 0.0).normalize();
            assert!((p.normal - radial).norm() < 1e-6, "outward: {:?}", p.normal);
            let k = p.curvature.expect("a circle has a curvature everywhere");
            assert!((k * r - 1.0).abs() < 1e-6, "1/{r}: read {k}");
        }
    }

    /// A torus cut through its middle is two circles, and the inner one is hollow: its curvature is
    /// negative, one over the hole's radius, where the outer one's is one over its own.
    #[test]
    fn a_torus_cut_through_its_middle_reads_its_hole_as_hollow() {
        struct Torus;
        impl ScalarField for Torus {
            fn distance(&self, p: Point3<f64>) -> f64 {
                (Vector2::new(p.x, p.y).norm() - 20.0).hypot(p.z) - 8.0
            }
        }
        let runs = section_outline(&Torus, plane(0.0), cube(-28.0, 28.0), 96);
        assert_eq!(runs.len(), 2, "two loops");
        let mut radii: Vec<(f64, f64)> = runs
            .iter()
            .map(|run| {
                let p = run.samples[0];
                (Vector2::new(p.at.x, p.at.y).norm(), p.curvature.expect("smooth"))
            })
            .collect();
        radii.sort_by(|a, b| a.0.total_cmp(&b.0));
        for run in &runs {
            let r = Vector2::new(run.samples[0].at.x, run.samples[0].at.y).norm();
            for p in &run.samples {
                let k = p.curvature.expect("smooth");
                let want = if r < 20.0 { -1.0 / 12.0 } else { 1.0 / 28.0 };
                assert!((k - want).abs() < 1e-6 * want.abs(), "at radius {r}: {k} for {want}");
            }
        }
        assert!((radii[0].0 - 12.0).abs() < 1e-6 && radii[0].1 < 0.0, "the hole: {:?}", radii[0]);
        assert!((radii[1].0 - 28.0).abs() < 1e-6 && radii[1].1 > 0.0, "the rim: {:?}", radii[1]);
    }

    /// A box cut through its middle is a square: nought curvature along its sides, and at each of
    /// its four corners a turn the comb breaks its envelope at rather than drawing across.
    #[test]
    fn a_box_cut_through_its_middle_reads_flat_sides_and_four_corners() {
        let block = Cuboid { centre: Point3::origin(), size: Vector3::new(20.0, 20.0, 20.0) };
        let runs = section_outline(&block, plane(0.0), cube(-10.0, 10.0), 96);
        assert_eq!(runs.len(), 1);
        let read: Vec<f64> = runs[0].samples.iter().filter_map(|p| p.curvature).collect();
        assert!(read.len() >= 88, "all but the samples near a corner read: {}", read.len());
        assert!(read.iter().all(|k| k.abs() < 1e-6), "flat: {read:?}");
        let comb = fieldform_scene::read_outline_comb(&runs, 10.0, false);
        assert_eq!(comb.joints.len(), 4, "four corners: {:?}", comb.joints);
        for joint in &comb.joints {
            assert!((joint.angle_degrees - 90.0).abs() < 1e-3, "a right angle: {}", joint.angle_degrees);
        }
        assert_eq!(comb.envelope.len(), 4, "the envelope in four pieces, one a side");
    }

    /// A block 44 on a side rounded at 12, cut through its middle, as a rounded square: the G1
    /// rounding is a quarter circle, so its comb reads nought along the sides and exactly one over
    /// twelve round each corner, with a step between; the G2 rounding reaches past that at its
    /// apex (`2^(1/2 − 1/3)/2` of the radius there) and climbs to it without a step. Neither has a
    /// turn the teeth cannot account for.
    #[test]
    fn a_rounded_block_s_comb_steps_at_g1_and_climbs_at_g2() {
        use fieldform_scene::{Continuity, Document, Fillet, Graph, Node, ParamRef, Place};
        let lit = ParamRef::Literal;
        let read = |continuity| {
            let mut g = Graph::empty();
            g.add(Node::Cuboid {
                centre: Place::At([lit(0.0); 3]),
                size: [lit(44.0); 3],
                turn: fieldform_scene::no_turn(),
                edge: Fillet { radius: lit(12.0), continuity, second: None },
            });
            let field = crate::GraphField::compile_graph(&Document::new(), &g, 1e-4).expect("compiles");
            section_outline(&field, plane(0.0), cube(-22.0, 22.0), 384)
        };
        let steps = |runs: &[OutlineRun]| -> (f64, f64) {
            let k: Vec<f64> = runs[0].samples.iter().map(|p| p.curvature.expect("smooth")).collect();
            let most = k.iter().copied().fold(0.0, f64::max);
            let step = (0..k.len()).map(|i| (k[(i + 1) % k.len()] - k[i]).abs()).fold(0.0, f64::max);
            (most, step)
        };
        let g1 = read(Continuity::G1);
        let g2 = read(Continuity::G2);
        assert_eq!((g1.len(), g2.len()), (1, 1));
        let ((most1, step1), (most2, step2)) = (steps(&g1), steps(&g2));
        println!("G1: most {most1} step {step1}; G2: most {most2} step {step2}");
        assert!((most1 * 12.0 - 1.0).abs() < 1e-4, "a G1 rounding is a quarter circle: {most1}");
        let apex = 2f64.powf(0.5 - 1.0 / 3.0) / 2.0 * 12.0;
        assert!((most2 * apex - 1.0).abs() < 2e-2, "G2 peaks at 1/{apex}: {most2}");
        assert!(step1 > 0.5 / 12.0, "G1 steps: {step1}");
        assert!(step2 < 0.2 / 12.0, "G2 climbs: {step2}");
        for runs in [&g1, &g2] {
            assert!(fieldform_scene::read_outline_comb(runs, 1.0, false).joints.is_empty(), "no corner");
        }
    }

    /// A plane that misses the box cuts nothing, and asks the field nothing.
    #[test]
    fn a_plane_past_the_body_cuts_nothing() {
        let ball = Sphere { centre: Point3::origin(), radius: 5.0 };
        assert!(section_outline(&ball, plane(100.0), cube(-5.0, 5.0), 32).is_empty());
    }
}

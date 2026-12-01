// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! The two walls a drafted section is read against where its draft has eaten what lay between
//! them.
//!
//! **A draft's reading is the section's distance plus the inset, and behind an edge the draft
//! has eaten that is the distance to the planes of two walls, not to where they meet.** A thin
//! tail is gone wherever its two walls have each come in past the middle, and the edge left is
//! where they cross -- further back than either wall is deep by one over the sine of half the
//! angle they close at. An aerofoil's trailing edge under a degree of draft read 0.76 to 1.0 mm
//! at a point 10 mm behind the edge (`blend_step_probe`), and a blend mixes by the reading: its
//! fillet's last sliver was drawn out along the tail that was not there, a step the owner found
//! (2026-11-28).
//!
//! So where two walls close on a point, the point is read against the edge the two make once
//! each is drafted and carried: [`drafted_wedge`], the distance to the intersection of two
//! half-spaces, in closed form.
//!
//! # Why that is a bound
//!
//! The solid lies inside a wall's drafted plane wherever the section lies inside the wall's
//! line, and inside both planes it is no nearer than their edge. A section does not lie inside
//! every one of its sides' lines -- a hollow wall stands outside its own tangent, and a neck
//! opens into a body outside both -- so each wall carries how far the boundary stands outside
//! it, as the one number `bulge`: no point of the boundary stands further outside the line than
//! `bulge` times the square of how far along the line it is from the wall's own middle.
//!
//! That is enough, and the argument is short. A point `x` of the section inset by `i` is inside
//! the section and at least `i` from its boundary. Leave it along the wall's outward normal:
//! the boundary is first met at `z`, at least `i` on, so `x` is outside the line inset by `i` by
//! no more than `z` is outside the line itself. And `z` is as far along the line as `x` is.
//! So of the solid within a distance `r` of a query -- which is read no further across the plane
//! than `r` over the sweep's rise -- every point is inside both planes moved out by
//! `bulge * (along + r * rise)^2`, and a reading `r` no greater than the distance to the edge
//! *those* planes make is one the solid cannot be nearer than. [`ThinPair::reach`] finds the
//! largest such `r`. Only the sides a point can leave through count toward a wall's `bulge`:
//! those facing the way the wall does.
//!
//! # Why a grid of pairs, and why they are mixed
//!
//! Which two walls close on a point is a search over the boundary, and the reading is taken at
//! every step of every ray. So the search is made once, at the nodes of a coarse grid over the
//! section ([`ThinGrid`]), and a point reads the pairs of the four nodes about it. Each pair is
//! a bound anywhere -- the argument above asks nothing of where the query is -- so the four
//! readings are mixed by the point's place among the nodes, and the mixture is a bound that
//! does not step where the nearest node changes. A field that steps there draws a crease
//! across every fillet that crosses it.
//!
//! **What the mixture does not do is change no faster than a distance does**: where two
//! neighbouring nodes name pairs that read differently at a point, the reading changes as fast as
//! they differ over a cell. Measured (`thin_rate_probe` in `fieldform-gpu`): behind the drafted
//! wing that asked for all this, 0.2 % of pairs of points a quarter of a millimetre apart change
//! faster than 1.05, the worst 1.43; on a tail whose two walls both curve, where the nodes name 59
//! pairs, 23. A bound is a bound however steep, so a march and a mesher's search for the surface
//! are unaffected; what leans on the rate is a box's interval and a tile's operand mask, which
//! could rule a drafted extrude out of a box it reads low in.
//!
//! **So the grid measures its own rate and the extrude reports it** ([`ThinGrid::rate`], ruled by
//! the owner 2026-11-29). Three answers were put to the owner -- the project notes keep a decision
//! record with all three and every measurement -- and the one first chosen, the largest over every
//! pair read from a list per cell, was built and measured: right (the wing 0.998, that tail 1.41)
//! and too dear, since an aerofoil's trailing edge is many near-equal pairs that no list could
//! leave out, and the wing's drafts went from 63 ms to between 228 and 342. Its code is kept
//! beside the record as a patch against this one. Two remedies were tried before that and
//! dropped: the largest of the 25 nodes' pairs about the nearest, each falling off over a cell
//! and a half (6.5 on that tail), and each node choosing again among its neighbours' pairs, which
//! changed nothing.

use nalgebra::{Point2, Vector2, Vector3};
use rayon::prelude::*;

/// How sharply two walls have to close before their edge is read at all, and before it is read
/// in full, as the cosine between their outward normals: 84 degrees between the walls, where
/// the edge is half as far again as the walls are deep, and 60, where it is twice. Between the
/// two the edge's share rises smoothly.
///
/// **By the walls and not by the point**, so that a pair's share is one number wherever it is
/// read. Measured at the point -- how much further the edge is than the nearer wall -- the
/// share went from nought to one across a narrow fan about every edge, and the reading rose
/// three millimetres a millimetre across it.
///
/// A section's square corners are left to the plain reading, as a sweep's are -- a drafted
/// square swept along a straight path and the same square extruded read alike, and are held to.
const THIN_FROM: f64 = -0.104_528_463;
const THIN_FULL: f64 = -0.5;

/// How many rounds the reach is refined by where a wall bulges ([`ThinPair::reach`]): each is
/// two more edge distances, and the shader takes the same number.
const THIN_STEPS: usize = 2;

/// Nodes along the longer side of a section's box, which is what the search costs: one walk of
/// the boundary a node.
const NODES_ALONG: usize = 96;

/// The insets a node's pair is chosen over, as shares of the way from the inset at which the
/// node leaves the solid to the deepest: the pair that does best across them, each inset's
/// best counting as one.
///
/// **A node is read at every inset past its own depth, and one pair has to serve them all.**
/// A pair is wanted most where the reading is small, which is just behind the edge, at an
/// inset a little over the node's depth. Chosen at the deepest inset alone, a node in a tail
/// took walls from further up the section, where the edge would be by then, and the first two
/// millimetres behind a wing's trailing edge read a seventh of what they were; chosen at the
/// least inset at which anything raised the reading, it took whatever stray pair did so
/// first, and behind the same edge further out the span the first five read a fifth.
const PAST_THE_EDGE: [f64; 5] = [0.0625, 0.125, 0.25, 0.5, 1.0];

/// A node no two walls close on.
pub const NO_PAIR: u32 = u32::MAX;

/// How far outside a wall's line a point of the boundary has to stand to be counted as outside
/// it, in millimetres: clear of the rounding of a straight wall drawn in several pieces.
const OUTSIDE_MM: f64 = 1e-9;

/// How a drafted section is carried through space, as far as a wall's plane needs: what the
/// inset gains for each millimetre along the sweep, which way the sweep leans across the
/// section's plane, and how far along the sweep a millimetre along the plane's normal is.
///
/// A wall whose tangent line has the outward normal `n` in the plane is, drafted and carried,
/// the plane `n . (p_xy - lean * p_z) + slope * rise * p_z = const`: a point is read where the
/// sweep lands it, `p_xy - lean * p_z`, at a height along the sweep of `rise * p_z`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Carried {
    /// What the inset gains for each millimetre along the sweep, signed: the draft's tangent
    /// where the walls are moving in, and its negative where the sweep runs the other way.
    pub slope: f64,
    /// The sweep's direction across the plane over its part along the normal: nought upright.
    pub lean: Vector2<f64>,
    /// One over the sweep's part along the normal: one upright, more as it leans.
    pub rise: f64,
}

impl Carried {
    /// A section that is not carried anywhere: the plane's own reading.
    pub(crate) const FLAT: Carried = Carried { slope: 0.0, lean: Vector2::new(0.0, 0.0), rise: 1.0 };

    /// The gradient of a wall's reading in space, for a wall whose tangent line has the outward
    /// normal `n` in the plane: not a unit vector, and its length is what the reading is
    /// divided by to be a distance to the wall's plane.
    pub(crate) fn wall(&self, n: Vector2<f64>) -> Vector3<f64> {
        Vector3::new(n.x, n.y, self.slope * self.rise - n.dot(&self.lean))
    }
}

/// The distance to where two drafted walls meet, from a point reading `u` outside one and `v`
/// outside the other, the two readings rising through space along `g1` and `g2`
/// ([`Carried::wall`]): the distance to the intersection of two half-spaces, exactly.
///
/// The point is `u / |g1|` and `v / |g2|` off the two planes, whose normals close at the cosine
/// `g1 . g2 / (|g1| |g2|)`. Then the nearer face where the point drops onto it inside the other
/// half-space, and the edge otherwise. With walls nearly parallel the edge is straight down the
/// draft, which is how far the solid is below.
pub(crate) fn drafted_wedge(u: f64, v: f64, g1: Vector3<f64>, g2: Vector3<f64>) -> f64 {
    let (l1, l2) = (g1.norm(), g2.norm());
    if !(l1 > 0.0 && l2 > 0.0) {
        return u.max(v);
    }
    let (a, b) = (u / l1, v / l2);
    let c = (g1.dot(&g2) / (l1 * l2)).clamp(-1.0, 1.0);
    if a <= 0.0 && b <= 0.0 {
        return a.max(b);
    }
    if a > 0.0 && b - a * c <= 0.0 {
        return a;
    }
    if b > 0.0 && a - b * c <= 0.0 {
        return b;
    }
    // The sine from the cross product and not from the cosine: two walls side by side close at
    // a cosine a hair off one, which the shader's single precision cannot take from one.
    let sin2 = g1.cross(&g2).norm_squared() / (l1 * l1 * l2 * l2);
    if sin2 <= 1e-12 {
        return a.max(b);
    }
    ((a * a + b * b - 2.0 * a * b * c) / sin2).sqrt()
}

/// One wall of a pair: a side of the section as its line, and how far the section stands
/// outside it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThinWall {
    /// The wall's outward normal, a unit vector in the plane.
    pub normal: Vector2<f64>,
    /// Its offset: a point `x` is `normal . x + offset` outside the line.
    pub offset: f64,
    /// Where along the line the wall's own middle is: `tangent . middle`, the tangent being the
    /// normal turned a quarter anticlockwise.
    pub at: f64,
    /// No point of the boundary a ray can leave through stands further outside the line than
    /// this times the square of how far along the line it is from `at`, per millimetre. Nought
    /// for a wall the whole section lies inside of.
    pub bulge: f64,
}

impl ThinWall {
    /// How far outside the line `q` is.
    pub(crate) fn outside(&self, q: Point2<f64>) -> f64 {
        self.normal.dot(&q.coords) + self.offset
    }

    /// How far along the line `q` is from the wall's own middle, signed.
    fn along(&self, q: Point2<f64>) -> f64 {
        self.normal.x * q.y - self.normal.y * q.x - self.at
    }
}

/// Two walls that close on a point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThinPair {
    /// One wall.
    pub first: ThinWall,
    /// And the other; which is which says nothing.
    pub second: ThinWall,
}

impl ThinPair {
    /// The distance from `q`, at an inset of `inset`, to the edge the two walls meet in once
    /// each is drafted and carried by `sweep`: a lower bound on the distance to the solid, and
    /// exact where the walls are flat. `None` where the point is inside both walls, or the
    /// section stands so far outside them within the reading's own reach that nothing is left.
    ///
    /// **A reach that holds itself up, by a rule with no branch in it.** A reach `r` is good
    /// where it is no more than `held(r)`, the distance to the edge with each wall moved out by
    /// what bulges within `r` (the module says why). `held` falls as `r` grows, so it crosses `r`
    /// once, at `r*`, and every `r` below that is good. Applied to nought, `held` gives `top`,
    /// above `r*`; applied to anything above `r*` it gives something below, and to anything below
    /// something above. So its odd iterates from nought -- `held(top)`, and that taken twice more
    /// -- all lie at or below `r*`, and the larger of them is the reading.
    ///
    /// **Not found by bracketing the crossing**, which is how it was first written: each step kept
    /// the chord's root only where it held, so the answer was one iterate or the one before as a
    /// sign fell, and the field jumped between them. On a drafted wing's curved walls it changed
    /// 15.8 mm in a millimetre behind the edge, and 1331 of 397,000 pairs of points a quarter of a
    /// millimetre apart faster than 1.05 (`thin_rate_probe`); the undrafted wing, none.
    pub(crate) fn reach(&self, q: Point2<f64>, inset: f64, sweep: Carried, steps: usize) -> Option<f64> {
        let u = self.first.outside(q) + inset;
        let v = self.second.outside(q) + inset;
        if u <= 0.0 && v <= 0.0 {
            return None;
        }
        let (g1, g2) = (sweep.wall(self.first.normal), sweep.wall(self.second.normal));
        let (s1, s2) = (self.first.along(q).abs(), self.second.along(q).abs());
        let (k1, k2) = (self.first.bulge, self.second.bulge);
        let held = |r: f64| {
            let w = r.max(0.0) * sweep.rise.abs();
            drafted_wedge(u - k1 * (s1 + w) * (s1 + w), v - k2 * (s2 + w) * (s2 + w), g1, g2)
        };
        let top = held(0.0);
        if !(top > 0.0) {
            return None;
        }
        if k1 <= 0.0 && k2 <= 0.0 {
            return Some(top);
        }
        let mut odd = held(top);
        let mut best = odd;
        for _ in 1..steps {
            odd = held(held(odd));
            best = best.max(odd);
        }
        (best > 0.0).then_some(best)
    }

    /// How much of the pair's edge is read: nought for walls that meet squarely or wider, one
    /// for walls closing at sixty degrees or less ([`THIN_FROM`], [`THIN_FULL`]).
    pub(crate) fn share(&self) -> f64 {
        let closing = self.first.normal.dot(&self.second.normal);
        let t = ((closing - THIN_FROM) / (THIN_FULL - THIN_FROM)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }

    /// [`Self::reach`] refined, and [`Self::share`]: what a point reads of the pair.
    pub(crate) fn reading(&self, q: Point2<f64>, inset: f64, sweep: Carried) -> Option<(f64, f64)> {
        let share = self.share();
        if !(share > 0.0) {
            return None;
        }
        Some((self.reach(q, inset, sweep, THIN_STEPS)?, share))
    }

    /// How much the pair raises a reading at `q`, at an inset of `inset` under a draft of
    /// `slope`: its share of how much further its edge is than the nearer of its walls. What a
    /// node chooses its pair by, with one step of the reach, which is a bound already.
    fn worth(&self, q: Point2<f64>, inset: f64, slope: f64) -> f64 {
        let share = self.share();
        if !(share > 0.0) {
            return 0.0;
        }
        let sweep = Carried { slope, ..Carried::FLAT };
        let Some(reach) = self.reach(q, inset, sweep, 1) else {
            return 0.0;
        };
        let u = self.first.outside(q) + inset;
        let v = self.second.outside(q) + inset;
        let nearer = (u / sweep.wall(self.first.normal).norm()).max(v / sweep.wall(self.second.normal).norm());
        share * (reach - nearer).max(0.0)
    }
}

/// The pairs of walls that close on a section's points, found at the nodes of a grid over it.
/// See the module for what it is read for and why a point reads four nodes.
#[derive(Clone, Debug, PartialEq)]
pub struct ThinGrid {
    lo: Point2<f64>,
    cell: f64,
    wide: usize,
    high: usize,
    /// One entry a node, row by row: which of `pairs` closes on it, or [`NO_PAIR`].
    nodes: Vec<u32>,
    pairs: Vec<ThinPair>,
    /// How fast the reading changes at most across the section's plane, as measured over the
    /// grid ([`Self::rate`]).
    rate: f64,
}

/// A side of the boundary, as the search reads it.
struct Side {
    a: Point2<f64>,
    ab: Vector2<f64>,
    length2: f64,
    wall: ThinWall,
}

impl Side {
    fn distance(&self, q: Point2<f64>) -> f64 {
        let t = ((q - self.a).dot(&self.ab) / self.length2).clamp(0.0, 1.0);
        (self.a + self.ab * t - q).norm()
    }
}

/// How far the boundary stands outside `wall`'s line, as [`ThinWall::bulge`]: the most, over
/// every side a ray leaving along the wall's normal can leave through, of how far outside the
/// line a point is over the square of how far along it. Infinite where such a point stands
/// straight out from the wall's own middle, which is another part of the section facing it.
fn bulge_of(points: &[Point2<f64>], normals: &[Option<Vector2<f64>>], k: usize, wall: &ThinWall) -> f64 {
    let n = points.len();
    let mut most: f64 = 0.0;
    for j in 0..n {
        if j == k {
            continue;
        }
        // A ray leaves the section through a side that faces the way it is going.
        match normals[j] {
            Some(normal) if normal.dot(&wall.normal) >= 0.0 => {}
            _ => continue,
        }
        let (a, b) = (points[j], points[(j + 1) % n]);
        let (out_a, out_b) = (wall.outside(a), wall.outside(b));
        if out_a <= OUTSIDE_MM && out_b <= OUTSIDE_MM {
            continue;
        }
        // The part of the side that is outside the line.
        let (t0, t1) = if out_a <= OUTSIDE_MM {
            ((OUTSIDE_MM - out_a) / (out_b - out_a), 1.0)
        } else if out_b <= OUTSIDE_MM {
            (0.0, (out_a - OUTSIDE_MM) / (out_a - out_b))
        } else {
            (0.0, 1.0)
        };
        let (along_a, along_b) = (wall.along(a), wall.along(b));
        let at = |t: f64| (out_a + (out_b - out_a) * t, along_a + (along_b - along_a) * t);
        let ((out0, along0), (out1, along1)) = (at(t0), at(t1));
        if along0 * along1 <= 0.0 {
            return f64::INFINITY;
        }
        most = most.max(out0 / (along0 * along0)).max(out1 / (along1 * along1));
        // Between the ends the ratio of a line to a square has one turning point.
        let (d_out, d_along) = (out1 - out0, along1 - along0);
        if d_out != 0.0 && d_along != 0.0 {
            let t = (d_out * along0 - 2.0 * d_along * out0) / (d_out * d_along);
            if t > 0.0 && t < 1.0 {
                let (out, along) = (out0 + d_out * t, along0 + d_along * t);
                if out > 0.0 {
                    most = most.max(out / (along * along));
                }
            }
        }
    }
    most
}

impl ThinGrid {
    /// The grid for a section whose walls a draft of tangent `slope` moves in by `deepest` at
    /// most, or `None` where no two walls close on any node: a section with nothing thin about
    /// it, or a draft that moves nothing in.
    ///
    /// **Which two, at a node: the pair that raises the reading most, among the sides near
    /// it** ([`ThinPair::worth`]). Any two walls bound the solid by their edge, so the furthest
    /// edge is the best that can be said. Read across the insets past the node's own depth
    /// ([`PAST_THE_EDGE`]), and under the draft -- two walls that run side by side meet
    /// only down the draft, and read flat they make no edge at all -- with each wall's bulge
    /// taken off, so that a wall the section stands far outside of is not chosen for an edge it
    /// cannot hold. Found by starting from the side the node is
    /// furthest outside and taking, in turn, the best partner for each. Choosing by which way
    /// the nearest wall faces was tried first, and at a tail cut square it chose the cut end
    /// and found nothing facing it.
    pub fn build(points: &[Point2<f64>], deepest: f64, slope: f64) -> Option<Self> {
        let n = points.len();
        if n < 3 || !(deepest > 0.0) || !deepest.is_finite() || !slope.is_finite() {
            return None;
        }
        let slope = slope.abs();
        // Which way round the boundary runs, so that a side's normal can be turned outward.
        let turn: f64 = (0..n)
            .map(|i| {
                let (a, b) = (points[i], points[(i + 1) % n]);
                a.x * b.y - b.x * a.y
            })
            .sum();
        let out = if turn >= 0.0 { 1.0 } else { -1.0 };
        let mut sides: Vec<Option<Side>> = (0..n)
            .map(|i| {
                let (a, b) = (points[i], points[(i + 1) % n]);
                let ab = b - a;
                let length2 = ab.norm_squared();
                if length2 <= 1e-24 {
                    return None;
                }
                let normal = Vector2::new(ab.y, -ab.x) * (out / length2.sqrt());
                let middle = a + ab * 0.5;
                let at = normal.x * middle.y - normal.y * middle.x;
                Some(Side { a, ab, length2, wall: ThinWall { normal, offset: -normal.dot(&a.coords), at, bulge: 0.0 } })
            })
            .collect();
        let normals: Vec<Option<Vector2<f64>>> = sides.iter().map(|s| s.as_ref().map(|s| s.wall.normal)).collect();
        let bulges: Vec<f64> = (0..n)
            .into_par_iter()
            .map(|k| sides[k].as_ref().map_or(f64::INFINITY, |s| bulge_of(points, &normals, k, &s.wall)))
            .collect();
        for (side, bulge) in sides.iter_mut().zip(&bulges) {
            if let Some(side) = side {
                side.wall.bulge = *bulge;
            }
        }
        // A side the section stands straight out from is no wall to read against.
        let sides: Vec<Side> = sides.into_iter().flatten().filter(|s| s.wall.bulge.is_finite()).collect();
        if sides.len() < 2 {
            return None;
        }

        // The box, and a little about it: past the box a point reads the nodes on its edge,
        // which are the pairs for whatever of the section is nearest it.
        let (mut lo, mut hi) = (points[0], points[0]);
        for p in points {
            lo = Point2::new(lo.x.min(p.x), lo.y.min(p.y));
            hi = Point2::new(hi.x.max(p.x), hi.y.max(p.y));
        }
        let pad = 2.0 * deepest;
        let lo = lo - Vector2::new(pad, pad);
        let size = hi - lo + Vector2::new(pad, pad);
        let cell = (size.x.max(size.y) / (NODES_ALONG - 1) as f64).max(1e-6);
        let wide = ((size.x / cell).ceil() as usize + 1).max(2);
        let high = ((size.y / cell).ceil() as usize + 1).max(2);

        let chosen: Vec<Option<(usize, usize)>> = (0..wide * high)
            .into_par_iter()
            .map_init(Vec::new, |near: &mut Vec<usize>, at| {
                let q = lo + Vector2::new((at % wide) as f64, (at / wide) as f64) * cell;
                Self::choose(points, &sides, q, deepest, slope, near)
            })
            .collect();

        // One record a pair, however many nodes it closes on.
        let mut index = std::collections::HashMap::new();
        let mut pairs = Vec::new();
        let nodes: Vec<u32> = chosen
            .into_iter()
            .map(|pair| match pair {
                None => NO_PAIR,
                Some(pair) => *index.entry(pair).or_insert_with(|| {
                    pairs.push(ThinPair { first: sides[pair.0].wall, second: sides[pair.1].wall });
                    (pairs.len() - 1) as u32
                }),
            })
            .collect();
        if pairs.is_empty() {
            return None;
        }
        let mut grid = Self { lo, cell, wide, high, nodes, pairs, rate: 1.0 };
        grid.rate = grid.measure_rate(points, deepest, slope);
        Some(grid)
    }

    /// How fast [`Self::lift`] changes across the section's plane, at most, as measured: over
    /// every cell a node of which names a pair, at three by three points of the cell, at four
    /// insets to the deepest and under the draft either way, the reading against one a twentieth
    /// of a cell off along each axis -- and an eighth again, and never below one. The plain
    /// reading is the section's own distance plus the inset, as a rounded draft reads it.
    ///
    /// **Measured, not proved, as the owner's ruling has it** (2026-11-29): the mixture changes
    /// fastest where neighbouring nodes' pairs read most apart, which moves smoothly over a cell,
    /// so nine points a cell find it to within what the eighth covers -- held against a rate
    /// read along lines a hundredth of a cell apart by `the_rate_said_covers_the_rate_read`.
    fn measure_rate(&self, points: &[Point2<f64>], deepest: f64, slope: f64) -> f64 {
        let n = points.len();
        let section = |q: Point2<f64>| -> f64 {
            let mut inside = false;
            let mut nearest = f64::INFINITY;
            for i in 0..n {
                let (a, b) = (points[i], points[(i + 1) % n]);
                if (a.y > q.y) != (b.y > q.y) && q.x < a.x + (q.y - a.y) / (b.y - a.y) * (b.x - a.x) {
                    inside = !inside;
                }
                let ab = b - a;
                let along = ab.norm_squared();
                let t = if along > 0.0 { ((q - a).dot(&ab) / along).clamp(0.0, 1.0) } else { 0.0 };
                nearest = nearest.min((a + ab * t - q).norm());
            }
            if inside { -nearest } else { nearest }
        };
        let (across, up) = (self.wide - 1, self.high - 1);
        let h = self.cell / 20.0;
        let sweeps = [Carried { slope, ..Carried::FLAT }, Carried { slope: -slope, ..Carried::FLAT }];
        let steepest = (0..across * up)
            .into_par_iter()
            .map(|at| {
                let (i, j) = (at % across, at / across);
                let named = [(0, 0), (1, 0), (0, 1), (1, 1)]
                    .iter()
                    .any(|(di, dj)| self.nodes[(j + dj) * self.wide + i + di] != NO_PAIR);
                if !named {
                    return 0.0;
                }
                let mut steepest: f64 = 0.0;
                for (fx, fy) in [(1.0, 1.0), (3.0, 1.0), (5.0, 1.0), (1.0, 3.0), (3.0, 3.0), (5.0, 3.0), (1.0, 5.0), (3.0, 5.0), (5.0, 5.0)] {
                    let q = self.lo + Vector2::new(i as f64 + fx / 6.0, j as f64 + fy / 6.0) * self.cell;
                    let (qx, qy) = (q + Vector2::new(h, 0.0), q + Vector2::new(0.0, h));
                    let (d, dx, dy) = (section(q), section(qx), section(qy));
                    for k in 1..=4 {
                        let inset = deepest * k as f64 / 4.0;
                        for sweep in sweeps {
                            let here = self.lift(q, inset, sweep, d + inset);
                            let along_x = self.lift(qx, inset, sweep, dx + inset) - here;
                            let along_y = self.lift(qy, inset, sweep, dy + inset) - here;
                            steepest = steepest.max(along_x.hypot(along_y) / h);
                        }
                    }
                }
                steepest
            })
            .reduce(|| 0.0, f64::max);
        (steepest * 1.125).max(1.0)
    }

    /// How fast the reading can change across the section's plane, in millimetres a millimetre:
    /// measured over the grid when it was built ([`Self::measure_rate`]), never below one. What a
    /// drafted extrude whose section carries this grid reports as its rate
    /// ([`crate::ScalarField::lipschitz`]), so that a box's interval and a tile's operand mask
    /// allow for it.
    pub fn rate(&self) -> f64 {
        self.rate
    }

    /// The pair of `sides` that closes on `q`, as their places in the list, lesser first.
    fn choose(
        points: &[Point2<f64>],
        sides: &[Side],
        q: Point2<f64>,
        deepest: f64,
        slope: f64,
        near: &mut Vec<usize>,
    ) -> Option<(usize, usize)> {
        // How deep in the section the node is, nought outside it: the inset at which the
        // drafted wall passes it. Deeper than the draft ever reaches, nothing is read.
        let n = points.len();
        let mut inside = false;
        let mut nearest = f64::INFINITY;
        for i in 0..n {
            let (a, b) = (points[i], points[(i + 1) % n]);
            if (a.y > q.y) != (b.y > q.y) && q.x < a.x + (q.y - a.y) / (b.y - a.y) * (b.x - a.x) {
                inside = !inside;
            }
            let ab = b - a;
            let along = ab.norm_squared();
            let t = if along > 0.0 { ((q - a).dot(&ab) / along).clamp(0.0, 1.0) } else { 0.0 };
            nearest = nearest.min((a + ab * t - q).norm());
        }
        let depth = if inside { nearest } else { 0.0 };
        if depth >= deepest {
            return None;
        }
        // The sides near the node: as near as the nearest, and twice the deepest inset on,
        // which is as far apart as two walls can be and still have the draft close them.
        near.clear();
        near.extend((0..sides.len()).filter(|k| sides[*k].distance(q) <= nearest + 2.0 * deepest));
        let insets = PAST_THE_EDGE.map(|share| depth + share * (deepest - depth));
        let edge = |a: usize, b: usize, inset: f64| {
            if a == b {
                return 0.0;
            }
            ThinPair { first: sides[a].wall, second: sides[b].wall }.worth(q, inset, slope)
        };
        // The best pair at each inset, and what it is worth there.
        let best = insets.map(|inset| {
            let past = |k: usize| sides[k].wall.outside(q) + inset;
            let partner = |one: usize| {
                near.iter().copied().max_by(|a, b| edge(one, *a, inset).total_cmp(&edge(one, *b, inset)))
            };
            let start = near.iter().copied().max_by(|a, b| past(*a).total_cmp(&past(*b)))?;
            let mut second = partner(start)?;
            let mut first = partner(second)?;
            second = partner(first)?;
            first = partner(second)?;
            let worth = edge(first, second, inset);
            (worth > 0.0).then_some((first, second, worth))
        });
        // And of those, the one that comes nearest the best at every inset.
        let across = |a: usize, b: usize| -> f64 {
            insets
                .iter()
                .zip(&best)
                .filter_map(|(inset, best)| best.map(|(_, _, most)| (edge(a, b, *inset) / most).min(1.0)))
                .sum()
        };
        let (first, second, _) = best
            .iter()
            .flatten()
            .copied()
            .max_by(|a, b| across(a.0, a.1).total_cmp(&across(b.0, b.1)))?;
        Some((first.min(second), first.max(second)))
    }

    /// `plain`, the reading a drafted wall has at `q` without this, raised toward the edges the
    /// walls about the point make: by each of the four nodes about it, the share of what its
    /// pair reads over `plain` that the node's nearness gives it. Every pair's reading is a
    /// bound and so is `plain`, so the mixture is one.
    ///
    /// For a point outside the drafted wall, where `plain` is positive: inside it there is
    /// nothing to raise.
    pub(crate) fn lift(&self, q: Point2<f64>, inset: f64, sweep: Carried, plain: f64) -> f64 {
        let gx = ((q.x - self.lo.x) / self.cell).clamp(0.0, (self.wide - 1) as f64);
        let gy = ((q.y - self.lo.y) / self.cell).clamp(0.0, (self.high - 1) as f64);
        let (i, j) = ((gx.floor() as usize).min(self.wide - 2), (gy.floor() as usize).min(self.high - 2));
        let (fx, fy) = (gx - i as f64, gy - j as f64);
        let node = |di: usize, dj: usize| self.nodes[(j + dj) * self.wide + i + di];
        let pairs = [node(0, 0), node(1, 0), node(0, 1), node(1, 1)];
        let mut weights = [(1.0 - fx) * (1.0 - fy), fx * (1.0 - fy), (1.0 - fx) * fy, fx * fy];
        // Nodes that name one pair read it once, with their shares of the point together: along
        // a tail most of the four do, and the shader does the same.
        for a in 1..4 {
            for b in 0..a {
                if weights[a] > 0.0 && pairs[a] == pairs[b] {
                    weights[b] += weights[a];
                    weights[a] = 0.0;
                }
            }
        }
        let mut raised = plain;
        for (pair, weight) in pairs.into_iter().zip(weights) {
            if weight <= 0.0 || pair == NO_PAIR {
                continue;
            }
            if let Some((reach, share)) = self.pairs[pair as usize].reading(q, inset, sweep) {
                raised += weight * share * (reach - plain).max(0.0);
            }
        }
        raised
    }

    /// The grid's lower corner in the section's plane, in millimetres.
    pub fn lo(&self) -> Point2<f64> {
        self.lo
    }

    /// The spacing between nodes, in millimetres.
    pub fn cell(&self) -> f64 {
        self.cell
    }

    /// Nodes across and up.
    pub fn size(&self) -> (usize, usize) {
        (self.wide, self.high)
    }

    /// Which pair closes on each node, row by row, or [`NO_PAIR`].
    pub fn nodes(&self) -> &[u32] {
        &self.nodes
    }

    /// The pairs the nodes name.
    pub fn pairs(&self) -> &[ThinPair] {
        &self.pairs
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The distance from `p` to the intersection of two half-spaces, by walking a fine grid of
    /// the edge and the two faces: what [`drafted_wedge`] says in closed form.
    fn wedge_by_search(p: Vector3<f64>, g1: Vector3<f64>, g2: Vector3<f64>) -> f64 {
        // Dykstra's alternating projections onto the two half-spaces `g . x <= 0`.
        let (n1, n2) = (g1.normalize(), g2.normalize());
        let (mut x, mut c1, mut c2) = (p, Vector3::zeros(), Vector3::zeros());
        for _ in 0..20_000 {
            let y = x + c1;
            let on1 = y - n1 * y.dot(&n1).max(0.0);
            c1 = y - on1;
            let y = on1 + c2;
            let on2 = y - n2 * y.dot(&n2).max(0.0);
            c2 = y - on2;
            x = on2;
        }
        (x - p).norm()
    }

    #[test]
    fn the_wedge_is_the_distance_to_where_two_half_spaces_meet() {
        let walls = [
            (Vector3::new(0.1, 1.0, 0.02), Vector3::new(0.1, -1.0, 0.02)),
            (Vector3::new(0.0, 1.0, 0.3), Vector3::new(0.6, -0.8, -0.1)),
            (Vector3::new(1.0, 0.0, 0.0), Vector3::new(0.0, 1.0, 0.0)),
            (Vector3::new(0.2, 1.0, 0.5), Vector3::new(-0.9, 0.3, 0.5)),
        ];
        for (g1, g2) in walls {
            for k in 0..200 {
                let t = k as f64;
                let p = Vector3::new((t * 0.37).sin() * 9.0, (t * 0.61).cos() * 7.0, (t * 0.23).sin() * 5.0);
                let said = drafted_wedge(g1.dot(&p), g2.dot(&p), g1, g2);
                if said <= 0.0 {
                    assert!(g1.dot(&p) <= 0.0 && g2.dot(&p) <= 0.0, "inside both is the only place it is not positive");
                    continue;
                }
                let found = wedge_by_search(p, g1, g2);
                assert!((said - found).abs() < 1e-6 * (1.0 + found), "{said} against {found} at {p:?}");
            }
        }
    }

    /// A kite: a long thin tail to the left of a blunt head.
    fn kite() -> Vec<Point2<f64>> {
        vec![Point2::new(-100.0, 0.0), Point2::new(0.0, -6.0), Point2::new(20.0, 0.0), Point2::new(0.0, 6.0)]
    }

    #[test]
    fn a_thin_tail_is_read_against_its_two_walls() {
        let grid = ThinGrid::build(&kite(), 3.0, 0.05).expect("a kite has a tail");
        // Behind the tail's tip on its axis, at an inset of two: the two long walls close at
        // an angle whose half has the sine 6 / hypot(100, 6), so the drafted tip is the inset
        // over that sine back from the tip, and flat walls are read exactly.
        let sine = 6.0 / 100.0f64.hypot(6.0);
        for behind in [1.0, 5.0, 20.0] {
            let q = Point2::new(-100.0 - behind, 0.0);
            let plain = behind + 2.0;
            let read = grid.lift(q, 2.0, Carried::FLAT, plain);
            let truth = behind + 2.0 / sine;
            assert!((read - truth).abs() < 1e-6 * truth, "{read} against {truth} at {behind} behind");
        }
    }

    #[test]
    fn a_square_corner_is_left_to_the_plain_reading() {
        let square = [Point2::new(0.0, 0.0), Point2::new(10.0, 0.0), Point2::new(10.0, 10.0), Point2::new(0.0, 10.0)];
        match ThinGrid::build(&square, 1.0, 0.05) {
            None => {}
            Some(grid) => {
                for k in 0..400 {
                    let t = k as f64;
                    let q = Point2::new(5.0 + (t * 0.37).sin() * 9.0, 5.0 + (t * 0.61).cos() * 9.0);
                    for inset in [0.2, 1.0] {
                        assert_eq!(grid.lift(q, inset, Carried::FLAT, 0.75), 0.75, "at {q:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_wall_the_section_stands_outside_of_says_by_how_much() {
        // A tail whose upper wall is hollow: the boundary rises above the first side's line.
        let points = vec![
            Point2::new(-100.0, 0.0),
            Point2::new(0.0, -4.0),
            Point2::new(20.0, 0.0),
            Point2::new(0.0, 12.0),
            Point2::new(-50.0, 2.5),
        ];
        let grid = ThinGrid::build(&points, 2.0, 0.05).expect("a tail");
        // The side from the tip to the knee is the hollow wall: the head stands outside it.
        let hollow = grid
            .pairs()
            .iter()
            .flat_map(|p| [p.first, p.second])
            .find(|w| w.normal.y > 0.9 && (w.outside(Point2::new(-75.0, 1.25))).abs() < 1e-9)
            .expect("the tail's upper wall is one of a pair");
        // The corner at (0, 12) is outside it, 50 along from the knee and 75 from the middle.
        let corner = Point2::new(0.0, 12.0);
        let (out, along) = (hollow.outside(corner), hollow.along(corner));
        assert!(out > 5.0, "the head stands {out} outside the tail's upper wall");
        assert!(hollow.bulge >= out / (along * along) - 1e-12, "and the wall says so: {}", hollow.bulge);
    }

    #[test]
    fn the_reading_does_not_step_between_nodes() {
        let grid = ThinGrid::build(&kite(), 3.0, 0.05).expect("a kite has a tail");
        let sweep = Carried { slope: 0.02, lean: Vector2::new(0.3, 0.1), rise: 1.1 };
        // Along lines that cross many nodes, a tenth of a cell at a time.
        let step = grid.cell() * 0.1;
        let mut steepest: f64 = 0.0;
        for (from, way) in [
            (Point2::new(-130.0, -9.0), Vector2::new(1.0, 0.13)),
            (Point2::new(-120.0, 8.0), Vector2::new(0.6, -0.8)),
            (Point2::new(-90.0, -12.0), Vector2::new(-0.2, 1.0)),
        ] {
            let way = way.normalize();
            let mut last: Option<f64> = None;
            for k in 0..600 {
                let q = from + way * (k as f64 * step);
                let read = grid.lift(q, 2.0, sweep, 0.0);
                if let Some(last) = last {
                    steepest = steepest.max((read - last).abs() / step);
                }
                last = Some(read);
            }
        }
        // A reach is a distance, which rises no faster than the point moves; a mixture of four
        // adds what the four differ by over a cell.
        assert!(steepest <= 1.5, "the reading rises {steepest} mm a millimetre somewhere");
    }

    /// **And where a wall bulges, which is where the reach is refined, it does not jump.** A tail
    /// whose walls are both hollow, read at a lean along lines through it, at two spacings eight
    /// times apart: a reading that changes continuously changes no faster seen finely than
    /// coarsely, and one that jumps changes eight times as fast. Found bracketing the crossing,
    /// the reach was one iterate or the one before as a sign fell, and a drafted wing's field
    /// changed 15.8 mm in a millimetre behind its edge.
    ///
    /// **How fast it changes is not held here, because it is not one**: where neighbouring nodes
    /// name pairs that read differently it changes as fast as they differ over a cell, 23 mm in a
    /// millimetre on this tail. See the module's note.
    #[test]
    fn where_a_wall_bulges_the_reading_does_not_jump() {
        let n = 60;
        let upper = (0..=n).map(|k| {
            let t = k as f64 / n as f64;
            Point2::new(-100.0 + 200.0 * t, 60.0 * t * t * (1.0 - t))
        });
        let lower = (1..n).rev().map(|k| {
            let t = k as f64 / n as f64;
            Point2::new(-100.0 + 200.0 * t, -30.0 * t * t * (1.0 - t))
        });
        let points: Vec<Point2<f64>> = upper.chain(lower).collect();
        let grid = ThinGrid::build(&points, 3.0, 0.03).expect("a hollow tail");
        assert!(grid.pairs().iter().any(|p| p.first.bulge > 0.0 && p.second.bulge > 0.0), "both walls bulge");
        let sweep = Carried { slope: 0.03, lean: Vector2::new(0.2, -0.1), rise: 1.05 };
        let steepest = |step: f64| -> f64 {
            let mut steepest: f64 = 0.0;
            for (from, way) in [
                (Point2::new(-125.0, -6.0), Vector2::new(1.0, 0.08)),
                (Point2::new(-110.0, 9.0), Vector2::new(0.5, -0.85)),
                (Point2::new(-80.0, -10.0), Vector2::new(-0.15, 1.0)),
                (Point2::new(-60.0, 12.0), Vector2::new(-0.9, -0.3)),
            ] {
                let way = way.normalize();
                let mut last: Option<f64> = None;
                let mut along = 0.0;
                while along < 130.0 {
                    let read = grid.lift(from + way * along, 2.5, sweep, 0.0);
                    if let Some(last) = last {
                        steepest = steepest.max((read - last).abs() / step);
                    }
                    last = Some(read);
                    along += step;
                }
            }
            steepest
        };
        let (coarse, fine) = (steepest(grid.cell() * 0.08), steepest(grid.cell() * 0.01));
        assert!(fine <= 1.25 * coarse + 0.1, "{coarse} mm a millimetre seen coarsely and {fine} finely");
    }

    /// **The rate a grid says covers the rate its reading is read at**, along lines across each
    /// section a hundredth of a cell at a time: on the kite, a tail whose upper wall is hollow, and
    /// a tail whose walls both curve -- where the mixture reads 23 mm a millimetre, and says so.
    #[test]
    fn the_rate_said_covers_the_rate_read() {
        let hollow_wall = vec![
            Point2::new(-100.0, 0.0),
            Point2::new(0.0, -4.0),
            Point2::new(20.0, 0.0),
            Point2::new(0.0, 12.0),
            Point2::new(-50.0, 2.5),
        ];
        let n = 60;
        let curved: Vec<Point2<f64>> = (0..=n)
            .map(|k| {
                let t = k as f64 / n as f64;
                Point2::new(-100.0 + 200.0 * t, 60.0 * t * t * (1.0 - t))
            })
            .chain((1..n).rev().map(|k| {
                let t = k as f64 / n as f64;
                Point2::new(-100.0 + 200.0 * t, -30.0 * t * t * (1.0 - t))
            }))
            .collect();
        for (name, points, deepest, slope) in
            [("the kite", kite(), 3.0, 0.05), ("the hollow-walled tail", hollow_wall, 2.0, 0.05), ("the curved tail", curved, 3.0, 0.03)]
        {
            let grid = ThinGrid::build(&points, deepest, slope).expect("a tail");
            let distance = |q: Point2<f64>| -> f64 {
                let m = points.len();
                let mut inside = false;
                let mut nearest = f64::INFINITY;
                for i in 0..m {
                    let (a, b) = (points[i], points[(i + 1) % m]);
                    if (a.y > q.y) != (b.y > q.y) && q.x < a.x + (q.y - a.y) / (b.y - a.y) * (b.x - a.x) {
                        inside = !inside;
                    }
                    let ab = b - a;
                    let t = ((q - a).dot(&ab) / ab.norm_squared()).clamp(0.0, 1.0);
                    nearest = nearest.min((a + ab * t - q).norm());
                }
                if inside { -nearest } else { nearest }
            };
            let step = grid.cell() * 0.01;
            let mut read: f64 = 0.0;
            for (from, way) in [
                (Point2::new(-125.0, -6.0), Vector2::new(1.0, 0.08)),
                (Point2::new(-110.0, 9.0), Vector2::new(0.5, -0.85)),
                (Point2::new(-80.0, -10.0), Vector2::new(-0.15, 1.0)),
                (Point2::new(-130.0, 0.5), Vector2::new(1.0, 0.0)),
            ] {
                let way = way.normalize();
                for inset in [deepest * 0.3, deepest * 0.8] {
                    let sweep = Carried { slope, ..Carried::FLAT };
                    let mut last: Option<f64> = None;
                    let mut along = 0.0;
                    while along < 130.0 {
                        let q = from + way * along;
                        let reading = grid.lift(q, inset, sweep, distance(q) + inset);
                        if let Some(last) = last {
                            read = read.max((reading - last).abs() / step);
                        }
                        last = Some(reading);
                        along += step;
                    }
                }
            }
            eprintln!("{name}: says {:.3}, read {read:.3}", grid.rate());
            assert!(grid.rate() >= read, "{name}: the grid says {} and is read changing at {read}", grid.rate());
        }
    }
}

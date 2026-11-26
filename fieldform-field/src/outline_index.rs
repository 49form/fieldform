// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! An outline's segments laid out so that a point's distance to it is found without trying them
//! all -- and found to the bit, which is the only reason this is allowed to exist.
//!
//! # What it replaces, and where that was paid
//!
//! The signed distance to a closed outline is the nearest of its segments, with a sign from
//! counting how many of them a ray from the point crosses. The walk that answers it tries every
//! segment for both, which is the right thing to write first and is linear in the outline: six
//! nanoseconds a segment, so three microseconds a reading on an outline of 500 points and twelve
//! on one of 2000 (`examples/kernel_audit.rs`).
//!
//! That was paid in two places, neither of them rare:
//!
//! - **Every bake of a profile.** A bake samples the walk at every corner of its grid, so the
//!   walk is the whole of what a bake costs, and a bake is most of what compiling an extrude, a
//!   revolve or a sweep costs -- on every edit that moves the section.
//! - **Every reading, once the tolerance is too fine to bake.** A grid is refused past a number of
//!   cells (`bake_cells`), and what a body then reads is the walk itself. A tessellation at the
//!   finest presets compiles at a quarter of a thousandth of the body's size and finer, where an
//!   outline spanning most of the body is past that number: the main section of an ordinary part
//!   read forty times slower at the detail one step up from the detail where it was baked.
//!
//! # Why the answer is the same number, and not merely as good
//!
//! The walk's distance is a minimum over the segments of one expression, and a minimum is the
//! same number whichever of them it is taken over, so long as the one that is least is among
//! them. So the search below may leave a segment out only when it cannot be the least -- and
//! since that is judged from a box's distance and the segment's own is worked out by other
//! arithmetic, it is judged with room for both to have rounded ([`OutlineIndex::walk`]). The sign
//! is a count of crossings, and a segment crosses the ray only if the point's height is within
//! its own, so the segments whose heights do not reach the point's are left out with nothing to
//! round at all. Each segment that is tried is tried by the very functions the walk uses.
//!
//! So nothing downstream can tell: a bake sampled through this is the bake it was, and a mesh
//! read through it is the mesh it was. The test below holds it to that over outlines chosen to
//! be awkward, at points chosen to be awkward.

use nalgebra::Point2;

/// Segments in a leaf of the search.
const LEAF: usize = 4;

/// The fewest points an outline has before laying it out is worth the laying: below this the
/// walk has finished before the search has found its way down.
pub(crate) const WORTH_INDEXING: usize = 32;

/// The most the lists of segments by height may hold, as a multiple of the segments there are.
///
/// A segment is listed under every band of heights it passes through, so an outline that goes
/// up and down many times -- a comb -- would list every tooth under every band, which is the
/// square of the outline. The bands are made fewer until the lists are this many times the
/// outline at most; a comb then has few bands and each lists most of it, which is the walk it
/// always was and no worse.
const LISTED: usize = 8;

/// How far a segment is from a point, as the walk works it out.
///
/// One function, used by the walk and by the search, so that a segment tried by either is tried
/// by the same arithmetic.
pub(crate) fn to_segment(a: Point2<f64>, b: Point2<f64>, q: Point2<f64>) -> f64 {
    let ab = b - a;
    let t = if ab.norm_squared() > 0.0 {
        ((q - a).dot(&ab) / ab.norm_squared()).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (q - (a + ab * t)).norm()
}

/// Whether a ray from `q` toward `+x` crosses the segment.
///
/// Crossing parity counts each edge once. The `>` and `<=` pair is what stops a ray passing
/// exactly through a vertex being counted twice: an edge owns its lower endpoint and not its
/// upper, so a vertex belongs to exactly one of the two edges meeting there.
pub(crate) fn crosses(a: Point2<f64>, b: Point2<f64>, q: Point2<f64>) -> bool {
    if (a.y > q.y) != (b.y > q.y) {
        let x = a.x + (q.y - a.y) / (b.y - a.y) * (b.x - a.x);
        return q.x < x;
    }
    false
}

#[derive(Debug, Clone, Copy)]
struct Node {
    lo: Point2<f64>,
    hi: Point2<f64>,
    /// For a leaf, where its segments start in `order`. An interior node's first child is the
    /// node after it, so this is unused there.
    first: u32,
    /// How many segments a leaf holds; nought marks an interior node.
    count: u32,
    /// An interior node's second child.
    right: u32,
}

impl Node {
    /// How far the box is from `q`, squared; nought inside it.
    fn distance_squared(&self, q: Point2<f64>) -> f64 {
        let dx = (self.lo.x - q.x).max(0.0).max(q.x - self.hi.x);
        let dy = (self.lo.y - q.y).max(0.0).max(q.y - self.hi.y);
        dx * dx + dy * dy
    }
}

/// See the head of this file.
#[derive(Debug, Clone)]
pub(crate) struct OutlineIndex {
    nodes: Vec<Node>,
    /// Segment numbers, each leaf's in a run. Segment `i` runs from point `i` to the one after,
    /// the last back to the first.
    order: Vec<u32>,
    /// The lowest and highest any point of the outline is.
    y_lo: f64,
    y_hi: f64,
    /// Bands of height per millimetre: a point's band is its height above `y_lo`, times this.
    bands_per_mm: f64,
    /// Where each band's segments start in `banded`; one past the last band is the end.
    band_starts: Vec<u32>,
    banded: Vec<u32>,
    /// The largest any coordinate of the outline is, either way: the scale its arithmetic
    /// rounds at.
    reach: f64,
}

impl OutlineIndex {
    /// Lays out the outline `points`, closed from its last point to its first.
    pub(crate) fn of(points: &[Point2<f64>]) -> Self {
        let n = points.len();
        let ends = |i: usize| (points[i], points[(i + 1) % n]);

        let mut order: Vec<u32> = (0..n as u32).collect();
        let middles: Vec<Point2<f64>> = (0..n)
            .map(|i| {
                let (a, b) = ends(i);
                Point2::from((a.coords + b.coords) * 0.5)
            })
            .collect();
        let mut nodes = Vec::with_capacity(n);
        if n > 0 {
            build(points, &middles, &mut order, 0, n, &mut nodes);
        }

        let mut y_lo = f64::INFINITY;
        let mut y_hi = f64::NEG_INFINITY;
        let mut reach = 0.0f64;
        let mut rise = 0.0;
        for i in 0..n {
            let (a, b) = ends(i);
            y_lo = y_lo.min(a.y);
            y_hi = y_hi.max(a.y);
            reach = reach.max(a.x.abs()).max(a.y.abs());
            rise += (b.y - a.y).abs();
        }
        let height = y_hi - y_lo;
        // As many bands as segments, or as few as keep the lists to `LISTED` times the outline:
        // a segment is listed once and once more for every band boundary it passes, and the
        // boundaries all the segments pass between them are their whole rise over a band.
        let bands = if height > 0.0 && rise > 0.0 {
            // Two of the `LISTED` are spoken for: the once every segment is listed anyway, and
            // the band more that rounding a height down to its band can add at each end.
            let most = ((LISTED - 2) as f64 * n as f64 * height / rise).floor();
            (most.min(n as f64) as usize).max(1)
        } else {
            1
        };
        let bands_per_mm = if height > 0.0 { bands as f64 / height } else { 0.0 };
        let band_of = |y: f64| (((y - y_lo) * bands_per_mm) as usize).min(bands - 1);

        let mut band_starts = vec![0u32; bands + 1];
        for i in 0..n {
            let (a, b) = ends(i);
            for band in band_of(a.y.min(b.y))..=band_of(a.y.max(b.y)) {
                band_starts[band + 1] += 1;
            }
        }
        for band in 0..bands {
            band_starts[band + 1] += band_starts[band];
        }
        let mut banded = vec![0u32; band_starts[bands] as usize];
        let mut filled = vec![0u32; bands];
        for i in 0..n {
            let (a, b) = ends(i);
            for band in band_of(a.y.min(b.y))..=band_of(a.y.max(b.y)) {
                banded[(band_starts[band] + filled[band]) as usize] = i as u32;
                filled[band] += 1;
            }
        }

        Self { nodes, order, y_lo, y_hi, bands_per_mm, band_starts, banded, reach }
    }

    /// The signed distance from `q` to the outline `points` this was laid out from: negative
    /// inside. The walk's own number, to the bit.
    pub(crate) fn walk(&self, points: &[Point2<f64>], q: Point2<f64>) -> f64 {
        let n = points.len();
        let ends = |i: u32| (points[i as usize], points[(i as usize + 1) % n]);

        // **How much nearer than its box a segment may be worked out to be.** A segment lies in
        // its box, so it is no nearer than the box -- on paper. Each is worked out in a dozen
        // operations on numbers of about the outline's and the point's own size, and each of
        // those rounds; so a box is passed over only when it is further than the nearest found
        // by more than that rounding could be, with a factor of several in hand. It costs a
        // search nothing it could measure: the room is a few parts in 10^14 of the outline.
        let room = 64.0 * f64::EPSILON * (self.reach + q.x.abs() + q.y.abs());

        let mut nearest = f64::INFINITY;
        // The nodes still to look at. One more than the search is deep at most, and the layout
        // is split at the median, so as deep as the logarithm of the outline's segments.
        let mut waiting = [0u32; 64];
        let mut held = usize::from(!self.nodes.is_empty());
        while held > 0 {
            held -= 1;
            let at = waiting[held];
            let node = &self.nodes[at as usize];
            // Asked as "is it within reach", so that a point with no position -- not a number
            // -- is within reach of nothing, and reads as far from everything as the walk
            // reads it. Squared on both sides, to ask a box without a square root; the square
            // of the reach is itself rounded, and is taken a little long for that.
            let reach = nearest + room;
            #[allow(clippy::neg_cmp_op_on_partial_ord)]
            if !(node.distance_squared(q) <= reach * reach * (1.0 + 8.0 * f64::EPSILON)) {
                continue;
            }
            if node.count > 0 {
                let run = node.first as usize..(node.first + node.count) as usize;
                for &segment in &self.order[run] {
                    let (a, b) = ends(segment);
                    nearest = nearest.min(to_segment(a, b, q));
                }
                continue;
            }
            // The nearer child last, so it is looked at first: what it finds is what lets the
            // further one be passed over.
            let (left, right) = (at + 1, node.right);
            let nearer_left = self.nodes[left as usize].distance_squared(q)
                <= self.nodes[right as usize].distance_squared(q);
            let (first, second) = if nearer_left { (right, left) } else { (left, right) };
            waiting[held] = first;
            waiting[held + 1] = second;
            held += 2;
        }

        // A segment crosses the ray only if the point's height is within its own, and every
        // segment whose heights reach the point's is listed under the point's band.
        let mut inside = false;
        if q.y >= self.y_lo && q.y <= self.y_hi {
            let bands = self.band_starts.len() - 1;
            let band = (((q.y - self.y_lo) * self.bands_per_mm) as usize).min(bands - 1);
            let run = self.band_starts[band] as usize..self.band_starts[band + 1] as usize;
            for &segment in &self.banded[run] {
                let (a, b) = ends(segment);
                if crosses(a, b, q) {
                    inside = !inside;
                }
            }
        }
        if inside { -nearest } else { nearest }
    }
}

/// Lays out one node over `order[start..end]` and everything under it, and returns its place.
fn build(
    points: &[Point2<f64>],
    middles: &[Point2<f64>],
    order: &mut [u32],
    start: usize,
    end: usize,
    nodes: &mut Vec<Node>,
) -> u32 {
    let n = points.len();
    let mut lo = Point2::new(f64::INFINITY, f64::INFINITY);
    let mut hi = Point2::new(f64::NEG_INFINITY, f64::NEG_INFINITY);
    let (mut middle_lo, mut middle_hi) = (lo, hi);
    for &segment in &order[start..end] {
        for p in [points[segment as usize], points[(segment as usize + 1) % n]] {
            lo = Point2::new(lo.x.min(p.x), lo.y.min(p.y));
            hi = Point2::new(hi.x.max(p.x), hi.y.max(p.y));
        }
        let m = middles[segment as usize];
        middle_lo = Point2::new(middle_lo.x.min(m.x), middle_lo.y.min(m.y));
        middle_hi = Point2::new(middle_hi.x.max(m.x), middle_hi.y.max(m.y));
    }

    let at = nodes.len() as u32;
    let count = end - start;
    if count <= LEAF {
        nodes.push(Node { lo, hi, first: start as u32, count: count as u32, right: 0 });
        return at;
    }

    // Split where the segments' middles spread furthest: along the other way both halves would
    // keep nearly the whole box and rule nothing out.
    let axis = usize::from(middle_hi.y - middle_lo.y > middle_hi.x - middle_lo.x);
    let half = start + count / 2;
    order[start..end].select_nth_unstable_by(count / 2, |a, b| {
        middles[*a as usize][axis].total_cmp(&middles[*b as usize][axis])
    });

    nodes.push(Node { lo, hi, first: 0, count: 0, right: 0 });
    build(points, middles, order, start, half, nodes);
    let right = build(points, middles, order, half, end, nodes);
    nodes[at as usize].right = right;
    at
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The walk this stands in for, written out: every segment, for the distance and the sign.
    fn whole_walk(points: &[Point2<f64>], q: Point2<f64>) -> f64 {
        let n = points.len();
        let mut nearest = f64::INFINITY;
        let mut inside = false;
        for i in 0..n {
            let (a, b) = (points[i], points[(i + 1) % n]);
            nearest = nearest.min(to_segment(a, b, q));
            if crosses(a, b, q) {
                inside = !inside;
            }
        }
        if inside { -nearest } else { nearest }
    }

    /// Outlines chosen to be awkward for a search: round, lobed, a comb whose teeth run the
    /// whole height, a square with its sides cut fine so that many segments lie along one line,
    /// one far from the origin, and one with a side of no length.
    fn outlines() -> Vec<(&'static str, Vec<Point2<f64>>)> {
        let ring = |n: usize, lobes: f64, at: f64| -> Vec<Point2<f64>> {
            (0..n)
                .map(|i| {
                    let a = i as f64 / n as f64 * std::f64::consts::TAU;
                    let r = 20.0 + 6.0 * (lobes * a).cos();
                    Point2::new(at + r * a.cos(), at + r * a.sin())
                })
                .collect()
        };
        let mut comb = Vec::new();
        for tooth in 0..120 {
            let x = tooth as f64 * 0.5;
            comb.push(Point2::new(x, 0.0));
            comb.push(Point2::new(x + 0.2, 30.0));
            comb.push(Point2::new(x + 0.3, 30.0));
            comb.push(Point2::new(x + 0.45, 0.0));
        }
        comb.push(Point2::new(60.0, -5.0));
        comb.push(Point2::new(0.0, -5.0));

        let mut square = Vec::new();
        for i in 0..100 {
            square.push(Point2::new(-10.0 + 0.2 * i as f64, -10.0));
        }
        for i in 0..100 {
            square.push(Point2::new(10.0, -10.0 + 0.2 * i as f64));
        }
        for i in 0..100 {
            square.push(Point2::new(10.0 - 0.2 * i as f64, 10.0));
        }
        for i in 0..100 {
            square.push(Point2::new(-10.0, 10.0 - 0.2 * i as f64));
        }

        let mut doubled = ring(64, 3.0, 0.0);
        doubled.insert(10, doubled[10]);

        vec![
            ("a ring", ring(500, 0.0, 0.0)),
            ("a lobed ring", ring(777, 5.0, 0.0)),
            ("a comb", comb),
            ("a square cut fine", square),
            ("a ring far from the origin", ring(300, 4.0, 1.0e6)),
            ("a ring with a side of no length", doubled),
            ("an outline too short to be worth it", ring(5, 0.0, 0.0)),
        ]
    }

    /// **The search reads what the walk reads, to the bit** -- which is the whole of its licence:
    /// a bake is sampled through it and a mesh is read through it, and neither may be able to
    /// tell. Asked on a grid through and well past each outline, on its points and the middles of
    /// its segments, a hair either side of them, at the heights of its points where a ray grazes
    /// a corner, and where there is no position to ask about.
    #[test]
    fn the_search_reads_what_the_whole_walk_reads_to_the_bit() {
        for (name, points) in outlines() {
            let index = OutlineIndex::of(&points);
            let mut lo = Point2::new(f64::INFINITY, f64::INFINITY);
            let mut hi = Point2::new(f64::NEG_INFINITY, f64::NEG_INFINITY);
            for p in &points {
                lo = Point2::new(lo.x.min(p.x), lo.y.min(p.y));
                hi = Point2::new(hi.x.max(p.x), hi.y.max(p.y));
            }
            let span = hi - lo;

            let mut asked: Vec<Point2<f64>> = Vec::new();
            for j in 0..97 {
                for i in 0..97 {
                    asked.push(Point2::new(
                        lo.x - span.x + 3.0 * span.x * i as f64 / 96.0,
                        lo.y - span.y + 3.0 * span.y * j as f64 / 96.0,
                    ));
                }
            }
            let n = points.len();
            for i in 0..n {
                let (a, b) = (points[i], points[(i + 1) % n]);
                let middle = Point2::from((a.coords + b.coords) * 0.5);
                for p in [a, middle] {
                    asked.push(p);
                    for (dx, dy) in [(1e-9, 0.0), (-1e-9, 0.0), (0.0, 1e-9), (0.0, -1e-9), (0.3, 0.0), (-40.0, 0.0)] {
                        asked.push(Point2::new(p.x + dx, p.y + dy));
                    }
                }
            }
            asked.push(Point2::new(f64::NAN, 0.0));
            asked.push(Point2::new(0.0, f64::NAN));
            asked.push(Point2::new(f64::INFINITY, 1.0));
            asked.push(Point2::new(1.0e12, -1.0e12));

            for q in asked {
                let (searched, walked) = (index.walk(&points, q), whole_walk(&points, q));
                assert_eq!(
                    searched.to_bits(),
                    walked.to_bits(),
                    "{name}: at {q:?} the search reads {searched} where the walk reads {walked}"
                );
            }
        }
    }

    /// **A comb does not cost the square of itself to lay out.** Every tooth passes through every
    /// band of heights, so listed under as many bands as there are segments it would be listed
    /// that many times over; the bands are made fewer instead.
    #[test]
    fn the_lists_by_height_stay_a_small_multiple_of_the_outline() {
        for (name, points) in outlines() {
            let index = OutlineIndex::of(&points);
            assert!(
                index.banded.len() <= LISTED * points.len(),
                "{name}: {} listed for {} segments",
                index.banded.len(),
                points.len()
            );
        }
    }
}

// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! A bounding volume hierarchy over triangles, for nearest-surface queries.
//!
//! # Why this is an accuracy feature, not just a speed one
//!
//! [`CageField`](crate::CageField) answers distance queries against a triangulation of the
//! limit surface, and how closely that triangulation follows the real surface is what sets the
//! *shading* of anything composed from it — the gradient of a distance-to-triangles field is
//! piecewise constant across each triangle and jumps at the seams, so too coarse a
//! triangulation reads as banding on a surface that should be smooth.
//!
//! Measured on a 1000 mm cube (`normal_accuracy`), the worst shading-normal error runs 8.99
//! degrees at subdivision level 2, 4.90 at level 3, 1.48 at level 4 and 0.18 at level 5. The
//! accuracy needed is therefore known; what made it unaffordable was that every query scanned
//! every triangle, so each level cost 4x the last. This is what buys those levels back.
//!
//! # Shape
//!
//! Binary, split at the median centroid along the widest axis, leaves of at most four
//! triangles. Queries descend nearest-child-first and prune any node whose box is already
//! farther than the best hit so far, which is what turns a linear scan into a logarithmic one.

use std::collections::HashMap;

use nalgebra::Point3;
use rayon::prelude::*;

/// A subtree over fewer triangles than this is built by the thread that has it. A task handed
/// to another thread costs more than the few thousand comparisons it would share out.
const SHARED_ABOVE: usize = 4096;

/// Triangles per leaf. Small enough that a leaf scan is cheap, large enough that the tree
/// does not become mostly pointer-chasing.
const LEAF_SIZE: usize = 4;

#[derive(Clone, Copy, Debug)]
struct Aabb {
    lo: Point3<f64>,
    hi: Point3<f64>,
}

impl Aabb {
    /// Whether two boxes share any point, each grown by `slack` -- so two triangles that touch
    /// within a tolerance are a pair the exact test sees.
    fn overlaps(&self, other: &Aabb, slack: f64) -> bool {
        (0..3).all(|i| self.lo[i] - slack <= other.hi[i] && other.lo[i] - slack <= self.hi[i])
    }

    fn empty() -> Self {
        Self {
            lo: Point3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY),
            hi: Point3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY),
        }
    }

    fn add(&mut self, p: Point3<f64>) {
        self.lo = Point3::new(self.lo.x.min(p.x), self.lo.y.min(p.y), self.lo.z.min(p.z));
        self.hi = Point3::new(self.hi.x.max(p.x), self.hi.y.max(p.y), self.hi.z.max(p.z));
    }

    /// Squared distance from `p` to the box; zero inside it.
    ///
    /// This is the pruning test, so it must never *over*-estimate — a box reported as farther
    /// than it is would let the search skip the triangle that actually wins.
    #[inline]
    fn distance_squared(&self, p: Point3<f64>) -> f64 {
        let dx = (self.lo.x - p.x).max(0.0).max(p.x - self.hi.x);
        let dy = (self.lo.y - p.y).max(0.0).max(p.y - self.hi.y);
        let dz = (self.lo.z - p.z).max(0.0).max(p.z - self.hi.z);
        dx * dx + dy * dy + dz * dz
    }
}

#[derive(Clone, Copy, Debug)]
struct Node {
    bounds: Aabb,
    /// For a leaf, where its triangles start in `order`. For an interior node, the index of
    /// its left child; the right child is the next node after that subtree.
    first: u32,
    /// Triangle count for a leaf; zero marks an interior node.
    count: u32,
    /// Interior nodes only: index of the right child.
    right: u32,
}

/// How many nodes [`Bvh::nearest`] can have waiting: more than the deepest tree needs, see there.
const NEAREST_STACK: usize = 64;

/// A bounding volume hierarchy over a fixed set of triangles.
pub(crate) struct Bvh {
    nodes: Vec<Node>,
    /// Triangle indices, permuted so each leaf owns a contiguous run.
    order: Vec<u32>,
}

impl Bvh {
    /// Builds a hierarchy over the given triangles.
    ///
    /// **On every thread, and the same tree as one thread builds.** The two halves of a split
    /// share nothing, so they are built side by side; and how many nodes a subtree comes to
    /// depends only on how many triangles it is over, so every node's place is known before any
    /// is built and each half writes straight into its own stretch of the one list. A tree is
    /// built for every cage and every imported mesh each time its field is, on the interface's
    /// thread, and on one thread it was 218 ms of a million triangles
    /// (`fieldform-field/examples/field_build_cost.rs`).
    pub(crate) fn build(positions: &[Point3<f64>], triangles: &[[u32; 3]]) -> Self {
        let mut order: Vec<u32> = (0..triangles.len() as u32).collect();
        let centroids: Vec<Point3<f64>> = triangles
            .par_iter()
            .map(|t| {
                let a = positions[t[0] as usize].coords;
                let b = positions[t[1] as usize].coords;
                let c = positions[t[2] as usize].coords;
                Point3::from((a + b + c) / 3.0)
            })
            .collect();

        let mut nodes = Vec::new();
        if !order.is_empty() {
            let mut sizes = HashMap::new();
            let whole = subtree_nodes(order.len(), &mut sizes);
            let unbuilt = Node { bounds: Aabb::empty(), first: 0, count: 0, right: 0 };
            nodes = vec![unbuilt; whole];
            build_node(positions, triangles, &centroids, &mut order, 0, &mut nodes, 0, &sizes);
        }
        Self { nodes, order }
    }

    /// Every pair of triangles whose boxes overlap, each grown by `slack`, handed to `found` as
    /// `(a, b)` with `a < b` and each pair once.
    ///
    /// **The hierarchy against itself**, descending the larger node of a pair of overlapping
    /// nodes, so the work is the overlapping part of the tree squared rather than the triangle
    /// count squared. A node against itself descends into its own children, which is where the
    /// pairs within one leaf come from. This is the traversal the self-intersection check runs;
    /// the exact triangle test is the caller's, since what counts as a crossing is its question.
    pub(crate) fn overlapping_pairs(
        &self,
        positions: &[Point3<f64>],
        triangles: &[[u32; 3]],
        slack: f64,
        mut found: impl FnMut(u32, u32),
    ) {
        if self.nodes.is_empty() {
            return;
        }
        // A leaf's box is the union of its triangles', so two leaves overlapping says nothing
        // about a pair of their triangles; checked per pair, which is far cheaper than the exact
        // test the caller runs on what gets through.
        let tri_box = |t: u32| {
            let mut b = Aabb::empty();
            for &v in &triangles[t as usize] {
                b.add(positions[v as usize]);
            }
            b
        };
        let mut found = |x: u32, y: u32| {
            if tri_box(x).overlaps(&tri_box(y), slack) {
                found(x, y);
            }
        };
        let mut stack: Vec<(u32, u32)> = vec![(0, 0)];
        while let Some((i, j)) = stack.pop() {
            let (a, b) = (&self.nodes[i as usize], &self.nodes[j as usize]);
            if i != j && !a.bounds.overlaps(&b.bounds, slack) {
                continue;
            }
            match (a.count > 0, b.count > 0) {
                (true, true) => {
                    let ta = &self.order[a.first as usize..(a.first + a.count) as usize];
                    let tb = &self.order[b.first as usize..(b.first + b.count) as usize];
                    // Two leaves own disjoint runs, so with `i != j` every `(x, y)` is a distinct
                    // pair seen once; a leaf against itself takes each pair the one way round.
                    for &x in ta {
                        for &y in tb {
                            if i == j {
                                if x < y {
                                    found(x, y);
                                }
                            } else {
                                found(x.min(y), x.max(y));
                            }
                        }
                    }
                }
                // Descend the interior node; both when they are the same node.
                (false, true) => {
                    stack.push((a.first, j));
                    stack.push((a.right, j));
                }
                (true, false) => {
                    stack.push((i, b.first));
                    stack.push((i, b.right));
                }
                (false, false) => {
                    if i == j {
                        stack.push((a.first, a.first));
                        stack.push((a.right, a.right));
                        stack.push((a.first, a.right));
                    } else {
                        stack.push((a.first, b.first));
                        stack.push((a.first, b.right));
                        stack.push((a.right, b.first));
                        stack.push((a.right, b.right));
                    }
                }
            }
        }
    }

    /// The hierarchy as two flat arrays, for a shader that has to traverse it itself.
    ///
    /// **Already flat, which is the only reason this is a method and not a rewrite.** The nodes
    /// are a `Vec` indexed by position and the leaf triangles are a permutation, so there is no
    /// pointer chasing to unpick — the same layout a GPU wants, arrived at for the CPU's own
    /// cache reasons.
    ///
    /// Bounds and links come apart because a buffer holds one scalar type: six floats per node,
    /// then three integers per node. `count == 0` marks an interior node, exactly as it does
    /// here.
    pub(crate) fn packed(&self) -> (Vec<f32>, Vec<u32>) {
        let mut bounds = Vec::with_capacity(self.nodes.len() * 6);
        let mut links = Vec::with_capacity(self.nodes.len() * 3);
        for node in &self.nodes {
            for v in [
                node.bounds.lo.x,
                node.bounds.lo.y,
                node.bounds.lo.z,
                node.bounds.hi.x,
                node.bounds.hi.y,
                node.bounds.hi.z,
            ] {
                // An empty node's bounds are infinite, which is a number a shader cannot use.
                // Clamped to the largest finite float, which bounds nothing differently: a ray
                // is never further away than that.
                bounds.push(if v.is_finite() { v as f32 } else { v.signum() as f32 * f32::MAX });
            }
            links.extend_from_slice(&[node.first, node.count, node.right]);
        }
        (bounds, links)
    }

    /// The leaf triangle order, which the packed nodes index into.
    pub(crate) fn order(&self) -> &[u32] {
        &self.order
    }

    /// Visits the triangles that could hold the nearest point to `p`, nearest first.
    ///
    /// `eval` is called with a triangle index and must return the squared distance from `p` to
    /// that triangle; the search uses the smallest value seen so far to prune. Keeping the
    /// triangle maths in the caller is deliberate — the caller also needs to know *which*
    /// feature of the triangle won, which matters for the inside/outside test.
    #[inline]
    pub(crate) fn nearest<F>(&self, p: Point3<f64>, mut eval: F)
    where
        F: FnMut(u32) -> f64,
    {
        if self.nodes.is_empty() {
            return;
        }
        let mut best = f64::INFINITY;
        // An explicit stack rather than recursion: this runs once per sample point when
        // meshing, which is millions of times.
        //
        // **And on the machine's stack, not the heap's.** It was a `Vec` made for every query,
        // so every reading of a cage or an imported mesh was an allocation and a release beside
        // its search. The tree halves its triangles at every split ([`subtree_nodes`]) and their
        // count fits a `u32`, so it is at most 32 levels deep; a node popped pushes two, so the
        // stack holds at most one more entry than there are levels above it.
        let mut stack = [(0u32, 0.0f64); NEAREST_STACK];
        let mut held = 1;
        stack[0] = (0, self.nodes[0].bounds.distance_squared(p));

        while held > 0 {
            held -= 1;
            let (index, bound) = stack[held];
            // The best hit may have improved since this node was pushed, so re-check.
            if bound >= best {
                continue;
            }
            let node = self.nodes[index as usize];

            if node.count > 0 {
                let start = node.first as usize;
                for &tri in &self.order[start..start + node.count as usize] {
                    let d = eval(tri);
                    if d < best {
                        best = d;
                    }
                }
                continue;
            }

            let left = node.first;
            let right = node.right;
            let dl = self.nodes[left as usize].bounds.distance_squared(p);
            let dr = self.nodes[right as usize].bounds.distance_squared(p);

            // Push the farther child first so the nearer one is popped first: descending
            // toward the likely winner tightens `best` early, which is what makes the pruning
            // above actually prune.
            let (far, near) = if dl <= dr { ((right, dr), (left, dl)) } else { ((left, dl), (right, dr)) };
            stack[held] = far;
            stack[held + 1] = near;
            held += 2;
        }
    }

    /// Number of nodes, for diagnostics and tests.
    #[cfg(test)]
    pub(crate) fn node_count(&self) -> usize {
        self.nodes.len()
    }
}

/// How many nodes the tree over `count` triangles has: itself, and its two halves' where it is
/// split. Every size a tree of `count` comes to is left in `sizes`, a couple a level, which is
/// what [`build_node`] reads to know where each half's nodes go before it builds them.
fn subtree_nodes(count: usize, sizes: &mut HashMap<usize, usize>) -> usize {
    if count <= LEAF_SIZE {
        return 1;
    }
    if let Some(&known) = sizes.get(&count) {
        return known;
    }
    let nodes = 1 + subtree_nodes(count / 2, sizes) + subtree_nodes(count - count / 2, sizes);
    sizes.insert(count, nodes);
    nodes
}

/// Builds the subtree over `order`, which is the whole order's `start..start + order.len()`,
/// into `nodes`, which is exactly as long as the subtree is and begins at `index` of the whole
/// list: the node itself first, then its left half's, then its right's.
#[allow(clippy::too_many_arguments)]
fn build_node(
    positions: &[Point3<f64>],
    triangles: &[[u32; 3]],
    centroids: &[Point3<f64>],
    order: &mut [u32],
    start: usize,
    nodes: &mut [Node],
    index: u32,
    sizes: &HashMap<usize, usize>,
) {
    let mut bounds = Aabb::empty();
    for &tri in order.iter() {
        for &v in &triangles[tri as usize] {
            bounds.add(positions[v as usize]);
        }
    }

    let count = order.len();

    if count <= LEAF_SIZE {
        nodes[0] = Node {
            bounds,
            first: start as u32,
            count: count as u32,
            right: 0,
        };
        return;
    }

    // Split along whichever axis the centroids spread over most: splitting a flat direction
    // leaves both children with nearly the parent's box and prunes nothing.
    let mut centroid_bounds = Aabb::empty();
    for &tri in order.iter() {
        centroid_bounds.add(centroids[tri as usize]);
    }
    let extent = centroid_bounds.hi - centroid_bounds.lo;
    let axis = if extent.x >= extent.y && extent.x >= extent.z {
        0
    } else if extent.y >= extent.z {
        1
    } else {
        2
    };

    let half = count / 2;
    order.select_nth_unstable_by(half, |a, b| {
        let ca = centroids[*a as usize][axis];
        let cb = centroids[*b as usize][axis];
        ca.partial_cmp(&cb).unwrap_or(std::cmp::Ordering::Equal)
    });

    // The left half's nodes follow this one, and the right half's follow those.
    let left_nodes = if half <= LEAF_SIZE { 1 } else { sizes[&half] };
    let (left, right) = (index + 1, index + 1 + left_nodes as u32);
    let (this, below) = nodes.split_at_mut(1);
    this[0] = Node { bounds, first: left, count: 0, right };
    let (left_nodes, right_nodes) = below.split_at_mut(left_nodes);
    let (left_order, right_order) = order.split_at_mut(half);
    if count >= SHARED_ABOVE {
        rayon::join(
            || build_node(positions, triangles, centroids, left_order, start, left_nodes, left, sizes),
            || build_node(positions, triangles, centroids, right_order, start + half, right_nodes, right, sizes),
        );
    } else {
        build_node(positions, triangles, centroids, left_order, start, left_nodes, left, sizes);
        build_node(positions, triangles, centroids, right_order, start + half, right_nodes, right, sizes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The build as it was before it was shared out: one thread, each node appended as it is
    /// reached. Kept as what [`Bvh::build`] is held to.
    fn appended(
        positions: &[Point3<f64>],
        triangles: &[[u32; 3]],
        centroids: &[Point3<f64>],
        order: &mut [u32],
        start: usize,
        end: usize,
        nodes: &mut Vec<Node>,
    ) -> u32 {
        let mut bounds = Aabb::empty();
        for &tri in &order[start..end] {
            for &v in &triangles[tri as usize] {
                bounds.add(positions[v as usize]);
            }
        }
        let index = nodes.len() as u32;
        let count = end - start;
        if count <= LEAF_SIZE {
            nodes.push(Node { bounds, first: start as u32, count: count as u32, right: 0 });
            return index;
        }
        let mut centroid_bounds = Aabb::empty();
        for &tri in &order[start..end] {
            centroid_bounds.add(centroids[tri as usize]);
        }
        let extent = centroid_bounds.hi - centroid_bounds.lo;
        let axis = if extent.x >= extent.y && extent.x >= extent.z {
            0
        } else if extent.y >= extent.z {
            1
        } else {
            2
        };
        let mid = start + count / 2;
        order[start..end].select_nth_unstable_by(count / 2, |a, b| {
            let ca = centroids[*a as usize][axis];
            let cb = centroids[*b as usize][axis];
            ca.partial_cmp(&cb).unwrap_or(std::cmp::Ordering::Equal)
        });
        nodes.push(Node { bounds, first: 0, count: 0, right: 0 });
        let left = appended(positions, triangles, centroids, order, start, mid, nodes);
        let right = appended(positions, triangles, centroids, order, mid, end, nodes);
        nodes[index as usize].first = left;
        nodes[index as usize].right = right;
        index
    }

    /// **Sharing the build out moves nothing.** Every node in the same place with the same box
    /// and the same children, and the triangles in the same order, as the build on one thread
    /// that appends each node as it reaches it -- at sizes either side of where the halves
    /// start to be shared, and at ones that split unevenly all the way down.
    #[test]
    fn the_tree_built_on_every_thread_is_the_tree_one_thread_appends() {
        for n in [1, 2, 3, 7, 12, 33, 46, 80, 131] {
            let (mut positions, triangles) = grid(n);
            // Off the plane and off the lattice, so no axis is flat and few centroids tie.
            for (k, p) in positions.iter_mut().enumerate() {
                let k = k as f64;
                *p += nalgebra::Vector3::new((k * 0.731).sin() * 0.3, (k * 1.37).cos() * 0.3, (k * 0.211).sin() * 4.0);
            }
            let built = Bvh::build(&positions, &triangles);

            let centroids: Vec<Point3<f64>> = triangles
                .iter()
                .map(|t| {
                    let [a, b, c] = t.map(|v| positions[v as usize].coords);
                    Point3::from((a + b + c) / 3.0)
                })
                .collect();
            let mut order: Vec<u32> = (0..triangles.len() as u32).collect();
            let mut nodes = Vec::new();
            appended(&positions, &triangles, &centroids, &mut order, 0, triangles.len(), &mut nodes);

            assert_eq!(built.order, order, "{} triangles: the order", triangles.len());
            assert_eq!(built.nodes.len(), nodes.len(), "{} triangles: how many nodes", triangles.len());
            for (k, (a, b)) in built.nodes.iter().zip(&nodes).enumerate() {
                assert_eq!(
                    (a.first, a.count, a.right, a.bounds.lo, a.bounds.hi),
                    (b.first, b.count, b.right, b.bounds.lo, b.bounds.hi),
                    "{} triangles: node {k}",
                    triangles.len(),
                );
            }
        }
    }

    /// A grid of triangles in the z = 0 plane, so the nearest one to any point is knowable.
    fn grid(n: usize) -> (Vec<Point3<f64>>, Vec<[u32; 3]>) {
        let mut positions = Vec::new();
        let mut triangles = Vec::new();
        for j in 0..=n {
            for i in 0..=n {
                positions.push(Point3::new(i as f64, j as f64, 0.0));
            }
        }
        let at = |i: usize, j: usize| (j * (n + 1) + i) as u32;
        for j in 0..n {
            for i in 0..n {
                triangles.push([at(i, j), at(i + 1, j), at(i + 1, j + 1)]);
                triangles.push([at(i, j), at(i + 1, j + 1), at(i, j + 1)]);
            }
        }
        (positions, triangles)
    }

    /// Squared distance from a point to a triangle, brute force, for comparison.
    fn tri_distance_squared(p: Point3<f64>, t: &[u32; 3], positions: &[Point3<f64>]) -> f64 {
        // Good enough for a planar test grid: nearest of the three vertices and the centroid.
        let a = positions[t[0] as usize];
        let b = positions[t[1] as usize];
        let c = positions[t[2] as usize];
        let centroid = Point3::from((a.coords + b.coords + c.coords) / 3.0);
        [a, b, c, centroid]
            .iter()
            .map(|q| (q - p).norm_squared())
            .fold(f64::INFINITY, f64::min)
    }

    /// The property that matters: pruning must never change the answer. A hierarchy that is
    /// merely fast and occasionally wrong would show up as isolated wrong-facing pixels, which
    /// is exactly the kind of bug that survives casual inspection.
    #[test]
    fn the_hierarchy_finds_the_same_nearest_triangle_as_a_full_scan() {
        let (positions, triangles) = grid(12);
        let bvh = Bvh::build(&positions, &triangles);

        for k in 0..200 {
            let p = Point3::new(
                (k as f64 * 0.37) % 14.0 - 1.0,
                (k as f64 * 0.71) % 14.0 - 1.0,
                (k as f64 * 0.13) % 5.0 - 2.5,
            );

            let brute = triangles
                .iter()
                .map(|t| tri_distance_squared(p, t, &positions))
                .fold(f64::INFINITY, f64::min);

            let mut found = f64::INFINITY;
            bvh.nearest(p, |i| {
                let d = tri_distance_squared(p, &triangles[i as usize], &positions);
                found = found.min(d);
                d
            });

            assert!(
                (found - brute).abs() < 1e-12,
                "at {p:?} the hierarchy found {found} but a full scan found {brute}"
            );
        }
    }

    /// The point of the thing: it must visit far fewer than every triangle.
    #[test]
    fn the_hierarchy_visits_a_small_fraction_of_the_triangles() {
        let (positions, triangles) = grid(24);
        let bvh = Bvh::build(&positions, &triangles);

        let p = Point3::new(12.0, 12.0, 3.0);
        let mut visited = 0;
        bvh.nearest(p, |i| {
            visited += 1;
            tri_distance_squared(p, &triangles[i as usize], &positions)
        });

        assert!(
            visited * 4 < triangles.len(),
            "visited {visited} of {} triangles, which is not much of a saving",
            triangles.len()
        );
    }

    #[test]
    fn every_triangle_appears_exactly_once() {
        let (positions, triangles) = grid(7);
        let bvh = Bvh::build(&positions, &triangles);
        let mut seen = vec![0usize; triangles.len()];
        // Force a full traversal by never letting the search prune.
        bvh.nearest(Point3::origin(), |i| {
            seen[i as usize] += 1;
            f64::INFINITY
        });
        assert!(seen.iter().all(|&c| c == 1), "{seen:?}");
    }

    #[test]
    fn an_empty_set_is_not_a_panic() {
        let bvh = Bvh::build(&[], &[]);
        assert_eq!(bvh.node_count(), 0);
        bvh.nearest(Point3::origin(), |_| panic!("nothing to visit"));
    }
}

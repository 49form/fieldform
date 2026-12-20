// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! Adaptive meshing: an octree that spends cells where the surface curves and saves them where
//! it does not.
//!
//! # Why the uniform mesher is not enough
//!
//! [`crate::mesh_field`] samples one grid over the whole box, so every part of the surface gets
//! the same cell whether it needs it or not. Measured on a 40 mm cube
//! (`examples/edge_fidelity.rs`), that lands **all** of the error on creases and **none** on
//! flats: a face meshes exactly at any resolution, while a crease is wrong by 0.43 of a cell and
//! only improves by making every cell smaller. So raising the resolution to sharpen an edge also
//! pays for flats that were already exact.
//!
//! Memory says the same thing louder. The uniform mesher allocates one sample per grid corner,
//! so 512 cells is 513³ × 8 bytes ≈ 1.1 GB and 1024 cells is 8.6 GB. An octree never holds the
//! cells it did not descend into.
//!
//! # And it is where the non-manifold edges get fixed
//!
//! One vertex per cell cannot represent two surface sheets crossing that cell, so an edge there
//! ends up used by more triangles than a surface allows. Measured on a real document, *every*
//! irregular edge in a uniform export was of this kind — 1319 of them at 0.4 mm, and not one
//! hole. A uniform grid has nowhere to put the fix; a tree can simply subdivide until the cell
//! holds one sheet, which is what [`is_manifold`] decides.
//!
//! # What decides a subdivision
//!
//! Four tests, and a cell subdivides if **any** says so: it is not manifold, the surface turns
//! too far inside it, it sags too far from flat, or it is longer than a cap. They are separate
//! because they fail in different places — see [`MeshTolerance`].
//!
//! # What this does not do
//!
//! It does not guarantee that a feature smaller than a cell is found. The flatness tests are
//! local: they read the surface where it crosses a cell's edges, so a bump entirely inside a
//! cell, touching none of them, is invisible to them. [`MeshTolerance::min_cell_mm`] and
//! [`FORCED_DEPTH`] bound that, and they are the honest controls for it rather than an
//! afterthought — an adaptive mesher claiming otherwise would be claiming to have solved
//! sampling.
//!
//! **What that cost, and the one case now covered.** A sheet lattice is *nothing but* features
//! thinner than a cell: a 2 mm wall passes between two corners of a 21 mm cell with both of them
//! outside it, so whether any wall is found at all comes down to where the grid falls. On the
//! owner's conformal Schwarz P part, meshed at Coarse, that was the difference between 130 576
//! triangles and **nothing**, decided by growing the box by 28 mm
//! (`examples/surface_edit_tessellation.rs`). So a field may now declare its thinnest feature
//! through [`ScalarField::feature_size`], and a cell that might hold surface keeps dividing
//! until it is no larger than that — at which point no wall fits between the ends of an edge.
//! It is not a general answer to sampling; it is the field saying what it knows and the mesher
//! believing it. Measured on the same part, at Coarse, over six boxes: 130 420 to 131 732
//! triangles where before it ranged 0 to 130 760, for 4% more time. On a gyroid cube that was
//! never missing walls (`examples/capped_lattice.rs`) it changes neither count nor time.
//!
//! **And a second, for round things.** A hole through a flat wall has the same trouble the other
//! way up: every edge crosses the face and none crosses the hole. A field may say, per region,
//! the radius of the smallest round thing whose surface passes there
//! ([`ScalarField::detail_within`]), and a cell larger than it divides. Measured on a reference
//! part (`fieldform-io/examples/reference_meshes_judged.rs`): four 4.4 mm vents missing at Coarse
//! and Normal were found, the furthest the part's surface sat from the mesh falling from 13.8 to
//! 3.8 chords and from 52 to 6.9, for 3% and 0.6% more triangles.
//!
//! # Where a vertex is put, and when that decides a division
//!
//! A cell's vertex is where its crossings' tangent planes meet, which on a dome whose rim is flat
//! is *above* the surface: the sag test, reading only the crossings, passes, and the vertex sits
//! clear. Measured on a ball at Coarse, vertices 8 to 26 chords off. So the field is read at the
//! solved vertex too, and a cell whose vertex is off by more than the chord divides; at the floor,
//! where it cannot, the vertex is taken down the gradient onto the surface instead.
//! `examples/mesh_export_judged.rs` holds the closed-form shapes to it.

use nalgebra::{Matrix3, Point3, Vector3};
use rayon::prelude::*;

use crate::{FieldMesh, ScalarField};

/// How closely a mesh must follow the field — defined in `fieldform-scene`, so that a block
/// saved in a document can hold one, and re-exported here where the mesher reads it.
pub use fieldform_scene::MeshTolerance;

/// The depth every cell is taken to before flatness is consulted.
///
/// The flatness tests read the surface only where it crosses a cell's *edges*, so they are blind
/// to anything fitting inside a cell without touching one. At the root that is the whole part.
/// Descending unconditionally first stops a single early "this looks flat" from discarding the
/// model — cheap, since these levels hold at most 8³ cells.
pub(crate) const FORCED_DEPTH: u32 = 3;


/// One cell of the tree.
#[derive(Debug, Clone, Copy)]
pub struct Cell {
    pub lo: Point3<f64>,
    /// Cubic, so one number. Keeping cells cubic lets an octant index describe a child
    /// completely.
    pub size: f64,
    pub depth: u32,
}

impl Cell {
    fn hi(&self) -> Point3<f64> {
        Point3::new(
            self.lo.x + self.size,
            self.lo.y + self.size,
            self.lo.z + self.size,
        )
    }

    /// Corner `c`, where bit 0 is +x, bit 1 is +y, bit 2 is +z.
    fn corner(&self, c: usize) -> Point3<f64> {
        Point3::new(
            self.lo.x + if c & 1 != 0 { self.size } else { 0.0 },
            self.lo.y + if c & 2 != 0 { self.size } else { 0.0 },
            self.lo.z + if c & 4 != 0 { self.size } else { 0.0 },
        )
    }

    /// The eight children, in the same bit order as [`Cell::corner`].
    fn children(&self) -> [Cell; 8] {
        std::array::from_fn(|c| self.child(c))
    }

    /// Child `c` alone. Every walk down the tree wants one child of a cell and not its seven
    /// siblings, and the balance and the contour are nothing but such walks.
    fn child(&self, c: usize) -> Cell {
        let h = self.size * 0.5;
        Cell {
            lo: Point3::new(
                self.lo.x + if c & 1 != 0 { h } else { 0.0 },
                self.lo.y + if c & 2 != 0 { h } else { 0.0 },
                self.lo.z + if c & 4 != 0 { h } else { 0.0 },
            ),
            size: h,
            depth: self.depth + 1,
        }
    }
}

/// What one leaf knows about the surface inside it.
#[derive(Debug)]
pub struct Leaf {
    /// The cell the leaf fills. The traversal carries each cell beside the tree rather than
    /// reading it here, so only the tests' depth count reads it, and only the tests store it.
    #[cfg(test)]
    pub cell: Cell,
    /// One vertex per surface sheet in this cell, each clamped into it.
    ///
    /// Almost always one. Two where the cell holds two sheets — the case a single vertex
    /// misrepresents, and the reason an export reported edges belonging to more triangles than
    /// a surface allows.
    pub vertices: Vec<Point3<f64>>,
    pub normals: Vec<Vector3<f64>>,
    /// Which sheet each of the twelve edges belongs to, so an edge reaching into this cell is
    /// given the vertex for *its* sheet rather than the cell's only one.
    pub of_edge: [u8; 12],
    /// Signs at the eight corners: `true` where the field is inside.
    pub inside: [bool; 8],
    /// The number the contour gave this leaf's first vertex, or [`NOT_WRITTEN`] until an edge
    /// reaches for it.
    ///
    /// **Kept in the leaf, where the contour used to keep a table of every leaf beside the tree.**
    /// Each quad asks four leaves for their vertices' numbers, and the table answered each from a
    /// hash of the leaf's address: a million entries on a mesh of a million vertices, so nearly
    /// every one of four million lookups was a miss in the cache as well as a hash. The leaf is
    /// already in hand when the question is asked. Only a leaf's second and later sheets still go
    /// to a table, and there are few of those.
    ///
    /// Atomic because the tree is shared between the cores that walk it for balancing; the
    /// contour that writes this is one walk on one thread.
    pub first_index: std::sync::atomic::AtomicU32,
}

/// What [`Leaf::first_index`] holds before the contour has written the leaf's vertex.
const NOT_WRITTEN: u32 = u32::MAX;

/// The tree.
#[derive(Debug)]
pub enum Tree {
    /// No surface here, and which side of it this region is on.
    ///
    /// The side is carried rather than inferred because the traversal asks empty regions for
    /// their sign: an edge with an empty cell on one side still needs to know whether that side
    /// is solid.
    Empty { inside: bool },
    Leaf(Box<Leaf>),
    Branch(Box<[Tree; 8]>),
}

impl Tree {
    /// The depth of every leaf that carries surface, appended to `out`.
    ///
    /// Nothing outside the tests asks how deep the leaves went or how many there are — the
    /// mesher walks the tree for itself — so this and [`Self::surface_leaves`] are the tests'
    /// view of how far a tolerance refined, and only the tests compile them.
    #[cfg(test)]
    fn leaf_depths(&self, out: &mut Vec<u32>) {
        match self {
            Tree::Empty { .. } => {}
            Tree::Leaf(l) => out.push(l.cell.depth),
            Tree::Branch(kids) => kids.iter().for_each(|k| k.leaf_depths(out)),
        }
    }

    /// How many leaves carry surface.
    ///
    /// The tests read it to see how far a tolerance refined, and `surface_leaf_count` is the
    /// exact count the memory estimate is measured against — counted by walking rather than
    /// through `leaf_depths`, which only the tests compile.
    fn surface_leaves(&self) -> usize {
        match self {
            Tree::Empty { .. } => 0,
            Tree::Leaf(_) => 1,
            Tree::Branch(kids) => kids.iter().map(Tree::surface_leaves).sum(),
        }
    }

    fn is_branch(&self) -> bool {
        matches!(self, Tree::Branch(_))
    }
}

/// Whether a cell's sign pattern can be represented by a single vertex.
///
/// **The test that fixes non-manifold edges.** Dual contouring puts one vertex in a cell and
/// joins vertices across sign-changing edges. That is only sound while the surface inside the
/// cell is *one sheet*: where two sheets pass through, one vertex has to stand for both, and the
/// edges around it end up shared by more triangles than a surface permits.
///
/// One sheet, in terms of the eight corner signs, means the inside corners are connected to each
/// other and the outside corners are connected to each other — **through faces**, not through
/// diagonals. Two inside corners touching only at a cube diagonal are the ambiguous case: the
/// field may join them or may not, and the cell cannot tell. Subdividing asks the question again
/// on a smaller cell, where it is usually no longer ambiguous.
///
/// A cell with no sign change at all is trivially manifold; it has no surface to misrepresent.
pub(crate) fn is_manifold(inside: [bool; 8]) -> bool {
    connected(&inside, true) && connected(&inside, false)
}

/// Whether the corners on one side of the surface form one face-connected group.
fn connected(inside: &[bool; 8], want: bool) -> bool {
    let members: Vec<usize> = (0..8).filter(|c| inside[*c] == want).collect();
    if members.len() <= 1 {
        return true;
    }
    // Flood fill from the first member. Two corners share a face when their indices differ in
    // exactly one bit — which is what makes this the *face* connectivity rather than the
    // diagonal one, and the whole point of the test.
    let mut seen = [false; 8];
    let mut stack = vec![members[0]];
    seen[members[0]] = true;
    let mut count = 1;
    while let Some(c) = stack.pop() {
        for bit in 0..3 {
            let n = c ^ (1 << bit);
            if inside[n] == want && !seen[n] {
                seen[n] = true;
                count += 1;
                stack.push(n);
            }
        }
    }
    count == members.len()
}

/// The 12 edges of a cell as corner-index pairs, in the same bit order as [`Cell::corner`].
const CELL_EDGES: [(usize, usize); 12] = [
    (0, 1),
    (2, 3),
    (4, 5),
    (6, 7),
    (0, 2),
    (1, 3),
    (4, 6),
    (5, 7),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
];

/// Which surface sheet each of a cell's twelve edges belongs to.
///
/// **This is what a single vertex per cell cannot express.** Dual contouring puts one vertex in a
/// cell and joins vertices across sign-changing edges, which is sound while the surface inside
/// that cell is one sheet. Where two pass through, one vertex has to stand for both, and every
/// edge around it ends up shared by more triangles than a surface permits — the non-manifold
/// edges an export reports.
///
/// Two sign-changing edges belong to the same sheet when their *inside* ends are connected
/// through faces of the cell. That is the same connectivity [`is_manifold`] tests, used to
/// separate rather than to refuse: a cell with two components of inside corners has two sheets,
/// and giving each its own vertex is what Ju and Schaefer's manifold dual contouring does.
///
/// Returns one label per edge, or `NO_SHEET` where the edge does not cross, and the number of
/// sheets found.
const NO_SHEET: u8 = u8::MAX;

fn sheets_of(inside: &[bool; 8]) -> ([u8; 12], usize) {
    // Label the inside corners by connected component, through faces only. Corners meeting at a
    // cube diagonal are *not* joined, which is exactly the ambiguity being separated.
    let mut label = [NO_SHEET; 8];
    let mut sheets = 0u8;
    for start in 0..8 {
        if !inside[start] || label[start] != NO_SHEET {
            continue;
        }
        let mut stack = vec![start];
        label[start] = sheets;
        while let Some(c) = stack.pop() {
            for bit in 0..3 {
                let n = c ^ (1 << bit);
                if inside[n] && label[n] == NO_SHEET {
                    label[n] = sheets;
                    stack.push(n);
                }
            }
        }
        sheets += 1;
    }

    // An edge crosses when its ends differ, and it belongs to the sheet wrapping its inside end.
    let mut of_edge = [NO_SHEET; 12];
    for (e, &(a, b)) in CELL_EDGES.iter().enumerate() {
        if inside[a] == inside[b] {
            continue;
        }
        of_edge[e] = if inside[a] { label[a] } else { label[b] };
    }
    (of_edge, sheets as usize)
}

/// Which of a cell's twelve edges runs along `axis` at the corner `ring_child` describes.
///
/// The traversal knows a minimal edge by its axis and which corner of a surrounding cell it sits
/// on. A leaf coarser than that edge still contains it, along the edge at the same corner — so
/// this is what lets a coarse neighbour say *which of its sheets* the edge belongs to, rather
/// than offering the one vertex it would have had.
fn edge_at_corner(axis: usize, want_u: usize, want_v: usize) -> usize {
    // Derived from `CELL_EDGES`'s own order, which groups the twelve by direction: four along
    // x, then y, then z, each varying by the two perpendicular bits in that order.
    match axis {
        0 => want_u + 2 * want_v,
        1 => 4 + want_v + 2 * want_u,
        _ => 8 + want_u + 2 * want_v,
    }
}

/// What a cell's sign-changing edges say about the surface in it.
struct Hermite {
    /// One vertex per surface sheet, and the normal there.
    ///
    /// Usually one. Two where the cell holds two sheets, which is the case a single vertex
    /// misrepresents — see [`sheets_of`].
    vertices: Vec<Point3<f64>>,
    normals: Vec<Vector3<f64>>,
    /// Which sheet each of the twelve edges belongs to, or [`NO_SHEET`].
    of_edge: [u8; 12],
    inside: [bool; 8],
    /// The widest angle between any two crossing normals, in radians.
    spread: f64,
    /// The furthest any crossing sits from the plane through their mean, in millimetres.
    sag: f64,
    /// How far the field reads at the furthest of the solved vertices, in millimetres.
    off: f64,
}

/// What the eight children of one cell have asked of the field at the places they share.
///
/// **Eight siblings have 27 corners between them, not 64, and 54 edges, not 96.** Each child
/// reads the field at its own eight corners and works out the crossing on each of its own
/// edges that changes sign -- a search of a dozen readings and, for a field with no normal of
/// its own, six more to difference one. A corner of the block belongs to as many as eight of the
/// children and an edge to as many as four, and each asked for itself. Counted on a gyroid wall,
/// the tree asked for 5.1 million crossings to place 0.93 million vertices
/// (`examples/kernel_audit.rs`).
///
/// **Shared between siblings only, because between siblings it is the same question to the
/// bit.** A child's corner is its parent's corner plus nought or a half, plus nought or a half
/// again, so the two children either side of a point inside the block reach it by the same sum
/// and hold the same number. Children of *different* parents reach a point between them by
/// different sums, which can differ in the last place; sharing there would give a mesh that is
/// as good and is not this one. So this is kept by the parent, for as long as its children are
/// being judged, and the tree is the tree it was.
///
/// Three points to an axis, so a point is `x + 3y + 9z` with each of them nought, one or two;
/// an edge is the point it leaves from and the axis it leaves along.
struct Siblings {
    corners: [f64; 27],
    /// A bit for each corner that has been read.
    read: u32,
    crossings: [(Point3<f64>, Vector3<f64>); 81],
    /// A bit for each edge whose crossing has been worked out.
    worked_out: u128,
}

impl Siblings {
    fn new() -> Self {
        Self {
            corners: [0.0; 27],
            read: 0,
            crossings: [(Point3::origin(), Vector3::zeros()); 81],
            worked_out: 0,
        }
    }

    /// The field's value at point `at`, if a sibling has read it.
    fn corner(&self, at: usize) -> Option<f64> {
        (self.read & (1 << at) != 0).then(|| self.corners[at])
    }

    fn keep_corner(&mut self, at: usize, value: f64) {
        self.corners[at] = value;
        self.read |= 1 << at;
    }

    /// The crossing on the edge leaving point `from` along `axis`, if a sibling has worked it
    /// out.
    fn crossing(&self, from: usize, axis: usize) -> Option<(Point3<f64>, Vector3<f64>)> {
        let slot = axis * 27 + from;
        (self.worked_out & (1 << slot) != 0).then(|| self.crossings[slot])
    }

    fn keep_crossing(&mut self, from: usize, axis: usize, crossing: (Point3<f64>, Vector3<f64>)) {
        let slot = axis * 27 + from;
        self.crossings[slot] = crossing;
        self.worked_out |= 1 << slot;
    }
}

/// Where a cell's children keep what they share: the parent's own to write to where they are
/// built in turn, and behind a lock where they are built side by side.
///
/// Side by side, the lock is held to look and to keep and never while the field is read, so the
/// children do not wait on each other for a reading. Two of them may then both read what neither
/// had found yet. That is one reading more than was needed and the same number twice: the field
/// answers a point the same whoever asks.
enum Kept<'a> {
    InTurn(&'a mut Siblings),
    SideBySide(&'a std::sync::Mutex<Siblings>),
}

/// One of a cell's eight children, with what its siblings have asked so far.
struct Among<'a> {
    siblings: Kept<'a>,
    /// Which child, in the bit order of [`Cell::children`].
    child: usize,
}

impl Among<'_> {
    /// Which of the block's 27 points this child's corner `corner` is.
    fn point(&self, corner: usize) -> usize {
        let along = |bit: usize| ((self.child >> bit) & 1) + ((corner >> bit) & 1);
        along(0) + 3 * along(1) + 9 * along(2)
    }

    /// The field's value at this child's corner `corner`, read by `read` if no sibling has.
    fn corner(&mut self, corner: usize, read: impl FnOnce() -> f64) -> f64 {
        let at = self.point(corner);
        match &mut self.siblings {
            Kept::InTurn(siblings) => siblings.corner(at).unwrap_or_else(|| {
                let value = read();
                siblings.keep_corner(at, value);
                value
            }),
            Kept::SideBySide(siblings) => {
                let known = siblings.lock().unwrap_or_else(|held| held.into_inner()).corner(at);
                known.unwrap_or_else(|| {
                    let value = read();
                    siblings.lock().unwrap_or_else(|held| held.into_inner()).keep_corner(at, value);
                    value
                })
            }
        }
    }

    /// The crossing on the edge leaving this child's corner `corner` along `axis`, worked out by
    /// `work_out` if no sibling has.
    fn crossing(
        &mut self,
        corner: usize,
        axis: usize,
        work_out: impl FnOnce() -> (Point3<f64>, Vector3<f64>),
    ) -> (Point3<f64>, Vector3<f64>) {
        let from = self.point(corner);
        match &mut self.siblings {
            Kept::InTurn(siblings) => siblings.crossing(from, axis).unwrap_or_else(|| {
                let crossing = work_out();
                siblings.keep_crossing(from, axis, crossing);
                crossing
            }),
            Kept::SideBySide(siblings) => {
                let known =
                    siblings.lock().unwrap_or_else(|held| held.into_inner()).crossing(from, axis);
                known.unwrap_or_else(|| {
                    let crossing = work_out();
                    siblings
                        .lock()
                        .unwrap_or_else(|held| held.into_inner())
                        .keep_crossing(from, axis, crossing);
                    crossing
                })
            }
        }
    }
}

fn hermite(
    field: &(dyn ScalarField + Sync),
    cell: &Cell,
    mut among: Option<Among<'_>>,
) -> Option<Hermite> {
    let mut values = [0.0f64; 8];
    for (c, value) in values.iter_mut().enumerate() {
        *value = match among.as_mut() {
            Some(among) => among.corner(c, || field.distance(cell.corner(c))),
            None => field.distance(cell.corner(c)),
        };
    }
    let inside: [bool; 8] = std::array::from_fn(|c| values[c] <= 0.0);
    let (of_edge, sheets) = sheets_of(&inside);
    if sheets == 0 {
        return None;
    }

    // Solved per sheet. The crossings of one sheet say nothing about where another's vertex
    // belongs, and averaging them together is precisely the mistake that puts one vertex
    // between two surfaces.
    let mut a = vec![Matrix3::zeros(); sheets];
    let mut b = vec![Vector3::zeros(); sheets];
    let mut mass = vec![Vector3::zeros(); sheets];
    let mut count = vec![0usize; sheets];
    let mut normals_of: Vec<Vec<Vector3<f64>>> = vec![Vec::new(); sheets];
    let mut points_of: Vec<Vec<Point3<f64>>> = vec![Vec::new(); sheets];

    for (e, &(ea, eb)) in CELL_EDGES.iter().enumerate() {
        let sheet = of_edge[e];
        if sheet == NO_SHEET {
            continue;
        }
        let s = sheet as usize;
        let work_out = || {
            let (pa, pb) = (cell.corner(ea), cell.corner(eb));
            let p = crate::mesh::refine_crossing(field, pa, pb, values[ea], values[eb]);
            (p, crate::mesh::surface_normal(field, p, cell.size * 1e-3))
        };
        // The edge leaves the lower of its two corners, and the twelve are listed four to an axis.
        let (p, n) = match among.as_mut() {
            Some(among) => among.crossing(ea, e / 4, work_out),
            None => work_out(),
        };
        a[s] += n * n.transpose();
        b[s] += n * n.dot(&p.coords);
        mass[s] += p.coords;
        count[s] += 1;
        normals_of[s].push(n);
        points_of[s].push(p);
    }

    let mut vertices = Vec::with_capacity(sheets);
    let mut normals = Vec::with_capacity(sheets);
    let mut spread: f64 = 0.0;
    let mut sag: f64 = 0.0;
    let mut off: f64 = 0.0;
    for s in 0..sheets {
        if count[s] == 0 {
            // A sheet whose corners are inside but whose edges never cross: every corner of the
            // cell is in the body. The leaf still has to have a vertex, and the centre stands in
            // for one -- which is honest only because nothing is to ask for it: a leaf an edge
            // would reach for is divided first ([`grazed`]).
            vertices.push(Point3::from(
                (cell.lo.coords + cell.hi().coords) * 0.5,
            ));
            normals.push(Vector3::z());
            continue;
        }
        let mean = Point3::from(mass[s] / count[s] as f64);
        let solved = crate::mesh::solve_qef(a[s], b[s], mean);
        let vertex = Point3::new(
            solved.x.clamp(cell.lo.x, cell.lo.x + cell.size),
            solved.y.clamp(cell.lo.y, cell.lo.y + cell.size),
            solved.z.clamp(cell.lo.z, cell.lo.z + cell.size),
        );
        off = off.max(field.distance(vertex).abs());
        vertices.push(vertex);

        // The widest disagreement between any two normals, not the spread about their mean. A
        // crease shows as two tight clusters pointing different ways, whose mean is a direction
        // neither takes — averaging first would report a small deviation for exactly the
        // feature this test exists to find.
        let ns = &normals_of[s];
        for i in 0..ns.len() {
            for j in (i + 1)..ns.len() {
                spread = spread.max(ns[i].dot(&ns[j]).clamp(-1.0, 1.0).acos());
            }
        }
        let mean_normal = ns
            .iter()
            .fold(Vector3::zeros(), |acc: Vector3<f64>, n| acc + n)
            .try_normalize(1e-12)
            .unwrap_or_else(Vector3::z);
        sag = sag.max(
            points_of[s]
                .iter()
                .map(|p| (p - mean).dot(&mean_normal).abs())
                .fold(0.0f64, f64::max),
        );
        normals.push(mean_normal);
    }

    Some(Hermite {
        vertices,
        normals,
        of_edge,
        inside,
        spread,
        sag,
        off,
    })
}

/// [`build_cancellable`] with nothing to stop it.
///
/// The mesher builds its own tree, through `build_cancellable`, so only the tests here ask for
/// one directly, and only the tests compile this (decision 1.4). It was the one thing that
/// handed a `Tree`, `Cell` or `Leaf` to another crate, so the root no longer names them.
#[cfg(test)]
fn build(
    field: &(dyn ScalarField + Sync),
    bounds: (Point3<f64>, Point3<f64>),
    tol: &MeshTolerance,
) -> (Tree, Cell) {
    build_cancellable(field, bounds, tol, &crate::Cancel::default())
}

/// Builds the tree over `bounds`, and returns it with the cubic root it was built on, giving up
/// as soon as `cancel` is set. What comes back from a cancelled build is a tree with holes in it
/// and is only fit to be thrown away, which is what every caller does.
pub(crate) fn build_cancellable(
    field: &(dyn ScalarField + Sync),
    bounds: (Point3<f64>, Point3<f64>),
    tol: &MeshTolerance,
    cancel: &crate::Cancel,
) -> (Tree, Cell) {
    let root = root_cell(bounds);
    // Infinite when the field declares nothing, which leaves the rule below switched off.
    let feature = field.feature_size().unwrap_or(f64::INFINITY);
    let mut tree = descend(field, &root, tol, feature, cancel, None);
    balance(&mut tree, root, field, tol, feature, cancel);
    (tree, root)
}

fn descend(
    field: &(dyn ScalarField + Sync),
    cell: &Cell,
    tol: &MeshTolerance,
    feature: f64,
    cancel: &crate::Cancel,
    among: Option<Among<'_>>,
) -> Tree {
    // **Checked at every cell**, which is where the mesher spends its time — a Fine mesh is
    // most of a minute of this recursion and nothing else. An atomic load against a cell's worth
    // of interval and Hermite work is lost in the noise, and it is what lets a stale run stop
    // within a cell of being told to rather than at the end.
    if cancel.is_cancelled() {
        return Tree::Empty { inside: false };
    }
    match decide(field, cell, tol, feature, among) {
        Decided::Branch => branch(field, cell, tol, feature, cancel),
        Decided::Done(tree) => {
            // Charged for what it holds, so a run past its memory stops itself here rather than
            // the allocator ending the process a few million leaves later.
            if let Tree::Leaf(leaf) = &tree
                && !cancel.charge(leaf_bytes(leaf))
            {
                return Tree::Empty { inside: false };
            }
            tree
        }
    }
}

/// What one cell of the tree becomes: finished here, or divided.
enum Decided {
    Done(Tree),
    Branch,
}

/// The heap a leaf holds: its box and its two vectors, with the allocator's bookkeeping on each.
fn leaf_bytes(leaf: &Leaf) -> usize {
    const PER_ALLOCATION: usize = 16;
    std::mem::size_of::<Leaf>()
        + leaf.vertices.capacity() * std::mem::size_of::<Point3<f64>>()
        + leaf.normals.capacity() * std::mem::size_of::<Vector3<f64>>()
        + 3 * PER_ALLOCATION
}

/// The heap a branch holds: its eight children's slots.
const BRANCH_BYTES: usize = 8 * std::mem::size_of::<Tree>() + 16;

/// Whether the surface is inside `cell` though no corner said so: a few Newton steps from the
/// centre onto the surface, and where they land. Short where the field is a lower bound, which
/// only lands sooner -- inside the cell more often, never outside it when the surface is in it
/// along the way -- so the error is one more look, not a body lost.
fn surface_inside(field: &(dyn ScalarField + Sync), cell: &Cell) -> bool {
    let mut p = Point3::from((cell.lo.coords + cell.hi().coords) * 0.5);
    let inside = |p: &Point3<f64>| {
        (0..3).all(|i| p[i] >= cell.lo[i] && p[i] <= cell.lo[i] + cell.size)
    };
    for _ in 0..4 {
        let value = field.distance(p);
        if value <= 0.0 {
            // Through to the other side of everything the corners read: inside the cell, it is
            // there to be found.
            return inside(&p);
        }
        let normal = crate::mesh::surface_normal(field, p, cell.size * 1e-3);
        p -= normal * value;
        if !inside(&p) {
            return false;
        }
    }
    true
}

/// Decides one cell, without descending into its children — the whole of the rule a cell is
/// judged by, so that the tree and the memory estimate's walk over it cannot disagree.
///
/// `among` is what the cell's siblings have already asked of the field, when it is being judged
/// beside them. It changes what is asked and nothing that is answered: a cell judged alone, as
/// the estimate judges it, is decided the same.
fn decide(
    field: &(dyn ScalarField + Sync),
    cell: &Cell,
    tol: &MeshTolerance,
    feature: f64,
    among: Option<Among<'_>>,
) -> Decided {
    // Whether the surface can be in here at all, from the field's own interval bound. This is
    // the step that makes an octree cheaper than a grid rather than merely differently shaped.
    let (lo_v, hi_v) = field.interval(cell.lo, cell.hi());
    if lo_v > 0.0 {
        return Decided::Done(Tree::Empty { inside: false });
    }
    if hi_v < 0.0 {
        return Decided::Done(Tree::Empty { inside: true });
    }

    let too_small = cell.size * 0.5 < tol.min_cell_mm;
    if cell.depth < FORCED_DEPTH && !too_small {
        return Decided::Branch;
    }
    // **A round thing smaller than the cell, whose surface may pass through it.** A hole through
    // a flat wall can sit between every pair of this cell's edges: they all cross the face, none
    // crosses the hole, and every test below then reads a flat face. Asked before them, since
    // what they would read here is the thing that cannot be trusted.
    if !too_small && field.detail_within(cell.lo, cell.hi()).is_some_and(|r| cell.size > r) {
        return Decided::Branch;
    }

    match hermite(field, cell, among) {
        // **Larger than the field's thinnest feature, and the surface may be here: look
        // closer.** No corner changed sign, but a wall thinner than this cell could lie between
        // two corners with both outside it — and a sheet lattice is nothing but such walls, so
        // taking the guess below would lose them all at once, by where the grid fell. Only the
        // field's own declaration switches this on: a solid with no thin features keeps the
        // guess, and with it the cost the note below measured.
        None if !too_small && cell.size > feature => Decided::Branch,
        // **A body thinner than the cell, with every corner outside it.** The interval only
        // says "maybe", and corners are eight samples: a wing 30 mm thick inside a 219 mm cell
        // has every corner outside and is lost whole -- reported as a plane-like part, a blend of
        // a revolve and a mirrored sweep, that tessellated to nought triangles (2026-11-11).
        //
        // **Asked where the surface is, not whether it could be near.** From the centre, a few
        // Newton steps onto the surface: where they land inside the cell, a surface crosses its
        // interior while no corner changed sign, which only something thinner than the cell or a
        // pocket inside it can do, and the cell is looked at closer. A surface passing beside
        // the cell lands outside it and changes nothing. The first version branched wherever
        // the rate bound allowed a crossing, which is every cell beside every surface: the field
        // crate's tests went from 44 s to 598 s, and capped at eight finest cells it still made a
        // ball at the finest detail ten times the triangles, because balancing carried the
        // refinement onto the cells that had stopped where they should.
        None if !too_small && surface_inside(field, cell) => Decided::Branch,
        // The interval said the surface might be here and no corner changed sign, so either it
        // misses this cell or it passes through too thinly to touch an edge.
        //
        // **Given a vertex anyway, rather than declared empty.** A cell with no vertex still
        // borders its neighbours' edges, and where a finer neighbour finds a crossing on a
        // sub-segment of an edge this cell only sampled at its ends, the quad has nowhere to
        // anchor and the surface opens — a crack exactly along a level change, which cost 9312
        // holes on a lattice.
        //
        // Subdividing instead was tried and is what a first reading suggests, but the interval
        // bound is loose: for a plane it reports "maybe" for a whole shell of cells that do not
        // contain the surface at all, so every one of them recurses to the floor. It took the
        // test suite from 0.01 s to 40 s and produced nothing.
        //
        // This costs nothing when it is wrong. A vertex is written to the mesh only when an
        // edge actually reaches for it, so a cell the surface really misses is never indexed
        // and the guess is discarded unread. Placed by one Newton step from the centre, which
        // is where the surface would be if it is here at all.
        //
        // **And where an edge would reach for it, the cell is divided after all** -- by the
        // balance, which is where the finer neighbour with the crossing is known ([`grazed`]).
        // That is the subdividing the paragraph above gave up on, asked of the handful of cells
        // it is true of instead of the shell of cells the bound cannot rule out.
        None => {
            let centre = Point3::from((cell.lo.coords + cell.hi().coords) * 0.5);
            let value = field.distance(centre);
            let normal = crate::mesh::surface_normal(field, centre, cell.size * 1e-3);
            let guess = centre - normal * value;
            Decided::Done(Tree::Leaf(Box::new(Leaf {
                #[cfg(test)]
                cell: *cell,
                vertices: vec![Point3::new(
                    guess.x.clamp(cell.lo.x, cell.lo.x + cell.size),
                    guess.y.clamp(cell.lo.y, cell.lo.y + cell.size),
                    guess.z.clamp(cell.lo.z, cell.lo.z + cell.size),
                )],
                normals: vec![normal],
                // No edge crosses, so no edge belongs to a sheet. An edge reaching in from a
                // finer neighbour falls back to the one vertex, which is the guess above.
                of_edge: [NO_SHEET; 12],
                // No corner changed sign, so every corner is on the same side and the cell
                // reports that honestly. Nothing here invents a crossing.
                inside: [value <= 0.0; 8],
                first_index: std::sync::atomic::AtomicU32::new(NOT_WRITTEN),
            })))
        }
        Some(h) => {
            let ambiguous = !is_manifold(h.inside);
            let turns = h.spread > tol.angle_deg.to_radians();
            let sags = h.sag > tol.chord_mm || h.off > tol.chord_mm;
            let long = tol.max_edge_mm > 0.0 && cell.size > tol.max_edge_mm;
            if !too_small && (ambiguous || turns || sags || long) {
                return Decided::Branch;
            }
            let mut vertices = h.vertices;
            if h.off > tol.chord_mm {
                for v in &mut vertices {
                    *v = onto_surface(field, *v, cell);
                }
            }
            Decided::Done(Tree::Leaf(Box::new(Leaf {
                #[cfg(test)]
                cell: *cell,
                vertices,
                normals: h.normals,
                of_edge: h.of_edge,
                inside: h.inside,
                first_index: std::sync::atomic::AtomicU32::new(NOT_WRITTEN),
            })))
        }
    }
}

/// A vertex taken down the field's gradient onto the surface, and kept in its cell.
///
/// Only for a cell at the floor whose solved vertex is off by more than the chord: anywhere else
/// that cell would have been divided instead. Newton steps kept in the cell, and a crease
/// vertex is left where it is by construction, since one the solve put on the crease reads
/// nought there and does not move.
fn onto_surface(field: &(dyn ScalarField + Sync), v: Point3<f64>, cell: &Cell) -> Point3<f64> {
    let into = |v: Point3<f64>| {
        Point3::new(
            v.x.clamp(cell.lo.x, cell.lo.x + cell.size),
            v.y.clamp(cell.lo.y, cell.lo.y + cell.size),
            v.z.clamp(cell.lo.z, cell.lo.z + cell.size),
        )
    };
    // **Kept in the cell at every step, not once at the end.** Two free steps and a clamp after
    // them left a drill point's apex vertex on the face of its cell 0.31 mm inside the material,
    // a quarter of a floor cell, where the steps had gone out through that face: the triangles
    // fanned round it faced into the part (backlog item 149). Clamped as it goes, a step that
    // would leave slides along the face towards where the surface meets it, which the cell holds
    // since its corners change sign. The best point any step reached is kept, so a step that
    // reads worse never undoes one that read better.
    let mut best = into(v);
    let mut best_d = field.distance(best).abs();
    let mut v = best;
    for _ in 0..ONTO_SURFACE_STEPS {
        let d = field.distance(v);
        if d.abs() < best_d {
            (best, best_d) = (v, d.abs());
        }
        if d == 0.0 {
            break;
        }
        let n = crate::mesh::surface_normal(field, v, cell.size * 1e-3);
        v = into(v - n * d);
    }
    if field.distance(v).abs() < best_d {
        best = v;
    }
    best
}

/// How many clamped steps [`onto_surface`] may take: two reach the surface where it is inside
/// the cell, as the free steps did, and the rest walk along a face where it is not.
const ONTO_SURFACE_STEPS: usize = 8;

/// Down to this depth a branch's eight children are built side by side, each on whichever core
/// is free; below it they are built in turn.
///
/// **The tree is the same tree either way.** A cell is judged from the field and its own box and
/// from nothing a sibling decides (`decide`), and the children are kept in their own order, so
/// which core built which changes no cell, no vertex and no bit of the mesh. What it changes is
/// the wait: the build was one recursion on one thread, and on a mesh of 1.9 million triangles it
/// was 8.8 s of a default export while fifteen cores stood idle (`examples/kernel_audit.rs`).
///
/// Six levels is 8^6 cells at most to hand out, far more than there are cores, so a region that
/// refines deeply does not leave the others waiting on it -- and few enough that the handing out
/// is nothing beside the cells under each one.
const PARALLEL_DEPTH: u32 = 6;

fn branch(
    field: &(dyn ScalarField + Sync),
    cell: &Cell,
    tol: &MeshTolerance,
    feature: f64,
    cancel: &crate::Cancel,
) -> Tree {
    if !cancel.charge(BRANCH_BYTES) {
        return Tree::Empty { inside: false };
    }
    let kids = cell.children();
    if cell.depth < PARALLEL_DEPTH {
        let siblings = std::sync::Mutex::new(Siblings::new());
        let built: Vec<Tree> = kids
            .par_iter()
            .enumerate()
            .map(|(c, kid)| {
                let among = Among { siblings: Kept::SideBySide(&siblings), child: c };
                descend(field, kid, tol, feature, cancel, Some(among))
            })
            .collect();
        let built: Box<[Tree; 8]> =
            built.into_boxed_slice().try_into().expect("a cell has eight children");
        return Tree::Branch(built);
    }
    let mut siblings = Siblings::new();
    Tree::Branch(Box::new(std::array::from_fn(|c| {
        let among = Among { siblings: Kept::InTurn(&mut siblings), child: c };
        descend(field, &kids[c], tol, feature, cancel, Some(among))
    })))
}


/// How deep this subtree goes.
fn max_depth(tree: &Tree, here: u32) -> u32 {
    match tree {
        Tree::Empty { .. } | Tree::Leaf(_) => here,
        Tree::Branch(kids) => kids
            .iter()
            .map(|k| max_depth(k, here + 1))
            .max()
            .unwrap_or(here),
    }
}

/// The subtree covering `p`, descended no further than `limit`.
fn subtree_at(tree: &Tree, cell: Cell, p: Point3<f64>, limit: u32) -> (&Tree, u32) {
    match tree {
        Tree::Branch(kids) if cell.depth < limit => {
            let mid = cell.size * 0.5;
            let c = usize::from(p.x >= cell.lo.x + mid)
                | usize::from(p.y >= cell.lo.y + mid) << 1
                | usize::from(p.z >= cell.lo.z + mid) << 2;
            subtree_at(&kids[c], cell.child(c), p, limit)
        }
        _ => (tree, cell.depth),
    }
}

/// Where the tree was divided in the round before, so that the next round looks only there.
///
/// **A round used to walk the whole tree to find what the last one had put out of step.** Six
/// rounds on a lattice's tree of 1.2 million leaves, a third of a second each on one thread, to
/// divide 25 454 cells, then 11 074, then 1 870, 168, 12 and none: 2.5 s, and on every thread
/// as long as building the tree had taken, 380 ms beside 376 -- most of it spent finding
/// nothing where nothing had changed. Looking for the leaves a crossing reaches for as well
/// ([`grazed`]) made that 4.2 s. Looking only where something was divided, the two together
/// are 1.7 s, and 255 ms on every thread: timed in this file's tests as the change was made,
/// the walks turn about in one process, since the balance by itself is not something an
/// example can call.
///
/// A leaf wants dividing because of what stands in the cells beside it -- across its faces, to
/// be out of step, and across its edges too, to be reached for ([`grazed`]). So a division can
/// change the answer only for leaves with the divided cell somewhere in the block of
/// three-by-three-by-three cells of their own size round them, and a part of the tree with no
/// division in its own block holds no such leaf: every leaf in it is smaller than it and inside
/// it. That is what is asked of each part as the walk comes to it.
///
/// Kept as a bit a cell for every level down to the children of the deepest cell divided, and
/// no further than [`Changed::DEPTH`]: set where a divided cell lies in the cell, is it, or
/// covers it, so that a block is twenty-seven bits to look at whatever the sizes of the cell
/// asking and the cell divided. Below the last level a cell asks about the block at that level,
/// which is larger than its own and so errs towards looking.
///
/// **Making this must cost nothing beside what it saves, on a small tree as well.** The first
/// version kept every level to the depth limit and set a covered cell a bit at a time: fifteen
/// milliseconds of a lattice's two hundred and fifty, which is nothing, and five on a bracket
/// whose whole balance was five on every thread, which is not -- the cells a flat face is
/// divided into are large, and each covered tens of thousands of bits. So the levels stop
/// where the divided cells do, and a covered cell is filled a row at a time, which is whole
/// words once a row is sixty-four long: six milliseconds on the lattice and under half of one
/// on the bracket, whose balance is five again.
struct Changed {
    /// The bits, a level to a vector. Empty while everything counts as changed, which is the
    /// first round.
    levels: Vec<Vec<u64>>,
    root: Cell,
}

impl Changed {
    /// 256 cells to an axis at the last level at most, two megabytes of bits: about the size of
    /// a leaf of a mesh worth the saving, and nothing beside the tree. A level more was tried on
    /// a tree whose leaves are a level deeper, and saved nothing: 2.24 s on one thread either
    /// way, with 25 ms of marking where there had been 6.
    const DEPTH: u32 = 8;

    /// Everything, which is what has changed before anything has been looked at.
    fn everything(root: Cell) -> Self {
        Self { levels: Vec::new(), root }
    }

    /// The cells just divided.
    fn of(root: Cell, divided: &[Cell]) -> Self {
        let last = divided.iter().map(|cell| cell.depth + 1).max().unwrap_or(0).min(Self::DEPTH);
        let mut levels: Vec<Vec<u64>> =
            (0..=last).map(|level| vec![0u64; (1usize << (3 * level)).div_ceil(64)]).collect();
        for cell in divided {
            let at = cell.depth.min(last);
            let [x, y, z] = Self::place(&root, cell, at);
            for level in 0..=last {
                let bits = &mut levels[level as usize];
                if level <= at {
                    // The cell it lies in, or is.
                    let up = at - level;
                    let bit = ((z >> up) << (2 * level)) | ((y >> up) << level) | (x >> up);
                    bits[bit / 64] |= 1 << (bit % 64);
                } else if cell.depth == at {
                    // The cells it covers, a row along x at a time. A row starts at a multiple
                    // of its own length, so a short one lies within a word and a long one is
                    // words whole.
                    let down = level - at;
                    let run = 1usize << down;
                    for dz in 0..run {
                        for dy in 0..run {
                            let first = (((z << down) + dz) << (2 * level))
                                | (((y << down) + dy) << level)
                                | (x << down);
                            if run >= 64 {
                                bits[first / 64..(first + run) / 64].fill(u64::MAX);
                            } else {
                                bits[first / 64] |= ((1u64 << run) - 1) << (first % 64);
                            }
                        }
                    }
                }
            }
        }
        Self { levels, root }
    }

    /// Which cell of `level` a cell's middle is in, counted from the root's corner.
    fn place(root: &Cell, cell: &Cell, level: u32) -> [usize; 3] {
        let across = (1usize << level) as f64;
        std::array::from_fn(|i| {
            let along = (cell.lo[i] + cell.size * 0.5 - root.lo[i]) / root.size * across;
            (along.floor().max(0.0) as usize).min((1usize << level) - 1)
        })
    }

    /// Whether anything was divided in the block of three by three by three cells of `cell`'s own
    /// size round it.
    fn near(&self, cell: &Cell) -> bool {
        if self.levels.is_empty() {
            return true;
        }
        let level = cell.depth.min(self.levels.len() as u32 - 1);
        let across = 1isize << level;
        let [x, y, z] = Self::place(&self.root, cell, level).map(|at| at as isize);
        let bits = &self.levels[level as usize];
        for dz in -1isize..=1 {
            for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    let (x, y, z) = (x + dx, y + dy, z + dz);
                    if x < 0 || y < 0 || z < 0 || x >= across || y >= across || z >= across {
                        continue;
                    }
                    let bit = ((z << (2 * level)) | (y << level) | x) as usize;
                    if bits[bit / 64] & (1 << (bit % 64)) != 0 {
                        return true;
                    }
                }
            }
        }
        false
    }
}

/// Leaves that have to be divided: more than one level coarser than a neighbour across a face,
/// or with no crossing of their own and one on their boundary all the same ([`grazed`]).
///
/// Read-only, so the subtrees near the root are walked side by side and their finds joined in
/// the order of the children: the list is the one a single walk makes. And only where something
/// was divided in the round before ([`Changed`]).
fn wanting(
    field: &(dyn ScalarField + Sync),
    changed: &Changed,
    tree: &Tree,
    cell: Cell,
    root: &Tree,
    root_cell: Cell,
    out: &mut Vec<Cell>,
) {
    if !changed.near(&cell) {
        return;
    }
    match tree {
        Tree::Branch(kids) if cell.depth < PARALLEL_DEPTH => {
            let found: Vec<Vec<Cell>> = (0..8usize)
                .into_par_iter()
                .map(|c| {
                    let mut found = Vec::new();
                    wanting(field, changed, &kids[c], cell.child(c), root, root_cell, &mut found);
                    found
                })
                .collect();
            for found in found {
                out.extend(found);
            }
        }
        Tree::Branch(kids) => {
            for c in 0..8 {
                wanting(field, changed, &kids[c], cell.child(c), root, root_cell, out);
            }
        }
        // Empty regions are left alone. They carry no vertex and join nothing, so how finely a
        // neighbour is cut cannot make them wrong -- and refining them would cost the whole
        // saving, since most of a box is empty.
        Tree::Empty { .. } => {}
        Tree::Leaf(leaf) => {
            let half = cell.size * 0.5;
            let centre = Point3::from(cell.lo.coords.add_scalar(half));
            for axis in 0..3 {
                for dir in [-1.0f64, 1.0] {
                    let mut p = centre;
                    p[axis] += dir * cell.size;
                    // Outside the root has no neighbour to be out of step with.
                    if p[axis] < root_cell.lo[axis]
                        || p[axis] > root_cell.lo[axis] + root_cell.size
                    {
                        continue;
                    }
                    let (sub, at) = subtree_at(root, root_cell, p, cell.depth);
                    if at == cell.depth && max_depth(sub, at) > cell.depth + 1 {
                        out.push(cell);
                        return;
                    }
                }
            }
            if leaf.of_edge.iter().all(|sheet| *sheet == NO_SHEET) {
                if grazed(field, cell, leaf.inside[0], root, root_cell) {
                    out.push(cell);
                }
            } else if grazed_in_part(field, cell, &leaf.inside, root, root_cell) {
                out.push(cell);
            }
        }
    }
}

/// Whether a leaf none of whose edges cross the surface is crossed by it all the same: a finer
/// cell beside it has a corner on this cell's own boundary that reads the other side.
///
/// **A leaf with no crossing has no vertex worth the name, and this is what makes sure none is
/// asked of it.** Its eight corners all read one side, so there is nothing to place a vertex by
/// and it is given a stand-in: its centre, or a step from its centre towards the surface. That
/// is harmless while nothing reaches for it, and a quad reaches for it exactly when an edge
/// that does cross has this cell beside it -- which is an edge of a *finer* neighbour, lying on
/// this cell's face or along its edge, one end either side of the surface. That is the surface
/// passing through this cell's boundary between its corners: a wall bulging through a face.
///
/// It was not looked for, and the stand-in was used. A hole of 4 mm radius through a bracket
/// puts its wall a few hundredths of a millimetre through the face of a cell 1.9 mm across; the
/// cells in the hole are finer, their edges on that face cross, and their quads were joined to
/// the coarse cell's centre: vertices 0.9 mm inside the solid, 28 chords at Normal, on every
/// export of such a part (`examples/kernel_audit.rs`, `reduce`, the rows as meshed).
///
/// So such a leaf is divided, like one out of step with its neighbours, until the corners that
/// read the other side are corners of its own cells and those cells have crossings to place a
/// vertex by -- and to be held to the chord by, which a stand-in never was, however well it was
/// placed. Nothing else is divided: a leaf the surface passes beside, or lies exactly along the
/// face of, has no such corner on its boundary, and a body with no such leaf comes out the mesh
/// it was, to the bit.
///
/// The eighteen neighbours across a face or an edge are looked at; one that only meets this
/// cell at a corner has no corner there but this cell's own.
fn grazed(
    field: &(dyn ScalarField + Sync),
    cell: Cell,
    solid: bool,
    root: &Tree,
    root_cell: Cell,
) -> bool {
    let centre = Point3::from(cell.lo.coords.add_scalar(cell.size * 0.5));
    for dz in -1i32..=1 {
        for dy in -1i32..=1 {
            for dx in -1i32..=1 {
                let along = [dx, dy, dz].iter().filter(|d| **d != 0).count();
                if along == 0 || along == 3 {
                    continue;
                }
                let lo = Point3::new(
                    cell.lo.x + f64::from(dx) * cell.size,
                    cell.lo.y + f64::from(dy) * cell.size,
                    cell.lo.z + f64::from(dz) * cell.size,
                );
                let p = centre + (lo - cell.lo);
                if (0..3).any(|i| p[i] < root_cell.lo[i] || p[i] > root_cell.lo[i] + root_cell.size) {
                    continue;
                }
                // As coarse as this cell or coarser, it has no corner on this boundary that is
                // not this cell's own.
                let (sub, at) = subtree_at(root, root_cell, p, cell.depth);
                if at != cell.depth || !sub.is_branch() {
                    continue;
                }
                let beside = Cell { lo, size: cell.size, depth: cell.depth };
                if reads_the_other_side(field, sub, beside, (cell.lo, cell.hi()), cell.size * 1e-9, solid) {
                    return true;
                }
            }
        }
    }
    false
}

/// Whether a leaf that does cross the surface is crossed by it again where it cannot see: a face
/// or an edge whose own corners all read one side, with a finer neighbour's corner on it reading
/// the other. [`grazed`] for the part of a leaf that has no crossing, where the leaf has some.
///
/// **What made a drill point's tip non-manifold** (backlog item 148). A finer cell's edge lying
/// on this leaf's face or edge crosses there, and the quad round that edge asks this leaf which
/// of its sheets the crossing belongs to -- by the leaf's own edge at the same corner, which has
/// no crossing to answer with, so the vertex of sheet nought is taken whatever it is. Round the
/// tip of a 118-degree cone inside a 2.54 mm plate that joined quads of two sheets through one
/// vertex: 22 edges with more than two triangles and 2 pinched vertices at Normal, 152 triangles
/// facing in around them, with no cell at the floor ambiguous at all -- the item's first guess --
/// and the weld and shape pass not involved. Divided until the corner that reads the other side
/// is a corner of its own cells, the leaf has a crossing there to answer by: the plate comes out
/// with none of the three faults and 96 triangles more, and a part with no such leaf comes out
/// the mesh it was.
fn grazed_in_part(
    field: &(dyn ScalarField + Sync),
    cell: Cell,
    inside: &[bool; 8],
    root: &Tree,
    root_cell: Cell,
) -> bool {
    // The faces, and the edges not on such a face, whose corners agree: each as the box it spans
    // and the side its corners read. Six faces and twelve edges at most, and asked of every leaf
    // the balance looks at, so kept on the stack.
    let mut parts = [(Point3::origin(), Point3::origin(), false); 18];
    let mut count = 0;
    let mut uniform_face = [[false; 2]; 3];
    let lo = cell.lo;
    let hi = cell.hi();
    for axis in 0..3 {
        for side in 0..2 {
            let mut corners = (0..8usize).filter(|c| (c >> axis) & 1 == side);
            let first = corners.next().expect("a face has corners");
            if corners.all(|c| inside[c] == inside[first]) {
                uniform_face[axis][side] = true;
                let (mut a, mut b) = (lo, hi);
                a[axis] = if side == 0 { lo[axis] } else { hi[axis] };
                b[axis] = a[axis];
                parts[count] = (a, b, inside[first]);
                count += 1;
            }
        }
    }
    for axis in 0..3 {
        for c in (0..8usize).filter(|c| (c >> axis) & 1 == 0) {
            let d = c | (1 << axis);
            if inside[c] != inside[d] {
                continue;
            }
            // On a face already listed, it is asked with the face.
            if (0..3).filter(|a| *a != axis).any(|a| uniform_face[a][(c >> a) & 1]) {
                continue;
            }
            parts[count] = (cell.corner(c), cell.corner(d), inside[c]);
            count += 1;
        }
    }
    if count == 0 {
        return false;
    }
    let parts = &parts[..count];
    let near = cell.size * 1e-9;
    let centre = Point3::from(cell.lo.coords.add_scalar(cell.size * 0.5));
    for dz in -1i32..=1 {
        for dy in -1i32..=1 {
            for dx in -1i32..=1 {
                let along = [dx, dy, dz].iter().filter(|d| **d != 0).count();
                if along == 0 || along == 3 {
                    continue;
                }
                let there = Point3::new(
                    cell.lo.x + f64::from(dx) * cell.size,
                    cell.lo.y + f64::from(dy) * cell.size,
                    cell.lo.z + f64::from(dz) * cell.size,
                );
                let p = centre + (there - cell.lo);
                if (0..3).any(|i| p[i] < root_cell.lo[i] || p[i] > root_cell.lo[i] + root_cell.size) {
                    continue;
                }
                let (sub, at) = subtree_at(root, root_cell, p, cell.depth);
                if at != cell.depth || !sub.is_branch() {
                    continue;
                }
                let beside = Cell { lo: there, size: cell.size, depth: cell.depth };
                for (part_lo, part_hi, solid) in parts {
                    if reads_the_other_side(field, sub, beside, (*part_lo, *part_hi), near, *solid) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// Whether anything under `tree`, which fills `cell`, has a corner on the boundary of `of` that
/// reads the other side of the surface from `solid`.
fn reads_the_other_side(
    field: &(dyn ScalarField + Sync),
    tree: &Tree,
    cell: Cell,
    (of_lo, of_hi): (Point3<f64>, Point3<f64>),
    near: f64,
    solid: bool,
) -> bool {
    // Two cells beside each other reach the plane between them by different sums, which can
    // differ in the last place: so "on" is to within `near`, a part in a thousand million of the
    // cell asked about.
    let touches = (0..3).all(|i| cell.lo[i] <= of_hi[i] + near && cell.lo[i] + cell.size >= of_lo[i] - near);
    if !touches {
        return false;
    }
    match tree {
        Tree::Branch(kids) => {
            (0..8).any(|c| reads_the_other_side(field, &kids[c], cell.child(c), (of_lo, of_hi), near, solid))
        }
        // A region the field's own bound puts wholly on one side, and it touches: the surface is
        // between it and the corners of the cell it touches.
        Tree::Empty { inside } => *inside != solid,
        Tree::Leaf(leaf) => (0..8).any(|c| {
            let corner = cell.corner(c);
            let on = (0..3).all(|i| corner[i] >= of_lo[i] - near && corner[i] <= of_hi[i] + near);
            // **Read again, and by more than rounding.** A surface lying exactly along the face
            // reads nought at every corner on it, and nought computed two ways can come out
            // either side; that is not the surface crossing the face, and dividing for it would
            // take the coarse side of every such face down to the fine side's size.
            on && leaf.inside[c] != solid && {
                let value = field.distance(corner);
                (value <= 0.0) != solid && value.abs() > near
            }
        }),
    }
}

/// Replaces the leaf occupying `target` with `divided`, a subdivision of it made beforehand.
fn put_at(tree: &mut Tree, cell: Cell, target: &Cell, divided: Tree) {
    if cell.depth == target.depth {
        *tree = divided;
        return;
    }
    let Tree::Branch(kids) = tree else { return };
    let mid = cell.size * 0.5;
    let centre = Point3::from(target.lo.coords.add_scalar(target.size * 0.5));
    let c = usize::from(centre.x >= cell.lo.x + mid)
        | usize::from(centre.y >= cell.lo.y + mid) << 1
        | usize::from(centre.z >= cell.lo.z + mid) << 2;
    put_at(&mut kids[c], cell.child(c), target, divided);
}

/// Subdivides until no leaf is more than one level coarser than a face-neighbour, and none
/// without a crossing of its own has one on its boundary ([`grazed`]).
///
/// **What stops the fans.** A leaf stands in for each of its own children during the traversal,
/// so every edge along its face reaches for the same vertex. Where a coarse leaf borders a much
/// finer region that is dozens of edges converging on one point — visible as a spray of long
/// triangles radiating from it, spanning geometry they should not.
///
/// Balancing bounds it: a face can then be met by at most four finer cells, so a vertex is
/// shared by a handful of quads rather than by however many the neighbour happened to cut. This
/// is the standard restriction an octree mesher carries, and it is not an optimisation — an
/// unbalanced tree produces a mesh that is wrong to look at.
///
/// Repeated to a fixed point, because subdividing one leaf can put it out of step with another.
/// The bound is a safety net rather than an expected limit: each round strictly refines, and the
/// floor already stops that.
fn balance(
    tree: &mut Tree,
    root_cell: Cell,
    field: &(dyn ScalarField + Sync),
    tol: &MeshTolerance,
    feature: f64,
    cancel: &crate::Cancel,
) {
    // **Every leaf once, and after that only where something was divided** ([`Changed`]). The
    // tree this leaves is the tree walking the whole of it every round leaves: a leaf that wants
    // dividing goes on wanting it however much else is divided first, so there is one tree all
    // of this can end at, and the order it is reached in is not part of it. A test holds the
    // two to the same mesh.
    let mut changed = Changed::everything(root_cell);
    for _ in 0..32 {
        if cancel.is_cancelled() {
            return;
        }
        let mut todo = Vec::new();
        wanting(field, &changed, tree, root_cell, tree, root_cell, &mut todo);
        // A cell already at the floor cannot be refined, and asking would loop forever. A round
        // with nothing else in it changes nothing, so every round after it would find the same
        // cells and change nothing either: the tree is at its fixed point.
        todo.retain(|cell| cell.size * 0.5 >= tol.min_cell_mm);
        if todo.is_empty() {
            return;
        }
        // **Divided side by side, then put in place in turn.** The cells are different leaves, and
        // what one divides into is read off the field and its own box, so dividing them is as
        // separable as the first build was; only writing the results into the one tree has to be
        // done a cell at a time, and that is a walk down and a pointer.
        let divided: Vec<Tree> =
            todo.par_iter().map(|cell| branch(field, cell, tol, feature, cancel)).collect();
        for (cell, divided) in todo.iter().zip(divided) {
            put_at(tree, root_cell, cell, divided);
        }
        changed = if walk_everything() {
            Changed::everything(root_cell)
        } else {
            Changed::of(root_cell, &todo)
        };
    }
}

#[cfg(test)]
/// Set by the test that holds a balance looking only where something changed to one that walks
/// the whole tree every round.
static WALK_EVERYTHING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether every round is to walk the whole tree; only ever so under test.
fn walk_everything() -> bool {
    #[cfg(test)]
    {
        WALK_EVERYTHING.load(std::sync::atomic::Ordering::Relaxed)
    }
    #[cfg(not(test))]
    {
        false
    }
}

// ---------------------------------------------------------------------------------------------
// Dual contouring over the tree
//
// The recursion is the one from Ju et al.: a cell's own children are visited, then the faces
// between them, then the edges between those. A quad is emitted only at a **minimal edge** — one
// no smaller cell subdivides — which is what makes neighbouring cells at different depths join
// up without cracks, and is why the whole traversal exists rather than a loop over leaves.
//
// The tables below are derived rather than transcribed, from one convention: a child index has
// bit 0 for +x, bit 1 for +y and bit 2 for +z, the same as [`Cell::corner`]. Every table is a
// consequence of that, and each is stated with the reasoning so it can be rechecked.
// ---------------------------------------------------------------------------------------------

/// The four pairs of children adjacent across the internal face perpendicular to each axis.
///
/// Two children share such a face when their indices differ in exactly that axis' bit, so the
/// minus-side child is the one with the bit clear.
fn face_pairs(axis: usize) -> [(usize, usize); 4] {
    let bit = 1 << axis;
    let mut out = [(0, 0); 4];
    let mut n = 0;
    for c in 0..8 {
        if c & bit == 0 {
            out[n] = (c, c | bit);
            n += 1;
        }
    }
    out
}

/// The two axes perpendicular to `axis`, in the order that makes a right-handed ring.
fn perpendicular(axis: usize) -> (usize, usize) {
    match axis {
        0 => (1, 2),
        1 => (2, 0),
        _ => (0, 1),
    }
}

/// The four children around each internal edge running along `axis`, in cyclic order.
///
/// An edge along `axis` is surrounded by four cells differing in the two perpendicular
/// directions. Taking them as (−,−), (+,−), (+,+), (−,+) in that plane gives a consistent
/// rotation, which is what lets the emitted quad be wound from the sign alone.
fn edge_groups(axis: usize) -> [[usize; 4]; 2] {
    let (u, v) = perpendicular(axis);
    let (bu, bv) = (1 << u, 1 << v);
    let bit = 1 << axis;
    std::array::from_fn(|half| {
        let base = if half == 1 { bit } else { 0 };
        [base, base | bu, base | bu | bv, base | bv]
    })
}

/// Which child of the cell at ring position `i` touches an edge along `axis`.
///
/// A cell at (−,−) relative to the edge meets it at its (+u,+v) corner, so its children on that
/// edge are the ones with both perpendicular bits set. Going round the ring flips them in turn.
fn ring_child(i: usize, axis: usize, half: usize) -> usize {
    let (u, v) = perpendicular(axis);
    let (want_u, want_v) = match i {
        0 => (1, 1),
        1 => (0, 1),
        2 => (0, 0),
        _ => (1, 0),
    };
    (half << axis) | (want_u << u) | (want_v << v)
}

/// One node of the traversal, resolved: a subtree together with the cell it occupies.
struct Node<'a> {
    tree: &'a Tree,
    cell: Cell,
}

impl<'a> Node<'a> {
    /// A child, or this node again when it is a leaf.
    ///
    /// **The step that makes mixed depths work.** A leaf standing in for its own children lets
    /// the recursion keep descending on the neighbours that *are* subdivided, until the edge is
    /// minimal, while the coarse side keeps offering the same vertex. That is exactly the
    /// behaviour a crack-free join needs, and it is why nothing here has to reason about
    /// levels.
    fn child(&self, c: usize) -> Node<'a> {
        match self.tree {
            Tree::Branch(kids) => Node {
                tree: &kids[c],
                cell: self.cell.child(c),
            },
            _ => Node {
                tree: self.tree,
                cell: self.cell,
            },
        }
    }

    fn is_branch(&self) -> bool {
        self.tree.is_branch()
    }

    /// The dual vertex, when this region has one.
    fn vertex(&self) -> Option<&Leaf> {
        match self.tree {
            Tree::Leaf(l) => Some(l),
            _ => None,
        }
    }

    /// Whether the point at corner `c` of this node's cell is inside.
    fn sign_at_corner(&self, c: usize) -> bool {
        match self.tree {
            Tree::Empty { inside } => *inside,
            Tree::Leaf(l) => l.inside[c],
            // Only reached through `child`, which never returns a branch as a leaf stand-in.
            Tree::Branch(_) => false,
        }
    }
}

/// What the traversal builds.
struct Contour {
    /// The run's token, which the buffers below are charged to as they grow.
    cancel: crate::Cancel,
    positions: Vec<Point3<f64>>,
    normals: Vec<Vector3<f64>>,
    triangles: Vec<[u32; 3]>,
    /// One index per vertex, assigned on first use, so a leaf's vertex is written once however
    /// many edges reach it -- for a leaf's second and later sheets only. Its first is numbered
    /// in the leaf itself ([`Leaf::first_index`]), which is nearly every vertex there is.
    index_of: std::collections::HashMap<(usize, usize), u32>,
}

impl Contour {
    /// `None` when the buffers could not grow, with the run's token tripped.
    fn index(&mut self, leaf: &Leaf, sheet: usize) -> Option<u32> {
        use std::sync::atomic::Ordering::Relaxed;
        let sheet = sheet.min(leaf.vertices.len().saturating_sub(1));
        if sheet == 0 {
            let known = leaf.first_index.load(Relaxed);
            if known != NOT_WRITTEN {
                return Some(known);
            }
            if !self.cancel.reserve(&mut self.positions, 1)
                || !self.cancel.reserve(&mut self.normals, 1)
            {
                return None;
            }
            let i = self.positions.len() as u32;
            self.positions.push(leaf.vertices[0]);
            self.normals.push(leaf.normals[0]);
            leaf.first_index.store(i, Relaxed);
            return Some(i);
        }
        // Keyed by the leaf's address, which is stable for the life of the tree and unique per
        // leaf — cheaper than hashing a position, and exact where a position could collide.
        let key = (leaf as *const Leaf as usize, sheet);
        if let Some(i) = self.index_of.get(&key) {
            return Some(*i);
        }
        if !self.cancel.reserve(&mut self.positions, 1) || !self.cancel.reserve(&mut self.normals, 1)
        {
            return None;
        }
        if self.index_of.len() == self.index_of.capacity() {
            // A slot is a key, a value and a control byte, at most eight to seven full.
            let more = self.index_of.capacity().max(64);
            let slot = std::mem::size_of::<((usize, usize), u32)>() + 1;
            if !self.cancel.charge(more * slot * 8 / 7) || self.index_of.try_reserve(more).is_err() {
                self.cancel.out_of_memory();
                return None;
            }
        }
        let i = self.positions.len() as u32;
        self.positions.push(leaf.vertices[sheet]);
        self.normals.push(leaf.normals[sheet]);
        self.index_of.insert(key, i);
        Some(i)
    }
}

fn cell_proc(n: &Node<'_>, out: &mut Contour) {
    if !n.is_branch() || out.cancel.is_cancelled() {
        return;
    }
    for c in 0..8 {
        cell_proc(&n.child(c), out);
    }
    for axis in 0..3 {
        for (a, b) in face_pairs(axis) {
            face_proc(&n.child(a), &n.child(b), axis, out);
        }
    }
    for axis in 0..3 {
        for group in edge_groups(axis) {
            let q = [
                n.child(group[0]),
                n.child(group[1]),
                n.child(group[2]),
                n.child(group[3]),
            ];
            edge_proc(&q, axis, out);
        }
    }
}

/// The face between two neighbours, perpendicular to `axis`, with `lo` on the minus side.
fn face_proc(lo: &Node<'_>, hi: &Node<'_>, axis: usize, out: &mut Contour) {
    if !lo.is_branch() && !hi.is_branch() {
        return;
    }
    let bit = 1 << axis;
    let (u, v) = perpendicular(axis);
    let (bu, bv) = (1 << u, 1 << v);

    // The four quadrants of the shared face. Each pairs a child of `lo` on its plus side with
    // the child of `hi` directly opposite.
    for &(su, sv) in &[(0, 0), (1, 0), (1, 1), (0, 1)] {
        let offset = (su * bu) | (sv * bv);
        face_proc(
            &lo.child(bit | offset),
            &hi.child(offset),
            axis,
            out,
        );
    }

    // The four edges lying in that face: two along each perpendicular direction, one for each
    // half of the face along the edge's own direction.
    //
    // Two rather than one per direction, because a child of `lo` spans only half the face: an
    // edge running the full width would not be contained by any single one of them, and the
    // four cells handed to `edge_proc` must each contain the whole edge.
    for (dir, other) in [(u, v), (v, u)] {
        for half in 0..2 {
            let q = ring_around_face(lo, hi, axis, dir, other, half);
            edge_proc(&q, dir, out);
        }
    }
}

/// The four cells around an edge lying in the face between `lo` and `hi`.
///
/// The edge runs along `dir`, sits at the middle of the face in `other`, and takes the `half`
/// portion of the face along `dir`. Its four neighbours therefore differ in `axis` — which is
/// what decides whether each comes from `lo` or from `hi` — and in `other`.
fn ring_around_face<'a>(
    lo: &Node<'a>,
    hi: &Node<'a>,
    axis: usize,
    dir: usize,
    other: usize,
    half: usize,
) -> [Node<'a>; 4] {
    // Only the first of the pair is compared against, since knowing which of `axis` and
    // `other` is `u` settles the other by elimination.
    let (u, _) = perpendicular(dir);
    std::array::from_fn(|i| {
        // Where this ring position sits relative to the edge, in the same convention
        // `ring_child` uses: a 1 means the cell is on the minus side of that direction, so the
        // child of it that touches the edge is the one with that bit set.
        let (want_u, want_v) = match i {
            0 => (1, 1),
            1 => (0, 1),
            2 => (0, 0),
            _ => (1, 0),
        };
        let want_axis = if u == axis { want_u } else { want_v };
        let want_other = if u == other { want_u } else { want_v };

        // On the minus side of `axis` is `lo`, and the child of it that reaches the shared face
        // is the one on its own plus side.
        let parent = if want_axis == 1 { lo } else { hi };
        let bit_axis = want_axis;
        // In `other` the edge is at the parent's midplane, so a cell on the minus side of the
        // edge is the child with that bit clear — the opposite sense to `axis`.
        let bit_other = 1 - want_other;
        parent.child((half << dir) | (bit_axis << axis) | (bit_other << other))
    })
}

/// Four cells around an edge running along `axis`, in cyclic order.
fn edge_proc(q: &[Node<'_>; 4], axis: usize, out: &mut Contour) {
    if q.iter().any(|n| n.is_branch()) {
        for half in 0..2 {
            let sub = std::array::from_fn(|i| q[i].child(ring_child(i, axis, half)));
            edge_proc(&sub, axis, out);
        }
        return;
    }
    emit(q, axis, out);
}

/// A minimal edge: every surrounding cell is a leaf, so this is where a quad belongs.
fn emit(q: &[Node<'_>; 4], axis: usize, out: &mut Contour) {
    // A run out of memory has stopped growing its buffers, so nothing more is written to them.
    if out.cancel.is_cancelled() {
        return;
    }
    // The finest of the four owns the edge. A coarser neighbour does not have these corners, so
    // its own signs would answer a different question.
    let Some(finest) = (0..4).max_by_key(|i| q[*i].cell.depth) else {
        return;
    };
    let (u, v) = perpendicular(axis);
    let (want_u, want_v) = match finest {
        0 => (1, 1),
        1 => (0, 1),
        2 => (0, 0),
        _ => (1, 0),
    };
    let base = (want_u << u) | (want_v << v);
    let (c0, c1) = (base, base | (1 << axis));
    let (s0, s1) = (
        q[finest].sign_at_corner(c0),
        q[finest].sign_at_corner(c1),
    );
    if s0 == s1 {
        return;
    }

    // Every corner of the quad must exist, and each cell offers the vertex for *its own sheet*.
    //
    // **This is the whole of the manifold fix.** A cell holding two sheets used to have one
    // vertex, so both sheets joined through it and the edges around it were shared by more
    // triangles than a surface permits. Each ring cell is now asked which sheet the edge in
    // question belongs to — by the edge at the same corner of its own twelve, which is the edge
    // containing this one whether the cell is the finest or coarser than it.
    let mut idx = [0u32; 4];
    for i in 0..4 {
        let Some(leaf) = q[i].vertex() else { return };
        let (wu, wv) = match i {
            0 => (1, 1),
            1 => (0, 1),
            2 => (0, 0),
            _ => (1, 0),
        };
        let sheet = leaf.of_edge[edge_at_corner(axis, wu, wv)];
        // A cell whose own corners show no crossing on that edge has one vertex and no sheets
        // to choose between — the guessed vertex a thin feature gets. Zero is that one.
        let Some(at) = out.index(leaf, if sheet == NO_SHEET { 0 } else { sheet as usize }) else {
            return;
        };
        idx[i] = at;
    }

    // Wound so the face points from inside to outside. The ring is right-handed about +axis, so
    // it faces along +axis when the far corner is the outside one.
    let ring = if s1 { [idx[0], idx[3], idx[2], idx[1]] } else { idx };

    // **A ring can name the same cell twice.** Where a coarse leaf meets finer neighbours, two
    // ring positions resolve to that one leaf — `Node::child` hands a leaf back for every child
    // asked of it — so the quad is really a triangle with one corner written twice. Emitting it
    // as a quad puts a zero-area half in the mesh and, worse, leaves the shared diagonal used
    // once: a tear exactly along the level change, which is where a tree is most likely to be
    // wrong and hardest to see.
    //
    // Collapsed cyclically, so a repeat anywhere in the ring is caught rather than only an
    // adjacent one.
    if !out.cancel.reserve(&mut out.triangles, 2) {
        return;
    }
    // In place, on the four it already has: this is asked once for every quad of the mesh.
    let mut kept = [0u32; 4];
    let mut count = 0;
    for v in ring {
        if count == 0 || kept[count - 1] != v {
            kept[count] = v;
            count += 1;
        }
    }
    if count > 1 && kept[0] == kept[count - 1] {
        count -= 1;
    }
    let ring = &kept[..count];

    match ring.len() {
        // A quad. Which diagonal is cut decides whether its two halves face the same way, so it
        // is decided by the field's own normals rather than by shape -- the same correction the
        // uniform mesher needed, where scoring the splits took inward-wound triangles from 4350
        // to 2105. The shorter diagonal breaks a tie, which is what keeps a long thin quad
        // joining cells of different sizes from folding.
        4 => {
            let agrees = |t: [u32; 3]| {
                let (pa, pb, pc) = (
                    out.positions[t[0] as usize],
                    out.positions[t[1] as usize],
                    out.positions[t[2] as usize],
                );
                let facing = out.normals[t[0] as usize]
                    + out.normals[t[1] as usize]
                    + out.normals[t[2] as usize];
                ((pb - pa).cross(&(pc - pa)).dot(&facing) > 0.0) as usize
            };
            let split_02 = [[ring[0], ring[1], ring[2]], [ring[0], ring[2], ring[3]]];
            let split_13 = [[ring[0], ring[1], ring[3]], [ring[1], ring[2], ring[3]]];
            let s02 = agrees(split_02[0]) + agrees(split_02[1]);
            let s13 = agrees(split_13[0]) + agrees(split_13[1]);

            let p = |i: u32| out.positions[i as usize];
            let chosen = if s02 != s13 {
                if s02 > s13 { split_02 } else { split_13 }
            } else if (p(ring[2]) - p(ring[0])).norm_squared()
                <= (p(ring[3]) - p(ring[1])).norm_squared()
            {
                split_02
            } else {
                split_13
            };
            out.triangles.extend_from_slice(&chosen);
        }
        3 => out.triangles.push([ring[0], ring[1], ring[2]]),
        // Two or fewer distinct cells around a sign-changing edge describes no surface at all.
        _ => {}
    }
}

/// Meshes the zero level set of `field` inside `bounds`, adaptively.
///
/// The counterpart to [`crate::mesh_field`]: same contract, same output, but the cells are
/// chosen rather than fixed. Returns an empty mesh when the surface does not cross the box,
/// which is a legitimate answer and not an error.
pub fn mesh_field_adaptive(
    field: &(dyn ScalarField + Sync),
    bounds: (Point3<f64>, Point3<f64>),
    tol: &MeshTolerance,
) -> FieldMesh {
    mesh_field_adaptive_cancellable(field, bounds, tol, &crate::Cancel::default())
        .expect("a token nobody holds is never set")
}

/// How many leaves carrying surface the tree over `bounds` at `tol` has before balancing, or
/// `None` if `cancel` was set first — the count [`estimate_surface_leaves`] samples for, made by
/// building the tree and throwing it away.
pub(crate) fn surface_leaf_count(
    field: &(dyn ScalarField + Sync),
    bounds: (Point3<f64>, Point3<f64>),
    tol: &MeshTolerance,
    cancel: &crate::Cancel,
) -> Option<usize> {
    let root = root_cell(bounds);
    let feature = field.feature_size().unwrap_or(f64::INFINITY);
    let held = cancel.used();
    let tree = descend(field, &root, tol, feature, cancel, None);
    let count = tree.surface_leaves();
    drop(tree);
    cancel.release(cancel.used().saturating_sub(held));
    (!cancel.is_cancelled()).then_some(count)
}

/// The cubic cell a tree over `bounds` is built on: as wide as the box's longest side, and
/// centred, so the room a non-cubic box gains is shared rather than added to one side.
fn root_cell((lo, hi): (Point3<f64>, Point3<f64>)) -> Cell {
    let extent = hi - lo;
    let size = extent.x.max(extent.y).max(extent.z);
    let centre = Point3::from((lo.coords + hi.coords) * 0.5);
    let half = size * 0.5;
    Cell { lo: Point3::new(centre.x - half, centre.y - half, centre.z - half), size, depth: 0 }
}

/// How many surface leaves the tree would have, from a sample of it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LeafEstimate {
    /// The expected count of surface leaves, before balancing.
    pub expected: f64,
    /// Cells the walk decided: what the estimate cost, against the tree it stands in for.
    pub cells_decided: usize,
}

/// The most cells the walk keeps at any one level.
pub(crate) const ESTIMATE_LEVEL: usize = 4096;

/// Estimates how many surface leaves the tree over `bounds` at `tol` has before balancing,
/// without building it.
///
/// **The tree's own rule, on a thinned copy of each level.** The walk judges cells exactly as
/// the build does (`decide`), one level at a time. A level of at most [`ESTIMATE_LEVEL`] cells
/// is kept whole; a larger one is thinned to that many by taking every so-many-th cell, and each
/// kept cell stands for the ones skipped beside it — it carries a weight, and a leaf adds its
/// weight to the count. So the walk is the build when the tree is small, and costs at most
/// [`ESTIMATE_LEVEL`] decisions a level when it is not.
///
/// **Thinned per level rather than sampled once at the top**, because that is where the leaves
/// are. The first version built a fixed sample of one shallow level in full, and read a cube
/// cage at the finest detail at a ninth of its leaves: they are concentrated under few of that
/// level's seven thousand cells, and a sample of 128 missed them. A region that keeps refining
/// becomes a larger share of each level below it, so a thinned level samples it in proportion —
/// and the levels are in the order the children were made, so the cells under one parent sit
/// together and an even stride over the list takes its share of every region. Measured within 8%
/// of the exact count on a ball, a cage and a gyroid block at every detail
/// (`examples/tessellation_memory.rs --leaves`).
pub(crate) fn estimate_surface_leaves(
    field: &(dyn ScalarField + Sync),
    bounds: (Point3<f64>, Point3<f64>),
    tol: &MeshTolerance,
    cancel: &crate::Cancel,
) -> Option<LeafEstimate> {
    let root = root_cell(bounds);
    let feature = field.feature_size().unwrap_or(f64::INFINITY);

    let mut expected = 0.0;
    let mut decided = 0usize;
    let mut level: Vec<(Cell, f64)> = vec![(root, 1.0)];
    while !level.is_empty() {
        let mut next: Vec<(Cell, f64)> = Vec::with_capacity(level.len() * 4);
        for (cell, weight) in &level {
            if cancel.is_cancelled() {
                return None;
            }
            decided += 1;
            match decide(field, cell, tol, feature, None) {
                Decided::Done(Tree::Leaf(_)) => expected += weight,
                Decided::Done(_) => {}
                Decided::Branch => next.extend(cell.children().map(|c| (c, *weight))),
            }
        }
        let n = next.len();
        if n > ESTIMATE_LEVEL {
            let k = ESTIMATE_LEVEL;
            let scale = n as f64 / k as f64;
            // The middle of each of `k` equal runs, so the first and last runs are sampled alike.
            next = (0..k).map(|i| next[(2 * i + 1) * n / (2 * k)]).map(|(c, w)| (c, w * scale)).collect();
        }
        level = next;
    }
    Some(LeafEstimate { expected, cells_decided: decided })
}


/// [`mesh_field_adaptive`], or `None` if `cancel` was set before the mesh was finished.
pub(crate) fn mesh_field_adaptive_cancellable(
    field: &(dyn ScalarField + Sync),
    bounds: (Point3<f64>, Point3<f64>),
    tol: &MeshTolerance,
    cancel: &crate::Cancel,
) -> Option<FieldMesh> {
    // A corner that reads exactly nought is given the side it belongs to (item 189).
    let sided = crate::sided_zeros::SidedZeros(field);
    let field: &(dyn ScalarField + Sync) = &sided;
    let held = cancel.used();
    let (tree, root) = build_cancellable(field, bounds, tol, cancel);
    let tree_bytes = cancel.used().saturating_sub(held);
    // Asked after the build rather than trusted to it: a build that was cancelled returns a tree
    // with empty cells where it stopped, and contouring that would produce a mesh with holes
    // that looks like an answer.
    if cancel.is_cancelled() {
        return None;
    }
    let mut out = Contour {
        cancel: cancel.clone(),
        positions: Vec::new(),
        normals: Vec::new(),
        triangles: Vec::new(),
        index_of: std::collections::HashMap::new(),
    };
    cell_proc(&Node { tree: &tree, cell: root }, &mut out);
    drop(tree);
    cancel.release(tree_bytes);
    if cancel.is_cancelled() {
        return None;
    }
    Some(FieldMesh {
        positions: out.positions,
        normals: out.normals,
        triangles: out.triangles,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A wall of `thickness` millimetres across Z, centred at `at`, which declares how thin it is
    /// unless `silent`.
    struct Wall {
        at: f64,
        thickness: f64,
        silent: bool,
    }

    impl ScalarField for Wall {
        fn distance(&self, p: Point3<f64>) -> f64 {
            (p.z - self.at).abs() - self.thickness * 0.5
        }

        fn feature_size(&self) -> Option<f64> {
            if self.silent { None } else { Some(self.thickness) }
        }
    }

    /// **A wall thinner than a cell is found, whether or not the field says how thin it is.** The
    /// mesher reads the field at corners, so a 1 mm wall lying between two of them leaves every
    /// corner outside it and every edge uncrossed — here the wall sits at z = 4 in a 64 mm box,
    /// where the forced levels put corners at multiples of 8. That is how a 2 mm sheet lattice
    /// came out as nothing at all from a box a few millimetres taller than one that meshed to
    /// 130 000 triangles. A field that declares its feature size is looked at closer by that.
    ///
    /// The silent half used to be missed, and that was written here as the behaviour every field
    /// that declares nothing gets -- until a plane-like blend of a revolve and a mirrored sweep
    /// tessellated to nought triangles (2026-11-11). A cell whose corners all read one side is
    /// now asked where the surface is, by a few Newton steps from its centre, and looked at
    /// closer where they land inside it, so a silent wall is found too.
    #[test]
    fn a_wall_thinner_than_a_cell_is_meshed_whether_or_not_the_field_declares_it() {
        let tol = MeshTolerance {
            chord_mm: 0.05,
            angle_deg: 10.0,
            max_edge_mm: 0.0,
            min_cell_mm: 0.25,
        };
        let box_of = (Point3::new(0.0, 0.0, 0.0), Point3::new(64.0, 64.0, 64.0));
        let spoken =
            mesh_field_adaptive(&Wall { at: 4.0, thickness: 1.0, silent: false }, box_of, &tol);
        assert!(
            spoken.triangles.len() > 100,
            "the wall should be meshed, got {} triangles",
            spoken.triangles.len()
        );
        // Both faces of it, where they actually are.
        let (lo, hi) = spoken
            .positions
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| {
                (lo.min(p.z), hi.max(p.z))
            });
        assert!(
            (lo - 3.5).abs() < 0.3 && (hi - 4.5).abs() < 0.3,
            "the meshed wall spans {lo:.2} to {hi:.2}, not 3.5 to 4.5"
        );

        let silent =
            mesh_field_adaptive(&Wall { at: 4.0, thickness: 1.0, silent: true }, box_of, &tol);
        assert!(
            silent.triangles.len() > 100,
            "without the declaration the walk from the centre still finds the wall: {} triangles",
            silent.triangles.len()
        );
    }

    /// A plate 2 mm thick with a hole 1.5 mm in radius through it, placed between the grid lines
    /// the forced depth lays down.
    struct HolePlate {
        declares: bool,
    }
    const HOLE_AT: (f64, f64) = (5.3, 9.7);
    impl HolePlate {
        fn hole(p: Point3<f64>) -> f64 {
            1.5 - (p.x - HOLE_AT.0).hypot(p.y - HOLE_AT.1)
        }
    }
    impl ScalarField for HolePlate {
        fn distance(&self, p: Point3<f64>) -> f64 {
            (p.z.abs() - 1.0).max(Self::hole(p))
        }
        fn detail_within(&self, lo: Point3<f64>, hi: Point3<f64>) -> Option<f64> {
            let centre = nalgebra::center(&lo, &hi);
            let reach = (hi - lo).norm() * 0.5;
            (self.declares && Self::hole(centre).abs() <= reach).then_some(1.5)
        }
    }

    /// **A hole between every edge is found where its radius is said, and lost where it is not**
    /// (backlog item 142). Every edge near the hole crosses the plate's flat faces and none crosses
    /// the hole, so a mesher reading crossings sees a flat face and stops; told the radius, it keeps
    /// dividing until a grid line has to pass through the circle. The silent plate is the control:
    /// it is what makes the first assertion about the declaration rather than about the grid.
    #[test]
    fn a_hole_between_every_edge_is_found_where_its_radius_is_declared() {
        let tol = MeshTolerance { chord_mm: 0.05, angle_deg: 20.0, max_edge_mm: 0.0, min_cell_mm: 0.25 };
        let bounds = (Point3::new(-32.0, -32.0, -32.0), Point3::new(32.0, 32.0, 32.0));
        let on_the_hole_wall = |mesh: &FieldMesh| {
            mesh.positions
                .iter()
                .filter(|p| p.z.abs() < 0.9 && (p.x - HOLE_AT.0).hypot(p.y - HOLE_AT.1) < 1.8)
                .count()
        };
        let declared = mesh_field_adaptive(&HolePlate { declares: true }, bounds, &tol);
        assert!(on_the_hole_wall(&declared) >= 8, "the hole's wall has {} vertices", on_the_hole_wall(&declared));
        let silent = mesh_field_adaptive(&HolePlate { declares: false }, bounds, &tol);
        assert_eq!(on_the_hole_wall(&silent), 0, "the control should miss the hole: the grid found it unasked");
    }

    /// A plate 120 by 60 by 10 with a hole of 4 mm radius through it at (45, -18): the bracket
    /// the reduce pass's tables are measured on, less its chamfers and three of its holes.
    struct Bracket;
    impl ScalarField for Bracket {
        fn distance(&self, p: Point3<f64>) -> f64 {
            let q = Vector3::new(p.x.abs() - 60.0, p.y.abs() - 30.0, p.z.abs() - 5.0);
            let plate = q.map(|v| v.max(0.0)).norm() + q.max().min(0.0);
            plate.max(4.0 - (p.x - 45.0).hypot(p.y + 18.0))
        }
    }

    /// **A wall that bulges through the face of a coarse cell is not joined to that cell's
    /// centre.** At Normal the hole's wall, at x = 49, stands 0.04 mm through the face of a cell
    /// 1.9 mm across whose corners are all in the plate. The cell has no crossing of its own and
    /// so no vertex but a stand-in; the finer cells in the hole have edges on that face that do
    /// cross, and their quads reached for the stand-in. Every vertex of the mesh was on the
    /// surface but those: 0.9 mm inside the plate, 28 chords.
    ///
    /// Held at the vertices and at the middle of every triangle, to two chords: the mesher's own
    /// vertices sit about one off where the wall curves.
    #[test]
    fn a_wall_bulging_through_the_face_of_a_coarse_cell_is_not_joined_to_its_centre() {
        let tol = fieldform_scene::MeshDetail::Normal.tolerance(120.0);
        let pad = tol.min_cell_mm;
        let bounds = (
            Point3::new(-60.0 - pad, -30.0 - pad, -5.0 - pad),
            Point3::new(60.0 + pad, 30.0 + pad, 5.0 + pad),
        );
        let mesh = mesh_field_adaptive(&Bracket, bounds, &tol);
        assert!(mesh.triangles.len() > 1000, "the bracket should mesh, not {}", mesh.triangles.len());
        let mut worst = (0.0f64, Point3::origin());
        let mut look = |p: Point3<f64>| {
            let off = Bracket.distance(p).abs();
            if off > worst.0 {
                worst = (off, p);
            }
        };
        mesh.positions.iter().for_each(|p| look(*p));
        for t in &mesh.triangles {
            let [a, b, c] = t.map(|v| mesh.positions[v as usize]);
            look(Point3::from((a.coords + b.coords + c.coords) / 3.0));
        }
        assert!(
            worst.0 <= 2.0 * tol.chord_mm,
            "the mesh stands {:.4} mm off the bracket at {:?}, {:.1} chords",
            worst.0,
            worst.1,
            worst.0 / tol.chord_mm
        );
    }

    /// A plate 2.54 mm thick with one standoff's boss on it, counterbored and drilled to a
    /// 118-degree point inside the plate: the first boss of the heatsink top the reference parts
    /// are measured on, in that part's own frame.
    struct DrilledBoss;
    impl ScalarField for DrilledBoss {
        fn distance(&self, p: Point3<f64>) -> f64 {
            let block = |lo: Vector3<f64>, hi: Vector3<f64>| {
                let q = (p.coords - (lo + hi) * 0.5).abs() - (hi - lo) * 0.5;
                q.map(|v| v.max(0.0)).norm() + q.max().min(0.0)
            };
            let (x, y) = (60.325, 6.35);
            let r = (p.x - x).hypot(p.y - y);
            // A cylinder about the boss's axis, between two heights.
            let rod = |radius: f64, z0: f64, z1: f64| {
                let q = Vector3::new(r - radius, (p.z - (z0 + z1) * 0.5).abs() - (z1 - z0) * 0.5, 0.0);
                Vector3::new(q.x.max(0.0), q.y.max(0.0), 0.0).norm() + q.x.max(q.y).min(0.0)
            };
            let plate = block(Vector3::new(0.0, 0.0, 0.0), Vector3::new(103.0, 70.0, 2.54));
            let boss = rod(4.8, 0.0, 9.5);
            let counterbore = rod(3.175, 5.715, 12.0);
            // The drill: its bore down to the point's apex, and the point a cone opening upward
            // from it at 59 degrees either side of the axis.
            let apex = 1.3954;
            let (sin, cos) = 59.0_f64.to_radians().sin_cos();
            let h = p.z - apex;
            let cone = if h * sin + r * cos < 0.0 { (r * r + h * h).sqrt() } else { r * cos - h * sin };
            let drill = rod(1.905, apex, 12.0).max(cone);
            plate.min(boss).max(-counterbore).max(-drill)
        }
    }

    /// **A drill point's tip inside a thin plate meshes manifold** (backlog item 148). Round the
    /// tip, finer cells have edges lying on a coarser leaf's face or edge whose own corners all
    /// read one side, and those edges cross: the leaf had no crossing there to say which of its
    /// sheets the quad belonged to, and sheet nought was taken. On the reference part that was 22
    /// edges with more than two triangles and 2 pinched vertices at Normal, with no cell at the
    /// floor ambiguous. Such a leaf is divided now ([`grazed_in_part`]). Measured when this was
    /// written, with the rule switched off: two overloaded edges at the tip on the first of the
    /// placements below. With it, none on any.
    #[test]
    fn a_drill_points_tip_inside_a_thin_plate_meshes_manifold() {
        let tol = fieldform_scene::MeshDetail::Normal.tolerance(103.0);
        let mut faults = Vec::new();
        for shift in [0.0, 0.37, 1.1] {
            let pad = tol.min_cell_mm + shift;
            let bounds = (Point3::new(-pad, -pad, -pad), Point3::new(103.0 + pad, 70.0 + pad, 9.5 + pad));
            let mesh = mesh_field_adaptive(&DrilledBoss, bounds, &tol);
            let j = crate::judge_mesh(&DrilledBoss, bounds, &mesh.positions, &mesh.triangles, tol.chord_mm);
            if j.overloaded_edges > 0 || j.pinched_vertices > 0 || j.open_edges > 0 {
                faults.push(format!(
                    "box grown {shift}: {} overloaded, {} pinched, {} open",
                    j.overloaded_edges, j.pinched_vertices, j.open_edges
                ));
            }
        }
        assert!(faults.is_empty(), "{}", faults.join("; "));
    }

    /// A wall that winds through a ball: thin, curved everywhere, and through a great many cells
    /// between their corners, which is what gives a balance the most to do.
    struct Winding;
    impl ScalarField for Winding {
        fn distance(&self, p: Point3<f64>) -> f64 {
            let k = std::f64::consts::TAU / 6.0;
            let (x, y, z) = (p.x * k, p.y * k, p.z * k);
            let wall = (x.sin() * y.cos() + y.sin() * z.cos() + z.sin() * x.cos()).abs() - 0.3;
            (wall / (k * 1.8)).max(p.coords.norm() - 9.0)
        }
        fn normalization(&self) -> crate::Normalization {
            crate::Normalization::LowerBound
        }
    }

    /// **A balance that looks only where it divided leaves the tree that walking the whole of it
    /// every round leaves.** Each round used to walk every leaf to find what the round before
    /// had put out of step; now a round looks only at the parts of the tree with a division
    /// beside them. That is the same tree only if nothing that wants dividing is ever outside
    /// what is looked at -- which is an argument, and this is the measurement: the same four
    /// bodies meshed both ways, to the bit. The bracket and the winding wall are the two with
    /// leaves that a crossing reaches for, so that rule is under the same test.
    #[test]
    fn a_balance_that_looks_only_where_it_divided_leaves_the_tree_walking_everything_leaves() {
        use std::sync::atomic::Ordering;
        let normal = fieldform_scene::MeshDetail::Normal.tolerance(120.0);
        let fine = MeshTolerance { chord_mm: 0.03, angle_deg: 15.0, max_edge_mm: 0.0, min_cell_mm: 0.2 };
        let cube = |r: f64| (Point3::new(-r, -r, -r), Point3::new(r, r, r));
        let pad = normal.min_cell_mm;
        type Body<'a> =
            (&'a str, &'a (dyn ScalarField + Sync), (Point3<f64>, Point3<f64>), &'a MeshTolerance);
        let bodies: [Body; 4] = [
            (
                "a bracket",
                &Bracket,
                (
                    Point3::new(-60.0 - pad, -30.0 - pad, -5.0 - pad),
                    Point3::new(60.0 + pad, 30.0 + pad, 5.0 + pad),
                ),
                &normal,
            ),
            ("a winding wall", &Winding, cube(9.6), &fine),
            ("a plate with a hole", &HolePlate { declares: true }, cube(32.0), &fine),
            ("a crease", &Crease, cube(7.3), &fine),
        ];
        let meshed = |everything: bool| -> Vec<FieldMesh> {
            WALK_EVERYTHING.store(everything, Ordering::Relaxed);
            let meshes = bodies
                .iter()
                .map(|(_, field, bounds, tol)| mesh_field_adaptive(*field, *bounds, tol))
                .collect();
            WALK_EVERYTHING.store(false, Ordering::Relaxed);
            meshes
        };
        let (looked, walked) = (meshed(false), meshed(true));
        for (((name, ..), looked), walked) in bodies.iter().zip(&looked).zip(&walked) {
            assert!(looked.triangles.len() > 500, "{name}: {} triangles is no mesh", looked.triangles.len());
            assert!(looked.triangles == walked.triangles, "{name}: the triangles differ");
            let bits = |m: &FieldMesh| -> Vec<[u64; 3]> {
                m.positions.iter().map(|p| [p.x.to_bits(), p.y.to_bits(), p.z.to_bits()]).collect()
            };
            assert!(bits(looked) == bits(walked), "{name}: a vertex is somewhere else");
        }
    }

    struct Flat;
    impl ScalarField for Flat {
        fn distance(&self, p: Point3<f64>) -> f64 {
            p.z
        }
        fn normal(&self, _p: Point3<f64>) -> Option<Vector3<f64>> {
            Some(Vector3::z())
        }
    }

    /// Two half-spaces at a right angle: a crease along the whole of Y, and no sag anywhere.
    struct Crease;
    impl ScalarField for Crease {
        fn distance(&self, p: Point3<f64>) -> f64 {
            p.x.max(p.z)
        }
        fn normalization(&self) -> crate::Normalization {
            crate::Normalization::LowerBound
        }
    }

    struct Sphere {
        radius: f64,
    }
    impl ScalarField for Sphere {
        fn distance(&self, p: Point3<f64>) -> f64 {
            p.coords.norm() - self.radius
        }
        fn normal(&self, p: Point3<f64>) -> Option<Vector3<f64>> {
            p.coords.try_normalize(1e-12)
        }
    }

    fn box_of(half: f64) -> (Point3<f64>, Point3<f64>) {
        (
            Point3::new(-half, -half, -half),
            Point3::new(half, half, half),
        )
    }

    fn edge_uses(mesh: &FieldMesh) -> std::collections::HashMap<(u32, u32), usize> {
        let mut uses = std::collections::HashMap::new();
        for t in &mesh.triangles {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                *uses.entry((a.min(b), a.max(b))).or_insert(0) += 1;
            }
        }
        uses
    }

    /// A flat surface stops at the forced depth, because nothing about it asks for more.
    #[test]
    fn a_flat_surface_costs_only_the_cells_it_is_forced_to_take() {
        let tol = MeshTolerance {
            chord_mm: 0.01,
            angle_deg: 15.0,
            max_edge_mm: 0.0,
            min_cell_mm: 0.001,
        };
        let (tree, _) = build(&Flat, box_of(10.0), &tol);
        let mut depths = Vec::new();
        tree.leaf_depths(&mut depths);
        assert!(!depths.is_empty(), "the plane should produce leaves");
        assert!(
            depths.iter().all(|d| *d == FORCED_DEPTH),
            "a plane should stop at the forced depth, deepest was {:?}",
            depths.iter().max()
        );
    }

    /// A crease is refined although it has no sag, which is why the angular test is its own test.
    #[test]
    fn a_crease_is_refined_although_it_has_no_sag() {
        let tol = MeshTolerance {
            chord_mm: 1.0,
            angle_deg: 15.0,
            max_edge_mm: 0.0,
            min_cell_mm: 0.2,
        };
        let (tree, root) = build(&Crease, box_of(10.0), &tol);
        let mut depths = Vec::new();
        tree.leaf_depths(&mut depths);
        let deepest = *depths.iter().max().expect("leaves");
        assert!(
            deepest > FORCED_DEPTH,
            "the crease should drive refinement past the forced depth, stopped at {deepest}"
        );
        let finest = root.size / (1u32 << deepest) as f64;
        assert!(
            finest >= tol.min_cell_mm * 0.5,
            "refined past the floor: {finest} mm against a {} mm floor",
            tol.min_cell_mm
        );
    }

    /// Tightening the angular tolerance buys more cells, and loosening it buys fewer.
    #[test]
    fn a_tighter_angle_costs_more_cells_and_a_looser_one_costs_fewer() {
        let at = |angle_deg: f64| {
            let tol = MeshTolerance {
                chord_mm: 1.0,
                angle_deg,
                max_edge_mm: 0.0,
                min_cell_mm: 0.05,
            };
            build(&Crease, box_of(10.0), &tol).0.surface_leaves()
        };
        let (loose, tight) = (at(60.0), at(5.0));
        assert!(
            tight > loose,
            "5 degrees gave {tight} leaves and 60 degrees gave {loose}"
        );
    }

    /// A capped edge length subdivides a plane that both other tests are happy with.
    #[test]
    fn a_maximum_edge_length_subdivides_a_surface_nothing_else_would() {
        let base = MeshTolerance {
            chord_mm: 1.0,
            angle_deg: 45.0,
            max_edge_mm: 0.0,
            min_cell_mm: 0.05,
        };
        let uncapped = build(&Flat, box_of(10.0), &base).0.surface_leaves();
        let capped = build(
            &Flat,
            box_of(10.0),
            &MeshTolerance {
                max_edge_mm: 0.5,
                ..base
            },
        )
        .0
        .surface_leaves();
        assert!(
            capped > uncapped,
            "capping the edge should cost cells: {capped} against {uncapped}"
        );
    }

    /// A cell holding two sheets reports two, and one holding one reports one.
    ///
    /// The partition the manifold fix rests on. A single vertex per cell is sound while the
    /// surface inside it is one sheet; where two pass through, one vertex makes every edge
    /// around it join both, and an export reports edges belonging to more triangles than a
    /// surface allows. Splitting by the connectivity of the inside corners is what separates
    /// them — and it is the *same* connectivity `is_manifold` tests, used to divide rather than
    /// to refuse.
    #[test]
    fn a_cell_with_two_sheets_gives_each_its_own_vertex() {
        // One corner in: one sheet, and the three edges leaving that corner belong to it.
        let mut one = [false; 8];
        one[0] = true;
        let (of_edge, sheets) = sheets_of(&one);
        assert_eq!(sheets, 1);
        assert_eq!(of_edge.iter().filter(|s| **s != NO_SHEET).count(), 3);

        // Two corners sharing a face: still one sheet, now with four crossing edges.
        let mut face = [false; 8];
        face[0] = true;
        face[1] = true;
        let (of_edge, sheets) = sheets_of(&face);
        assert_eq!(sheets, 1);
        assert!(of_edge.iter().all(|s| *s == NO_SHEET || *s == 0));

        // Opposite corners, touching only at the cube's diagonal: two sheets, and the edges
        // divide between them rather than all reaching one vertex.
        let mut diagonal = [false; 8];
        diagonal[0] = true;
        diagonal[7] = true;
        let (of_edge, sheets) = sheets_of(&diagonal);
        assert_eq!(sheets, 2, "corners meeting at a diagonal are two sheets");
        assert_eq!(of_edge.iter().filter(|s| **s == 0).count(), 3);
        assert_eq!(of_edge.iter().filter(|s| **s == 1).count(), 3);

        // And nothing at all: no sheets, so `hermite` has nothing to solve.
        assert_eq!(sheets_of(&[false; 8]).1, 0);
        assert_eq!(sheets_of(&[true; 8]).1, 1);
    }

    /// Which of the twelve edges a corner names, checked against the table's own order.
    #[test]
    fn an_edge_at_a_corner_is_the_edge_that_corner_names() {
        for axis in 0..3 {
            let (u, v) = perpendicular(axis);
            for want_u in 0..2 {
                for want_v in 0..2 {
                    let e = edge_at_corner(axis, want_u, want_v);
                    let (a, b) = CELL_EDGES[e];
                    // It runs along `axis`: its ends differ in that bit and no other.
                    assert_eq!(a ^ b, 1 << axis, "edge {e} does not run along {axis}");
                    // And sits at the corner asked for, in the perpendicular directions.
                    assert_eq!((a >> u) & 1, want_u, "edge {e} is not at u={want_u}");
                    assert_eq!((a >> v) & 1, want_v, "edge {e} is not at v={want_v}");
                }
            }
        }
    }

    /// The ambiguous sign patterns are the ones with a diagonal, and only those.
    #[test]
    fn a_cell_is_manifold_exactly_when_each_side_is_face_connected() {
        // Nothing, everything, and one corner: all trivially one sheet.
        assert!(is_manifold([false; 8]));
        assert!(is_manifold([true; 8]));
        let mut one = [false; 8];
        one[0] = true;
        assert!(is_manifold(one));

        // Two corners sharing a face: still one sheet.
        let mut face = [false; 8];
        face[0] = true;
        face[1] = true;
        assert!(is_manifold(face));

        // Two corners meeting only at a cube diagonal: the ambiguous case, and the whole reason
        // this test exists. One vertex cannot stand for both sheets.
        let mut diagonal = [false; 8];
        diagonal[0] = true;
        diagonal[7] = true;
        assert!(!is_manifold(diagonal));

        // Two corners meeting only along a face diagonal: ambiguous for the same reason.
        let mut face_diagonal = [false; 8];
        face_diagonal[0] = true;
        face_diagonal[3] = true;
        assert!(!is_manifold(face_diagonal));
    }

    /// A sphere meshes to a closed surface: every edge belongs to exactly two triangles.
    ///
    /// The property the whole traversal exists for. Cells of different sizes meet all over a
    /// sphere — it is curved everywhere, so the tree is not uniform — and a join that did not
    /// account for that would leave cracks along every level change.
    #[test]
    fn an_adaptive_sphere_is_closed_and_manifold() {
        let mesh = mesh_field_adaptive(
            &Sphere { radius: 10.0 },
            box_of(16.0),
            &MeshTolerance {
                chord_mm: 0.05,
                angle_deg: 20.0,
                max_edge_mm: 0.0,
                min_cell_mm: 0.05,
            },
        );
        assert!(!mesh.triangles.is_empty(), "the sphere should mesh");

        let uses = edge_uses(&mesh);
        let torn = uses.values().filter(|n| **n == 1).count();
        let over = uses.values().filter(|n| **n > 2).count();
        assert_eq!(torn, 0, "{torn} edges belong to only one triangle");
        assert_eq!(over, 0, "{over} edges belong to more than two triangles");
    }

    /// And the vertices sit on the surface, so it is the right closed surface.
    #[test]
    fn an_adaptive_spheres_vertices_lie_on_the_sphere() {
        let radius = 10.0;
        let tol = MeshTolerance {
            chord_mm: 0.05,
            angle_deg: 20.0,
            max_edge_mm: 0.0,
            min_cell_mm: 0.05,
        };
        let mesh = mesh_field_adaptive(&Sphere { radius }, box_of(16.0), &tol);
        let worst = mesh
            .positions
            .iter()
            .map(|p| (p.coords.norm() - radius).abs())
            .fold(0.0f64, f64::max);
        assert!(
            worst < 0.2,
            "worst vertex sits {worst:.4} mm off a {radius} mm sphere"
        );
    }
}

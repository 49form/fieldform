// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! Signed distance to a closed triangle mesh — a cage's limit surface, or an imported one.
//!
//! One type, two ways in. The machinery here was written for a cage and turned out never to
//! have been about cages: it wants positions, triangles and a normal per vertex, and where
//! those came from is not its business. [`MeshField::from_cage`] tessellates a limit surface
//! into them; [`MeshField::from_mesh`] takes them from a file. The import note called this "the
//! wall" and estimated a new leaf; the leaf was already here behind a cage-shaped door.

use crate::bvh::Bvh;
use crate::BakeSide;
use fieldform_cage::{Cage, CageError};
use nalgebra::{Point3, Vector3};
use rayon::prelude::*;
use std::collections::HashMap;

/// Result of a closest-point query.
#[derive(Copy, Clone, Debug)]
pub struct ClosestPoint {
    /// The nearest point on the triangulated surface, millimetres.
    pub point: Point3<f64>,
    /// Signed distance: negative inside the surface, positive outside.
    pub signed_distance: f64,
    /// The limit surface's exact analytic normal at `point`, barycentric-interpolated from
    /// the triangle it landed on — not the triangle's own flat facet normal, and not derived
    /// by finite-differencing this field. See [`CageField`]'s docs for why that distinction
    /// is the point.
    pub normal: Vector3<f64>,
}

/// Which part of a triangle a closest point landed on. This matters for sign
/// determination: a point closest to an edge or vertex is equidistant from several
/// triangles, and picking any one of their face normals gives the wrong answer in concave
/// regions. The pseudonormal for the actual feature is what's provably correct.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum Feature {
    Face(usize),
    Edge(u32, u32),
    Vertex(u32),
}

/// Beyond this, two faces meeting at an edge are a *crease* and are shaded separately.
///
/// 30\u{b0} is the usual choice and it holds here for a reason worth writing down: the STEP
/// importer's angular deflection decides how far apart two adjacent facets on a curved face can
/// be, and the "normal" preset is 0.2 rad = 11.5\u{b0}, so neighbours differ by at most about
/// 23\u{b0} — under the threshold, so a tessellated cylinder stays smooth by construction. A
/// machined edge is 90\u{b0} and is nowhere near it.
///
/// The coarse preset is 0.5 rad = 28.6\u{b0}, where neighbours can exceed 30\u{b0} and a curved
/// face begins to shade as facets. That is honest rather than a failure: at that deflection the
/// facets are visible in the silhouette anyway, and shading them smooth would be painting over a
/// tessellation the user asked for.
const CREASE_ANGLE_DEG: f64 = 30.0;

/// A closed triangle mesh, as a signed distance field.
///
/// Closed is a requirement, not a preference: the sign comes from which side of the surface a
/// point is on, and an open mesh has no inside to be on the wrong side of.
///
/// The sign test is the angle-weighted pseudonormal of Bærentzen & Aanæs, which is what makes
/// it *provably* right rather than usually right. Picking the nearest triangle's own normal
/// fails wherever the closest point lands on an edge or a vertex — there it is equidistant from
/// several triangles, and in a concave region their normals disagree about the answer.
pub struct MeshField {
    positions: Vec<Point3<f64>>,
    triangles: Vec<[u32; 3]>,
    /// The best normal available at each vertex, and where it came from depends on the door
    /// used: [`MeshField::from_cage`] supplies the limit surface's *exact analytic* normals,
    /// which is why raising the tessellation level does not trade shading against position.
    /// [`MeshField::from_mesh`] has no analytic surface to ask, so it supplies the same
    /// angle-weighted average the sign test builds — the best a triangle soup can offer.
    shading_normals: Vec<Vector3<f64>>,
    /// One normal per triangle *corner*, when the mesh came from a file rather than a cage.
    ///
    /// Empty for a cage, whose `shading_normals` are the limit surface's own analytic normals
    /// and are genuinely per-vertex everywhere but on a crease — and a crease is a few edges of
    /// the cage, so its corners go in `crease_corners` instead of a full second set.
    ///
    /// Per corner rather than per vertex because a crease needs one vertex to carry a different
    /// normal for each face meeting there, which a per-vertex array cannot express. See
    /// [`MeshField::from_mesh`] for what goes in it.
    corner_normals: Vec<[Vector3<f64>; 3]>,
    /// A cage's per-corner normals, for only the triangles touching a creased edge: each side of
    /// the crease shades with its own normal right up to the crease, where a per-vertex normal
    /// would blend the two across a whole row of triangles. Empty on an uncreased cage.
    crease_corners: HashMap<u32, [Vector3<f64>; 3]>,
    /// The edges whose two triangles carry different normals at both ends: the creases, as
    /// tessellated. A point whose nearest place is on one reads the two sides' bisector; one
    /// on any other edge of a triangle with normals of its own reads that triangle's.
    crease_keys: std::collections::HashSet<(u32, u32)>,
    face_normals: Vec<Vector3<f64>>,
    /// Angle-weighted vertex pseudonormals (Bærentzen & Aanæs). The angle weighting is
    /// what makes the inside/outside test correct rather than merely usually-right.
    vertex_pseudonormals: Vec<Vector3<f64>>,
    /// Sum of the two adjacent faces' normals, keyed by the edge's ordered endpoints.
    edge_pseudonormals: HashMap<(u32, u32), Vector3<f64>>,
    /// Whether each vertex ends an edge whose faces fold by more than [`CREASE_ANGLE_DEG`]:
    /// what a bake asks to know that a closest point on a vertex is on a crease. See
    /// [`MeshField::closest_and_crease`].
    crease_vertices: Vec<bool>,
    /// Which side of the surface each triangle is in, as a number under [`BakeSide::COUNT`]: see
    /// [`MeshField::side_numbers`]. What a bake asks to know which of a cell's samples describe
    /// one face and which the face across a crease from it.
    sides: Vec<u8>,
    /// Spatial index over `triangles`, so a query does not scan all of them.
    bvh: Bvh,
}

impl std::fmt::Debug for MeshField {
    /// A summary, not the contents. An imported mesh can be millions of triangles, and a
    /// `Debug` that printed them would be unreadable in exactly the situation it is reached
    /// for — a failing assertion, in a terminal.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MeshField")
            .field("vertices", &self.positions.len())
            .field("triangles", &self.triangles.len())
            .finish()
    }
}

/// A cage's limit surface, as a field.
///
/// The same type as [`MeshField`], under the name the cage side of the codebase calls it. Not a
/// wrapper and not a copy: sampling a limit surface produces a closed triangle mesh, so there
/// was never a second thing here to be kept in step with the first.
pub type CageField = MeshField;

/// Why a triangle mesh could not become a field.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MeshError {
    /// No triangles at all.
    Empty,
    /// A triangle names a vertex the position list does not have.
    BadIndex(u32),
    /// An edge shared by other than exactly two triangles, so the mesh is not a closed
    /// surface and has no inside for a sign to refer to.
    NotClosed {
        /// The offending edge's two vertex indices.
        edge: (u32, u32),
        /// How many triangles use it: one is a tear, three or more is a fin.
        uses: usize,
    },
}

impl std::fmt::Display for MeshError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MeshError::Empty => write!(f, "the mesh has no triangles"),
            MeshError::BadIndex(v) => {
                write!(
                    f,
                    "a triangle refers to vertex {v}, which is not in the mesh"
                )
            }
            MeshError::NotClosed { edge, uses } => write!(
                f,
                "the mesh is not closed: the edge between vertices {} and {} is used by {uses} \
                 triangles rather than 2, so the mesh has no inside",
                edge.0, edge.1,
            ),
        }
    }
}

impl std::error::Error for MeshError {}

impl MeshField {
    /// Builds the field from a control cage: sample the limit surface on a uniform
    /// `2^levels`-resolution grid per face, welding shared edges and corners into one
    /// watertight mesh — see [`fieldform_subd::LimitSurface::tessellate`].
    ///
    /// Positions and normals both come from that one evaluation, so raising `levels` no
    /// longer trades position accuracy against shading smoothness: normals are exact
    /// regardless of level, and `levels` only controls how closely the *distance* field
    /// tracks the true surface between sample points.
    pub fn from_cage(cage: &Cage, levels: usize) -> Result<Self, CageError> {
        // The tessellation the self-intersection check reads too, built once for both when they
        // overlap (`shared_tessellation`): the check judges exactly the surface this field is
        // made from. Only the positions, normals and triangles are taken -- where on the surface
        // each triangle came from is a different question, asked by the conformal cell map
        // through `SurfaceMap`.
        let shared = crate::shared_tessellation(cage, levels);
        let (triangles, crease_corners) =
            weld_coincident(&shared.positions, &shared.normals, &shared.triangles, &shared.crease_corner_normals);
        let mut field = Self::from_triangles(shared.positions.clone(), shared.normals.clone(), triangles);
        field.crease_corners = crease_corners;
        field.crease_keys = field.crease_sides();
        field.sides = field.side_numbers();
        Ok(field)
    }

    /// Builds the field from an arbitrary closed triangle mesh — an import, rather than a cage.
    ///
    /// The door the import note said had to exist before a STEP, STL or triangulated OBJ importer
    /// had anywhere to put its result. A `Cage` refuses anything that is not closed, manifold
    /// and all-quad, which is right for scaffolding a limit surface and wrong for finished
    /// geometry that is only ever going to be referenced, cut against or blended with.
    ///
    /// **Closed is still required**, and checked rather than assumed. It is the one property
    /// the sign test cannot do without: an open mesh has no inside, so every "distance" it
    /// produced would carry a sign invented from whichever triangle happened to be nearest.
    /// Refusing is the honest answer, and it is the same refusal `Cage::from_faces` makes for
    /// the same underlying reason.
    ///
    /// Normals are the angle-weighted vertex averages the sign test already computes, since
    /// there is no analytic surface to ask for better ones.
    pub fn from_mesh(
        positions: Vec<Point3<f64>>,
        triangles: Vec<[u32; 3]>,
    ) -> Result<Self, MeshError> {
        if triangles.is_empty() {
            return Err(MeshError::Empty);
        }
        let limit = positions.len() as u32;
        for t in &triangles {
            for &v in t {
                if v >= limit {
                    return Err(MeshError::BadIndex(v));
                }
            }
        }

        // Every edge used by exactly two triangles is what closed and manifold means here, and
        // one pass counts both failures at once: a count of one is a hole, and three or more is
        // a seam where sheets meet and "inside" stops being a single region.
        //
        // Counted by sorting the edges, so every use of one lies in a run: a table from edge to
        // count was three million entries filed one at a time for a million triangles, where
        // the sort is shared out over every thread.
        let mut uses: Vec<(u32, u32)> =
            triangles.par_iter().flat_map_iter(|t| (0..3).map(move |k| edge_key(t[k], t[(k + 1) % 3]))).collect();
        uses.par_sort_unstable();
        // The lowest offending edge rather than whichever a table happens to yield first, so
        // the same bad file names the same edge every time it is opened. An error a user is
        // going to quote back has to be reproducible. The runs are in order, so it is the first.
        if let Some(run) = uses.chunk_by(|a, b| a == b).find(|run| run.len() != 2) {
            return Err(MeshError::NotClosed { edge: run[0], uses: run.len() });
        }
        drop(uses);

        // Placeholder normals: `from_triangles` computes the angle-weighted pseudonormals it
        // needs for the sign test anyway. They are the right answer for the *sign*, and they
        // were once used for shading too — which is the bug this replaces.
        let placeholder = vec![Vector3::zeros(); positions.len()];
        let mut field = Self::from_triangles(positions, placeholder, triangles);
        field.shading_normals = field.vertex_pseudonormals.clone();
        field.corner_normals = field.crease_corner_normals();
        field.crease_keys = field.crease_sides();
        field.sides = field.side_numbers();
        Ok(field)
    }

    /// The angle triangle `face` subtends at vertex `v`, or zero if it does not use it.
    ///
    /// The same weighting the vertex pseudonormals use, and for the same reason: it makes the
    /// result independent of how the neighbourhood happens to be triangulated, so a face split
    /// into two long slivers does not outvote one kept whole.
    fn corner_angle(&self, face: usize, v: u32) -> f64 {
        let t = &self.triangles[face];
        let Some(k) = t.iter().position(|&x| x == v) else {
            return 0.0;
        };
        let p = self.positions[v as usize];
        let e0 = (self.positions[t[(k + 1) % 3] as usize] - p).try_normalize(1e-12);
        let e1 = (self.positions[t[(k + 2) % 3] as usize] - p).try_normalize(1e-12);
        match (e0, e1) {
            (Some(e0), Some(e1)) => e0.dot(&e1).clamp(-1.0, 1.0).acos(),
            _ => 0.0,
        }
    }

    /// A shading normal per triangle corner, averaged only across neighbours that are not
    /// separated from it by a crease.
    ///
    /// **Why this is not the vertex pseudonormals.** Those average every face meeting a vertex,
    /// which is correct for the sign test and wrong for shading a machined part: at a box's
    /// corner the average of three perpendicular faces points diagonally, and since a box face
    /// is two triangles, barycentric interpolation carries that error across the entire face.
    /// Measured before this existed, on a 200 x 120 x 40 box: the normal on the flat +Z face
    /// swung from 0° at the centre to **45° at the edge** — a face with a gradient painted on
    /// it, which is what "always makes things look rounder than they actually are" describes.
    /// `fieldform-gpu/examples/baked_edge_rounding.rs` prints the table, and shows that raising
    /// the bake resolution does not touch it: the bake was faithfully reproducing a normal that
    /// was already wrong.
    ///
    /// **Why not simply the face normal.** That is flat shading, and it fixes the machined case
    /// by breaking the other one: a tessellated cylinder is a real curved surface approximated
    /// by facets, and flat-shading it shows every facet. Both complaints have been made about
    /// this viewport, a week apart.
    ///
    /// So: average across a neighbour only when the two faces differ by less than
    /// [`CREASE_ANGLE_DEG`]. A machined edge is 90° and stays sharp; a tessellated curve's
    /// facets are a few degrees apart and stay smooth.
    fn crease_corner_normals(&self) -> Vec<[Vector3<f64>; 3]> {
        // Triangles meeting each vertex, as one flat array with an index into it — a counting
        // sort rather than a `Vec` per vertex. An imported assembly is 100 000 triangles and
        // 50 000 vertices, and a `Vec<Vec<_>>` there is 50 000 separate allocations for a
        // structure read once and dropped.
        let vertex_count = self.positions.len();
        let mut starts = vec![0u32; vertex_count + 1];
        for t in &self.triangles {
            for &v in t {
                starts[v as usize + 1] += 1;
            }
        }
        for i in 0..vertex_count {
            starts[i + 1] += starts[i];
        }
        let mut filled = starts.clone();
        let mut incident = vec![0u32; self.triangles.len() * 3];
        for (i, t) in self.triangles.iter().enumerate() {
            for &v in t {
                incident[filled[v as usize] as usize] = i as u32;
                filled[v as usize] += 1;
            }
        }
        let at_vertex = |v: u32| -> &[u32] {
            &incident[starts[v as usize] as usize..starts[v as usize + 1] as usize]
        };

        let cos_crease = CREASE_ANGLE_DEG.to_radians().cos();
        // A triangle's three are its own business: each reads the faces round its corners and
        // writes nothing another reads, so they are worked out on every thread. Eighteen arc
        // cosines a triangle, which on one thread was most of what an imported mesh's field
        // took to build (`fieldform-field/examples/field_build_cost.rs`).
        self.triangles
            .par_iter()
            .enumerate()
            .map(|(i, t)| {
                let own = self.face_normals[i];
                let mut corners = [own; 3];
                for (k, &v) in t.iter().enumerate() {
                    let mut sum = Vector3::zeros();
                    for &j in at_vertex(v) {
                        let other = self.face_normals[j as usize];
                        // Weighted by the angle the face subtends at this vertex, the same
                        // weighting the pseudonormals use and for the same reason: it makes the
                        // result independent of how the neighbourhood happens to be
                        // triangulated.
                        if own.dot(&other) >= cos_crease {
                            sum += other * self.corner_angle(j as usize, v);
                        }
                    }
                    corners[k] = sum.try_normalize(1e-12).unwrap_or(own);
                }
                corners
            })
            .collect()
    }

    fn from_triangles(
        positions: Vec<Point3<f64>>,
        shading_normals: Vec<Vector3<f64>>,
        triangles: Vec<[u32; 3]>,
    ) -> Self {
        let face_normals: Vec<Vector3<f64>> = triangles
            .par_iter()
            .map(|t| {
                let a = positions[t[0] as usize];
                let b = positions[t[1] as usize];
                let c = positions[t[2] as usize];
                // Guarded, where a cage's own tessellation never needed it: a sliver
                // triangle is normal in an imported mesh and its cross product is zero, and
                // an unguarded normalize turns that into NaN that spreads through every
                // pseudonormal touching it. A degenerate face subtends no angle and so
                // contributes nothing, which is also the geometrically right answer.
                (b - a)
                    .cross(&(c - a))
                    .try_normalize(1e-12)
                    .unwrap_or_else(Vector3::zeros)
            })
            .collect();

        // **What each corner adds to its vertex, worked out on every thread; the adding, in the
        // triangles' own order on one.** The weight is two directions made unit and an arc
        // cosine a corner, three million of them for a million triangles, and no corner's
        // depends on another's. The sums are another matter: a sum of floats is the order it
        // was taken in, so they are taken in the order they always were and come to the same
        // bits (`a_field_built_on_one_thread_is_the_field_built_on_all`).
        let weighed: Vec<[Vector3<f64>; 3]> = triangles
            .par_iter()
            .zip(face_normals.par_iter())
            .map(|(t, n)| {
                std::array::from_fn(|k| {
                    let cur = t[k];
                    let prev = t[(k + 2) % 3];
                    let next = t[(k + 1) % 3];

                    // Weight each incident face normal by the angle it subtends at this
                    // vertex — the specific weighting that makes the resulting pseudonormal
                    // valid for inside/outside tests.
                    let p = positions[cur as usize];
                    let e0 = (positions[next as usize] - p).try_normalize(1e-12);
                    let e1 = (positions[prev as usize] - p).try_normalize(1e-12);
                    // A repeated vertex has no direction to subtend an angle between, so it
                    // weighs nothing rather than poisoning the sum.
                    let angle = match (e0, e1) {
                        (Some(e0), Some(e1)) => e0.dot(&e1).clamp(-1.0, 1.0).acos(),
                        _ => 0.0,
                    };
                    n * angle
                })
            })
            .collect();

        let mut vertex_pseudonormals = vec![Vector3::zeros(); positions.len()];
        // Room for every edge of a closed mesh at once, three to two triangles, so the table is
        // not grown and re-filed a dozen times on the way to a million and a half entries.
        let mut edge_pseudonormals: HashMap<(u32, u32), Vector3<f64>> =
            HashMap::with_capacity(triangles.len() * 3 / 2 + 1);

        for (i, t) in triangles.iter().enumerate() {
            let n = face_normals[i];
            for k in 0..3 {
                let cur = t[k];
                let next = t[(k + 1) % 3];
                vertex_pseudonormals[cur as usize] += weighed[i][k];

                // Edge pseudonormal: the sum of both adjacent faces' normals. Keyed
                // undirected so both triangles sharing the edge accumulate into one entry.
                let key = edge_key(cur, next);
                *edge_pseudonormals.entry(key).or_insert_with(Vector3::zeros) += n;
            }
        }

        for n in &mut vertex_pseudonormals {
            let len = n.norm();
            if len > 1e-12 {
                *n /= len;
            }
        }

        let mut crease_vertices = vec![false; positions.len()];
        for (&(a, b), sum) in &edge_pseudonormals {
            if folds_as_crease(sum) {
                crease_vertices[a as usize] = true;
                crease_vertices[b as usize] = true;
            }
        }

        let bvh = Bvh::build(&positions, &triangles);
        Self {
            positions,
            triangles,
            shading_normals,
            corner_normals: Vec::new(),
            crease_corners: HashMap::new(),
            crease_keys: std::collections::HashSet::new(),
            face_normals,
            vertex_pseudonormals,
            edge_pseudonormals,
            crease_vertices,
            sides: Vec::new(),
            bvh,
        }
    }

    /// Signed distance from `p` to the limit surface: negative inside, positive outside.
    ///
    /// **The distance and nothing else.** This went through [`Self::closest`], which also works
    /// out the shading normal at the nearest place: three map lookups, a set of barycentric
    /// weights and a normalising, for a number a distance reading drops. A mesh, a relaxation
    /// and a measurement ask for distances by the million and for a normal seldom, so the
    /// search is shared ([`Self::nearest`]) and the normal is left to who wants it.
    pub fn distance(&self, p: Point3<f64>) -> f64 {
        self.nearest(p).1
    }

    /// Closest point on the surface to `p`, with its signed distance.
    ///
    /// Searched through a bounding volume hierarchy rather than by scanning every triangle.
    /// That is what makes a finer triangulation affordable, and a finer triangulation is what
    /// makes composed surfaces shade smoothly — see [`crate::bvh`] for the measurements.
    pub fn closest(&self, p: Point3<f64>) -> ClosestPoint {
        self.closest_with_feature(p).0
    }

    /// [`Self::closest_and_crease`], and the number of the side the closest point is in: its
    /// triangle's, from [`Self::side_numbers`]. On a crease that is one of the sides meeting
    /// there, whichever the search found first, and a bake does not read it.
    pub fn closest_and_side(&self, p: Point3<f64>) -> (ClosestPoint, bool, u8) {
        let (closest, feature, triangle) = self.closest_with_feature(p);
        (closest, self.on_crease(feature), self.sides.get(triangle).copied().unwrap_or(0))
    }

    /// [`Self::closest`], and whether the shading normal there is the wrong plane for a bake:
    /// the closest point is an edge or a vertex that touches a crease -- an edge whose two faces
    /// fold by more than [`CREASE_ANGLE_DEG`], the same threshold that splits the shading, so a
    /// bake and the shading agree about what a crease is.
    ///
    /// **Touches, not only lies along.** A vertex on a crease shades with the bisector of its
    /// two sides, and an edge's shading normal is interpolated from its ends, so an edge running
    /// *off* the crease carries part of the bisector too. On the table leg's cap those edges
    /// tilted their samples' planes across the crease and bevelled it by up to 0.45 of a cell
    /// at a few places (`fieldform-gpu/examples/crease_bake_probe.rs`). A closest point on a
    /// *face* is never one: a face beside a crease shades with its own side's corner normals.
    ///
    /// **An import's edge is one only where it is a crease itself.** Every triangle of an import
    /// has corner normals of its own, so an edge running off a crease reads its own side's normal
    /// (`shading_normal`) and tilts nothing. And an import's triangles are long: a hole's wall is
    /// a strip of them from one rim to the other, so every edge of the wall touches a crease at
    /// both ends, and under the rule above every sample nearest one -- a quarter of those a
    /// millimetre behind the wall of a 6 mm hole, its whole depth -- was stored as a crease's and
    /// its cell read as planes where there was no fold to keep.
    pub fn closest_and_crease(&self, p: Point3<f64>) -> (ClosestPoint, bool) {
        let (closest, feature, _) = self.closest_with_feature(p);
        (closest, self.on_crease(feature))
    }

    fn on_crease(&self, feature: Feature) -> bool {
        match feature {
            Feature::Face(_) => false,
            Feature::Edge(a, b) if self.corner_normals.is_empty() => {
                self.crease_vertices[a as usize] || self.crease_vertices[b as usize]
            }
            Feature::Edge(a, b) => self.parts_sides(edge_key(a, b)),
            Feature::Vertex(v) => self.crease_vertices[v as usize],
        }
    }

    fn closest_with_feature(&self, p: Point3<f64>) -> (ClosestPoint, Feature, usize) {
        let (point, signed_distance, feature, triangle) = self.nearest(p);
        let normal = self.shading_normal(point, feature, triangle);
        (ClosestPoint { point, signed_distance, normal }, feature, triangle)
    }

    /// The nearest place on the surface to `p`, the signed distance to it, and which feature of
    /// which triangle it is on: the search every query shares.
    fn nearest(&self, p: Point3<f64>) -> (Point3<f64>, f64, Feature, usize) {
        let mut best_dist_sq = f64::INFINITY;
        let mut best_point = Point3::origin();
        let mut best_feature = Feature::Face(0);
        let mut best_triangle = 0usize;

        self.bvh.nearest(p, |i| {
            let i = i as usize;
            let t = &self.triangles[i];
            let a = self.positions[t[0] as usize];
            let b = self.positions[t[1] as usize];
            let c = self.positions[t[2] as usize];
            let (q, feature) = closest_point_on_triangle(p, a, b, c, i, t);
            let d_sq = (q - p).norm_squared();
            if d_sq < best_dist_sq {
                best_dist_sq = d_sq;
                best_point = q;
                best_feature = feature;
                best_triangle = i;
            }
            d_sq
        });

        let sign_normal = self.pseudonormal(best_feature);
        let offset = p - best_point;
        let sign = if offset.dot(&sign_normal) < 0.0 {
            -1.0
        } else {
            1.0
        };

        (best_point, sign * best_dist_sq.sqrt(), best_feature, best_triangle)
    }

    /// The pseudonormal used for the inside/outside sign test — a flat-facet or
    /// angle-weighted average over the triangulation, not the true surface normal. See
    /// [`Self::shading_normal`] for the one shading actually wants.
    fn pseudonormal(&self, feature: Feature) -> Vector3<f64> {
        match feature {
            Feature::Face(i) => self.face_normals[i],
            Feature::Vertex(v) => self.vertex_pseudonormals[v as usize],
            Feature::Edge(a, b) => self
                .edge_pseudonormals
                .get(&edge_key(a, b))
                .copied()
                .unwrap_or_else(Vector3::zeros),
        }
    }

    /// The limit surface's exact analytic normal at `point`, interpolated from
    /// `shading_normals` rather than from `face_normals`/the pseudonormals above — those
    /// exist only to get the *sign* right near edges and vertices, and using them for shading
    /// is exactly the flat-facet artifact `shading_normals` was built to avoid.
    ///
    /// **On an edge, the normals of the triangle it was found on, unless the edge is a crease.**
    /// A vertex on a crease carries the bisector of its two sides, which is the right answer
    /// on the crease and the wrong one anywhere off it: an edge running out from a crease
    /// interpolated from the bisector at one end, and every point whose nearest place was on
    /// such an edge shaded tilted toward the other side. Down the middle line of a table leg's
    /// creased end, where the tessellation's edges run square off the rim, that was 28 degrees
    /// a third of a metre from a rim whose side is flat. The triangle's own corners carry its
    /// side's normal at the crease, as its face already reads.
    fn shading_normal(&self, point: Point3<f64>, feature: Feature, triangle: usize) -> Vector3<f64> {
        let own_corners =
            self.corner_normals.get(triangle).or_else(|| self.crease_corners.get(&(triangle as u32))).is_some();
        match feature {
            Feature::Edge(a, b) if own_corners && !self.crease_keys.contains(&edge_key(a, b)) => {
                self.shading_normal(point, Feature::Face(triangle), triangle)
            }
            Feature::Vertex(v) => self.shading_normals[v as usize],
            Feature::Edge(a, b) => {
                let pa = self.positions[a as usize];
                let pb = self.positions[b as usize];
                let len_sq = (pb - pa).norm_squared();
                let t = if len_sq > 1e-18 {
                    ((point - pa).dot(&(pb - pa)) / len_sq).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let n = self.shading_normals[a as usize] * (1.0 - t)
                    + self.shading_normals[b as usize] * t;
                n.try_normalize(1e-12)
                    .unwrap_or(self.shading_normals[a as usize])
            }
            Feature::Face(i) => {
                let t = &self.triangles[i];
                let a = self.positions[t[0] as usize];
                let b = self.positions[t[1] as usize];
                let c = self.positions[t[2] as usize];
                let (u, v, w) = barycentric(point, a, b, c);
                // Per corner when the mesh carries them, which is the case that has creases to
                // keep. A cage has none and interpolates its own analytic normals instead.
                let (na, nb, nc) = match self.corner_normals.get(i).or_else(|| self.crease_corners.get(&(i as u32))) {
                    Some([na, nb, nc]) => (*na, *nb, *nc),
                    None => (
                        self.shading_normals[t[0] as usize],
                        self.shading_normals[t[1] as usize],
                        self.shading_normals[t[2] as usize],
                    ),
                };
                let n = na * u + nb * v + nc * w;
                n.try_normalize(1e-12).unwrap_or(self.face_normals[i])
            }
        }
    }

    /// Number of triangles in the sampled surface, for diagnostics.
    pub fn triangle_count(&self) -> usize {
        self.triangles.len()
    }
}

/// A tessellation's triangles with the samples that landed on one point made one vertex, and the
/// triangles that collapse with them dropped; the crease corners re-keyed to match.
///
/// **Why the sign test needs it.** The descent stops a few levels down beside an irregular
/// vertex and gives every sample still that close the vertex's exact limit position, so a block
/// of samples -- eight by eight at level 6 -- sits on one point under as many indices, and the
/// triangles between them have no area and no normal. On a smooth surface the triangles round
/// the block agree with the ones missing and nothing shows. Along a crease they do not: a rim
/// edge whose triangle on one side is one of those has only the other side's facet in its
/// pseudonormal, and where the two sides meet at more than a right angle every point off that
/// side of the corner reads as inside. A table leg's creased end cap drew surface in empty
/// space, tens of metres from the leg (`fieldform-field/examples/crease_cap_probe.rs`).
/// Welded, each such edge and the corner itself see their whole fan again.
///
/// The positions are bit-identical (all of them come from the same closed form), so the weld
/// is exact. A triangle whose corner moved onto another sample keeps the normals it shaded with
/// as crease corners, so welding changes the sign test and not the picture.
fn weld_coincident(
    positions: &[Point3<f64>],
    normals: &[Vector3<f64>],
    triangles: &[[u32; 3]],
    crease_corner_normals: &[(u32, [Vector3<f64>; 3])],
) -> (Vec<[u32; 3]>, HashMap<u32, [Vector3<f64>; 3]>) {
    // `+ 0.0` so a negative zero and a positive one are one point.
    let key = |p: &Point3<f64>| [(p.x + 0.0).to_bits(), (p.y + 0.0).to_bits(), (p.z + 0.0).to_bits()];
    let mut first: HashMap<[u64; 3], u32> = HashMap::with_capacity(positions.len());
    let canon: Vec<u32> = positions.iter().enumerate().map(|(i, p)| *first.entry(key(p)).or_insert(i as u32)).collect();
    let given: HashMap<u32, [Vector3<f64>; 3]> = crease_corner_normals.iter().copied().collect();
    if first.len() == positions.len() {
        return (triangles.to_vec(), given);
    }
    let mut kept = Vec::with_capacity(triangles.len());
    let mut corners = HashMap::new();
    for (i, t) in triangles.iter().enumerate() {
        let w = t.map(|v| canon[v as usize]);
        if w[0] == w[1] || w[1] == w[2] || w[0] == w[2] {
            continue;
        }
        let at = kept.len() as u32;
        if let Some(n) = given.get(&(i as u32)) {
            corners.insert(at, *n);
        } else if (0..3).any(|k| t[k] != w[k] && normals[t[k] as usize] != normals[w[k] as usize]) {
            corners.insert(at, t.map(|v| normals[v as usize]));
        }
        kept.push(w);
    }
    (kept, corners)
}

fn edge_key(a: u32, b: u32) -> (u32, u32) {
    if a < b { (a, b) } else { (b, a) }
}

impl MeshField {
    /// The edges whose two triangles carry different normals at both ends: the creases, as the
    /// per-corner normals have them -- a cage's crease corners, or an import's corner normals.
    /// An edge between two triangles with the same normals at its ends lies within one side.
    fn crease_sides(&self) -> std::collections::HashSet<(u32, u32)> {
        let corners: Vec<(u32, &[Vector3<f64>; 3])> = if self.corner_normals.is_empty() {
            self.crease_corners.iter().map(|(t, c)| (*t, c)).collect()
        } else {
            self.corner_normals.iter().enumerate().map(|(t, c)| (t as u32, c)).collect()
        };
        // **Every side of every edge, sorted by edge, so an edge's two lie together.** Which of
        // `corners` and which of its three, rather than the normals themselves: sixteen bytes a
        // side to sort where the normals are forty-eight. This was a table from each edge to a
        // list of its sides, a list allocated an edge, and for an import -- whose every triangle
        // has corner normals -- that was a million and more small lists made one at a time: most
        // of a second in a million triangles' field, on one thread
        // (`fieldform-field/examples/field_build_cost.rs`). The test below reads an edge's two
        // sides alike whichever comes first, so the order within a pair is no part of the answer.
        let mut sides: Vec<((u32, u32), u32, u8)> = corners
            .par_iter()
            .enumerate()
            .flat_map_iter(|(at, (t, _))| {
                let tri = self.triangles[*t as usize];
                (0..3u8).map(move |k| (edge_key(tri[k as usize], tri[(k as usize + 1) % 3]), at as u32, k))
            })
            .collect();
        sides.par_sort_unstable();
        // A triangle's side of one of its edges: the normals it gives the lesser end and the
        // greater.
        let side = |&(_, at, k): &((u32, u32), u32, u8)| {
            let (t, normals) = corners[at as usize];
            let tri = self.triangles[t as usize];
            let k = k as usize;
            let (i, j) = (tri[k], tri[(k + 1) % 3]);
            let (ni, nj) = (normals[k], normals[(k + 1) % 3]);
            if i < j { (ni, nj) } else { (nj, ni) }
        };
        let differ = |a: Vector3<f64>, b: Vector3<f64>| a.dot(&b) < 1.0 - 1e-9;
        sides
            .chunk_by(|a, b| a.0 == b.0)
            .filter_map(|edge| match edge {
                [one, other] => {
                    let (one, other) = (side(one), side(other));
                    (differ(one.0, other.0) && differ(one.1, other.1)).then_some(edge[0].0)
                }
                _ => None,
            })
            .collect()
    }
}

impl MeshField {
    /// Whether the two triangles of `edge` are in different sides of the surface: it is a crease
    /// as the corner normals have it ([`Self::crease_sides`]), or it folds by more than
    /// [`CREASE_ANGLE_DEG`], which is what a bake's crease is.
    fn parts_sides(&self, edge: (u32, u32)) -> bool {
        self.crease_keys.contains(&edge) || self.edge_pseudonormals.get(&edge).is_some_and(folds_as_crease)
    }

    /// A number for each triangle's side of the surface: the triangles reached from it without
    /// crossing a crease ([`Self::parts_sides`]) have the same one, and two sides that meet at a
    /// crease have different ones.
    ///
    /// **A number and not a name**, because a bake stores it in what room a normal's length
    /// leaves, which is [`BakeSide::COUNT`] values. So the sides are coloured like a map, each
    /// taking the lowest number none of its neighbours has; and none that a neighbour's
    /// neighbour has either, where one is left, since the two faces of a thin plate meet no
    /// crease between them and can still share a cell. A side with more neighbours than there are
    /// numbers shares one with a neighbour, and a cell holding both reads their crease blunt.
    fn side_numbers(&self) -> Vec<u8> {
        let count = self.triangles.len();
        let mut uses: Vec<((u32, u32), u32)> = self
            .triangles
            .par_iter()
            .enumerate()
            .flat_map_iter(|(i, t)| (0..3).map(move |k| (edge_key(t[k], t[(k + 1) % 3]), i as u32)))
            .collect();
        uses.par_sort_unstable();

        // The sides: triangles joined across every edge that parts none.
        fn root(parent: &mut [u32], mut i: u32) -> u32 {
            while parent[i as usize] != i {
                parent[i as usize] = parent[parent[i as usize] as usize];
                i = parent[i as usize];
            }
            i
        }
        let mut parent: Vec<u32> = (0..count as u32).collect();
        let mut parted: Vec<(u32, u32)> = Vec::new();
        for edge in uses.chunk_by(|a, b| a.0 == b.0) {
            let [one, other] = edge else { continue };
            if self.parts_sides(one.0) {
                parted.push((one.1, other.1));
            } else {
                let (a, b) = (root(&mut parent, one.1), root(&mut parent, other.1));
                if a != b {
                    parent[a.max(b) as usize] = a.min(b);
                }
            }
        }
        // Numbered in the order of their first triangles, so the same mesh is numbered the same
        // way every time it is opened.
        let mut index = vec![u32::MAX; count];
        let mut sides = 0u32;
        let of: Vec<u32> = (0..count as u32)
            .map(|i| {
                let r = root(&mut parent, i) as usize;
                if index[r] == u32::MAX {
                    index[r] = sides;
                    sides += 1;
                }
                index[r]
            })
            .collect();

        let mut meets: Vec<(u32, u32)> = parted
            .iter()
            .flat_map(|&(a, b)| {
                let (a, b) = (of[a as usize], of[b as usize]);
                [(a, b), (b, a)]
            })
            .filter(|(a, b)| a != b)
            .collect();
        meets.sort_unstable();
        meets.dedup();
        let mut starts = vec![0usize; sides as usize + 1];
        for &(a, _) in &meets {
            starts[a as usize + 1] += 1;
        }
        for i in 0..sides as usize {
            starts[i + 1] += starts[i];
        }
        let beside = |side: u32| meets[starts[side as usize]..starts[side as usize + 1]].iter().map(|m| m.1);

        const NONE: u8 = u8::MAX;
        let every = (1u32 << BakeSide::COUNT) - 1;
        let mut number = vec![NONE; sides as usize];
        for side in 0..sides {
            let (mut near, mut far) = (0u32, 0u32);
            for other in beside(side) {
                if number[other as usize] != NONE {
                    near |= 1 << number[other as usize];
                }
                for beyond in beside(other) {
                    if beyond != side && number[beyond as usize] != NONE {
                        far |= 1 << number[beyond as usize];
                    }
                }
            }
            let free = [!(near | far) & every, !near & every].into_iter().find(|free| *free != 0);
            number[side as usize] = free.map_or(0, |free| free.trailing_zeros() as u8);
        }
        of.into_iter().map(|side| number[side as usize]).collect()
    }
}

/// Whether an edge whose two face normals sum to `sum` folds by more than [`CREASE_ANGLE_DEG`].
///
/// Two unit normals an angle `θ` apart sum to a length of `2 cos(θ/2)`, so the edge
/// pseudonormal already holds the fold and nothing new need be stored per edge. A degenerate
/// face contributes a zero normal and makes its edges read as creases, which costs a bake one
/// sample read as a plane through that edge and nothing else.
fn folds_as_crease(sum: &Vector3<f64>) -> bool {
    sum.norm() < 2.0 * (CREASE_ANGLE_DEG.to_radians() * 0.5).cos()
}

/// Barycentric weights of `p` with respect to triangle `abc`. Assumes `p` already lies in the
/// triangle's plane (true of every point [`closest_point_on_triangle`] returns as a face hit).
#[inline]
fn barycentric(p: Point3<f64>, a: Point3<f64>, b: Point3<f64>, c: Point3<f64>) -> (f64, f64, f64) {
    let v0 = b - a;
    let v1 = c - a;
    let v2 = p - a;
    let d00 = v0.dot(&v0);
    let d01 = v0.dot(&v1);
    let d11 = v1.dot(&v1);
    let d20 = v2.dot(&v0);
    let d21 = v2.dot(&v1);
    let denom = d00 * d11 - d01 * d01;
    if denom.abs() < 1e-18 {
        return (1.0, 0.0, 0.0);
    }
    let v = (d11 * d20 - d01 * d21) / denom;
    let w = (d00 * d21 - d01 * d20) / denom;
    (1.0 - v - w, v, w)
}

/// Closest point on triangle `abc` to `p`, plus which feature of the triangle it landed on.
///
/// The standard Voronoi-region method (Ericson, *Real-Time Collision Detection*): check the
/// regions outside each vertex and edge in turn, and fall through to the face interior.
#[inline]
pub(crate) fn closest_point_on_triangle(
    p: Point3<f64>,
    a: Point3<f64>,
    b: Point3<f64>,
    c: Point3<f64>,
    tri_index: usize,
    tri: &[u32; 3],
) -> (Point3<f64>, Feature) {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;

    let d1 = ab.dot(&ap);
    let d2 = ac.dot(&ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, Feature::Vertex(tri[0]));
    }

    let bp = p - b;
    let d3 = ab.dot(&bp);
    let d4 = ac.dot(&bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, Feature::Vertex(tri[1]));
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (a + ab * v, Feature::Edge(tri[0], tri[1]));
    }

    let cp = p - c;
    let d5 = ab.dot(&cp);
    let d6 = ac.dot(&cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, Feature::Vertex(tri[2]));
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (a + ac * w, Feature::Edge(tri[0], tri[2]));
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (b + (c - b) * w, Feature::Edge(tri[1], tri[2]));
    }

    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    (a + ab * v + ac * w, Feature::Face(tri_index))
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    fn cube_field() -> CageField {
        CageField::from_cage(&Cage::cube(), 3).unwrap()
    }

    /// **Sharing the corners' weights out moves no sum.** Each vertex's pseudonormal is the one
    /// the single loop made, which weighed a corner and added it in the same breath: the same
    /// weights, added in the same order, to the bit.
    #[test]
    fn a_vertex_normal_summed_from_weights_worked_out_apart_is_the_one_loop_made() {
        let field = CageField::from_cage(&Cage::cube_of(1000.0), 4).unwrap();
        let mut expected = vec![Vector3::zeros(); field.positions.len()];
        for (i, t) in field.triangles.iter().enumerate() {
            let n = field.face_normals[i];
            for k in 0..3 {
                let (cur, prev, next) = (t[k], t[(k + 2) % 3], t[(k + 1) % 3]);
                let p = field.positions[cur as usize];
                let e0 = (field.positions[next as usize] - p).try_normalize(1e-12);
                let e1 = (field.positions[prev as usize] - p).try_normalize(1e-12);
                let angle = match (e0, e1) {
                    (Some(e0), Some(e1)) => e0.dot(&e1).clamp(-1.0, 1.0).acos(),
                    _ => 0.0,
                };
                expected[cur as usize] += n * angle;
            }
        }
        for n in &mut expected {
            let len = n.norm();
            if len > 1e-12 {
                *n /= len;
            }
        }
        let bits = |v: &Vector3<f64>| [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()];
        for (k, (made, loop_made)) in field.vertex_pseudonormals.iter().zip(&expected).enumerate() {
            assert_eq!(bits(made), bits(loop_made), "vertex {k}");
        }
    }

    /// **A field built on one thread is the field built on all of them**: its surface, its
    /// normals for shading and for the sign, every edge's, and the search tree's order.
    #[test]
    fn a_field_built_on_one_thread_is_the_field_built_on_all() {
        let cage = fieldform_subd::subdivide_n(&Cage::cube_of(1000.0), 2).unwrap();
        let alone = rayon::ThreadPoolBuilder::new().num_threads(1).build().expect("a pool of one");
        // Each let go before the next is made, so the second tessellates for itself and is not
        // handed the first's.
        let one = alone.install(|| CageField::from_cage(&cage, 4).unwrap());
        let (positions, triangles, shading, sign, edges, order) = (
            one.positions.clone(),
            one.triangles.clone(),
            one.shading_normals.clone(),
            one.vertex_pseudonormals.clone(),
            one.edge_pseudonormals.clone(),
            one.bvh.order().to_vec(),
        );
        drop(one);
        let all = CageField::from_cage(&cage, 4).unwrap();
        assert!(all.triangles.len() > 8192, "large enough that the tree's halves are shared out");
        assert_eq!(all.positions, positions);
        assert_eq!(all.triangles, triangles);
        assert_eq!(all.shading_normals, shading);
        assert_eq!(all.vertex_pseudonormals, sign);
        assert_eq!(all.edge_pseudonormals, edges);
        assert_eq!(all.bvh.order(), &order[..]);
    }

    /// Asked together, a cage's distance and normal are the two it gives when asked apart: the
    /// one search has to land where each of the two would have, on a face, an edge and a corner
    /// alike, inside and out.
    #[test]
    fn a_cage_answers_its_distance_and_normal_together_as_it_does_apart() {
        use crate::ScalarField;
        let field = CageField::from_cage(&Cage::cube_of(1000.0), 3).unwrap();
        for k in 0..600 {
            let p = Point3::new(
                ((k * 37) % 1600) as f64 - 800.0,
                ((k * 71) % 1600) as f64 - 800.0,
                ((k * 13) % 1600) as f64 - 800.0,
            );
            let (distance, normal) = ScalarField::distance_and_normal(&field, p);
            assert_eq!(distance, ScalarField::distance(&field, p), "the distance at {p:?}");
            assert_eq!(normal, ScalarField::normal(&field, p), "the normal at {p:?}");
        }
    }

    /// The hierarchy must not change any answer, on real cage geometry and including the
    /// inside/outside test — pruning that occasionally flipped a sign would read as a speck of
    /// inverted surface rather than as an obvious failure.
    ///
    /// The comparison is on the **signed distance**, not on which triangle won. Those are not
    /// the same requirement: a point equidistant from two triangles has no single right answer
    /// for *which*, and the two search orders legitimately disagree there (this test found
    /// exactly that at [200, 600, 200] when it demanded matching closest points). The signed
    /// distance is what the rest of the system consumes, and it is identical either way.
    #[test]
    fn bvh_queries_agree_with_a_full_scan_on_a_real_cage() {
        let field = CageField::from_cage(&Cage::cube_of(1000.0), 3).unwrap();

        let mut checked = 0;
        for k in 0..400 {
            let p = Point3::new(
                ((k * 37) % 1600) as f64 - 800.0,
                ((k * 71) % 1600) as f64 - 800.0,
                ((k * 13) % 1600) as f64 - 800.0,
            );

            // The same search, scanning every triangle in index order.
            let mut best_sq = f64::INFINITY;
            let mut best_point = Point3::origin();
            let mut best_feature = Feature::Face(0);
            for (i, t) in field.triangles.iter().enumerate() {
                let a = field.positions[t[0] as usize];
                let b = field.positions[t[1] as usize];
                let c = field.positions[t[2] as usize];
                let (q, feature) = closest_point_on_triangle(p, a, b, c, i, t);
                let d_sq = (q - p).norm_squared();
                if d_sq < best_sq {
                    best_sq = d_sq;
                    best_point = q;
                    best_feature = feature;
                }
            }
            let normal = field.pseudonormal(best_feature);
            let sign = if (p - best_point).dot(&normal) < 0.0 {
                -1.0
            } else {
                1.0
            };
            let expected = sign * best_sq.sqrt();

            let got = field.closest(p).signed_distance;
            assert!(
                (got - expected).abs() < 1e-9,
                "at {p:?}: hierarchy {got} vs full scan {expected}"
            );
            checked += 1;
        }
        assert_eq!(checked, 400);
    }

    #[test]
    fn origin_is_inside_and_surface_points_are_on_it() {
        let field = cube_field();

        // The centre of a closed surface must be inside, i.e. negative.
        let at_origin = field.distance(Point3::origin());
        assert!(
            at_origin < 0.0,
            "origin should be inside the surface, got {at_origin}"
        );

        // Every vertex of the sampled surface lies on it, so distance there is ~0.
        for &p in &field.positions {
            assert_relative_eq!(field.distance(p), 0.0, epsilon = 1e-4);
        }
    }

    #[test]
    fn distance_grows_linearly_moving_away_along_an_axis() {
        let field = cube_field();
        // Far outside along +X, the distance should track how far we've moved: adding 1.0
        // to the query's distance from the surface adds ~1.0 to the reported distance.
        let d1 = field.distance(Point3::new(2.0, 0.0, 0.0));
        let d2 = field.distance(Point3::new(3.0, 0.0, 0.0));
        assert!(d1 > 0.0 && d2 > 0.0, "points outside should be positive");
        assert_relative_eq!(d2 - d1, 1.0, epsilon = 1e-3);
    }

    #[test]
    fn sign_flips_exactly_once_crossing_the_surface() {
        // Walk a ray from deep inside to well outside; the sign must change exactly once.
        // More than one flip would mean the inside/outside test is unstable — the failure
        // mode a naive closest-face-normal test produces near edges and vertices.
        let field = cube_field();
        let mut flips = 0;
        let mut prev = field.distance(Point3::origin()).signum();
        for i in 1..=200 {
            let t = i as f64 / 200.0 * 2.0;
            let d = field.distance(Point3::new(t, t * 0.3, t * 0.7));
            let s = d.signum();
            if s != prev {
                flips += 1;
                prev = s;
            }
        }
        assert_eq!(flips, 1, "expected exactly one inside->outside transition");
    }

    #[test]
    fn cube_limit_surface_is_roughly_spherical() {
        // The whole premise: a cube cage's limit surface is a rounded, sphere-like form.
        // Measure it by how far the surface sits from the origin along several directions.
        let field = cube_field();
        let dirs = [
            Vector3::new(1.0, 0.0, 0.0),
            Vector3::new(0.0, 1.0, 0.0),
            Vector3::new(0.0, 0.0, 1.0),
            Vector3::new(1.0, 1.0, 1.0).normalize(),
            Vector3::new(1.0, 1.0, 0.0).normalize(),
        ];
        let radii: Vec<f64> = dirs
            .iter()
            .map(|d| {
                // distance(origin) is negative; the surface along `d` is that far out.
                let inside = -field.distance(Point3::origin());
                // Refine by walking out until the sign flips.
                let mut lo = 0.0f64;
                let mut hi = inside * 3.0 + 1.0;
                for _ in 0..40 {
                    let mid = (lo + hi) * 0.5;
                    if field.distance(Point3::from(d * mid)) < 0.0 {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                (lo + hi) * 0.5
            })
            .collect();

        let min = radii.iter().cloned().fold(f64::INFINITY, f64::min);
        let max = radii.iter().cloned().fold(0.0f64, f64::max);
        assert!(
            max / min < 1.2,
            "limit surface should be near-spherical; radii {radii:?}"
        );
        // And strictly inside the original cage, whose corners sit at radius sqrt(3)/2.
        assert!(max < 0.5 * 3.0f64.sqrt());
    }

    #[test]
    fn gradient_points_outward() {
        // Central differences on the field should give an outward-pointing normal; check
        // it roughly agrees with the radial direction on a near-spherical surface.
        let field = cube_field();
        let p = Point3::new(0.45, 0.1, 0.1);
        let h = 1e-3;
        let grad = Vector3::new(
            field.distance(p + Vector3::new(h, 0.0, 0.0))
                - field.distance(p - Vector3::new(h, 0.0, 0.0)),
            field.distance(p + Vector3::new(0.0, h, 0.0))
                - field.distance(p - Vector3::new(0.0, h, 0.0)),
            field.distance(p + Vector3::new(0.0, 0.0, h))
                - field.distance(p - Vector3::new(0.0, 0.0, h)),
        ) / (2.0 * h);

        assert_relative_eq!(grad.norm(), 1.0, epsilon = 0.1);
        assert!(
            grad.dot(&p.coords.normalize()) > 0.8,
            "gradient {grad:?} should point outward at {p:?}"
        );
    }

    use crate::ScalarField;

    /// A closed box as a triangle soup: eight corners, twelve triangles, outward winding.
    fn box_mesh(half: f64) -> (Vec<Point3<f64>>, Vec<[u32; 3]>) {
        let h = half;
        let positions = vec![
            Point3::new(-h, -h, -h),
            Point3::new(h, -h, -h),
            Point3::new(h, h, -h),
            Point3::new(-h, h, -h),
            Point3::new(-h, -h, h),
            Point3::new(h, -h, h),
            Point3::new(h, h, h),
            Point3::new(-h, h, h),
        ];
        let triangles = vec![
            [0, 2, 1],
            [0, 3, 2], // -Z
            [4, 5, 6],
            [4, 6, 7], // +Z
            [0, 1, 5],
            [0, 5, 4], // -Y
            [3, 7, 6],
            [3, 6, 2], // +Y
            [0, 4, 7],
            [0, 7, 3], // -X
            [1, 2, 6],
            [1, 6, 5], // +X
        ];
        (positions, triangles)
    }

    /// What a bake is told about a box: beyond an edge its closest point is on a crease and the
    /// direction it stores is the one *from the edge*, which a plane through the edge needs; over
    /// the middle of a face it is not, and it stores the face's own normal.
    #[test]
    fn a_box_edge_is_a_crease_and_the_bake_is_given_the_direction_from_it() {
        let (positions, triangles) = box_mesh(5.0);
        let mesh = MeshField::from_mesh(positions, triangles).expect("a closed box");

        let beyond_edge = Point3::new(7.0, 0.5, 6.0);
        let (closest, on_crease) = mesh.closest_and_crease(beyond_edge);
        assert!(on_crease, "the +X/+Z edge folds by 90°");
        assert_relative_eq!(closest.point, Point3::new(5.0, 0.5, 5.0), epsilon = 1e-9);
        let (value, normal, side) = mesh.bake_sample(beyond_edge);
        assert_eq!(side, BakeSide::Crease);
        assert_relative_eq!(value, 5f64.sqrt(), epsilon = 1e-9);
        assert_relative_eq!(normal.expect("a normal"), Vector3::new(2.0, 0.0, 1.0).normalize(), epsilon = 1e-9);

        let over_face = Point3::new(1.0, -1.5, 8.0);
        let (_, on_crease) = mesh.closest_and_crease(over_face);
        assert!(!on_crease, "the middle of a face is no crease");
        let (_, normal, side) = mesh.bake_sample(over_face);
        assert!(matches!(side, BakeSide::Face(_)));
        assert_relative_eq!(normal.expect("a normal"), Vector3::z(), epsilon = 1e-9);
    }

    /// A smooth cage tells a bake about no crease anywhere, so its bake is what it always was.
    #[test]
    fn an_uncreased_cage_reports_no_crease_to_a_bake() {
        let cage = Cage::cube_of(100.0);
        let field = MeshField::from_cage(&cage, 4).expect("a cube subdivides");
        for i in 0..400 {
            let a = i as f64 * 2.399_963_23;
            let dir = Vector3::new(a.cos(), a.sin(), (i as f64 * 0.37).sin()).normalize();
            for reach in [10.0, 40.0, 70.0] {
                let (_, _, side) = field.bake_sample(Point3::origin() + dir * reach);
                assert_eq!(side, BakeSide::Face(0), "a smooth limit surface has no fold of 30° anywhere");
            }
        }
    }

    /// A disc with a round hole through it about the Y axis, as an importer leaves one: flat
    /// faces top and bottom, and each wall a strip of long triangles from one rim to the other.
    fn ring_mesh(inner: f64, outer: f64, half: f64, segments: u32) -> (Vec<Point3<f64>>, Vec<[u32; 3]>) {
        let mut positions = Vec::new();
        for k in 0..segments {
            let (sin, cos) = (std::f64::consts::TAU * k as f64 / segments as f64).sin_cos();
            for (r, y) in [(inner, -half), (inner, half), (outer, -half), (outer, half)] {
                positions.push(Point3::new(r * cos, y, r * sin));
            }
        }
        let mut triangles = Vec::new();
        for k in 0..segments {
            let (a, b) = (4 * k, 4 * ((k + 1) % segments));
            // The top, the bottom, the outer wall and the hole's, each wound to face out of the solid.
            for [p, q, r, s] in [[a + 1, b + 1, b + 3, a + 3], [a, a + 2, b + 2, b], [a + 2, a + 3, b + 3, b + 2], [a, b, b + 1, a + 1]] {
                triangles.push([p, q, r]);
                triangles.push([p, r, s]);
            }
        }
        (positions, triangles)
    }

    /// **An import's wall is one side, and only its rims are creases.** Every edge of a hole's
    /// wall runs from the rim at one end of it to the rim at the other, so each touches a crease
    /// at both ends; told that such an edge was a crease, a bake read the whole wall as planes
    /// where it has no fold, and the rim of a 6 mm hole came back in shards
    /// (`fieldform-gpu/examples/mesh_rim_probe.rs`). And the wall is one side whichever of its
    /// thirty-two facets a point is nearest, and not the side the face above it is.
    #[test]
    fn a_holes_wall_is_one_side_and_only_its_rims_are_creases() {
        let (inner, half) = (3.0, 3.0);
        let (positions, triangles) = ring_mesh(inner, 10.0, half, 32);
        let ring = MeshField::from_mesh(positions, triangles).expect("a closed ring");
        let at = |r: f64, turn: f64, y: f64| {
            let (sin, cos) = (std::f64::consts::TAU * turn / 32.0).sin_cos();
            Point3::new(r * cos, y, r * sin)
        };

        // In the solid, level with a corner of the hole: the closest point is on the edge
        // between two of the wall's facets, which folds by eleven degrees and runs rim to rim.
        let (closest, on_crease, wall) = ring.closest_and_side(at(inner + 0.4, 5.0, 0.3));
        assert_relative_eq!(closest.signed_distance, -0.4, epsilon = 1e-9);
        assert!(!on_crease, "an edge of the wall touches both rims and is no crease itself");
        for k in 0..64 {
            let (_, on_crease, side) = ring.closest_and_side(at(inner - 0.5, k as f64 * 0.5, -2.0 + k as f64 / 16.0));
            assert!(!on_crease);
            assert_eq!(side, wall, "the wall is one side all the way round");
        }

        let (_, on_crease, top) = ring.closest_and_side(at(6.5, 3.3, half + 0.5));
        assert!(!on_crease);
        assert_ne!(top, wall, "the face above the hole is another side than its wall");
        let (_, on_crease, bottom) = ring.closest_and_side(at(6.5, 3.3, -half - 0.5));
        assert!(!on_crease);
        assert!(bottom != wall && bottom != top, "a side two creases away keeps a number of its own while there is one");

        // Above the top face and inside the hole, the closest point is the rim.
        let (_, on_crease, _) = ring.closest_and_side(at(inner - 0.4, 7.5, half + 0.4));
        assert!(on_crease, "the rim folds by 90°");
        assert_eq!(ring.bake_sample(at(inner - 0.4, 7.5, half + 0.4)).2, BakeSide::Crease);
        assert_eq!(ring.bake_sample(at(inner + 0.4, 5.0, 0.3)).2, BakeSide::Face(wall));
    }

    /// A box's six faces have six numbers: each meets four of the others at a crease and is two
    /// creases from the fifth, and there are eight numbers to give.
    #[test]
    fn the_faces_of_a_box_are_six_sides() {
        let (positions, triangles) = box_mesh(5.0);
        let mesh = MeshField::from_mesh(positions, triangles).expect("a closed box");
        let mut numbers: Vec<u8> = [Vector3::x(), -Vector3::x(), Vector3::y(), -Vector3::y(), Vector3::z(), -Vector3::z()]
            .iter()
            .map(|out| {
                let (_, on_crease, side) = mesh.closest_and_side(Point3::new(0.7, -1.1, 0.4) + out * 8.0);
                assert!(!on_crease);
                side
            })
            .collect();
        numbers.sort_unstable();
        numbers.dedup();
        assert_eq!(numbers.len(), 6);
        assert!(numbers.iter().all(|n| *n < BakeSide::COUNT));
    }

    /// The test that says the whole thing works: a mesh of a cube has to agree with the cube.
    ///
    /// It checks the sign and the distance together against a field whose answer is known
    /// exactly and computed a completely different way, which no amount of self-consistency
    /// could. Corners and edges are included deliberately — they are where the nearest point is
    /// equidistant from several triangles, and where a naive face-normal sign test is wrong.
    #[test]
    fn a_meshed_cube_agrees_with_the_analytic_one() {
        let (positions, triangles) = box_mesh(5.0);
        let mesh = MeshField::from_mesh(positions, triangles).expect("a closed box");
        let exact = crate::Cuboid::cube(Point3::origin(), 10.0);

        let mut worst = 0.0f64;
        for i in -9..=9 {
            for j in -9..=9 {
                for k in -9..=9 {
                    let p = Point3::new(i as f64 * 1.1, j as f64 * 1.1, k as f64 * 1.1);
                    let got = mesh.distance(p);
                    let want = exact.distance(p);
                    assert_eq!(
                        got < 0.0,
                        want < 0.0,
                        "sign disagrees at {p:?}: mesh {got}, cube {want}",
                    );
                    worst = worst.max((got - want).abs());
                }
            }
        }
        assert!(worst < 1e-9, "worst distance disagreement {worst}");
    }

    fn creased_cube(size: f64) -> Cage {
        let mut cube = Cage::cube_of(size);
        for (a, b) in cube.edges().collect::<Vec<_>>() {
            cube.set_creased(a, b, true);
        }
        cube
    }

    /// **Each side of a crease shades with its own normal right up to the crease**, and a point
    /// whose closest point is on the crease reads the bisector. Per-vertex normals alone would
    /// tilt the face's last row of triangles toward the other side, which is a crease drawn soft.
    #[test]
    fn a_creased_cage_shades_each_side_with_its_own_normal_up_to_the_crease() {
        let field = MeshField::from_cage(&creased_cube(10.0), 4).unwrap();
        for p in [Point3::new(4.97, 0.3, 5.2), Point3::new(4.999, -2.1, 5.01), Point3::new(-4.98, 4.98, 5.4)] {
            let n = field.closest(p).normal;
            assert!((n - Vector3::z()).norm() < 1e-9, "beside the crease at {p:?} the +Z face reads {n:?}");
        }
        let n = field.closest(Point3::new(5.5, 0.3, 5.5)).normal;
        assert!((n - Vector3::new(1.0, 0.0, 1.0).normalize()).norm() < 1e-9, "on the crease: {n:?}");
    }

    /// The contract holds over a creased cage: a true distance away from its creases, where the
    /// gradient turns by right.
    #[test]
    fn a_creased_cage_has_a_unit_gradient_away_from_its_creases() {
        let field = MeshField::from_cage(&creased_cube(10.0), 3).unwrap();
        let points: Vec<Point3<f64>> = box_probes()
            .into_iter()
            .filter(|p| {
                let d = [p.x.abs() - 5.0, p.y.abs() - 5.0, p.z.abs() - 5.0];
                let near = |a: f64, b: f64| (a - b).abs() < 0.05;
                !(near(d[0], d[1]) || near(d[1], d[2]) || near(d[0], d[2]))
            })
            .collect();
        assert!(points.len() > 200);
        let worst = crate::gradient_deviation(&field, &points, 1e-4);
        assert!(worst < 1e-6, "worst gradient deviation {worst}");
    }

    /// A creased cage's tessellation is one closed mesh: the per-side normals live per triangle
    /// corner and the welds are untouched, so nothing a crease does can open a seam.
    #[test]
    fn a_creased_cages_tessellation_is_closed() {
        let mut cage = fieldform_subd::subdivide_n(&Cage::cube_of(10.0), 1).unwrap();
        let ring = cage.face_vertices(fieldform_cage::FaceId::from_index(0));
        for k in 0..4 {
            cage.set_creased(ring[k], ring[(k + 1) % 4], true);
        }
        let far = cage.vertex_ids().last().unwrap();
        for n in cage.adjacent_vertices(far) {
            cage.set_creased(far, n, true);
        }
        let t = crate::shared_tessellation(&cage, 3);
        assert!(!t.crease_corner_normals.is_empty());
        MeshField::from_mesh(t.positions.clone(), t.triangles.clone()).expect("closed and manifold");
    }

    /// The owner's table-leg cage, in millimetres, as saved after the crease.
    fn table_leg() -> (Vec<Point3<f64>>, Vec<Vec<u32>>, Vec<(u32, u32)>) {
        let p = [
            [54000.0, 0.0, 7000.0], [18350.412368774418, 8947.632789611816, -6523.301124572754],
            [16629.104614257812, 8729.155540466309, -8779.63924407959], [54000.0, 0.0, -13000.0],
            [16629.104614257812, 11270.844459533691, -8779.63924407959], [54000.0, 20000.0, -13000.0],
            [18350.412368774418, 11052.367210388184, -6523.301124572754], [54000.0, 20000.0, 7000.0],
            [-74591.23992919922, 8682.605743408203, -16185.945510864258],
            [-73779.57153320312, 8677.207946777344, -22533.397674560547],
            [-73779.57153320312, 11322.792053222656, -22533.397674560547],
            [-74591.23992919922, 11317.394256591797, -16185.945510864258],
            [-89691.64276123047, 4225.790977478027, -6887.783050537109],
            [-85457.6416015625, 8463.43994140625, -21038.28811645508],
            [-85457.6416015625, 11536.56005859375, -21038.28811645508],
            [-89691.64276123047, 15774.209022521973, -6887.783050537109],
            [-92280.60150146484, 6844.611167907715, -42753.787994384766],
            [-92280.60150146484, 13155.389785766602, -42753.787994384766],
            [-91224.38049316406, 11000.0, -36988.948822021484], [-91224.38049316406, 9000.0, -36988.948822021484],
            [-100000.0, 0.0, 0.0], [-100000.0, 0.0, -20000.0], [-100000.0, 20000.0, -20000.0],
            [-100000.0, 20000.0, 0.0], [-100000.0, 0.0, -40000.0], [-100000.0, 0.0, -60000.0],
            [-100000.0, 20000.0, -60000.0], [-100000.0, 20000.0, -40000.0],
        ];
        let f: [[u32; 4]; 26] = [
            [0, 1, 2, 3], [3, 2, 4, 5], [5, 4, 6, 7], [7, 6, 1, 0], [1, 8, 9, 2], [2, 9, 10, 4],
            [4, 10, 11, 6], [6, 11, 8, 1], [8, 12, 13, 9], [10, 14, 15, 11], [11, 15, 12, 8],
            [9, 16, 17, 10], [10, 17, 18, 14], [14, 18, 19, 13], [13, 19, 16, 9], [12, 20, 21, 13],
            [13, 21, 22, 14], [14, 22, 23, 15], [15, 23, 20, 12], [19, 24, 25, 16], [16, 25, 26, 17],
            [17, 26, 27, 18], [18, 27, 24, 19], [7, 0, 3, 5], [20, 23, 22, 21], [24, 27, 26, 25],
        ];
        let creases = vec![(20, 21), (20, 23), (21, 22), (22, 23)];
        (p.iter().map(|q| Point3::new(q[0], q[1], q[2])).collect(), f.iter().map(|q| q.to_vec()).collect(), creases)
    }

    /// The table leg creased, and the same cage left smooth.
    fn creased_table_leg() -> (Cage, Cage, f64) {
        let (positions, faces, creases) = table_leg();
        let smooth = Cage::from_faces(positions.clone(), &faces).expect("the table leg is a cage");
        let mut mesh = smooth.mesh().clone();
        let pairs: Vec<_> = creases
            .iter()
            .map(|&(a, b)| (fieldform_cage::VertexId::from_index(a as usize), fieldform_cage::VertexId::from_index(b as usize)))
            .collect();
        mesh.apply_creases(&pairs).expect("every crease is an edge");
        let creased = Cage::try_from_mesh(mesh).map_err(|(_, e)| e).expect("still a cage");
        let (lo, hi) = positions.iter().fold(
            (Point3::from([f64::INFINITY; 3]), Point3::from([f64::NEG_INFINITY; 3])),
            |(lo, hi), p| (lo.inf(p), hi.sup(p)),
        );
        (smooth, creased, (hi - lo).norm())
    }

    /// **Creasing a cap changes the sign nowhere away from it.** The descent gives a block of
    /// samples an irregular vertex's limit position, and along the creased rim of a table leg's
    /// end cap the triangles collapsed there took the side face out of a rim edge's pseudonormal:
    /// points tens of metres off the cap's corners read as inside, and the viewport drew surface
    /// in empty space. Welded, no point far from both surfaces disagrees with the smooth cage.
    ///
    /// The control is the same creased field built unwelded, which must disagree somewhere far
    /// off, or this test could not see the fault it is here for.
    #[test]
    fn creasing_a_cap_changes_the_sign_nowhere_away_from_it() {
        let (smooth, creased, size) = creased_table_leg();
        let levels = 4;
        let fs = MeshField::from_cage(&smooth, levels).unwrap();
        let fc = MeshField::from_cage(&creased, levels).unwrap();
        let shared = crate::shared_tessellation(&creased, levels);
        let unwelded = MeshField::from_triangles(shared.positions.clone(), shared.normals.clone(), shared.triangles.clone());
        let (lo, hi) = shared.positions.iter().fold(
            (Point3::from([f64::INFINITY; 3]), Point3::from([f64::NEG_INFINITY; 3])),
            |(lo, hi), p| (lo.inf(p), hi.sup(p)),
        );
        let pad = 0.1 * size;
        let n = 32;
        let far_flips = |f: &MeshField| {
            let mut count = 0;
            for i in 0..n {
                for j in 0..n {
                    for k in 0..n {
                        let s = |a: f64, b: f64, t: usize| a - pad + (b - a + 2.0 * pad) * (t as f64 + 0.5) / n as f64;
                        let p = Point3::new(s(lo.x, hi.x, i), s(lo.y, hi.y, j), s(lo.z, hi.z, k));
                        let (a, b) = (fs.distance(p), f.distance(p));
                        if a.signum() != b.signum() && a.abs().min(b.abs()) > 0.02 * size {
                            count += 1;
                        }
                    }
                }
            }
            count
        };
        assert!(far_flips(&unwelded) > 0, "the control: unwelded, the creased rim reads inside far off its corners");
        assert_eq!(far_flips(&fc), 0, "welded, no sign far from both surfaces differs from the smooth cage's");
    }

    /// **Beside a crease the field shades with that side's normal on every feature, not only on
    /// faces.** Down the middle of the table leg's creased end the tessellation's edges run
    /// square off the rim, so a point there finds its nearest place on an edge whose rim end is
    /// a crease vertex, carrying the bisector of the two sides. Interpolated from it, the flat
    /// side beside the rim read 28 degrees off a third of a metre out; read from the triangle's
    /// own corners, it reads the side's normal all the way to the rim.
    #[test]
    fn beside_a_crease_every_feature_shades_with_its_own_sides_normal() {
        let (_, creased, _) = creased_table_leg();
        let field = MeshField::from_cage(&creased, 4).unwrap();
        // The side's surface `s` along from the rim at `y`, found straight down from above.
        let side_at = |y: f64, s: f64| {
            let x = -100_000.0 + s;
            let (mut out, mut inn) = (5_000.0, -5_000.0);
            for _ in 0..60 {
                let mid = 0.5 * (out + inn);
                if field.distance(Point3::new(x, y, mid)) <= 0.0 { inn = mid } else { out = mid }
            }
            Point3::new(x, y, inn)
        };
        let mut worst: f64 = 0.0;
        for k in 1..=30 {
            let s = 50.0 * k as f64;
            // The side's own normal on the middle line: the mean of two read inside triangles
            // either side of it, where the side turns alike each way.
            let side = (field.closest(side_at(9_850.0, s)).normal + field.closest(side_at(10_150.0, s)).normal).normalize();
            let n = field.closest(side_at(10_000.0, s)).normal;
            worst = worst.max(n.dot(&side).clamp(-1.0, 1.0).acos().to_degrees());
        }
        assert!(worst < 0.5, "the side beside the rim reads up to {worst} degrees off its own normal");
    }

    /// The weld leaves the field's mesh closed -- every edge two triangles -- and takes the
    /// collapsed triangles out rather than leaving them.
    #[test]
    fn a_welded_cage_field_is_closed_and_has_no_collapsed_triangles() {
        let (_, creased, _) = creased_table_leg();
        let field = MeshField::from_cage(&creased, 4).unwrap();
        let shared = crate::shared_tessellation(&creased, 4);
        assert!(field.triangles.len() < shared.triangles.len(), "some triangles collapsed and went");
        let mut uses: HashMap<(u32, u32), usize> = HashMap::new();
        for t in &field.triangles {
            assert!(t[0] != t[1] && t[1] != t[2] && t[0] != t[2], "no triangle names a vertex twice");
            for k in 0..3 {
                *uses.entry(edge_key(t[k], t[(k + 1) % 3])).or_insert(0) += 1;
            }
        }
        assert!(uses.values().all(|&c| c == 2), "every edge is used by two triangles");
        // Every crease corner the tessellation carried still names a triangle the field has.
        assert!(field.crease_corners.keys().all(|&i| (i as usize) < field.triangles.len()));
    }

    /// D8's standing requirement for any new field source. A box is flat-sided, so the
    /// gradient is unit everywhere except on the creases where it genuinely turns.
    #[test]
    fn a_mesh_field_has_a_unit_gradient_away_from_its_creases() {
        let (positions, triangles) = box_mesh(5.0);
        let mesh = MeshField::from_mesh(positions, triangles).expect("a closed box");
        let exact = crate::Cuboid::cube(Point3::origin(), 10.0);
        let points: Vec<Point3<f64>> = box_probes()
            .into_iter()
            .filter(|p| {
                // Off the diagonals inside and away from the edges outside, the same filter
                // the analytic cube's own gradient test uses and for the same reason.
                let d = [p.x.abs() - 5.0, p.y.abs() - 5.0, p.z.abs() - 5.0];
                let near = |a: f64, b: f64| (a - b).abs() < 0.05;
                !(near(d[0], d[1]) || near(d[1], d[2]) || near(d[0], d[2]))
            })
            .collect();
        assert!(points.len() > 200, "not enough probes survived the filter");
        let worst = crate::gradient_deviation(&mesh, &points, 1e-4);
        assert!(worst < 1e-6, "worst gradient deviation {worst}");
        let _ = exact;
    }

    fn box_probes() -> Vec<Point3<f64>> {
        let mut out = Vec::new();
        for i in -8..=8 {
            for j in -8..=8 {
                for k in -8..=8 {
                    out.push(Point3::new(i as f64 * 1.3, j as f64 * 1.7, k as f64 * 1.9));
                }
            }
        }
        out
    }

    /// The creases as they were found before the sides were sorted: a table from each edge to a
    /// list of its sides, filled a triangle at a time.
    fn creases_by_a_table_of_lists(field: &MeshField) -> std::collections::HashSet<(u32, u32)> {
        let corners: Vec<(u32, &[Vector3<f64>; 3])> = if field.corner_normals.is_empty() {
            field.crease_corners.iter().map(|(t, c)| (*t, c)).collect()
        } else {
            field.corner_normals.iter().enumerate().map(|(t, c)| (t as u32, c)).collect()
        };
        let mut sides: HashMap<(u32, u32), Vec<(Vector3<f64>, Vector3<f64>)>> = HashMap::new();
        for (t, corners) in corners {
            let tri = field.triangles[t as usize];
            for k in 0..3 {
                let (i, j) = (tri[k], tri[(k + 1) % 3]);
                let (ni, nj) = (corners[k], corners[(k + 1) % 3]);
                sides.entry(edge_key(i, j)).or_default().push(if i < j { (ni, nj) } else { (nj, ni) });
            }
        }
        let differ = |a: Vector3<f64>, b: Vector3<f64>| a.dot(&b) < 1.0 - 1e-9;
        sides
            .into_iter()
            .filter_map(|(key, two)| match two.as_slice() {
                [one, other] if differ(one.0, other.0) && differ(one.1, other.1) => Some(key),
                _ => None,
            })
            .collect()
    }

    /// **Sorting the sides finds the creases the table of lists found**: on an import with a
    /// crease along every edge of a box, on one that is a curved surface with none, and on
    /// cages creased round a face and where three creases meet.
    #[test]
    fn the_creases_found_by_sorting_are_the_ones_a_table_of_lists_found() {
        let (positions, triangles) = box_mesh(5.0);
        let boxed = MeshField::from_mesh(positions, triangles).expect("a closed box");
        assert!(!boxed.crease_keys.is_empty(), "a box has creases");
        let curved = fieldform_subd::LimitSurface::new(&Cage::cube_of(100.0)).tessellate(4);
        let curved = MeshField::from_mesh(curved.positions, curved.triangles).expect("closed");
        let cubed = MeshField::from_cage(&creased_cube(100.0), 4).expect("a creased cube bakes");
        assert!(!cubed.crease_keys.is_empty(), "a creased cube has creases");
        let (leg, _, _) = creased_table_leg();
        let leg = MeshField::from_cage(&leg, 3).expect("the leg bakes");
        for (name, field) in [("a box", &boxed), ("a curved import", &curved), ("a creased cube", &cubed), ("a leg", &leg)] {
            assert_eq!(field.crease_keys, creases_by_a_table_of_lists(field), "{name}");
        }
    }

    /// **And the edge an open or a seamed mesh is refused for is the one a count in a table
    /// named**: the lowest that is not used twice, with how often it is used.
    #[test]
    fn a_mesh_refused_names_the_lowest_edge_not_used_twice_and_its_uses() {
        let (positions, closed) = box_mesh(5.0);
        let mut holed = closed.clone();
        holed.pop();
        let mut finned = closed.clone();
        finned.push([0, 1, 2]);
        finned.push([0, 2, 1]);
        finned.push([2, 1, 0]);
        for triangles in [holed, finned] {
            let mut uses: HashMap<(u32, u32), usize> = HashMap::new();
            for t in &triangles {
                for k in 0..3 {
                    *uses.entry(edge_key(t[k], t[(k + 1) % 3])).or_insert(0) += 1;
                }
            }
            let (&edge, &count) =
                uses.iter().filter(|&(_, &c)| c != 2).min_by_key(|(e, _)| **e).expect("an edge not used twice");
            match MeshField::from_mesh(positions.clone(), triangles) {
                Err(MeshError::NotClosed { edge: named, uses: counted }) => {
                    assert_eq!((named, counted), (edge, count));
                }
                other => panic!("refused as not closed, not {:?}", other.err()),
            }
        }
    }

    /// An open mesh is refused rather than answered, because the sign it would produce is
    /// invented. This is the whole reason `from_mesh` returns a `Result`.
    #[test]
    fn an_open_mesh_is_refused_rather_than_given_an_inside() {
        let (positions, mut triangles) = box_mesh(5.0);
        triangles.pop();
        let err = MeshField::from_mesh(positions, triangles).expect_err("a box with a hole");
        assert!(matches!(err, MeshError::NotClosed { .. }), "got {err:?}");
        // And the message has to name the problem rather than the symptom.
        assert!(err.to_string().contains("not closed"), "{err}");
    }

    /// A fin welded to a closed box has no single inside either, and the same one pass catches
    /// it: the shared edge is now used three times and the fin's own two edges once each.
    ///
    /// Asserted as the *kind* of failure rather than a particular edge, because a fin creates
    /// several at once and which one is reported is a detail. That it is reported
    /// deterministically is not a detail, and is checked below.
    #[test]
    fn a_non_manifold_seam_is_refused_too() {
        let (mut positions, mut triangles) = box_mesh(5.0);
        positions.push(Point3::new(0.0, 0.0, 20.0));
        triangles.push([0, 1, 8]);
        let err =
            MeshField::from_mesh(positions.clone(), triangles.clone()).expect_err("a fin on a box");
        assert!(matches!(err, MeshError::NotClosed { .. }), "got {err:?}");

        // The same file has to name the same edge every time, or a user cannot report it.
        for _ in 0..8 {
            let again = MeshField::from_mesh(positions.clone(), triangles.clone())
                .expect_err("still a fin");
            assert_eq!(again, err, "the reported edge moved between runs");
        }
    }

    #[test]
    fn a_mesh_with_no_triangles_or_a_bad_index_is_refused() {
        assert!(matches!(
            MeshField::from_mesh(Vec::new(), Vec::new()).err(),
            Some(MeshError::Empty),
        ));
        let (positions, _) = box_mesh(1.0);
        assert!(matches!(
            MeshField::from_mesh(positions, vec![[0, 1, 99]]).err(),
            Some(MeshError::BadIndex(99)),
        ));
    }

    /// A flat face on an imported mesh shades flat, and a gentle one still shades smooth.
    ///
    /// Both halves matter and they pull against each other. `from_mesh` used to hand shading
    /// the angle-weighted vertex pseudonormals — right for the sign test, wrong for a machined
    /// part: at a box's corner they average three perpendicular faces and point diagonally, and
    /// a box face is two triangles, so barycentric interpolation carried that across the whole
    /// face. It measured **45°** of tilt on a face whose true normal is constant.
    ///
    /// Flat shading would fix that and break the other case, which is why there is a crease
    /// angle rather than a switch: a tessellated cylinder is a genuinely curved surface and
    /// must not come out faceted. Both complaints have been made about this viewport.
    #[test]
    fn a_flat_face_shades_flat_and_a_tessellated_curve_still_shades_smooth() {
        // A box: every edge is 90 degrees, so every corner is a crease.
        let boxed = creased_box([40.0, 24.0, 8.0]);
        for i in 0..9 {
            let y = 12.0 * i as f64 / 10.0;
            let n = boxed
                .normal(Point3::new(0.0, y, 4.0))
                .expect("a mesh carries normals");
            let tilt = n.dot(&Vector3::z()).clamp(-1.0, 1.0).acos().to_degrees();
            assert!(
                tilt < 1e-6,
                "the flat face tilted {tilt} degrees at y = {y}"
            );
        }

        // A cylinder tessellated at 64 sides: neighbours are 5.6 degrees apart, well inside the
        // crease angle, so the barrel must still interpolate rather than facet.
        let tube = tessellated_cylinder(20.0, 40.0, 64);
        let mut worst_step: f64 = 0.0;
        let mut previous: Option<Vector3<f64>> = None;
        for i in 0..64 {
            let a = std::f64::consts::TAU * i as f64 / 64.0;
            let p = Point3::new(20.0 * a.cos(), 20.0 * a.sin(), 0.0);
            let n = tube.normal(p).expect("a mesh carries normals");
            if let Some(prev) = previous {
                worst_step = worst_step.max(prev.dot(&n).clamp(-1.0, 1.0).acos().to_degrees());
            }
            previous = Some(n);
        }
        // A faceted barrel jumps by a whole facet between one facet and the next; a smooth one
        // turns by that much continuously, so consecutive samples never step further than the
        // sampling itself.
        assert!(
            worst_step < 8.0,
            "the barrel stepped {worst_step} degrees between samples, which is faceting",
        );
    }

    /// A cage keeps its own analytic normals, which the crease rule must not touch.
    ///
    /// The two doors into `MeshField` want opposite things: a subdivision surface is smooth
    /// everywhere and has no creases to preserve, so applying the mesh rule to it would replace
    /// exact normals with an average of facet normals — undoing the accuracy the limit surface
    /// was evaluated for.
    #[test]
    fn a_cage_keeps_its_analytic_normals_rather_than_creased_ones() {
        let cage = fieldform_cage::Cage::cube_of(40.0);
        let field = MeshField::from_cage(&cage, 4).expect("the cage builds");
        assert!(
            field.corner_normals.is_empty(),
            "a cage has no creases and must not carry corner normals",
        );
    }

    fn creased_box(size: [f64; 3]) -> MeshField {
        let h = Vector3::new(size[0], size[1], size[2]) * 0.5;
        let corners: Vec<Point3<f64>> = [
            (-1.0, -1.0, -1.0),
            (1.0, -1.0, -1.0),
            (1.0, 1.0, -1.0),
            (-1.0, 1.0, -1.0),
            (-1.0, -1.0, 1.0),
            (1.0, -1.0, 1.0),
            (1.0, 1.0, 1.0),
            (-1.0, 1.0, 1.0),
        ]
        .iter()
        .map(|(x, y, z)| Point3::new(x * h.x, y * h.y, z * h.z))
        .collect();
        let faces: [[usize; 4]; 6] = [
            [0, 3, 2, 1],
            [4, 5, 6, 7],
            [0, 1, 5, 4],
            [3, 7, 6, 2],
            [0, 4, 7, 3],
            [1, 2, 6, 5],
        ];
        let mut triangles = Vec::new();
        for [a, b, c, d] in faces {
            triangles.push([a as u32, b as u32, c as u32]);
            triangles.push([a as u32, c as u32, d as u32]);
        }
        MeshField::from_mesh(corners, triangles).expect("a closed box")
    }

    /// A closed cylinder as triangles, which is what a curved CAD face arrives as.
    fn tessellated_cylinder(radius: f64, height: f64, sides: usize) -> MeshField {
        let h = height * 0.5;
        let mut positions = vec![Point3::new(0.0, 0.0, -h), Point3::new(0.0, 0.0, h)];
        for i in 0..sides {
            let a = std::f64::consts::TAU * i as f64 / sides as f64;
            positions.push(Point3::new(radius * a.cos(), radius * a.sin(), -h));
            positions.push(Point3::new(radius * a.cos(), radius * a.sin(), h));
        }
        let lo = |i: usize| (2 + 2 * (i % sides)) as u32;
        let hi = |i: usize| (3 + 2 * (i % sides)) as u32;
        let mut triangles = Vec::new();
        for i in 0..sides {
            triangles.push([lo(i), lo(i + 1), hi(i + 1)]);
            triangles.push([lo(i), hi(i + 1), hi(i)]);
            triangles.push([0, lo(i + 1), lo(i)]);
            triangles.push([1, hi(i), hi(i + 1)]);
        }
        MeshField::from_mesh(positions, triangles).expect("a closed cylinder")
    }
}

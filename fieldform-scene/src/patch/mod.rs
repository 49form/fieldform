// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! Single-span tensor-product Bézier patches: the surface a patch sheet is built from.
//!
//! # One polynomial per patch
//!
//! A sheet built for highlight inspection is judged by its normals and its curvature, and both
//! are read from the patch's own derivatives. A patch that is one polynomial has them everywhere
//! and exactly, with no knot inside it where curvature could step unseen. Where one polynomial
//! cannot hold a shape, the answer is a second patch sharing an edge with the first, so every
//! joint is an edge somebody can see and set the continuity of.
//!
//! **Polynomial, not rational.** A rational patch would hold a circle exactly, and costs a
//! division in every derivative and a weight in every continuity condition. The design takes the
//! other side of that trade: a revolved surface approximates its circle and reports by how much.
//!
//! # What is exact
//!
//! Raising a degree, splitting at a parameter, restricting to a range and turning the patch over
//! give the same surface, point for point, up to the rounding of the arithmetic that computes the
//! new control points. A split goes further: the two halves *share* the cut, the same computed
//! points handed to both. Lowering a degree is not exact, so it is not offered here at all; it
//! belongs to a rebuild that reports what it moved.
//!
//! # Layout
//!
//! A degree `(p, q)` patch has `(p + 1) × (q + 1)` control points `P[i][j]`, `i` along `u` and
//! `j` along `v`, stored row by row: `P[i][j]` at `i * (q + 1) + j`. So a row `i` is a curve
//! along `v` and is contiguous, and `P[i][0]`, `P[i][q]`, `P[0][j]`, `P[p][j]` are the four edges.

mod bezier;
mod fit;
mod square;
#[cfg(test)]
mod tests;

pub use square::{square, Square, SquareCurves, SquareEdge, SquareError};

use nalgebra::{Point3, Vector3};
use serde::{Deserialize, Serialize};

/// The lowest degree a patch may have in either direction.
///
/// Cubic, because that is the least that can meet G1 on both opposite edges, and a patch that
/// cannot do that cannot sit in the middle of a quilt. A line or a quadratic arriving as an edge
/// is raised to it, which is exact.
pub const PATCH_DEGREE_MIN: usize = 3;

/// The highest degree a patch may have in either direction.
///
/// Nine leaves ten rows across, which is what G3 on both opposite edges consumes (eight) with
/// room to shape between them. Odd and even degrees alike: an even one meets an uneven pair of
/// edge conditions without rounding up.
pub const PATCH_DEGREE_MAX: usize = 9;

/// The farthest a control point may be from the origin, in millimetres: a million kilometres.
///
/// Far beyond anything modelled, and far enough inside what an `f64` holds that every derivative
/// a degree-9 patch has — differences of control points times up to 72 — and the cross product of
/// two of them stay finite. Past it a patch would evaluate to infinities and NaN without having
/// been refused.
pub const PATCH_COORDINATE_MAX: f64 = 1e12;

/// One of a patch's two parameter directions.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PatchDirection {
    /// Along `u`, which is along the index `i`.
    U,
    /// Along `v`, which is along the index `j`.
    V,
}

impl std::fmt::Display for PatchDirection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            PatchDirection::U => "u",
            PatchDirection::V => "v",
        })
    }
}

/// One of a patch's four edges, named by the parameter that is fixed along it.
///
/// **In loop order**, and the order is a convention the whole quilt depends on: `v = 0` in
/// increasing `u`, then `u = 1` in increasing `v`, then `v = 1` in decreasing `u`, then `u = 0` in
/// decreasing `v`. Seen from the side the normal `S_u × S_v` points to, that loop runs
/// counter-clockwise — so two patches sharing an edge are oriented alike exactly when they walk
/// it in opposite directions, which is a test of two point lists rather than of two surfaces.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PatchSide {
    /// `v = 0`, walked in increasing `u`.
    V0,
    /// `u = 1`, walked in increasing `v`.
    U1,
    /// `v = 1`, walked in decreasing `u`.
    V1,
    /// `u = 0`, walked in decreasing `v`.
    U0,
}

impl PatchSide {
    /// The four edges in the order the boundary loop visits them.
    pub const LOOP: [PatchSide; 4] = [PatchSide::V0, PatchSide::U1, PatchSide::V1, PatchSide::U0];

    /// The direction the edge runs in, which is the direction its curve's degree is counted in.
    pub fn along(self) -> PatchDirection {
        match self {
            PatchSide::V0 | PatchSide::V1 => PatchDirection::U,
            PatchSide::U0 | PatchSide::U1 => PatchDirection::V,
        }
    }
}

/// Why a patch was refused, or an operation on one.
///
/// Each carries the numbers that were wrong, so the message can say what to change rather than
/// only that something was.
#[derive(thiserror::Error, Debug, PartialEq)]
pub enum PatchError {
    /// A degree outside what a patch may have.
    #[error(
        "a patch's degree runs from {PATCH_DEGREE_MIN} to {PATCH_DEGREE_MAX}; along {direction} it \
         would be {degree}"
    )]
    DegreeOutOfRange {
        /// The direction the degree is along.
        direction: PatchDirection,
        /// The degree asked for.
        degree: usize,
    },
    /// A flat net whose length is not what its two degrees take.
    #[error("a degree ({degree_u}, {degree_v}) patch has {needed} control points, not {got}")]
    PointCount {
        /// The degree along `u` the net was given with.
        degree_u: usize,
        /// The degree along `v` the net was given with.
        degree_v: usize,
        /// How many points those degrees take: `(degree_u + 1) * (degree_v + 1)`.
        needed: usize,
        /// How many arrived.
        got: usize,
    },
    /// Rows of different lengths, which are not a net.
    #[error("row {row} has {got} control points where the first row has {expected}")]
    RaggedRows {
        /// The first row whose length is not the first row's.
        row: usize,
        /// The first row's length, which every row must have.
        expected: usize,
        /// The length of the row at fault.
        got: usize,
    },
    /// A control point with a coordinate that is infinite or not a number.
    #[error("control point {index} is not a finite position")]
    NotFinite {
        /// Its place in the net, counted row by row.
        index: usize,
    },
    /// A control point with a coordinate beyond [`PATCH_COORDINATE_MAX`].
    #[error("control point {index} is more than {PATCH_COORDINATE_MAX} mm from the origin")]
    TooFar {
        /// Its place in the net, counted row by row.
        index: usize,
    },
    /// A restriction continued so far past the patch that the control points it needs cannot be
    /// held. Named by the range rather than by a point, because the range is what was asked for.
    #[error(
        "the range {from} to {to} reaches so far past the patch that its control points would \
         leave what a patch can hold"
    )]
    RangeTooFar {
        /// Where the range asked for starts, in the patch's own parameter.
        from: f64,
        /// Where it ends.
        to: f64,
    },
    /// An elevation asked to go down a degree, which would be a fit and not the same surface.
    #[error(
        "lowering the degree along {direction} from {from} to {to} would change the surface; that \
         is a rebuild, which fits a new surface and says how far it moved, and is not done here"
    )]
    Lowering {
        /// The direction it was asked along.
        direction: PatchDirection,
        /// The degree the patch has along it.
        from: usize,
        /// The lower degree asked for.
        to: usize,
    },
    /// A split at an edge or past one, which would leave a half with no extent.
    #[error("a split needs a parameter strictly between 0 and 1, not {at}")]
    SplitOutside {
        /// The parameter asked for.
        at: f64,
    },
    /// A restriction to a range that is empty, runs backwards or is not finite.
    #[error("a restriction needs a range that runs forward, and {from} to {to} does not")]
    EmptyRange {
        /// Where the range asked for starts.
        from: f64,
        /// Where it ends.
        to: f64,
    },
}

/// A single-span polynomial patch of degree 3 to 9 each way, in canonical millimetres.
///
/// Serialized through [`PatchData`], so a patch read from a file has passed the same checks as
/// one built in the app.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(into = "PatchData", try_from = "PatchData")]
pub struct Patch {
    degree_u: usize,
    degree_v: usize,
    points: Vec<Point3<f64>>,
}

/// How a patch is written to a file: the degrees and the net, row by row, as flat triples.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PatchData {
    /// The degree along `u`.
    pub degree_u: usize,
    /// The degree along `v`.
    pub degree_v: usize,
    /// The net row by row, `P[i][j]` at `i * (degree_v + 1) + j`, each point its X, Y and Z in
    /// millimetres.
    pub points: Vec<[f64; 3]>,
}

impl From<Patch> for PatchData {
    fn from(p: Patch) -> Self {
        Self {
            degree_u: p.degree_u,
            degree_v: p.degree_v,
            points: p.points.iter().map(|q| [q.x, q.y, q.z]).collect(),
        }
    }
}

impl TryFrom<PatchData> for Patch {
    type Error = PatchError;

    fn try_from(d: PatchData) -> Result<Self, PatchError> {
        Patch::new(
            d.degree_u,
            d.degree_v,
            d.points.into_iter().map(|[x, y, z]| Point3::new(x, y, z)).collect(),
        )
    }
}

/// A patch's position and derivatives at one parameter pair.
///
/// The second derivatives are here because two things cannot do without them: the closest-point
/// solve, whose Newton step is the Hessian of the squared distance, and every curvature reading.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PatchPoint {
    /// `S(u, v)`: the point itself, in millimetres.
    pub position: Point3<f64>,
    /// `S_u`: how the point moves along `u`, per unit of the parameter.
    pub du: Vector3<f64>,
    /// `S_v`: how it moves along `v`.
    pub dv: Vector3<f64>,
    /// `S_uu`: how `S_u` changes along `u`.
    pub duu: Vector3<f64>,
    /// `S_uv`: how `S_u` changes along `v`, which is how `S_v` changes along `u`.
    pub duv: Vector3<f64>,
    /// `S_vv`: how `S_v` changes along `v`.
    pub dvv: Vector3<f64>,
}

impl PatchPoint {
    /// `S_u × S_v`, unnormalised: the side the patch faces, and how fast its area grows.
    pub fn normal(&self) -> Vector3<f64> {
        self.du.cross(&self.dv)
    }

    /// The unit normal, or `None` where the patch is degenerate and has no tangent plane.
    ///
    /// Two ways a tangent plane can be missing while the arithmetic still returns a vector, and
    /// both are judged against the patch's own sizes rather than an absolute floor. Where the
    /// tangents are parallel their cross product is rounding, of whatever size they are: the worst
    /// rounding measured was a sine of 1.7e-13, at a corner 10 m from the origin, against a sine of
    /// order one on a real tangent plane. And where one tangent is itself rounding — an edge pinched
    /// to a point a few ulps across — it still has a direction, chosen by the rounding, and so would
    /// the normal; its length is then a few ulps of the position, and that is what it is held to.
    pub fn unit_normal(&self) -> Option<Vector3<f64>> {
        let n = self.normal();
        let length = n.norm();
        let (du, dv) = (self.du.norm(), self.dv.norm());
        let rounding = 1e-11 * self.position.coords.amax().max(1.0);
        (length.is_finite() && du > rounding && dv > rounding && length > 1e-10 * du * dv).then(|| n / length)
    }
}

fn check_degree(direction: PatchDirection, degree: usize) -> Result<(), PatchError> {
    if (PATCH_DEGREE_MIN..=PATCH_DEGREE_MAX).contains(&degree) {
        Ok(())
    } else {
        Err(PatchError::DegreeOutOfRange { direction, degree })
    }
}

impl Patch {
    /// Builds a patch from its net, row by row, refusing anything malformed.
    pub fn new(degree_u: usize, degree_v: usize, points: Vec<Point3<f64>>) -> Result<Self, PatchError> {
        check_degree(PatchDirection::U, degree_u)?;
        check_degree(PatchDirection::V, degree_v)?;
        let needed = (degree_u + 1) * (degree_v + 1);
        if points.len() != needed {
            return Err(PatchError::PointCount { degree_u, degree_v, needed, got: points.len() });
        }
        if let Some(index) = points.iter().position(|p| !p.coords.iter().all(|c| c.is_finite())) {
            return Err(PatchError::NotFinite { index });
        }
        if let Some(index) = points.iter().position(|p| p.coords.amax() > PATCH_COORDINATE_MAX) {
            return Err(PatchError::TooFar { index });
        }
        Ok(Self { degree_u, degree_v, points })
    }

    /// Builds a patch from rows: `rows[i][j]` is `P[i][j]`, so each row runs along `v`.
    pub fn from_rows(rows: Vec<Vec<Point3<f64>>>) -> Result<Self, PatchError> {
        let expected = rows.first().map_or(0, Vec::len);
        if let Some((row, r)) = rows.iter().enumerate().find(|(_, r)| r.len() != expected) {
            return Err(PatchError::RaggedRows { row, expected, got: r.len() });
        }
        let (degree_u, degree_v) = (rows.len().saturating_sub(1), expected.saturating_sub(1));
        Self::new(degree_u, degree_v, rows.into_iter().flatten().collect())
    }

    /// Built from vectors the operations here produce, whose counts and degrees are right by
    /// construction; only the degree range is still worth asking about.
    fn from_vectors(degree_u: usize, degree_v: usize, points: Vec<Vector3<f64>>) -> Result<Self, PatchError> {
        Self::new(degree_u, degree_v, points.into_iter().map(Point3::from).collect())
    }

    /// The degree along `u`: one less than the net has rows.
    pub fn degree_u(&self) -> usize {
        self.degree_u
    }

    /// The degree along `v`: one less than a row has points.
    pub fn degree_v(&self) -> usize {
        self.degree_v
    }

    /// The degree along `direction`, for what works the same either way.
    pub fn degree(&self, direction: PatchDirection) -> usize {
        match direction {
            PatchDirection::U => self.degree_u,
            PatchDirection::V => self.degree_v,
        }
    }

    /// The whole net, row by row.
    pub fn points(&self) -> &[Point3<f64>] {
        &self.points
    }

    /// `P[i][j]`. Panics if either index is past its degree, as `row` does: a column index one
    /// past its row would otherwise read the first point of the next row and say nothing.
    pub fn point(&self, i: usize, j: usize) -> Point3<f64> {
        assert!(
            i <= self.degree_u && j <= self.degree_v,
            "P[{i}][{j}] is outside a ({}, {}) net",
            self.degree_u,
            self.degree_v
        );
        self.points[i * (self.degree_v + 1) + j]
    }

    /// Row `i`: the control points of the curve along `v` at the `i`-th place across `u`.
    pub fn row(&self, i: usize) -> &[Point3<f64>] {
        let w = self.degree_v + 1;
        &self.points[i * w..(i + 1) * w]
    }

    /// Column `j`: the control points of the curve along `u` at the `j`-th place across `v`.
    pub fn column(&self, j: usize) -> Vec<Point3<f64>> {
        (0..=self.degree_u).map(|i| self.point(i, j)).collect()
    }

    /// The point at `(u, v)`.
    ///
    /// **Not clamped.** The polynomial is defined everywhere, and continuing it past an edge is
    /// what a natural extension is, so a caller that wants the patch and only the patch clamps
    /// for itself. Agrees to the bit with [`Patch::derivatives`]' position.
    pub fn evaluate(&self, u: f64, v: f64) -> Point3<f64> {
        let w = self.degree_v + 1;
        let mut across = [Vector3::zeros(); bezier::MAX_POINTS];
        for (i, slot) in across.iter_mut().enumerate().take(self.degree_u + 1) {
            *slot = bezier::point(w, |j| self.points[i * w + j].coords, v);
        }
        Point3::from(bezier::point(self.degree_u + 1, |i| across[i], u))
    }

    /// The point and its first and second derivatives at `(u, v)`, not clamped.
    ///
    /// Each row is reduced along `v` to its point and two derivatives; those three sets of
    /// `p + 1` values are curves along `u`, and reducing them along `u` gives all six answers —
    /// de Casteljau both ways, with no second set of differentiated control points to keep in
    /// step with the first.
    pub fn derivatives(&self, u: f64, v: f64) -> PatchPoint {
        let w = self.degree_v + 1;
        let n = self.degree_u + 1;
        let zero = Vector3::zeros();
        let (mut at, mut along, mut bend) =
            ([zero; bezier::MAX_POINTS], [zero; bezier::MAX_POINTS], [zero; bezier::MAX_POINTS]);
        for i in 0..n {
            let [p, d1, d2] = bezier::jet(w, |j| self.points[i * w + j].coords, v);
            at[i] = p;
            along[i] = d1;
            bend[i] = d2;
        }
        let [position, du, duu] = bezier::jet(n, |i| at[i], u);
        let [dv, duv, _] = bezier::jet(n, |i| along[i], u);
        let dvv = bezier::point(n, |i| bend[i], u);
        PatchPoint { position: Point3::from(position), du, dv, duu, duv, dvv }
    }

    /// The control points of the curve along `v` at a fixed `u`.
    pub fn iso_u(&self, u: f64) -> Vec<Point3<f64>> {
        (0..=self.degree_v)
            .map(|j| Point3::from(bezier::point(self.degree_u + 1, |i| self.point(i, j).coords, u)))
            .collect()
    }

    /// The control points of the curve along `u` at a fixed `v`.
    pub fn iso_v(&self, v: f64) -> Vec<Point3<f64>> {
        (0..=self.degree_u)
            .map(|i| Point3::from(bezier::point(self.degree_v + 1, |j| self.row(i)[j].coords, v)))
            .collect()
    }

    /// The control points of one edge's curve, walked in loop order (see [`PatchSide`]).
    pub fn boundary(&self, side: PatchSide) -> Vec<Point3<f64>> {
        let (p, q) = (self.degree_u, self.degree_v);
        match side {
            PatchSide::V0 => (0..=p).map(|i| self.point(i, 0)).collect(),
            PatchSide::U1 => (0..=q).map(|j| self.point(p, j)).collect(),
            PatchSide::V1 => (0..=p).rev().map(|i| self.point(i, q)).collect(),
            PatchSide::U0 => (0..=q).rev().map(|j| self.point(0, j)).collect(),
        }
    }

    /// The box around the control net, which contains the patch over `[0, 1]²`.
    ///
    /// The convex-hull property: every point of the patch in its range is a convex combination
    /// of the control points. Conservative rather than tight, which is the side a bound that
    /// prunes a search has to err on.
    pub fn control_bounds(&self) -> (Point3<f64>, Point3<f64>) {
        let mut lo = self.points[0];
        let mut hi = self.points[0];
        for p in &self.points[1..] {
            lo = lo.inf(p);
            hi = hi.sup(p);
        }
        (lo, hi)
    }

    /// Applies a curve operation to every column (along `u`) or every row (along `v`), giving
    /// one or two nets of the same layout.
    fn map_lines<const N: usize>(
        &self,
        direction: PatchDirection,
        op: impl Fn(&[Vector3<f64>]) -> [Vec<Vector3<f64>>; N],
    ) -> [(usize, usize, Vec<Vector3<f64>>); N] {
        let (p, q) = (self.degree_u, self.degree_v);
        match direction {
            PatchDirection::U => {
                let columns: Vec<[Vec<Vector3<f64>>; N]> = (0..=q)
                    .map(|j| op(&(0..=p).map(|i| self.point(i, j).coords).collect::<Vec<_>>()))
                    .collect();
                std::array::from_fn(|k| {
                    let new_p = columns[0][k].len() - 1;
                    let mut net = vec![Vector3::zeros(); (new_p + 1) * (q + 1)];
                    for (j, c) in columns.iter().enumerate() {
                        for (i, x) in c[k].iter().enumerate() {
                            net[i * (q + 1) + j] = *x;
                        }
                    }
                    (new_p, q, net)
                })
            }
            PatchDirection::V => {
                let rows: Vec<[Vec<Vector3<f64>>; N]> = (0..=p)
                    .map(|i| op(&self.row(i).iter().map(|x| x.coords).collect::<Vec<_>>()))
                    .collect();
                std::array::from_fn(|k| {
                    let new_q = rows[0][k].len() - 1;
                    let net = rows.iter().flat_map(|r| r[k].iter().copied()).collect();
                    (p, new_q, net)
                })
            }
        }
    }

    /// The same surface at a higher degree along `direction`. Exact.
    ///
    /// Refuses to lower: that is a fit, not a change of representation, and a call that could
    /// do either would make every caller check which one it got.
    pub fn elevated(&self, direction: PatchDirection, to: usize) -> Result<Patch, PatchError> {
        let from = self.degree(direction);
        if to < from {
            return Err(PatchError::Lowering { direction, from, to });
        }
        check_degree(direction, to)?;
        let [(p, q, net)] = self.map_lines(direction, |line| {
            let mut line = line.to_vec();
            while line.len() < to + 1 {
                line = bezier::elevate(&line);
            }
            [line]
        });
        Patch::from_vectors(p, q, net)
    }

    /// The two patches either side of the iso-line at `at` along `direction`, each over its own
    /// `[0, 1]²`. Exact, and the halves share the cut to the bit.
    pub fn split(&self, direction: PatchDirection, at: f64) -> Result<(Patch, Patch), PatchError> {
        if !(at > 0.0 && at < 1.0) {
            return Err(PatchError::SplitOutside { at });
        }
        let [(p0, q0, a), (p1, q1, b)] = self.map_lines(direction, |line| {
            let (l, r) = bezier::split(line, at);
            [l, r]
        });
        Ok((Patch::from_vectors(p0, q0, a)?, Patch::from_vectors(p1, q1, b)?))
    }

    /// The same polynomial over `[from, to]` along `direction`, re-expressed over `[0, 1]`.
    ///
    /// Inside `[0, 1]` that is a sub-patch, which is what a shrink, a T-junction and a partial
    /// alignment take. Past it, it is the patch continued — the natural extension — which is
    /// exact algebra and loses accuracy as the range grows, so how far to go is a tool's
    /// decision to bound, not this function's.
    pub fn restricted(&self, direction: PatchDirection, from: f64, to: f64) -> Result<Patch, PatchError> {
        if !(from.is_finite() && to.is_finite() && from < to) {
            return Err(PatchError::EmptyRange { from, to });
        }
        let [(p, q, net)] = self.map_lines(direction, |line| [bezier::restrict(line, from, to)]);
        // Continued far enough, a polynomial's control points leave what a patch can hold; that is
        // a fact about the range asked for, so it is the range that is named.
        Patch::from_vectors(p, q, net).map_err(|e| match e {
            PatchError::NotFinite { .. } | PatchError::TooFar { .. } => PatchError::RangeTooFar { from, to },
            other => other,
        })
    }

    /// The patch with `u` and `v` swapped: the net transposed.
    ///
    /// **This is the orientation flip.** The surface is the same set of points, `S'(u, v) =
    /// S(v, u)`, and its normal `S'_u × S'_v = S_v × S_u` points the other way. Swapping the
    /// directions rather than reversing one keeps both edges that met at `(0, 0)` meeting there,
    /// so a relation recorded against a corner moves with a re-index rather than a re-walk.
    pub fn transposed(&self) -> Patch {
        let (p, q) = (self.degree_u, self.degree_v);
        let mut points = Vec::with_capacity(self.points.len());
        for j in 0..=q {
            for i in 0..=p {
                points.push(self.point(i, j));
            }
        }
        Patch { degree_u: q, degree_v: p, points }
    }

    /// The patch with one direction run backwards. Also reverses the normal.
    pub fn reversed(&self, direction: PatchDirection) -> Patch {
        let (p, q) = (self.degree_u, self.degree_v);
        let mut points = Vec::with_capacity(self.points.len());
        for i in 0..=p {
            for j in 0..=q {
                let (a, b) = match direction {
                    PatchDirection::U => (p - i, j),
                    PatchDirection::V => (i, q - j),
                };
                points.push(self.point(a, b));
            }
        }
        Patch { degree_u: p, degree_v: q, points }
    }
}

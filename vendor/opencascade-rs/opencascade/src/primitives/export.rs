//! fieldform addition: the constructions a B-rep export is built from.
//!
//! **Every one answers `None` where the kernel could not build it**, instead of the abort the
//! rest of this crate gives: `Shape::union` and `fillet_edges` ask a builder for its shape
//! without asking whether it has one, and a builder with none throws through Rust. An export
//! tries things that are allowed to fail and has something else to do when they do.
use crate::primitives::{Compound, Shape};
use cxx::UniquePtr;
use glam::DVec3;
use opencascade_sys as ffi;

/// How two solids are combined.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BooleanKind {
    /// Everything either holds.
    Union,
    /// The first without what the second holds.
    Difference,
    /// What both hold.
    Intersection,
}

impl BooleanKind {
    fn code(self) -> i32 {
        match self {
            BooleanKind::Union => 0,
            BooleanKind::Difference => 1,
            BooleanKind::Intersection => 2,
        }
    }
}

/// The kinds of surface a shape's faces lie on, in the order [`Shape::surface_census`] counts
/// them.
pub const SURFACE_KINDS: [&str; 11] = [
    "plane",
    "cylinder",
    "cone",
    "sphere",
    "torus",
    "bezier",
    "b-spline",
    "revolution",
    "extrusion",
    "offset",
    "other",
];

fn some(shape: UniquePtr<ffi::topo_ds::TopoDS_Shape>) -> Option<Shape> {
    if shape.is_null() || shape.IsNull() {
        None
    } else {
        Some(Shape { inner: shape })
    }
}

fn flat(points: &[DVec3]) -> Vec<f64> {
    points.iter().flat_map(|p| [p.x, p.y, p.z]).collect()
}

impl Shape {
    /// Another handle on the same shape. The kernel shares what lies beneath, so this copies
    /// nothing.
    #[must_use]
    pub fn share(&self) -> Shape {
        Shape::from_shape(&self.inner)
    }

    /// An edge along a NURBS curve: the curve itself, not a fit of it. `knots` is the knot
    /// vector in full, one longer than the poles and the degree together.
    pub fn nurbs_edge(degree: usize, poles: &[DVec3], weights: &[f64], knots: &[f64]) -> Option<Shape> {
        some(ffi::b_rep_export::brep_edge_from_nurbs(degree as i32, &flat(poles), weights, knots))
    }

    /// The flat face a loop of edges bounds, the edges in any order and direction, ends within
    /// `tolerance` counted as one corner. `None` unless they make one closed loop in a plane.
    pub fn profile_face<T: AsRef<Shape>>(
        edges: impl IntoIterator<Item = T>,
        tolerance: f64,
    ) -> Option<Shape> {
        let loose: Shape = Compound::from_shapes(edges).into();
        some(ffi::b_rep_export::brep_profile_face(&loose.inner, tolerance))
    }

    /// This face carried along `by`, as a solid.
    pub fn prism(&self, by: DVec3) -> Option<Shape> {
        some(ffi::b_rep_export::brep_prism(&self.inner, by.x, by.y, by.z))
    }

    /// This face turned about an axis by `radians`, as a solid; a full turn is the whole of it.
    pub fn revolution(&self, origin: DVec3, axis: DVec3, radians: f64) -> Option<Shape> {
        some(ffi::b_rep_export::brep_revolution(
            &self.inner,
            origin.x,
            origin.y,
            origin.z,
            axis.x,
            axis.y,
            axis.z,
            radians,
        ))
    }

    /// This shape moved by a similarity, given as the three rows of `x' = M x + t`: `M` a
    /// rotation or a reflection times one positive scale.
    pub fn moved(&self, rows: &[f64; 12]) -> Option<Shape> {
        some(ffi::b_rep_export::brep_transform(&self.inner, rows))
    }

    /// Two shapes combined with a hard edge where they cross. `fuzzy` is how near two
    /// surfaces count as one, and nought leaves it to the kernel.
    pub fn combined(&self, other: &Shape, kind: BooleanKind, fuzzy: f64) -> Option<Shape> {
        some(ffi::b_rep_export::brep_boolean(&self.inner, &other.inner, kind.code(), fuzzy))
    }

    /// The same, with the edges the two crossed in rounded to `radius` by the kernel's own
    /// rolling ball, or cut to a chamfer of that leg. Answers with how many seam edges there
    /// were; with none it is the plain boolean.
    pub fn combined_and_rounded(
        &self,
        other: &Shape,
        kind: BooleanKind,
        fuzzy: f64,
        radius: f64,
        chamfer: bool,
    ) -> Option<(Shape, usize)> {
        let shape = some(ffi::b_rep_export::brep_boolean_blended(
            &self.inner,
            &other.inner,
            kind.code(),
            fuzzy,
            radius,
            chamfer,
        ))?;
        Some((shape, ffi::b_rep_export::brep_last_seam_edges().max(0) as usize))
    }

    /// Every sharp edge rounded to `radius`, or chamfered by it.
    pub fn softened(&self, radius: f64, chamfer: bool) -> Option<Shape> {
        some(ffi::b_rep_export::brep_soften_edges(&self.inner, radius, chamfer))
    }

    /// Faces lying on one surface merged into one, and edges on one curve likewise.
    pub fn unified(&self) -> Option<Shape> {
        some(ffi::b_rep_export::brep_unify(&self.inner))
    }

    /// Every face that closes on itself cut in two, along its seam and half way round, so that
    /// no face of the result meets itself. The surfaces are the same ones.
    pub fn closed_faces_halved(&self) -> Option<Shape> {
        some(ffi::b_rep_export::brep_closed_faces_halved(&self.inner))
    }

    /// Every face on a surface of revolution that goes less than the whole way round, laid on a
    /// rational B-spline patch of its own that covers what the face covers and no more. The
    /// shape is the same; the surface no longer closes on itself under the face.
    pub fn revolutions_as_patches(&self) -> Option<Shape> {
        some(ffi::b_rep_export::brep_revolutions_as_patches(&self.inner))
    }

    /// Whether the kernel's own checker passes the shape.
    pub fn is_valid(&self) -> bool {
        ffi::b_rep_export::brep_is_valid(&self.inner)
    }

    /// What the kernel's checker holds against the shape, in its own words; empty when it
    /// passes.
    pub fn complaints(&self) -> String {
        ffi::b_rep_export::brep_check_report(&self.inner)
    }

    /// The volume the shape encloses.
    pub fn volume(&self) -> f64 {
        ffi::b_rep_export::brep_volume(&self.inner)
    }

    /// How many faces lie on each kind of surface, in the order of [`SURFACE_KINDS`].
    pub fn surface_census(&self) -> [usize; 11] {
        let counts = ffi::b_rep_export::brep_surface_census(&self.inner);
        let mut out = [0usize; 11];
        for (slot, count) in out.iter_mut().zip(counts) {
            *slot = count.max(0) as usize;
        }
        out
    }

    /// A face on a NURBS surface, bounded by the surface's own four sides. `poles` run `u`
    /// outermost, `count_u` rows of `count_v`; `weights` is empty for a surface with none.
    /// `run_u` cuts the surface to a run of `u` first, and `None` keeps all of it.
    #[allow(clippy::too_many_arguments)]
    pub fn nurbs_face(
        degree_u: usize,
        degree_v: usize,
        count_u: usize,
        count_v: usize,
        poles: &[DVec3],
        weights: &[f64],
        knots_u: &[f64],
        knots_v: &[f64],
        run_u: Option<(f64, f64)>,
    ) -> Option<Shape> {
        let (from_u, to_u) = run_u.unwrap_or((0.0, 0.0));
        some(ffi::b_rep_export::brep_face_from_nurbs(
            degree_u as i32,
            degree_v as i32,
            count_u as i32,
            count_v as i32,
            &flat(poles),
            weights,
            knots_u,
            knots_v,
            from_u,
            to_u,
        ))
    }

    /// How many sides the last [`Shape::solid_from_faces`] left unshared, or how many seam
    /// edges the last [`Shape::combined_and_rounded`] found: whichever ran last.
    pub fn last_count() -> usize {
        ffi::b_rep_export::brep_last_seam_edges().max(0) as usize
    }

    /// Planar faces grown, or shrunk when `distance` is negative, in their own plane, with
    /// arcs round the corners growing opens. An empty compound where nothing is left.
    pub fn offset_in_plane(&self, distance: f64) -> Option<Shape> {
        some(ffi::b_rep_export::brep_offset_planar(&self.inner, distance))
    }

    /// The pieces of this shape's own faces that are still on the result of combining it
    /// with `tool` -- a `Difference` or an `Intersection` -- and none of the faces the
    /// operation laid bare: its skin, as far as the operation left it.
    pub fn skin_after(&self, tool: &Shape, kind: BooleanKind, fuzzy: f64) -> Option<Shape> {
        some(ffi::b_rep_export::brep_skin_after(&self.inner, &tool.inner, kind.code(), fuzzy))
    }

    /// Where this shape's skin and another's cross on the result of combining them, as the
    /// kernel found it: each run of seam edges walked in order, with whether it closes on
    /// itself and points along it about `spacing` apart.
    pub fn seams_with(&self, other: &Shape, kind: BooleanKind, fuzzy: f64, spacing: f64) -> Vec<(bool, Vec<DVec3>)> {
        let flat = ffi::b_rep_export::brep_seam_points(&self.inner, &other.inner, kind.code(), fuzzy, spacing);
        let mut runs = Vec::new();
        let mut at = 0;
        while at + 2 <= flat.len() {
            let (count, closed) = (flat[at] as usize, flat[at + 1] > 0.5);
            at += 2;
            if at + count * 3 > flat.len() {
                break;
            }
            let points = (0..count).map(|i| DVec3::new(flat[at + i * 3], flat[at + i * 3 + 1], flat[at + i * 3 + 2])).collect();
            at += count * 3;
            runs.push((closed, points));
        }
        runs
    }

    /// This shape's faces in the groups that hang together by a shared side.
    pub fn face_groups(&self) -> Vec<Shape> {
        let count = ffi::b_rep_export::brep_face_group_count(&self.inner);
        (0..count).filter_map(|i| some(ffi::b_rep_export::brep_face_group(&self.inner, i))).collect()
    }

    /// The area of this shape's faces.
    pub fn area(&self) -> f64 {
        ffi::b_rep_export::brep_area(&self.inner)
    }

    /// The loosest tolerance anything in this shape carries: how far apart the kernel itself
    /// says two things it calls joined may be.
    pub fn loosest_tolerance(&self) -> f64 {
        ffi::b_rep_export::brep_loosest_tolerance(&self.inner)
    }

    /// This shape cut into pieces by faces that cross it, every piece kept.
    pub fn split_by<T: AsRef<Shape>>(&self, cutters: impl IntoIterator<Item = T>, fuzzy: f64) -> Option<Shape> {
        let loose: Shape = Compound::from_shapes(cutters).into();
        some(ffi::b_rep_export::brep_split(&self.inner, &loose.inner, fuzzy))
    }

    /// The solid a set of faces encloses once their shared sides are sewn within `tolerance`.
    pub fn solid_from_faces<T: AsRef<Shape>>(
        faces: impl IntoIterator<Item = T>,
        tolerance: f64,
    ) -> Option<Shape> {
        let loose: Shape = Compound::from_shapes(faces).into();
        some(ffi::b_rep_export::brep_solid_from_faces(&loose.inner, tolerance))
    }
}

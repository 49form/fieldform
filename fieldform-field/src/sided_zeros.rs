// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! A field as a mesher reads it: a reading of exactly nought is given a side.
//!
//! **A mesher decides inside and outside by sign, and nought has none.** Both meshers count it as
//! inside, which is right on a surface -- the crossing lands on the node either way -- and wrong on
//! a *sheet* of nought with the field rising on both sides. Two cutters that touch leave one in the
//! hole they cut: the difference reads `max(a, -c1, -c2)`, and on the face they share both cutters
//! read nought. A grid node exactly on that face read inside against every neighbour, and an
//! export closed the hole with a double membrane, 740 triangles of it through a 10 mm hole at a
//! 0.05 mm chord (backlog item 189, `touching_cutters_probe`). Nodes land exactly on such faces
//! as a rule rather than by chance: a box centred on the part puts a node on every round plane,
//! and touching cutters meet on round planes because they are typed so.
//!
//! **Counting nought as outside is the same fault turned over.** A union of bodies that touch
//! buries their shared face inside the solid as a sheet of nought with the field *falling* on both
//! sides (item 113), and that rule would mesh it as a void. The two sheets read the same at the
//! node and differ beside it, so a node that reads exactly nought is read again a little way off
//! it, a pair of opposite points at a time along the four diagonals of a cube: inside if any reads
//! below nought, outside if none of the eight does. A surface through the node has a side below
//! nought and stays inside, as it always was.
//!
//! **Diagonals, not axes.** Read along the axes, a node on a face square to z read four points on
//! the face itself before the two off it, and a node on a box's edge or corner read nought along
//! every axis -- each nudge stays on the boundary -- and was put outside. A diagonal pair is split
//! by any plane through the node that does not contain it, so a face costs two readings, and an
//! edge's or a corner's solid holds one of the eight diagonals, so it stays inside.
//!
//! **Only the meshers read through this, and only an exact nought costs anything.** A reading
//! that is not nought passes through with one comparison; two more readings, at most eight, are
//! taken only at a node that is exactly on a surface. The viewport's march never meshes and is not touched: it
//! already steps over a sheet, because it confirms a candidate by a reading past it and past a
//! sheet the field rises again.

use crate::{Normalization, ScalarField};
use nalgebra::{Point3, Vector3};
use std::ops::Deref;
use std::sync::Arc;

/// `field`, with every reading of exactly nought replaced by a value of the side it belongs to.
pub(crate) struct SidedZeros<F>(pub(crate) F);

/// How far off a node the readings are taken, along each axis, relative to how far the node is from the
/// origin, and the least of it. Far enough that the reading is off the sheet by more than the
/// rounding a composed field carries -- some 1e-13 of the coordinates -- and far below any
/// feature a tolerance can ask for.
const STEP_RELATIVE: f64 = 1e-9;

/// The magnitude a node read as exactly nought is given: the least positive normal number, so a
/// crossing interpolated along an edge from it lands on the node, where the surface is.
const SIDE: f64 = f64::MIN_POSITIVE;

/// The side of a point that reads exactly nought: [`-SIDE`](SIDE) inside, [`SIDE`] outside.
pub(crate) fn side_of_nought(field: &(impl ScalarField + ?Sized), p: Point3<f64>) -> f64 {
    let step = STEP_RELATIVE * (1.0 + p.coords.amax());
    let below = [[1.0, 1.0, 1.0], [1.0, 1.0, -1.0], [1.0, -1.0, 1.0], [-1.0, 1.0, 1.0]].into_iter().any(|d| {
        let along = Vector3::from(d) * step;
        field.distance(p + along) < 0.0 || field.distance(p - along) < 0.0
    });
    if below { -SIDE } else { SIDE }
}

impl<F> SidedZeros<F>
where
    F: Deref + Send + Sync,
    F::Target: ScalarField,
{
    fn sided(&self, p: Point3<f64>, value: f64) -> f64 {
        // `-0.0 == 0.0`, so both noughts are read again.
        if value == 0.0 { side_of_nought(&*self.0, p) } else { value }
    }
}

impl<F> ScalarField for SidedZeros<F>
where
    F: Deref + Send + Sync,
    F::Target: ScalarField,
{
    fn distance(&self, p: Point3<f64>) -> f64 {
        self.sided(p, self.0.distance(p))
    }

    fn normal(&self, p: Point3<f64>) -> Option<Vector3<f64>> {
        self.0.normal(p)
    }

    fn distance_and_normal(&self, p: Point3<f64>) -> (f64, Option<Vector3<f64>>) {
        let (value, normal) = self.0.distance_and_normal(p);
        (self.sided(p, value), normal)
    }

    fn bake_sample(&self, p: Point3<f64>) -> (f64, Option<Vector3<f64>>, crate::BakeSide) {
        let (value, normal, side) = self.0.bake_sample(p);
        (self.sided(p, value), normal, side)
    }

    fn normalization(&self) -> Normalization {
        self.0.normalization()
    }

    fn clearance(&self, p: Point3<f64>) -> f64 {
        self.0.clearance(p)
    }

    fn distance_and_clearance(&self, p: Point3<f64>) -> (f64, f64) {
        let (value, clearance) = self.0.distance_and_clearance(p);
        (self.sided(p, value), clearance)
    }

    /// The shortened field read the same way, so a block of the grid that reads the field
    /// shortened to itself gives its noughts the same sides the whole field would.
    fn pruned_to(&self, lo: Point3<f64>, hi: Point3<f64>) -> Option<Arc<dyn ScalarField + Send + Sync>> {
        self.0
            .pruned_to(lo, hi)
            .map(|shortened| Arc::new(SidedZeros(shortened)) as Arc<dyn ScalarField + Send + Sync>)
    }

    fn lipschitz(&self) -> f64 {
        self.0.lipschitz()
    }

    fn feature_size(&self) -> Option<f64> {
        self.0.feature_size()
    }

    fn detail_within(&self, lo: Point3<f64>, hi: Point3<f64>) -> Option<f64> {
        self.0.detail_within(lo, hi)
    }

    fn hollow_within(&self, lo: Point3<f64>, hi: Point3<f64>) -> Option<f64> {
        self.0.hollow_within(lo, hi)
    }

    fn interval(&self, lo: Point3<f64>, hi: Point3<f64>) -> (f64, f64) {
        self.0.interval(lo, hi)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GraphField, MeshTolerance, judge_mesh, mesh_field, mesh_field_adaptive};
    use fieldform_scene::{BooleanOp, Document, Graph, Node, NodeId, ParamRef, Place};

    fn cuboid(graph: &mut Graph, centre: [f64; 3], size: [f64; 3]) -> NodeId {
        graph.add(Node::Cuboid {
            edge: Default::default(),
            centre: Place::At(centre.map(ParamRef::Literal)),
            size: size.map(ParamRef::Literal),
            turn: fieldform_scene::no_turn(),
        })
    }

    /// A 30 mm block less a 10 x 10 mm hole along z, cut by two bars that share the face x = 0
    /// or by one bar.
    fn drilled(touching: bool) -> GraphField {
        let mut graph = Graph::empty();
        let block = cuboid(&mut graph, [0.0; 3], [30.0; 3]);
        let cutters = if touching {
            vec![
                cuboid(&mut graph, [-2.5, 0.0, 0.0], [5.0, 10.0, 40.0]),
                cuboid(&mut graph, [2.5, 0.0, 0.0], [5.0, 10.0, 40.0]),
            ]
        } else {
            vec![cuboid(&mut graph, [0.0; 3], [10.0, 10.0, 40.0])]
        };
        let inputs = std::iter::once(block).chain(cutters).map(Into::into).collect();
        graph.add(Node::Boolean { op: BooleanOp::Difference, inputs });
        GraphField::compile_graph(&Document::new(), &graph, 1e-4).expect("compiles")
    }

    /// Two 10 mm cubes sharing the face x = 10, as two bodies of one part.
    fn touching_cubes() -> GraphField {
        let mut graph = Graph::empty();
        cuboid(&mut graph, [5.0, 0.0, 0.0], [10.0; 3]);
        cuboid(&mut graph, [15.0, 0.0, 0.0], [10.0; 3]);
        GraphField::compile_graph(&Document::new(), &graph, 1e-4).expect("compiles")
    }

    /// Closed, in one piece and of the volume it should have, and facing out if `facing` says so.
    /// Flat triangles are allowed: the raw mesher makes them where a node lies exactly on a flat
    /// face, and an export's weld removes them.
    fn sound(field: &GraphField, bounds: (Point3<f64>, Point3<f64>), mesh: &crate::FieldMesh, volume: f64, facing: bool) {
        let j = judge_mesh(field, bounds, &mesh.positions, &mesh.triangles, 0.25);
        assert!(
            j.open_edges == 0 && j.overloaded_edges == 0 && j.pinched_vertices == 0 && j.shells == 1,
            "closed, in one piece: {j:?}",
        );
        assert!(!facing || j.is_outward(), "facing out: {j:?}");
        assert!((j.volume_mm3 - volume).abs() < 1e-6 * volume, "{} mm3, not {volume}", j.volume_mm3);
    }

    fn triangles_within(mesh: &crate::FieldMesh, lo: [f64; 3], hi: [f64; 3]) -> usize {
        mesh.triangles
            .iter()
            .filter(|tri| {
                let c = tri.iter().fold(Point3::origin(), |s, &i| s + mesh.positions[i as usize].coords / 3.0);
                (0..3).all(|i| c[i] > lo[i] && c[i] < hi[i])
            })
            .count()
    }

    #[test]
    fn a_sheet_between_cutters_is_outside_and_a_face_buried_in_a_union_inside() {
        let hole = drilled(true);
        assert_eq!(hole.distance(Point3::origin()), 0.0, "the sheet reads nought, 5 mm from every wall");
        assert_eq!(side_of_nought(&hole, Point3::origin()), SIDE, "both sides of it are hole");
        let union = touching_cubes();
        let buried = Point3::new(10.0, 1.0, 2.0);
        assert_eq!(union.distance(buried), 0.0, "the shared face reads nought inside the solid");
        assert_eq!(side_of_nought(&union, buried), -SIDE, "both sides of it are solid");
        // A plain surface through the node keeps the side the meshers always gave it.
        let wall = Point3::new(0.0, 1.0, 2.0);
        assert_eq!(union.distance(wall), 0.0);
        assert_eq!(side_of_nought(&union, wall), -SIDE);
        // And so does a node on a box's edge or corner, where every nudge along an axis stays on
        // the boundary and reads nought.
        let (edge, corner) = (Point3::new(0.0, 5.0, 2.0), Point3::new(0.0, 5.0, 5.0));
        assert_eq!((union.distance(edge), union.distance(corner)), (0.0, 0.0));
        assert_eq!(side_of_nought(&union, edge), -SIDE, "an edge's solid holds a diagonal");
        assert_eq!(side_of_nought(&union, corner), -SIDE, "and so does a corner's");
    }

    /// The case itself, at the resolutions that put a node on the shared face: two touching
    /// cutters mesh as the one cutter does, with nothing across the hole, closed, and an export of
    /// them facing out.
    #[test]
    fn touching_cutters_mesh_as_one_cutter_does() {
        let (two, one) = (drilled(true), drilled(false));
        let bounds = (Point3::new(-16.0, -16.0, -16.0), Point3::new(16.0, 16.0, 16.0));
        let hole = ([-4.5, -4.5, -14.5], [4.5, 4.5, 14.5]);
        let uniform = mesh_field(&two, bounds, 32);
        assert_eq!(triangles_within(&uniform, hole.0, hole.1), 0, "no membrane across the hole");
        assert_eq!(uniform.triangles.len(), mesh_field(&one, bounds, 32).triangles.len());
        let tol = MeshTolerance { chord_mm: 0.05, angle_deg: 15.0, max_edge_mm: 0.0, min_cell_mm: 0.25 };
        let adaptive = mesh_field_adaptive(&two, bounds, &tol);
        assert_eq!(triangles_within(&adaptive, hole.0, hole.1), 0, "nor in the tree an export meshes");
        let export = crate::tessellate(&two, bounds, &tol, false, false, &crate::Cancel::new(), &crate::Progress::new())
            .expect("not cancelled")
            .mesh;
        assert_eq!(triangles_within(&export, hole.0, hole.1), 0, "nor in the export itself");
        // A 30 mm block less a 10 x 10 mm hole through it. The raw meshes are not asked to face
        // out: where the sheet meets a wall and a face of the block, each leaves a sliver some
        // 3e-5 mm wide lying in the face, wound either way, as a node on a flat face leaves a
        // flat triangle. The export's weld takes them out, and the export is asked.
        sound(&two, bounds, &uniform, 24_000.0, false);
        sound(&two, bounds, &adaptive, 24_000.0, false);
        sound(&two, bounds, &export, 24_000.0, true);
    }

    /// The other sheet: a face two touching bodies share is buried in the solid, and a node on it
    /// stays inside, so it is not meshed as a void.
    #[test]
    fn a_face_buried_in_a_union_is_not_meshed() {
        let union = touching_cubes();
        // A cell of 1 mm from x = -6 puts a node on x = 10.
        let bounds = (Point3::new(-6.0, -16.0, -16.0), Point3::new(26.0, 16.0, 16.0));
        let mesh = mesh_field(&union, bounds, 32);
        assert_eq!(triangles_within(&mesh, [9.5, -4.0, -4.0], [10.5, 4.0, 4.0]), 0, "no void at the shared face");
        sound(&union, bounds, &mesh, 2_000.0, true);
    }
}

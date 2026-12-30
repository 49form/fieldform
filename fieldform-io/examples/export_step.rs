// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! A part written as STEP by retracing its blocks, and the result measured against the field.
//!
//! **Phase 0 of the STEP export design, a draft kept outside the repository: a test of the
//! idea, not the exporter.** A field has no faces, so the usual way to write one as a B-rep is
//! to fit sheets over its zero set, which is slow and gives a patchwork. But a part here is not only a field: it is a graph
//! of blocks most of which are ordinary CAD features driven by NURBS curves. So this walks the
//! graph and asks the kernel for the same feature -- a sphere for a sphere, the profile's own
//! curves swept for an extrude, turned for a revolve -- and combines them with the kernel's
//! booleans. Nothing is fitted.
//!
//! **The field stays the definition and the referee.** Whatever comes out is written, read
//! back from the file, and meshed by the kernel, and every vertex of that mesh -- a point
//! exactly on the B-rep that is in the file -- is read in the part's own field. A block this
//! cannot lower is refused by name and its body left out, so what the run cannot do is counted
//! rather than hidden. The other direction, and the volume, are `compare_to_step`'s, pointed
//! at the file this writes.
//!
//! Two grades come out of it. *Exact* is the kernel's own surface for the block's own shape.
//! *Kernel* is the kernel's nearest feature where the block's surface is not one it has -- its
//! rolling-ball fillet standing in for a blend, which is the blend only where the two surfaces
//! cross square -- and each of those is measured against the field of its own subtree, so the
//! figure says how far that substitution is off.
//!
//! **`strips=1` builds the part the idea stands on.** A blend is in nearly half of what is
//! modelled here and it is not the kernel's fillet. With `strips=1` a two-operand blend is
//! *constructed* where it stands in the tree, and whatever is above it is built on the result:
//!
//! - The blend's surface is one known curve in its two operands' values, so points on it are
//!   solved for directly along each seam and bicubic sheets put through them: a strip where
//!   the blend runs from one operand to the other, a cap where it is wider than what it joins.
//! - The skin it replaces is found by the kernel, exactly: a blend differs from the plain
//!   boolean only where both operands read less than its radius, which is what the two
//!   operands *grown* by the radius have in common, and a grown operand is the kernel's own
//!   offset of the same feature (`Export::grown`). Nothing is cut with the strip itself.
//! - Each strip is sewn to the skin under it, which closes only if its edges are the curves
//!   the kernel parted the skin along, and the solid is then sewn again with the strips in
//!   place of that skin. A seam whose strip will not build is left hard, by name.
//! - The result is read in the blend's own field and weighed against it.
//! - A blend so wide that it swallows a sphere on a block with sharp edges has no seam to
//!   march along, and is built from the block instead (`Export::over_block`): one face over
//!   each face, edge and corner of the block, a surface of revolution wherever the two
//!   distances the blend is a formula of share an axis, which is nearly everywhere.
//!
//! Where an operand cannot be grown -- a softened rim, a skin, a cage -- the blend falls back
//! to the kernel's fillet, measured as before.
//!
//! `cargo run -p fieldform-io --features step --example export_step -- <part.fform> <out.step> [linear=0.02] [angular=0.1] [compile=0.001] [fuzzy=0] [strips=1] [trim=192] [sew=0.3] [check=1] [debug=1] [seams=1] [patches=1]`
//!
//! `check=1` reads every lowered block in the field of its own subtree; `debug=1` says where
//! the time went and writes the pieces of each blend beside the file; `converge=1` prints how a
//! strip's sheet converges as its grid is refined; `dump=1` prints the tree.
//!
//! **A face that goes the whole way round is written as two halves.** A revolve's skin is one
//! face on one surface in the kernel, meeting itself along a seam. Readers that keep no seams
//! cut such a face on the way in, and with holes in it they cut it wherever suits them: a
//! fuselage with a wing root either side came into one as four pieces with a join running
//! aslant between the roots. So the file is cut here, along the seam and half way round, which
//! for a profile drawn on a mirror's plane is the plane itself. `seams=1` writes them whole.
//!
//! **`patches=1` writes each part of a turn on a patch of its own.** A half of a fuselage is
//! still a piece of a surface that closes on itself, with the half's own side on the surface's
//! seam, and one reader drew such a half with its trim astray along that side. Asked for, every
//! face on a surface of revolution that goes less than the whole way round is written on a
//! rational B-spline patch that ends where the face does: the same shape, and nothing left for
//! a reader to decide. Whether that is what the reader tripped on is not yet known.

use fieldform_field::{
    extrude_section, graph_extent, loop_from, resolve_frame, resolve_pivot, resolve_place_for,
    revolve_wedge, with_infills_lowered, with_turns_flattened, Extent, GraphField, PatternLayout,
    PatternShape, ScalarField, PROFILE_TURN_DEGREES, sweep_direction,
};
use fieldform_scene::{
    BooleanOp, Continuity, CurveId, Document, Fillet, Graph, LoftSmooth, Node, NodeId, Operand,
    Outline, ParamRef, Place, RimEnds, Sides, Sweep,
};
use nalgebra::{Matrix3, Point3, Rotation3, Unit, Vector3, Vector4};
use opencascade::glam::{dvec3, DVec3};
use opencascade::mesh::Mesher;
use opencascade::primitives::{BooleanKind, Compound, Edge, Shape, SURFACE_KINDS};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

/// The order-keeping map over `count` items, on every core.
fn parallel<T: Send>(count: usize, work: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let chunk = count.div_ceil(threads).max(1);
    let work = &work;
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                scope.spawn(move || {
                    ((t * chunk).min(count)..((t + 1) * chunk).min(count)).map(work).collect::<Vec<T>>()
                })
            })
            .collect();
        handles.into_iter().flat_map(|h| h.join().expect("a worker finished")).collect()
    })
}

/// Why a block was not lowered: which, and what about it.
#[derive(Debug, Clone)]
struct Refusal {
    node: NodeId,
    kind: &'static str,
    why: String,
}

/// What a block is called in the report.
fn kind_of(node: &Node) -> &'static str {
    match node {
        Node::Cage(_) => "cage",
        Node::Mesh(_) => "mesh",
        Node::Sphere { .. } => "sphere",
        Node::Cuboid { .. } => "cuboid",
        Node::SkewedBox { .. } => "skewed box",
        Node::Cylinder { .. } => "cylinder",
        Node::Cone { .. } => "cone",
        Node::Lattice { .. } => "lattice",
        Node::Expression { .. } => "expression",
        Node::Extrude { .. } => "extrude",
        Node::Revolve { .. } => "revolve",
        Node::Plane { .. } => "plane",
        Node::Empty => "empty",
        Node::Point { .. } => "point",
        Node::Torus { .. } => "torus",
        Node::Oloid { .. } => "oloid",
        Node::Capsule { .. } => "capsule",
        Node::Coil { .. } => "coil",
        Node::Thread { .. } => "thread",
        Node::Hole { .. } => "hole",
        Node::Pipe { .. } => "pipe",
        Node::Sweep { .. } => "sweep",
        Node::Loft { .. } => "loft",
        Node::Blend { .. } => "blend",
        Node::Boolean { .. } => "boolean",
        Node::Morph { .. } => "morph",
        Node::Twist { .. } => "twist",
        Node::Attract { .. } => "attract",
        Node::Pattern { .. } => "pattern",
        Node::Mirror { .. } => "mirror",
        Node::Scale { .. } => "scale",
        Node::Shell { .. } => "shell",
        Node::Infill { .. } => "infill",
        Node::Ramp { .. } => "ramp",
        Node::Offset { .. } => "offset",
        Node::Transform { .. } => "transform",
        Node::Unknown(_) => "unknown",
    }
}

fn at(p: Point3<f64>) -> DVec3 {
    dvec3(p.x, p.y, p.z)
}

fn dir(v: Vector3<f64>) -> DVec3 {
    dvec3(v.x, v.y, v.z)
}

/// The three rows of `x' = M x + t`, which is how the kernel is told a placement.
fn rows(m: &Matrix3<f64>, t: &Vector3<f64>) -> [f64; 12] {
    [
        m[(0, 0)], m[(0, 1)], m[(0, 2)], t.x,
        m[(1, 0)], m[(1, 1)], m[(1, 2)], t.y,
        m[(2, 0)], m[(2, 1)], m[(2, 2)], t.z,
    ]
}

/// Where copy `i` of a pattern stands, as the motion that takes the body there: the layout's own
/// `placement`, which is not public, written out again from the shape it is public about.
fn copy_placement(layout: &PatternLayout, i: u32) -> (Rotation3<f64>, Vector3<f64>) {
    match &layout.shape {
        PatternShape::Row { step, bias, .. } => (Rotation3::identity(), step * (f64::from(i) + bias)),
        PatternShape::Grid { step, count, bias, step2, bias2, .. } => {
            let (a, b) = (f64::from(i % count) + bias, f64::from(i / count) + bias2);
            (Rotation3::identity(), step * a + step2 * b)
        }
        PatternShape::Ring { at, axis, step, bias, .. } => {
            let unit = Unit::new_normalize(axis * Vector3::z());
            let turn = Rotation3::from_axis_angle(&unit, step * (f64::from(i) + bias));
            (turn, at.coords - turn * at.coords)
        }
    }
}

/// A kernel substitute that was measured: which block, what stood in for what, and how far
/// its surface reads from the field of that block's own subtree.
struct Measured {
    node: NodeId,
    what: String,
    worst: Option<f64>,
    p99: Option<f64>,
}

/// A blend of two operands: where its own surface is constructed.
struct BlendSite {
    node: NodeId,
    a: NodeId,
    b: NodeId,
    kind: BooleanKind,
    radius: f64,
    exponent: f64,
}

/// One of the two a mirrored pair is made of, as a blend's seam on its side of the mirror
/// needs it: the operand as this one alone, and the blend as it is against only this one.
struct Half {
    field: GraphField,
    blend: GraphField,
}

/// A blend's operand that is a body joined to its own mirror image, taken apart.
struct Halves {
    /// Whether it is the blend's second operand and not its first.
    second: bool,
    origin: Vector3<f64>,
    normal: Vector3<f64>,
    /// The block mirrored, and whether it is the one followed where `normal` points.
    input: NodeId,
    input_ahead: bool,
    ahead: Half,
    behind: Half,
}

impl Halves {
    fn at(&self, seam: &Seam) -> &Half {
        if seam.on.iter().all(|p| self.normal.dot(&(p.coords - self.origin)) > 0.0) { &self.ahead } else { &self.behind }
    }
}

impl BlendSite {
    fn clone_site(&self) -> Option<BlendSite> {
        Some(BlendSite { node: self.node, a: self.a, b: self.b, kind: self.kind, radius: self.radius, exponent: self.exponent })
    }

    /// Where the operands read along the blend's section: `t` from one rail to the other.
    ///
    /// **By the angle about the section's own centre, `(k, k)`.** The section is
    /// `(k - a)^n + (k - b)^n = k^n`, and the obvious way to walk it -- `cos^(2/n)`,
    /// `sin^(2/n)` of an angle -- has an infinite slope at each rail for `n = 3`, where the
    /// curve leaves the rail with no curvature at all. A sheet put through points spaced that
    /// way converged like `h^(2/3)`. The ray from the centre meets the curve smoothly
    /// everywhere, for any `n`.
    fn section(&self, t: f64) -> (f64, f64) {
        let (k, n) = (self.radius, self.exponent);
        let (ua, ub) = match self.kind {
            BooleanKind::Union => (1.0, 1.0),
            BooleanKind::Difference => (-1.0, 1.0),
            BooleanKind::Intersection => (-1.0, -1.0),
        };
        let f = t * std::f64::consts::FRAC_PI_2;
        let r = k / (f.cos().powf(n) + f.sin().powf(n)).powf(1.0 / n);
        (ua * (k - r * f.cos()), ub * (k - r * f.sin()))
    }
}

/// One seam of a blend, followed down the middle of the blend's section.
struct Seam {
    closed: bool,
    /// What it is called in a report: its length and a point on it.
    what: String,
    /// Points where both operands read nought, in order along it.
    on: Vec<Point3<f64>>,
    /// Whether the blend is wider here than what it joins: its section cannot be followed from
    /// one operand to the other, so there is no middle and no strip, only a cap.
    wide: bool,
    /// The curve down the middle of the blend's section, and the distance along it at each.
    middle: Vec<Point3<f64>>,
    run: Vec<f64>,
    whole: f64,
}

impl Seam {
    fn at(&self, d: f64) -> Point3<f64> {
        let d = if self.closed { d.rem_euclid(self.whole) } else { d.clamp(0.0, self.whole) };
        let i = self.run.partition_point(|l| *l <= d).clamp(1, self.middle.len()) - 1;
        let (from, to) = (self.middle[i], self.middle[(i + 1) % self.middle.len()]);
        let span = (to - from).norm().max(1e-12);
        from + (to - from) * ((d - self.run[i]) / span).clamp(0.0, 1.0)
    }
}

/// One sheet of a strip: the whole of a seam that turns no corner, or the run between two.
struct Patch {
    /// Whether it runs all the way round a closed seam, lapping its own ends.
    closed: bool,
    /// Where each of its rows is along the seam's middle curve, and the run of that which is
    /// the face: a lapped loop's first and last three rows are past it.
    s: Vec<f64>,
    from: f64,
    to: f64,
    grid: Vec<Vec<Point3<f64>>>,
    sheet: Sheet,
}

/// The direction a field rises in at a point, if it has one.
fn unit(field: &GraphField, p: Point3<f64>) -> Option<Vector3<f64>> {
    gradient(field, p).try_normalize(1e-12)
}

/// A closed band of a blend's surface as sheets, from the rows `row_at` solves at a place round
/// the band and a set of places across it. With them, the places across that were used and how
/// many corners the band turns.
///
/// **Where an edge of the band turns a corner, the band is cut there.** A seam that crosses a
/// sharp edge of an operand takes the strip's edge round the corner with it, and the blend's
/// surface comes to a point there: just off the operand's edge it wraps round the edge at
/// whatever small distance it is from it, so its curvature has no bound. One smooth sheet
/// through that rounds the corner off -- by half a millimetre on the first wing's trailing
/// edge, at three millimetres a station -- and no longer meets the operand's skin. So each
/// corner is found, on a finer walk than the grid, as the place where one of `marks` -- the
/// operands' own directions at the ends of a row -- jumps, and stays jumped however near the
/// two rows are brought; the band is a sheet between corners, each its own face, sharing the
/// row that ends on the corner.
///
/// **Stations are spaced by how far the fastest-moving place across the band moves**, not by
/// the seam's length: round a thin trailing edge the middle of the blend hardly moves while
/// its edge on the wing goes round the whole edge. And they crowd toward each corner, each
/// half as far again from it as the last, which is how fast the surface changes there.
fn sheets_round(
    whole: f64,
    stations: usize,
    t: &[f64],
    row_at: &(dyn Fn(f64, &[f64]) -> Option<Vec<Point3<f64>>> + Sync),
    marks: &(dyn Fn(&[Point3<f64>]) -> Vec<Option<Vector3<f64>>> + Sync),
) -> Result<(Vec<Patch>, Vec<f64>, usize), String> {
    let solved = |at: &[f64], t: &[f64]| -> Result<Vec<Vec<Point3<f64>>>, String> {
        let rows: Vec<Option<Vec<Point3<f64>>>> = parallel(at.len(), |r| row_at(at[r], t));
        let lost = rows.iter().filter(|r| r.is_none()).count();
        if lost > 0 {
            return Err(format!("{lost} of {} rows did not solve", rows.len()));
        }
        Ok(rows.into_iter().flatten().collect())
    };
    let through = |closed: bool, s: Vec<f64>, from: f64, to: f64, grid: Vec<Vec<Point3<f64>>>, t: &[f64]| -> Result<Patch, String> {
        let sheet = Sheet::through(&grid, &s, t).ok_or_else(|| "the sheet through its points did not solve".to_string())?;
        Ok(Patch { closed, s, from, to, grid, sheet })
    };
    let step = whole / stations as f64;
    let fine = stations * 4;
    let at = |n: usize| whole * n as f64 / fine as f64;
    let places: Vec<f64> = (0..fine).map(at).collect();
    let scout = solved(&places, t)?;
    let marked: Vec<Vec<Option<Vector3<f64>>>> = parallel(fine, |i| marks(&scout[i]));
    let mut corners: Vec<f64> = Vec::new();
    for i in 0..fine {
        for which in 0..marked[i].len() {
            let (Some(before), Some(after)) = (marked[i][which], marked[(i + 1) % fine][which]) else { continue };
            if before.angle(&after).to_degrees() < 8.0 {
                continue;
            }
            // Between these two rows the mark goes from one value to another. Which side of
            // the corner a row is on is which of the two its own is nearer.
            let mark = |s: f64| row_at(s, t).and_then(|row| marks(&row)[which]);
            let (mut lo, mut hi) = (at(i), at(i + 1));
            for _ in 0..40 {
                let mid = 0.5 * (lo + hi);
                let Some(here) = mark(mid) else {
                    return Err("a row beside a corner did not solve".into());
                };
                if here.angle(&before) <= here.angle(&after) { lo = mid } else { hi = mid }
            }
            // A turn that is only quick closes up as the two rows are brought together; a
            // corner does not.
            let beside = step * 0.01;
            let (Some(low), Some(high)) = (mark(lo - beside), mark(hi + beside)) else { continue };
            if low.angle(&high).to_degrees() >= 5.0 {
                corners.push(0.5 * (lo + hi));
            }
        }
    }
    if corners.is_empty() {
        // Three stations past each end of the loop, so the sheet is smooth across where the
        // loop was cut.
        let s: Vec<f64> = (-3..stations as i64 + 4).map(|i| i as f64 * step).collect();
        let grid = solved(&s, t)?;
        return Ok((vec![through(true, s, 0.0, whole, grid, t)?], t.to_vec(), 0));
    }
    corners.sort_by(f64::total_cmp);
    corners.dedup_by(|x, y| (*x - *y).abs() < 1e-3);
    // The places across are left as they are. Crowding them toward each edge as the stations
    // crowd toward each corner was tried on the first wing: it took the sheet's worst from
    // 0.11 to 0.09 mm, let the loosest sewn joint out from 0.07 to 0.11, and made the kernel's
    // mesh of the face six times the size.
    let columns: Vec<f64> = t.to_vec();
    // How far the fastest-moving place across the band has moved, at each place round it, from
    // the first corner once round and back to it.
    let corner_rows = solved(&corners, t)?;
    let mut ring: Vec<(f64, &Vec<Point3<f64>>)> =
        places.iter().copied().zip(scout.iter()).chain(corners.iter().copied().zip(corner_rows.iter())).collect();
    ring.sort_by(|x, y| x.0.total_cmp(&y.0));
    let first = ring.iter().position(|(s, _)| *s == corners[0]).unwrap_or(0);
    ring.rotate_left(first);
    let mut moved: Vec<(f64, f64)> = Vec::with_capacity(ring.len() + 1);
    let mut so_far = 0.0;
    for i in 0..=ring.len() {
        let (s, row) = ring[i % ring.len()];
        let s = if i == ring.len() || s < corners[0] { s + whole } else { s };
        if i > 0 {
            so_far += row.iter().zip(ring[i - 1].1).map(|(p, q)| (p - q).norm()).fold(0.0, f64::max);
        }
        moved.push((s, so_far));
    }
    let pace = so_far / stations as f64;
    let finest = (pace * 0.01).max(1e-3);
    let moved_at = |s: f64| moved.iter().find(|(x, _)| (*x - s).abs() < 1e-12).map(|(_, l)| *l);
    let place_at = |l: f64| {
        let i = moved.partition_point(|(_, x)| *x <= l).clamp(1, moved.len() - 1);
        let ((s0, l0), (s1, l1)) = (moved[i - 1], moved[i]);
        if l1 - l0 < 1e-12 { s0 } else { s0 + (s1 - s0) * ((l - l0) / (l1 - l0)).clamp(0.0, 1.0) }
    };
    let mut patches = Vec::new();
    for (m, from) in corners.iter().enumerate() {
        let to = if m + 1 < corners.len() { corners[m + 1] } else { corners[0] + whole };
        let (Some(start), Some(end)) = (moved_at(*from), moved_at(to)) else {
            return Err("a corner was lost among the rows".into());
        };
        let length = end - start;
        let mut toward = vec![0.0];
        let mut gap = finest;
        while gap < pace && toward[toward.len() - 1] + gap < length * 0.5 {
            toward.push(toward[toward.len() - 1] + gap);
            gap *= 1.5;
        }
        let reach = toward[toward.len() - 1];
        let even = (((length - 2.0 * reach) / pace).ceil() as usize).max(1);
        let mut along: Vec<f64> = toward.clone();
        along.extend((1..even).map(|r| reach + (length - 2.0 * reach) * r as f64 / even as f64));
        along.extend(toward.iter().rev().map(|x| length - x));
        if along.len() < 4 {
            return Err("two corners nearer together than a sheet can be put between".into());
        }
        // **The row two sheets share is one row, solved once.** Solved again for the second
        // sheet it need not come out the same: where an edge of the band lies on an operand's
        // own edge the last step of a row is not a smooth problem, and a difference in the
        // sixteenth digit of where the row starts moved its end by more than the kernel will
        // call one point.
        let last = along.len() - 1;
        let between: Vec<f64> = (1..last).map(|r| place_at(start + along[r])).collect();
        let mut grid = Vec::with_capacity(along.len());
        grid.push(corner_rows[m].clone());
        grid.extend(solved(&between, &columns)?);
        grid.push(corner_rows[(m + 1) % corners.len()].clone());
        // The sheet's own measure along is how far its rows have moved, which is nearer to
        // length along the surface than the seam's is.
        let s: Vec<f64> = along.iter().map(|x| start + x).collect();
        patches.push(through(false, s, start, end, grid, &columns)?);
    }
    Ok((patches, columns, corners.len()))
}

/// Points on a loop that came in no order, put in order round it: by angle about their middle,
/// in the plane they lie nearest to.
fn in_order_round(mut points: Vec<Point3<f64>>) -> Vec<Point3<f64>> {
    let middle = points.iter().fold(Vector3::zeros(), |sum, p| sum + p.coords) / points.len() as f64;
    let mut spread = nalgebra::Matrix3::<f64>::zeros();
    for p in &points {
        let from = p.coords - middle;
        spread += from * from.transpose();
    }
    let eigen = nalgebra::SymmetricEigen::new(spread);
    let mut widest = [0usize, 1, 2];
    widest.sort_by(|x, y| eigen.eigenvalues[*y].total_cmp(&eigen.eigenvalues[*x]));
    let u: Vector3<f64> = eigen.eigenvectors.column(widest[0]).into_owned();
    let v: Vector3<f64> = eigen.eigenvectors.column(widest[1]).into_owned();
    let turn = |p: &Point3<f64>| (p.coords - middle).dot(&v).atan2((p.coords - middle).dot(&u));
    points.sort_by(|x, y| turn(x).total_cmp(&turn(y)));
    points.dedup_by(|x, y| (*x - *y).norm() < 1e-7);
    points
}

/// A surface read in a field, weighed by area: see [`Export::read_in`].
struct Reading {
    points: usize,
    mean: f64,
    p99: f64,
    worst: f64,
    place: Point3<f64>,
}

/// The blend's surface along one seam. See [`Export::strip`].
struct Strip {
    stations: usize,
    arcs: usize,
    /// Where across the section each column of the grid is.
    t: Vec<f64>,
    /// How many corners of an operand the seam crosses, each of which the blend fans round.
    fans: usize,
    patches: Vec<Patch>,
    solved_in: f64,
}

impl Strip {
    /// How far the solved points read from a field, and the sheets between them -- halfway
    /// along and halfway across -- at their 99th hundredth and at their worst.
    fn read_in(&self, blend: &GraphField) -> (f64, f64, f64) {
        let mut on_blend = 0.0f64;
        let mut reads = Vec::new();
        for patch in &self.patches {
            on_blend = patch.grid.iter().flatten().map(|p| blend.distance(*p).abs()).fold(on_blend, f64::max);
            for pair in patch.s.windows(2) {
                if pair[0] < patch.from - 1e-9 || pair[1] > patch.to + 1e-9 {
                    continue;
                }
                for across in self.t.windows(2) {
                    for (ds, dt) in [(0.5, 0.5), (0.5, 0.0), (0.0, 0.5)] {
                        let p = patch.sheet.at(pair[0] + (pair[1] - pair[0]) * ds, across[0] + (across[1] - across[0]) * dt);
                        reads.push(blend.distance(p).abs());
                    }
                }
            }
        }
        reads.sort_by(f64::total_cmp);
        (on_blend, reads[(reads.len() - 1) * 99 / 100], reads[reads.len() - 1])
    }
}

/// A blend whose own surface was constructed, and how it reads.
struct Built {
    node: NodeId,
    what: String,
    /// How many seams have their strip, and what was said of each that was left hard.
    built: usize,
    left: Vec<String>,
    /// The worst of the strips' sheets against the blend, between the points they pass through.
    sheet_p99: f64,
    sheet_worst: f64,
    /// The whole blended solid read in the blend's own field: points, mean, p99, worst, where.
    reads: Option<(usize, f64, f64, f64, Point3<f64>)>,
    /// The solid's volume and the field's.
    volumes: Option<(f64, f64)>,
    seconds: f64,
}

impl Built {
    fn print(&self) {
        println!(
            "  constructed at block {}: {}; {} seams built, {} left hard, in {:.1} s",
            self.node.raw(),
            self.what,
            self.built,
            self.left.len(),
            self.seconds
        );
        println!(
            "    the worst of its sheets, between the points it was put through: p99 {:.5}, worst {:.5} mm",
            self.sheet_p99, self.sheet_worst
        );
        if let Some((count, mean, p99, worst, at)) = self.reads {
            println!(
                "    read in the blend's own field, {count} points, weighed by area: mean {mean:.5}  p99 {p99:.5}  worst {worst:.5} mm at ({:.2}, {:.2}, {:.2})",
                at.x, at.y, at.z
            );
        }
        if let Some((solid, field)) = self.volumes {
            println!("    volume {solid:.1} mm3; the field's, over a grid, {field:.1} ({:+.3}%)", (solid / field - 1.0) * 100.0);
        }
    }

    fn line(&self) -> String {
        let reads = self.reads.map_or("unread".to_string(), |(_, mean, p99, worst, _)| format!("mean {mean:.4} p99 {p99:.4} worst {worst:.4}"));
        format!("{} constructed: {} seams, {} left hard [{reads}]", self.what, self.built, self.left.len())
    }
}

/// A cubic B-spline through points: Piegl and Tiller's global interpolation, clamped.
struct Spline {
    knots: Vec<f64>,
    count: usize,
}

impl Spline {
    /// The knots that go with `params`, by averaging: at least four of them.
    fn through(params: &[f64]) -> Self {
        let n = params.len();
        let mut knots = vec![params[0]; 4];
        for j in 1..n - 3 {
            knots.push((params[j] + params[j + 1] + params[j + 2]) / 3.0);
        }
        knots.extend([params[n - 1]; 4]);
        Self { knots, count: n }
    }

    /// The span `u` falls in and the four basis functions that are not nought there.
    fn basis(&self, u: f64) -> (usize, [f64; 4]) {
        let k = &self.knots;
        let mut span = 3;
        while span + 1 < self.count && u >= k[span + 1] {
            span += 1;
        }
        let mut n = [1.0, 0.0, 0.0, 0.0];
        let (mut left, mut right) = ([0.0; 4], [0.0; 4]);
        for j in 1..4 {
            left[j] = u - k[span + 1 - j];
            right[j] = k[span + j] - u;
            let mut saved = 0.0;
            for r in 0..j {
                let width = right[r + 1] + left[j - r];
                let temp = if width.abs() > 1e-300 { n[r] / width } else { 0.0 };
                n[r] = saved + right[r + 1] * temp;
                saved = left[j - r] * temp;
            }
            n[j] = saved;
        }
        (span, n)
    }

    /// The matrix that takes poles to the points at `params`.
    fn collocation(&self, params: &[f64]) -> nalgebra::DMatrix<f64> {
        let mut m = nalgebra::DMatrix::zeros(params.len(), self.count);
        for (row, u) in params.iter().enumerate() {
            let (span, n) = self.basis(*u);
            for (j, value) in n.iter().enumerate() {
                m[(row, span - 3 + j)] = *value;
            }
        }
        m
    }
}

/// A bicubic B-spline surface through a grid of points: stations along the seam by arc
/// positions across it.
struct Sheet {
    along: Spline,
    across: Spline,
    /// One matrix a coordinate, stations by arcs.
    poles: [nalgebra::DMatrix<f64>; 3],
}

impl Sheet {
    fn through(grid: &[Vec<Point3<f64>>], s: &[f64], t: &[f64]) -> Option<Self> {
        let (along, across) = (Spline::through(s), Spline::through(t));
        let (lu_s, lu_t) = (along.collocation(s).lu(), across.collocation(t).lu());
        let mut poles = Vec::new();
        for k in 0..3 {
            let q = nalgebra::DMatrix::from_fn(s.len(), t.len(), |i, j| grid[i][j][k]);
            // `A_s D A_t^T = Q`, one side at a time.
            let half = lu_s.solve(&q)?;
            poles.push(lu_t.solve(&half.transpose())?.transpose());
        }
        let [x, y, z]: [nalgebra::DMatrix<f64>; 3] = poles.try_into().ok()?;
        Some(Self { along, across, poles: [x, y, z] })
    }

    fn at(&self, s: f64, t: f64) -> Point3<f64> {
        let ((i0, ns), (j0, nt)) = (self.along.basis(s), self.across.basis(t));
        let mut p = Point3::origin();
        for (a, wa) in ns.iter().enumerate() {
            for (b, wb) in nt.iter().enumerate() {
                for k in 0..3 {
                    p[k] += wa * wb * self.poles[k][(i0 - 3 + a, j0 - 3 + b)];
                }
            }
        }
        p
    }
}

/// The gradient of a field by central differences, which is right for a field whose value is
/// only a lower bound as well as for a true distance.
fn gradient(field: &GraphField, p: Point3<f64>) -> Vector3<f64> {
    let h = 1e-4;
    Vector3::new(
        field.distance(p + Vector3::x() * h) - field.distance(p - Vector3::x() * h),
        field.distance(p + Vector3::y() * h) - field.distance(p - Vector3::y() * h),
        field.distance(p + Vector3::z() * h) - field.distance(p - Vector3::z() * h),
    ) / (2.0 * h)
}

/// The point near `from` where the two operands read `(wa, wb)`, moving only in the plane their
/// two gradients span, which is the plane the blend's own section lies in.
///
/// **To a hundred-millionth of a millimetre where the fields are smooth, and to a millionth
/// where one has a crease.** A field that is a lower bound and not a distance is made of
/// pieces, and its slope steps where two meet: a loft's does in the open air fifty millimetres
/// off the wing. A point wanted on such a crease is come at from either side in turn, each
/// step by the slope of the side it is on, and closes on it by a tenth a step and not by
/// squaring: forty steps left one 2.6e-8 mm short, and with it two stations of a wing's root
/// and so the whole blend. So the nearest it came is kept, and is the answer if it is within a
/// millionth, which is a ten-thousandth of what anything here is sewn at.
fn where_they_read(a: &GraphField, b: &GraphField, from: Point3<f64>, wa: f64, wb: f64, reach: f64) -> Option<Point3<f64>> {
    let mut p = from;
    let mut best = (f64::INFINITY, from);
    for _ in 0..80 {
        let (fa, fb) = (a.distance(p) - wa, b.distance(p) - wb);
        let off = fa.abs().max(fb.abs());
        if off < 1e-8 {
            return Some(p);
        }
        if off < best.0 {
            best = (off, p);
        }
        let (ga, gb) = (gradient(a, p), gradient(b, p));
        let (aa, ab, bb) = (ga.dot(&ga), ga.dot(&gb), gb.dot(&gb));
        let det = aa * bb - ab * ab;
        if det.abs() < 1e-9 * aa * bb {
            break;
        }
        let (la, lb) = ((-fa * bb + fb * ab) / det, (-fb * aa + fa * ab) / det);
        let mut step = ga * la + gb * lb;
        let length = step.norm();
        if length > reach {
            step *= reach / length;
        }
        p += step;
    }
    (best.0 < 1e-6).then_some(best.1)
}

/// As [`where_they_read`], but only among the points of one plane: `from` moved along `e1` and
/// `e2`. Two readings and two ways to move, so the point is the only one there.
fn where_they_read_in(
    a: &GraphField,
    b: &GraphField,
    from: Point3<f64>,
    (wa, wb): (f64, f64),
    (e1, e2): (Vector3<f64>, Vector3<f64>),
    reach: f64,
) -> Option<Point3<f64>> {
    let mut p = from;
    let mut best = (f64::INFINITY, from);
    for _ in 0..80 {
        let (fa, fb) = (a.distance(p) - wa, b.distance(p) - wb);
        let off = fa.abs().max(fb.abs());
        if off < 1e-8 {
            return Some(p);
        }
        if off < best.0 {
            best = (off, p);
        }
        let (ga, gb) = (gradient(a, p), gradient(b, p));
        let (a1, a2, b1, b2) = (ga.dot(&e1), ga.dot(&e2), gb.dot(&e1), gb.dot(&e2));
        let det = a1 * b2 - a2 * b1;
        if det.abs() < 1e-9 {
            break;
        }
        let mut step = e1 * ((-fa * b2 + fb * a2) / det) + e2 * ((-fb * a1 + fa * b1) / det);
        let length = step.norm();
        if length > reach {
            step *= reach / length;
        }
        p += step;
    }
    (best.0 < 1e-6).then_some(best.1)
}

/// An extrude's profile and the run it is carried along. See [`Export::swept`].
struct Swept {
    /// The profile's face, in the profile's own plane.
    face: Shape,
    /// The way it is carried: the plane's normal, or the sweep's own direction when it leans.
    along: Vector3<f64>,
    /// The cosine between the two, which is what a leaning extrude's field is multiplied by.
    honesty: f64,
    /// Where along that way the solid begins and ends.
    lo: f64,
    hi: f64,
}

/// A revolve's footprint and what it is turned about. See [`Export::turning`].
struct Turning {
    /// The flat faces that are turned: the profile's, or what is left of it once the far side
    /// is folded over the axis.
    faces: Vec<Shape>,
    origin: Vector3<f64>,
    axis: Vector3<f64>,
    /// Degrees: where the wedge starts, and how much of a turn it is.
    from: f64,
    total: f64,
    whole: bool,
    /// A box over the half of space on the profile's side of the axis.
    near_side: Shape,
}

struct Export<'a> {
    doc: &'a Document,
    graph: &'a Graph,
    done: HashMap<NodeId, Shape>,
    /// How many blocks of each kind were lowered to the kernel's own surface for them.
    exact: BTreeMap<&'static str, usize>,
    /// The kernel substitutes, each to be measured.
    kernel: Vec<Measured>,
    /// The two-operand blends that were lowered, for [`Export::converge`].
    blends: Vec<BlendSite>,
    /// Whether a two-operand blend's own surface is constructed, or the kernel's fillet is
    /// asked to stand in for it.
    strips: bool,
    /// The blends whose own surface was constructed.
    built: Vec<Built>,
    /// Where the result is written, for what is written beside it.
    out: String,
    /// Whether the pieces a construction is made from are written beside the result.
    debug: bool,
    /// Half the side of the box a half-space is cut to.
    far: f64,
    fuzzy: f64,
    /// Whether a parallel of a profile has been built yet. See [`Export::fuzz`].
    offsets: std::cell::Cell<bool>,
    /// How near two sides must be to be sewn into one, when a strip is put into a solid.
    /// **Far looser than the strip is true**, and that is a fault of this spike, not a
    /// setting: where the seam crosses a sharp edge of an operand the strip's own edge turns
    /// a corner there, a smooth sheet rounds it, and the two are a few tenths of a millimetre
    /// apart over a millimetre or two. The strip has to be split at such an edge (the spec's
    /// section 5.4, step 5), which this does not do.
    sew: f64,
    /// How many stations along its middle a strip that is put into a solid has.
    trim_stations: usize,
    linear: f64,
    angular: f64,
    compile: f64,
}

impl Export<'_> {
    /// How far apart two things may be and still be one to the kernel's booleans.
    ///
    /// **A hundredth of a millimetre once any parallel of a profile is in the tree.** The
    /// kernel's parallel of a curve is itself an approximation, and booleans between solids
    /// built on two of them went quietly wrong at nought and at a micron: a wing grown by a
    /// blend's radius and its mirror image, which overlap by a million cubic millimetres, came
    /// back as two solids with nothing in common, and every answer after that was nonsense
    /// with a valid solid's name on it. At a hundredth they are one solid.
    fn fuzz(&self) -> f64 {
        if self.offsets.get() { self.fuzzy.max(1e-2) } else { self.fuzzy }
    }

    fn refuse<T>(&self, node: NodeId, why: impl Into<String>) -> Result<T, Refusal> {
        let kind = self.graph.node(node).map_or("missing", kind_of);
        Err(Refusal { node, kind, why: why.into() })
    }

    fn number(&self, node: NodeId, r: &ParamRef) -> Result<f64, Refusal> {
        if r.driver().is_some() {
            return self.refuse(node, "a number that follows a ramp");
        }
        match self.doc.resolve(r) {
            Some(v) if v.is_finite() => Ok(v),
            _ => self.refuse(node, "a number that does not resolve"),
        }
    }

    fn triple(&self, node: NodeId, r: &[ParamRef; 3]) -> Result<Vector3<f64>, Refusal> {
        Ok(Vector3::new(self.number(node, &r[0])?, self.number(node, &r[1])?, self.number(node, &r[2])?))
    }

    fn place(&self, node: NodeId, place: &Place) -> Result<Point3<f64>, Refusal> {
        let resolve = |r: &ParamRef| self.doc.resolve(r);
        resolve_place_for(self.doc, self.graph, node, place, &resolve)
            .or_else(|e| self.refuse(node, format!("its place: {e}")))
    }

    fn ends(&self, node: NodeId, ends: &fieldform_scene::Ends) -> Result<(Point3<f64>, Point3<f64>), Refusal> {
        let resolve = |r: &ParamRef| self.doc.resolve(r).unwrap_or(f64::NAN);
        let (a, b) = fieldform_field::ends_at(ends, self.doc, self.graph, &resolve);
        if a.coords.iter().chain(b.coords.iter()).all(|c| c.is_finite()) && (b - a).norm() > 1e-9 {
            Ok((a, b))
        } else {
            self.refuse(node, "two ends that are one point, or do not resolve")
        }
    }

    fn input(&mut self, node: NodeId, slot: &Operand) -> Result<Shape, Refusal> {
        match slot.source() {
            Some(id) => self.lower(id),
            None => self.refuse(node, "an empty slot"),
        }
    }

    fn moved(&self, node: NodeId, shape: &Shape, m: &Matrix3<f64>, t: &Vector3<f64>) -> Result<Shape, Refusal> {
        shape.moved(&rows(m, t)).map_or_else(|| self.refuse(node, "the kernel would not place it"), Ok)
    }

    fn count(&mut self, node: NodeId) {
        let kind = self.graph.node(node).map_or("missing", kind_of);
        *self.exact.entry(kind).or_default() += 1;
    }

    /// The edges a rounded or chamfered primitive has, softened; the primitive as it is when
    /// the edge is hard. Square edges of a true-distance solid, so the kernel's fillet is the
    /// field's own surface for a round, and a substitute for the other two shapes.
    fn edged(&mut self, node: NodeId, shape: Shape, edge: &Fillet) -> Result<Shape, Refusal> {
        let radius = self.number(node, &edge.radius)?;
        if radius <= 0.0 {
            return Ok(shape);
        }
        let chamfer = edge.continuity == Continuity::Chamfer;
        let Some(soft) = shape.softened(radius, chamfer) else {
            return self.refuse(node, format!("the kernel could not soften its edges by {radius}"));
        };
        if edge.continuity == Continuity::G2 || edge.second_leg().is_some() {
            self.kernel.push(Measured {
                node,
                what: format!("{:?} edge of {radius} mm as the kernel's round", edge.continuity),
                worst: None,
                p99: None,
            });
        }
        Ok(soft)
    }

    /// The flat face a profile's curves bound: the curves themselves, pole for pole.
    fn profile_face(&self, node: NodeId, seed: CurveId, ignore: Option<CurveId>) -> Result<Shape, Refusal> {
        let members = match loop_from(self.doc, seed, ignore) {
            Ok(members) => members,
            Err(e) => return self.refuse(node, format!("its profile: {e}")),
        };
        let mut edges: Vec<Shape> = Vec::new();
        for id in members {
            let Some(curve) = self.doc.curves.get(&id) else {
                return self.refuse(node, "a curve that is not in the document");
            };
            let poles: Vec<DVec3> = curve.control_points().iter().map(|p| at(*p)).collect();
            if curve.degree() == 1 {
                // A polyline is its sides. One B-spline with a corner at every knot is a curve
                // the kernel reads and then trips over in a boolean.
                for pair in poles.windows(2) {
                    if (pair[1] - pair[0]).length() > 1e-9 {
                        edges.push(Edge::segment(pair[0], pair[1]).into());
                    }
                }
                continue;
            }
            match Shape::nurbs_edge(curve.degree(), &poles, curve.weights(), curve.knots()) {
                Some(edge) => edges.push(edge),
                None => return self.refuse(node, format!("the kernel would not take curve {}", curve.name)),
            }
        }
        Shape::profile_face(edges.iter(), 2.0 * fieldform_scene::JOINED_MM).map_or_else(
            || self.refuse(node, "its curves do not make one flat closed face in the kernel"),
            Ok,
        )
    }

    /// A solid of revolution about `+Z` from a half-outline of lines and arcs, placed on an
    /// axis from `base` towards `top`. `outline` runs from the axis round to the axis again.
    fn turned(&self, node: NodeId, outline: Vec<Shape>, base: Point3<f64>, top: Point3<f64>) -> Result<Shape, Refusal> {
        let Some(face) = Shape::profile_face(outline.iter(), 1e-7) else {
            return self.refuse(node, "its half-outline does not close in the kernel");
        };
        let Some(solid) = face.revolution(DVec3::ZERO, DVec3::Z, std::f64::consts::TAU) else {
            return self.refuse(node, "the kernel would not turn its half-outline");
        };
        let turn = fieldform_field::rotation_from_z(top - base);
        self.moved(node, &solid, turn.matrix(), &base.coords)
    }

    /// An extrude read as the field reads it: its profile's face in the profile's own plane,
    /// and the run it is carried along.
    ///
    /// **A leaning sweep is the same solid sheared**, and exactly so. The field slides a point
    /// back along the sweep until it lands on the profile's plane, asks the profile about where
    /// it landed, and asks the depth about how far it slid (`SkewExtrusion`). That is the
    /// profile's face carried along the sweep's own direction, with the depth measured along
    /// the sweep and the two ends parallel to the profile's plane.
    fn swept(&self, id: NodeId, node: &Node) -> Result<Swept, Refusal> {
        let Node::Extrude { outline, sweep, start, height, sides, draft, rims, .. } = node else {
            return self.refuse(id, "not an extrude");
        };
        let doc = self.doc;
        let resolve = |r: &ParamRef| doc.resolve(r);
        let Outline::Closed { profile } = outline else {
            return self.refuse(id, "a wall, which is an offset of an open chain");
        };
        let side_two_draft = match sides {
            Sides::Two { draft, .. } => self.number(id, draft)?,
            _ => 0.0,
        };
        if self.number(id, draft)? != 0.0 || side_two_draft != 0.0 {
            return self.refuse(id, "a draft");
        }
        if self.number(id, &rims.radius)? > 0.0 {
            return self.refuse(id, "softened rims");
        }
        let Some(seed) = profile.source() else {
            return self.refuse(id, "an empty profile slot");
        };
        let section = match extrude_section(self.doc, outline, sweep, PROFILE_TURN_DEGREES) {
            Ok(section) => section,
            Err(e) => return self.refuse(id, format!("its section: {e}")),
        };
        let normal = section.normal.normalize();
        let (along, honesty) = match sweep {
            Sweep::Normal => (normal, 1.0),
            leaning => {
                let Some(toward) = sweep_direction(self.doc, leaning, &resolve) else {
                    return self.refuse(id, "a sweep with no direction");
                };
                let honesty = toward.dot(&normal).abs();
                if honesty < 1e-6 {
                    return self.refuse(id, "a sweep lying in its profile's plane");
                }
                (toward, honesty)
            }
        };
        let (h, from) = (self.number(id, height)?, self.number(id, start)?);
        let (lo, hi) = match sides {
            Sides::One => (from.min(from + h), from.max(from + h)),
            Sides::Symmetric => (from - h.abs() * 0.5, from + h.abs() * 0.5),
            Sides::Two { height: other, .. } => {
                let forward = if h < 0.0 { -1.0 } else { 1.0 };
                let (a, b) = (from - forward * self.number(id, other)?.abs(), from + forward * h.abs());
                (a.min(b), a.max(b))
            }
        };
        if hi - lo <= 1e-9 {
            return self.refuse(id, "no depth");
        }
        let face = self.profile_face(id, seed, sweep.source())?;
        Ok(Swept { face, along, honesty, lo, hi })
    }

    /// A revolve read as the field reads it: the flat faces that are turned, and about what.
    fn turning(&self, id: NodeId, node: &Node) -> Result<Turning, Refusal> {
        let Node::Revolve { outline, frame, angle, sides, rims } = node else {
            return self.refuse(id, "not a revolve");
        };
        let doc = self.doc;
        let resolve = |r: &ParamRef| doc.resolve(r);
        let Outline::Closed { profile } = outline else {
            return self.refuse(id, "a wall, which is an offset of an open chain");
        };
        let Some(seed) = profile.source() else {
            return self.refuse(id, "an empty profile slot");
        };
        let (origin, turn) = match resolve_frame(self.doc, self.graph, frame, &resolve) {
            Ok(found) => found,
            Err(e) => return self.refuse(id, format!("its axis: {e}")),
        };
        let axis = turn * Vector3::z();
        let (from, total) = match revolve_wedge(self.doc, angle, sides) {
            Ok(found) => found,
            Err(e) => return self.refuse(id, format!("its angle: {e}")),
        };
        let whole = total >= 360.0 - 1e-9;
        if !whole && self.number(id, &rims.radius)? > 0.0 {
            return self.refuse(id, "softened rims");
        }
        // The field turns the profile's *radial footprint*, which is the profile only when it
        // lies in a plane through the axis. Off that plane the turned surface is not a surface
        // of revolution of these curves, and is a later phase's.
        let members = match loop_from(self.doc, seed, frame.curve_source()) {
            Ok(members) => members,
            Err(e) => return self.refuse(id, format!("its profile: {e}")),
        };
        let radial = |p: &Point3<f64>| {
            let q = p.coords - origin;
            q - axis * q.dot(&axis)
        };
        let curves: Vec<_> = members.iter().filter_map(|c| self.doc.curves.get(c)).collect();
        let out = curves
            .iter()
            .flat_map(|c| c.control_points())
            .map(radial)
            .max_by(|a, b| a.norm().total_cmp(&b.norm()));
        let Some(out) = out.filter(|v| v.norm() > 1e-7).map(|v| v.normalize()) else {
            return self.refuse(id, "a profile that lies on the axis");
        };
        let across = axis.cross(&out);
        if curves.iter().flat_map(|c| c.control_points()).any(|p| (p.coords - origin).dot(&across).abs() > 1e-6) {
            return self.refuse(id, "a profile off the plane through its axis");
        }
        let crosses = curves.iter().flat_map(|c| c.tessellate(0.01)).any(|p| radial(&p).dot(&out) < -1e-6);
        let face = self.profile_face(id, seed, frame.curve_source())?;
        let w = self.far;
        let basis = Matrix3::from_columns(&[out, across, axis]);
        let side = |from: f64, to: f64| Shape::box_from_corners(dvec3(from, -w, -w), dvec3(to, w, w)).moved(&rows(&basis, &origin));
        let (Some(near_side), Some(far_side)) = (side(0.0, w), side(-w, 0.0)) else {
            return self.refuse(id, "the kernel would not place the cut along its axis");
        };
        let mut faces = vec![face.share()];
        if crosses {
            // **The field folds the far side onto the near one and fills even-odd**
            // (`Profile::about_axis`), so what is turned is the part of either half the other
            // does not cover. The same here: the face cut along the axis, the far piece carried
            // round by half a turn, and the two taken from each other.
            if !whole {
                return self.refuse(id, "a profile that crosses its axis, turned through part of a turn");
            }
            let near = self.combine(id, &face, &near_side, BooleanKind::Intersection)?;
            let far = self.combine(id, &face, &far_side, BooleanKind::Intersection)?;
            let half = Rotation3::from_axis_angle(&Unit::new_normalize(axis), std::f64::consts::PI);
            let folded = self.moved(id, &far, half.matrix(), &(origin - half * origin))?;
            faces.clear();
            for (keep, drop) in [(&near, &folded), (&folded, &near)] {
                let piece = self.combine(id, keep, drop, BooleanKind::Difference)?;
                faces.extend(piece.faces().map(Shape::from));
            }
            if faces.is_empty() {
                return self.refuse(id, "a profile whose two sides cover each other, which is no solid");
            }
        }
        Ok(Turning { faces, origin, axis, from, total, whole, near_side })
    }

    /// Flat faces turned about a revolve's axis through its wedge, and joined.
    fn turn(&self, id: NodeId, turning: &Turning, faces: &[Shape]) -> Result<Shape, Refusal> {
        let axis = Unit::new_normalize(turning.axis);
        let origin = turning.origin;
        let mut turned: Option<Shape> = None;
        for face in faces {
            let mut face = face.share();
            if !turning.whole && turning.from != 0.0 {
                let spin = Rotation3::from_axis_angle(&axis, turning.from.to_radians());
                face = self.moved(id, &face, spin.matrix(), &(origin - spin * origin))?;
            }
            let radians = if turning.whole { std::f64::consts::TAU } else { turning.total.to_radians() };
            let Some(solid) = face.revolution(dir(origin), dir(turning.axis), radians) else {
                return self.refuse(id, "the kernel would not turn its profile");
            };
            turned = Some(match turned {
                None => solid,
                Some(so_far) => self.combine(id, &so_far, &solid, BooleanKind::Union)?,
            });
        }
        turned.map_or_else(|| self.refuse(id, "nothing to turn"), Ok)
    }

    /// Flat faces grown by `d` in their own plane, or shrunk when it is negative: each face
    /// on its own, and the results joined. `None` where the kernel could not.
    fn grown_in_plane(&self, faces: &[Shape], d: f64) -> Option<Vec<Shape>> {
        self.offsets.set(true);
        let mut grown: Vec<Shape> = Vec::new();
        for face in faces {
            let before = face.area();
            let mut made = face.offset_in_plane(d)?;
            // Which way is out is the face's own business, and it is not always the way asked.
            if (made.area() - before) * d < 0.0 {
                made = face.offset_in_plane(-d)?;
            }
            grown.extend(made.faces().map(Shape::from));
        }
        Some(grown)
    }

    /// Where a block's field reads `d`: the block grown by `d`, or shrunk when it is negative.
    /// `None` when it is shrunk to nothing, which is an answer.
    ///
    /// **The spec's section 5.7, for the blocks it is exact on.** An offset block is `F - d`,
    /// so its surface is a level set of its input's field and not, in general, the kernel's
    /// offset of its input's surface. It is pushed down to the leaves -- through a union as the
    /// union of what its operands grow to, through a mirror and a rigid move unchanged -- and at
    /// a leaf whose field is a distance in its own section the level set is the section grown
    /// in its plane, which the kernel does exactly. The same thing is what says where a blend's
    /// strip meets each operand, since that is where the *other* operand reads the radius.
    fn grown(&mut self, asked_by: NodeId, id: NodeId, d: f64) -> Result<Option<Shape>, Refusal> {
        if d == 0.0 {
            return self.lower(id).map(Some);
        }
        let Some(node) = self.graph.node(id).cloned() else {
            return self.refuse(asked_by, "a block that is not in the graph");
        };
        match &node {
            Node::Sphere { centre, radius } => {
                let (c, r) = (self.place(id, centre)?, self.number(id, radius)? + d);
                Ok((r > 1e-9).then(|| Shape::sphere(r).at(at(c)).build()))
            }
            Node::Cuboid { centre, size, edge, turn } => {
                if self.number(id, &edge.radius)? > 0.0 {
                    return self.refuse(asked_by, "an offset of a cuboid with softened edges");
                }
                let (c, s) = (self.place(id, centre)?, self.triple(id, size)?.abs().add_scalar(2.0 * d));
                if s.min() <= 1e-9 {
                    return Ok(None);
                }
                let turn = self.turn_of(turn);
                let upright = turn.angle() < 1e-12;
                let solid = if upright { Shape::box_from_corners(at(c - s * 0.5), at(c + s * 0.5)) } else { Shape::box_from_corners(dir(-s * 0.5), dir(s * 0.5)) };
                // Outward a box's distance rounds every edge and corner by the distance itself.
                let solid = if d < 0.0 {
                    solid
                } else {
                    match solid.softened(d, false) {
                        Some(rounded) => rounded,
                        None => return self.refuse(asked_by, "the kernel could not round a grown cuboid"),
                    }
                };
                if upright {
                    return Ok(Some(solid));
                }
                self.moved(asked_by, &solid, turn.matrix(), &c.coords).map(Some)
            }
            Node::Cylinder { ends, radius, edge } => {
                if self.number(id, &edge.radius)? > 0.0 {
                    return self.refuse(asked_by, "an offset of a cylinder with softened edges");
                }
                let ((base, top), r) = (self.ends(id, ends)?, self.number(id, radius)?.abs() + d);
                let along = (top - base).normalize();
                let length = (top - base).norm() + 2.0 * d;
                if r <= 1e-9 || length <= 1e-9 {
                    return Ok(None);
                }
                let solid = Shape::cylinder(at(base - along * d), r, dir(along), length);
                if d < 0.0 {
                    return Ok(Some(solid));
                }
                solid.softened(d, false).map_or_else(|| self.refuse(asked_by, "the kernel could not round a grown cylinder"), |s| Ok(Some(s)))
            }
            Node::Revolve { rims, .. } => {
                if self.number(id, &rims.radius)? > 0.0 {
                    return self.refuse(asked_by, "an offset of a revolve with softened rims");
                }
                let turning = self.turning(id, &node)?;
                if !turning.whole {
                    return self.refuse(asked_by, "an offset of part of a turn, whose flat ends move too");
                }
                // **In the plane through the axis, on both sides of it.** The field's distance
                // is to the footprint and to its image across the axis alike, so what is grown
                // is the two together: a bore closes when the offset is wider than it, and an
                // outline that reaches the axis does not grow a wall along it.
                let half = Rotation3::from_axis_angle(&Unit::new_normalize(turning.axis), std::f64::consts::PI);
                let o = turning.origin;
                // **Where the footprint only touches the axis, the two are joined by their own
                // edges.** A profile closed along its axis has an edge on it, and its image has
                // the same one. The kernel's union of two flat faces that share no more than an
                // edge was left as two faces, each then shrunk away from the axis as well, and
                // the hollow of a fuselage came out with a rod down its middle the offset's own
                // radius. So the edges of both that are not on the axis are made one outline,
                // and that is the face, if it closes and its area is the two's together.
                let off_axis = |p: DVec3| {
                    let q = Vector3::new(p.x, p.y, p.z) - o;
                    (q - turning.axis * q.dot(&turning.axis)).norm()
                };
                let mut pieces: Vec<Shape> = Vec::new();
                for face in &turning.faces {
                    let image = self.moved(id, face, half.matrix(), &(o - half * o))?;
                    pieces.extend([face.share(), image]);
                }
                let (mut outline, mut on_axis) = (Vec::new(), 0usize);
                for piece in &pieces {
                    for edge in piece.edges() {
                        if edge.approximation_segments().all(|p| off_axis(p) < 1e-6) {
                            on_axis += 1;
                        } else {
                            outline.push(Shape::from(&edge));
                        }
                    }
                }
                let apart: f64 = pieces.iter().map(Shape::area).sum();
                let by_edges = (on_axis > 0)
                    .then(|| Shape::profile_face(outline.iter(), 1e-6))
                    .flatten()
                    .filter(|face| (face.area() - apart).abs() <= 1e-6 * apart);
                if self.debug {
                    println!(
                        "        a revolve's footprint and its image across the axis: {on_axis} edges on the axis; {}",
                        if by_edges.is_some() { "joined by their own edges into one face" } else { "joined by the kernel's union" }
                    );
                }
                let faces: Vec<Shape> = match by_edges {
                    Some(face) => vec![face],
                    None => {
                        let mut both: Option<Shape> = None;
                        for piece in &pieces {
                            both = Some(match both {
                                None => piece.share(),
                                Some(so_far) => self.combine(id, &so_far, piece, BooleanKind::Union)?,
                            });
                        }
                        let Some(both) = both.and_then(|b| b.unified()) else {
                            return self.refuse(asked_by, "the kernel could not join a revolve's footprint to its image");
                        };
                        both.faces().map(Shape::from).collect()
                    }
                };
                if self.debug {
                    println!("        what is grown in its plane by {d} mm: {} faces", faces.len());
                }
                let Some(grown) = self.grown_in_plane(&faces, d) else {
                    return self.refuse(asked_by, format!("the kernel could not offset a revolve's footprint by {d} mm"));
                };
                let mut joined: Option<Shape> = None;
                for face in &grown {
                    joined = Some(match joined {
                        None => face.share(),
                        Some(so_far) => self.combine(id, &so_far, face, BooleanKind::Union)?,
                    });
                }
                let mut near: Vec<Shape> = Vec::new();
                if let Some(joined) = joined.and_then(|j| if grown.len() > 1 { j.unified() } else { Some(j) }) {
                    let kept = self.combine(id, &joined, &turning.near_side, BooleanKind::Intersection)?;
                    near.extend(kept.faces().map(Shape::from));
                }
                if near.is_empty() {
                    return Ok(None);
                }
                self.turn(id, &turning, &near).map(Some)
            }
            Node::Extrude { sweep, .. } => {
                let swept = self.swept(id, &node)?;
                // **Exact for a leaning sweep, and for a straight one shrunk.** A leaning
                // extrude's field is the larger of its profile's reading and its depth's, times
                // the lean's cosine, so its level set is the profile grown in its plane by the
                // distance over that cosine, between ends moved by the same: no rounding where
                // they meet. A straight one's is a true distance, and grown outward its rims
                // round, which this does not build.
                if matches!(sweep, Sweep::Normal) && d > 0.0 {
                    return self.refuse(asked_by, "an offset outward of a straight extrude, whose rims round");
                }
                let by = d / swept.honesty;
                let Some(grown) = self.grown_in_plane(std::slice::from_ref(&swept.face), by) else {
                    return self.refuse(asked_by, format!("the kernel could not offset an extrude's profile by {by} mm"));
                };
                let (lo, hi) = (swept.lo - by, swept.hi + by);
                if grown.is_empty() || hi - lo <= 1e-9 {
                    return Ok(None);
                }
                let mut solid: Option<Shape> = None;
                for face in &grown {
                    let face = self.moved(id, face, &Matrix3::identity(), &(swept.along * lo))?;
                    let Some(piece) = face.prism(dir(swept.along * (hi - lo))) else {
                        return self.refuse(asked_by, "the kernel would not sweep a grown profile");
                    };
                    solid = Some(match solid {
                        None => piece,
                        Some(so_far) => self.combine(id, &so_far, &piece, BooleanKind::Union)?,
                    });
                }
                Ok(solid)
            }
            Node::Loft { .. } => {
                let loft = self.lofting(id, &node)?;
                if d < 0.0 {
                    return self.refuse(asked_by, "an offset inward of a loft, whose sections close up on themselves");
                }
                match self.loft_grown(id, &loft, d) {
                    Ok(solid) => Ok(Some(solid)),
                    Err(why) => self.refuse(asked_by, why),
                }
            }
            Node::Mirror { input, frame, join } => {
                let doc = self.doc;
                let resolve = |r: &ParamRef| doc.resolve(r);
                let (origin, turn) = match resolve_frame(self.doc, self.graph, frame, &resolve) {
                    Ok(found) => found,
                    Err(e) => return self.refuse(id, format!("its plane: {e}")),
                };
                let n = turn * Vector3::z();
                let Some(inner) = input.source() else {
                    return self.refuse(id, "an empty slot");
                };
                let Some(inner) = self.grown(asked_by, inner, d)? else {
                    return Ok(None);
                };
                let flip = Matrix3::identity() - n * n.transpose() * 2.0;
                let image = self.moved(id, &inner, &flip, &(n * (2.0 * n.dot(&origin))))?;
                if *join { self.combine(id, &inner, &image, BooleanKind::Union).map(Some) } else { Ok(Some(image)) }
            }
            Node::Transform { input, translation, rotation, scale, about } => {
                let doc = self.doc;
                let resolve = |r: &ParamRef| doc.resolve(r);
                let (t, r, s) = (self.triple(id, translation)?, self.triple(id, rotation)?, self.number(id, scale)?);
                if s <= 0.0 {
                    return self.refuse(id, "a scale of nothing or less");
                }
                let turn = Rotation3::from_euler_angles(r.x.to_radians(), r.y.to_radians(), r.z.to_radians());
                let c = match resolve_pivot(self.doc, self.graph, id, about, &resolve) {
                    Ok(c) => c,
                    Err(e) => return self.refuse(id, format!("its pivot: {e}")),
                };
                let Some(inner) = input.source() else {
                    return self.refuse(id, "an empty slot");
                };
                // A scale scales the field's value with the solid, so the distance inside it
                // is the distance asked for over the scale.
                let Some(inner) = self.grown(asked_by, inner, d / s)? else {
                    return Ok(None);
                };
                self.moved(id, &inner, &(turn.matrix() * s), &(t + c.coords - turn * (c.coords * s))).map(Some)
            }
            Node::Boolean { op, inputs } => {
                // `min(a, b) - d` is the union of the two grown; `max(a, -b) - d` is the first
                // grown less the second *shrunk*; `max(a, b) - d` is what both grown hold.
                let mut joined: Option<Shape> = None;
                for (i, slot) in inputs.iter().enumerate() {
                    let Some(inner) = slot.source() else {
                        return self.refuse(id, "an empty slot");
                    };
                    let taken_away = *op == BooleanOp::Difference && i > 0;
                    let next = self.grown(asked_by, inner, if taken_away { -d } else { d })?;
                    joined = match (op, i, joined, next) {
                        (_, 0, _, next) => next,
                        (BooleanOp::Union, _, Some(so_far), Some(next)) => Some(self.combine(id, &so_far, &next, BooleanKind::Union)?),
                        (BooleanOp::Union, _, so_far, next) => so_far.or(next),
                        (BooleanOp::Difference, _, Some(so_far), Some(next)) => Some(self.combine(id, &so_far, &next, BooleanKind::Difference)?),
                        (BooleanOp::Difference, _, so_far, _) => so_far,
                        (BooleanOp::Intersection, _, Some(so_far), Some(next)) => Some(self.combine(id, &so_far, &next, BooleanKind::Intersection)?),
                        (BooleanOp::Intersection, _, _, _) => None,
                    };
                }
                Ok(joined)
            }
            other => self.refuse(asked_by, format!("an offset of a {}, which this has no rule for yet", kind_of(other))),
        }
    }

    fn combine(&self, node: NodeId, a: &Shape, b: &Shape, kind: BooleanKind) -> Result<Shape, Refusal> {
        a.combined(b, kind, self.fuzz())
            .map_or_else(|| self.refuse(node, format!("the kernel's {kind:?} failed")), Ok)
    }

    fn lower(&mut self, id: NodeId) -> Result<Shape, Refusal> {
        if let Some(shape) = self.done.get(&id) {
            return Ok(shape.share());
        }
        let shape = self.lower_new(id)?;
        self.done.insert(id, shape.share());
        Ok(shape)
    }

    fn lower_new(&mut self, id: NodeId) -> Result<Shape, Refusal> {
        let Some(node) = self.graph.node(id).cloned() else {
            return self.refuse(id, "a block that is not in the graph");
        };
        let doc = self.doc;
        let resolve = |r: &ParamRef| doc.resolve(r);
        let shape = match &node {
            Node::Sphere { centre, radius } => {
                let (c, r) = (self.place(id, centre)?, self.number(id, radius)?);
                if r <= 1e-9 {
                    return self.refuse(id, "no radius");
                }
                Shape::sphere(r).at(at(c)).build()
            }
            Node::Cuboid { centre, size, edge, turn } => {
                let (c, s) = (self.place(id, centre)?, self.triple(id, size)?.abs());
                if s.min() <= 1e-9 {
                    return self.refuse(id, "a side of no length");
                }
                // Turned about its own centre, when it is turned at all.
                let turn = self.turn_of(turn);
                let solid = if turn.angle() < 1e-12 {
                    Shape::box_from_corners(at(c - s * 0.5), at(c + s * 0.5))
                } else {
                    let upright = Shape::box_from_corners(dir(-s * 0.5), dir(s * 0.5));
                    self.moved(id, &upright, turn.matrix(), &c.coords)?
                };
                self.edged(id, solid, edge)?
            }
            Node::Cylinder { ends, radius, edge } => {
                let ((base, top), r) = (self.ends(id, ends)?, self.number(id, radius)?.abs());
                if r <= 1e-9 {
                    return self.refuse(id, "no radius");
                }
                let solid = Shape::cylinder(at(base), r, dir(top - base), (top - base).norm());
                self.edged(id, solid, edge)?
            }
            Node::Cone { ends, base_radius, top_radius, edge } => {
                let (base, top) = self.ends(id, ends)?;
                let (r0, r1) = (self.number(id, base_radius)?.abs(), self.number(id, top_radius)?.abs());
                if self.number(id, &edge.radius)? > 0.0 {
                    return self.refuse(id, "softened edges on a cone, which do not meet square");
                }
                let length = (top - base).norm();
                if r0.max(r1) <= 1e-9 {
                    return self.refuse(id, "no radius");
                }
                let upright = if (r0 - r1).abs() <= 1e-9 {
                    Shape::cylinder(DVec3::ZERO, r0, DVec3::Z, length)
                } else {
                    Shape::cone().bottom_radius(r0).top_radius(r1).height(length).build()
                };
                let turn = fieldform_field::rotation_from_z(top - base);
                self.moved(id, &upright, turn.matrix(), &base.coords)?
            }
            Node::Torus { centre, major_radius, minor_radius, .. } => {
                let c = self.place(id, centre)?;
                let (major, minor) = (self.number(id, major_radius)?, self.number(id, minor_radius)?);
                if minor <= 1e-9 || major <= minor {
                    // A torus whose tube reaches its own axis is a solid the kernel's torus is
                    // not: the field keeps the outside of the self-crossing, the kernel both.
                    return self.refuse(id, "a tube that reaches the axis");
                }
                let ring = Edge::circle(dvec3(major, 0.0, 0.0), DVec3::Y, minor);
                let Some(face) = Shape::profile_face([Shape::from(ring)].iter(), 1e-7) else {
                    return self.refuse(id, "the kernel would not close its section");
                };
                let Some(solid) = face.revolution(DVec3::ZERO, DVec3::Z, std::f64::consts::TAU) else {
                    return self.refuse(id, "the kernel would not turn its section");
                };
                self.moved(id, &solid, &Matrix3::identity(), &c.coords)?
            }
            Node::Capsule { ends, start_radius, end_radius } => {
                let (base, top) = self.ends(id, ends)?;
                let (r0, r1) = (self.number(id, start_radius)?.abs(), self.number(id, end_radius)?.abs());
                let length = (top - base).norm();
                if r0.min(r1) <= 1e-9 {
                    return self.refuse(id, "an end of no radius");
                }
                if (r0 - r1).abs() >= length {
                    return self.refuse(id, "one end inside the other");
                }
                // Two spheres and the cone tangent to both: the tangent circles sit at this
                // lean from each sphere's equator.
                let lean = ((r0 - r1) / length).asin();
                let (c, s) = (lean.cos(), lean.sin());
                let p = |r: f64, z: f64| dvec3(r, 0.0, z);
                let (foot, low, high, tip) = (p(0.0, -r0), p(r0 * c, r0 * s), p(r1 * c, length + r1 * s), p(0.0, length + r1));
                let mid = |from: f64, to: f64, r: f64, z: f64| {
                    let a = (from + to) * 0.5;
                    p(r * a.cos(), z + r * a.sin())
                };
                let quarter = std::f64::consts::FRAC_PI_2;
                let outline: Vec<Shape> = vec![
                    Edge::arc(foot, mid(-quarter, lean, r0, 0.0), low).into(),
                    Edge::segment(low, high).into(),
                    Edge::arc(high, mid(lean, quarter, r1, length), tip).into(),
                    Edge::segment(tip, foot).into(),
                ];
                self.turned(id, outline, base, top)?
            }
            Node::Plane { origin, flipped, .. } => {
                // Everything below the plane, or above it when flipped, cut to a box far
                // larger than the part: a half-space has no B-rep, and whatever it is combined
                // with is what bounds it.
                let (o, w) = (self.place(id, origin)?, self.far);
                let (lo, hi) = if *flipped { (o.z, o.z + w) } else { (o.z - w, o.z) };
                Shape::box_from_corners(dvec3(o.x - w, o.y - w, lo), dvec3(o.x + w, o.y + w, hi))
            }
            Node::Extrude { .. } => {
                let swept = self.swept(id, &node)?;
                let face = self.moved(id, &swept.face, &Matrix3::identity(), &(swept.along * swept.lo))?;
                match face.prism(dir(swept.along * (swept.hi - swept.lo))) {
                    Some(solid) => solid,
                    None => return self.refuse(id, "the kernel would not sweep its profile"),
                }
            }
            Node::Revolve { .. } => {
                let turning = self.turning(id, &node)?;
                self.turn(id, &turning, &turning.faces)?
            }
            Node::Loft { .. } => {
                let loft = self.lofting(id, &node)?;
                self.loft_solid(id, &loft)?
            }
            Node::Offset { input, distance } => {
                let d = self.number(id, distance)?;
                let Some(inner) = input.source() else {
                    return self.refuse(id, "an empty slot");
                };
                match self.grown(id, inner, d)? {
                    Some(solid) => solid,
                    None => return self.refuse(id, format!("an offset of {d} mm, which leaves nothing")),
                }
            }
            Node::Transform { input, translation, rotation, scale, about } => {
                let (t, r, s) = (self.triple(id, translation)?, self.triple(id, rotation)?, self.number(id, scale)?);
                if s <= 0.0 {
                    return self.refuse(id, "a scale of nothing or less");
                }
                let turn = Rotation3::from_euler_angles(r.x.to_radians(), r.y.to_radians(), r.z.to_radians());
                let c = match resolve_pivot(self.doc, self.graph, id, about, &resolve) {
                    Ok(c) => c,
                    Err(e) => return self.refuse(id, format!("its pivot: {e}")),
                };
                let inner = self.input(id, input)?;
                self.moved(id, &inner, &(turn.matrix() * s), &(t + c.coords - turn * (c.coords * s)))?
            }
            Node::Mirror { input, frame, join } => {
                let (origin, turn) = match resolve_frame(self.doc, self.graph, frame, &resolve) {
                    Ok(found) => found,
                    Err(e) => return self.refuse(id, format!("its plane: {e}")),
                };
                let n = turn * Vector3::z();
                let inner = self.input(id, input)?;
                let flip = Matrix3::identity() - n * n.transpose() * 2.0;
                let image = self.moved(id, &inner, &flip, &(n * (2.0 * n.dot(&origin))))?;
                if *join { self.combine(id, &inner, &image, BooleanKind::Union)? } else { image }
            }
            Node::Pattern { input, fillet, .. } => {
                let layout = match PatternLayout::of(self.doc, self.graph, id) {
                    Ok(layout) => layout,
                    Err(e) => return self.refuse(id, e.say()),
                };
                let radius = self.number(id, &fillet.radius)?.max(0.0);
                let inner = self.input(id, input)?;
                let mut joined: Option<Shape> = None;
                let mut seams = 0;
                for (i, left_out) in layout.excluded.iter().enumerate() {
                    if *left_out {
                        continue;
                    }
                    let (turn, shift) = copy_placement(&layout, i as u32);
                    let copy = self.moved(id, &inner, turn.matrix(), &shift)?;
                    joined = Some(match joined {
                        None => copy,
                        Some(so_far) if radius > 0.0 => {
                            match so_far.combined_and_rounded(&copy, BooleanKind::Union, self.fuzz(), radius, false) {
                                Some((shape, found)) => {
                                    seams += found;
                                    shape
                                }
                                None => return self.refuse(id, format!("the kernel could not round copy {i} into the rest by {radius}")),
                            }
                        }
                        Some(so_far) => self.combine(id, &so_far, &copy, BooleanKind::Union)?,
                    });
                }
                let Some(joined) = joined else {
                    return self.refuse(id, "no copies");
                };
                if radius > 0.0 {
                    self.kernel.push(Measured {
                        node: id,
                        what: format!("copies rounded together by {radius} mm as the kernel's fillet over {seams} seam edges"),
                        worst: None,
                        p99: None,
                    });
                    return Ok(joined);
                }
                joined
            }
            Node::Boolean { op, inputs } | Node::Blend { op, inputs, .. } => {
                let kind = match op {
                    BooleanOp::Union => BooleanKind::Union,
                    BooleanOp::Difference => BooleanKind::Difference,
                    BooleanOp::Intersection => BooleanKind::Intersection,
                };
                let (radius, chamfer, shape_of) = match &node {
                    Node::Blend { fillet, .. } => {
                        (self.number(id, &fillet.radius)?.max(0.0), fillet.continuity == Continuity::Chamfer, fillet.continuity)
                    }
                    _ => (0.0, false, Continuity::G1),
                };
                let site = match (&node, inputs.as_slice()) {
                    (Node::Blend { fillet, .. }, [a, b]) if radius > 0.0 => match (a.source(), b.source()) {
                        (Some(a), Some(b)) => Some(BlendSite { node: id, a, b, kind, radius, exponent: fillet.exponent() }),
                        _ => None,
                    },
                    _ => None,
                };
                // **The field's own blend, built, before the kernel's fillet is asked.**
                let mut not_built = String::new();
                if let (true, Some(site)) = (self.strips, &site) {
                    let (sa, sb) = (self.lower(site.a)?, self.lower(site.b)?);
                    match self.constructed(site, &sa, &sb) {
                        Ok(solid) => {
                            self.blends.extend(site.clone_site());
                            return Ok(solid);
                        }
                        Err(why) => {
                            println!("  blend at block {}: not constructed: {why}", id.raw());
                            not_built = format!("; and its own surface was not constructed: {why}");
                        }
                    }
                }
                let mut joined: Option<Shape> = None;
                let mut seams = 0;
                for slot in inputs {
                    let next = self.input(id, slot)?;
                    joined = Some(match joined {
                        None => next,
                        Some(so_far) if radius > 0.0 => {
                            match so_far.combined_and_rounded(&next, kind, self.fuzz(), radius, chamfer) {
                                Some((shape, found)) => {
                                    seams += found;
                                    shape
                                }
                                None => {
                                    return self.refuse(id, format!("the kernel could not build a {shape_of:?} join of {radius} mm along the seam{not_built}"));
                                }
                            }
                        }
                        Some(so_far) => self.combine(id, &so_far, &next, kind)?,
                    });
                }
                let Some(joined) = joined else {
                    return self.refuse(id, "nothing to combine");
                };
                self.blends.extend(site);
                if radius > 0.0 {
                    // **Not the field's surface in general.** The field's blend is a function of
                    // the two operands' values; the kernel's is a ball rolled along the seam.
                    // They are one surface where the operands are true distances crossing
                    // square, and the measurement below says how far apart they are here.
                    self.kernel.push(Measured {
                        node: id,
                        what: format!("{shape_of:?} blend of {radius} mm as the kernel's fillet over {seams} seam edges"),
                        worst: None,
                        p99: None,
                    });
                    return Ok(joined);
                }
                joined
            }
            other => {
                let why = match other {
                    Node::Sweep { .. } | Node::Pipe { .. } => "a skin built on the block's own rails and frames: phase 3",
                    Node::Cage(_) => "a cage, whose regular faces are B-spline patches already: phase 4",
                    Node::Shell { .. } => "an offset of the field's value, not of the surface: phase 4",
                    Node::Twist { .. } | Node::Attract { .. } | Node::Morph { .. } | Node::Scale { .. } => "a warp: constructed where the input is, phase 5",
                    Node::Lattice { .. } | Node::Expression { .. } | Node::Mesh(_) | Node::Infill { .. } => "no CAD feature behind it: fitted or faceted, phase 6",
                    Node::Hole { .. } | Node::Coil { .. } | Node::Thread { .. } | Node::Oloid { .. } | Node::SkewedBox { .. } => "exact in the kernel, and not yet written",
                    _ => "not a solid",
                };
                return self.refuse(id, why);
            }
        };
        self.count(id);
        Ok(shape)
    }

    /// The vertices of the kernel's mesh of a shape: points exactly on the B-rep.
    /// A shape's surface read in a field: how far from the field's own surface it lies.
    ///
    /// **Weighed by area, not counted by point.** The points are the corners of the kernel's
    /// own mesh of the shape, which crowd wherever a surface curves or a sheet's stations do --
    /// a strip with its stations drawn in toward a corner put a third of the part's points
    /// within a millimetre of two corners, and the ninety-ninth point in a hundred was then a
    /// reading of those corners and not of the part. So each point stands for a third of every
    /// triangle it is a corner of.
    fn read_in(&self, shape: &Shape, field: &GraphField) -> Option<Reading> {
        let mesh = Mesher::try_new_angular(shape, self.linear, self.angular, false).ok()?.mesh().ok()?;
        let points: Vec<Point3<f64>> = mesh.vertices.iter().map(|v| Point3::new(v.x, v.y, v.z)).collect();
        if mesh.skipped_faces > 0 {
            println!("    NOT READ: {} of the shape's faces, which the kernel gave no triangles for", mesh.skipped_faces);
        }
        if points.is_empty() {
            return None;
        }
        let mut area = vec![0.0f64; points.len()];
        for corners in mesh.indices.chunks_exact(3) {
            if corners.iter().any(|i| *i >= points.len()) {
                continue;
            }
            let (p, q, r) = (points[corners[0]], points[corners[1]], points[corners[2]]);
            let third = (q - p).cross(&(r - p)).norm() / 6.0;
            corners.iter().for_each(|i| area[*i] += third);
        }
        let mut total: f64 = area.iter().sum();
        if total <= 0.0 {
            area.iter_mut().for_each(|a| *a = 1.0);
            total = points.len() as f64;
        }
        let reads: Vec<f64> = parallel(points.len(), |i| field.distance(points[i]).abs());
        let mean = reads.iter().zip(&area).map(|(r, a)| r * a).sum::<f64>() / total;
        let mut order: Vec<usize> = (0..points.len()).collect();
        order.sort_by(|x, y| reads[*x].total_cmp(&reads[*y]));
        let worst_at = order[order.len() - 1];
        let (mut below, mut p99) = (0.0, reads[worst_at]);
        for i in &order {
            below += area[*i];
            if below >= 0.99 * total {
                p99 = reads[*i];
                break;
            }
        }
        Some(Reading { points: points.len(), mean, p99, worst: reads[worst_at], place: points[worst_at] })
    }

    fn points_on(&self, shape: &Shape) -> Option<Vec<Point3<f64>>> {
        let mesh = Mesher::try_new_angular(shape, self.linear, self.angular, false).ok()?.mesh().ok()?;
        Some(mesh.vertices.iter().map(|v| Point3::new(v.x, v.y, v.z)).collect())
    }

    /// The seams of a blend: where its two operands cross on the plain boolean of them, each
    /// followed down the middle of the blend's section. With them, what could not be followed.
    fn seams(&self, site: &BlendSite, a: &GraphField, b: &GraphField, sa: &Shape, sb: &Shape) -> (Vec<Seam>, Vec<String>) {
        let k = site.radius;
        let lost: Vec<String> = Vec::new();
        // **The kernel's own seam edges, joined end to end and walked in order.** Finding the
        // seam among the result's mesh and chaining what was found nearest to nearest went
        // wrong on the first wing it met: near a trailing edge the next point along a surface
        // is farther off than the one across the wing, and the chain crossed over.
        let runs = sa.seams_with(sb, site.kind, self.fuzz(), (k * 0.02).max(0.05));
        let (half_a, half_b) = site.section(0.5);
        println!(
            "  blend at block {}: {:?}, exponent {}, {k} mm; {} seams on the plain boolean",
            site.node.raw(),
            site.kind,
            site.exponent,
            runs.len()
        );
        if runs.is_empty() {
            return (Vec::new(), vec!["no seam to follow: the two do not cross, so any blend here bridges a gap".into()]);
        }
        let mut seams: Vec<Seam> = Vec::new();
        for (closed, run) in runs {
            let chain: Vec<Point3<f64>> = run.iter().map(|p| Point3::new(p.x, p.y, p.z)).collect();
            if chain.len() < 3 {
                continue;
            }
            let mut lengths = vec![0.0];
            for pair in chain.windows(2) {
                lengths.push(lengths.last().unwrap() + (pair[1] - pair[0]).norm());
            }
            let total = lengths[lengths.len() - 1] + if closed { (chain[0] - chain[chain.len() - 1]).norm() } else { 0.0 };
            let on_chain = |d: f64| {
                let d = if closed { d.rem_euclid(total) } else { d.clamp(0.0, total) };
                let i = lengths.partition_point(|l| *l <= d).clamp(1, chain.len()) - 1;
                let (from, to) = (chain[i], chain[(i + 1) % chain.len()]);
                let span = (to - from).norm().max(1e-12);
                from + (to - from) * ((d - lengths[i]) / span).clamp(0.0, 1.0)
            };
            // **Stations along the middle of the blend, not along the seam.** Where the
            // seam turns a corner -- it crosses an edge of one operand -- the blend fans
            // round it, and stations spaced along the seam leave that fan with none. The
            // curve down the middle of the blend's section is smooth there, so it is
            // followed instead: found from the seam, then walked at even spacing.
            let dense = 768usize;
            let found: Vec<Option<Point3<f64>>> = parallel(dense, |i| {
                let d = total * i as f64 / if closed { dense as f64 } else { (dense - 1) as f64 };
                let on_seam = where_they_read(a, b, on_chain(d), 0.0, 0.0, k)?;
                where_they_read(a, b, on_seam, half_a, half_b, k * 0.5)
            });
            let middle: Vec<Point3<f64>> = found.into_iter().flatten().collect();
            let what = format!(
                "{} seam of {:.0} mm through ({:.1}, {:.1}, {:.1})",
                if closed { "a closed" } else { "an open" },
                total,
                chain[0].x,
                chain[0].y,
                chain[0].z
            );
            if middle.len() < dense * 9 / 10 {
                println!("    {what}; the blend is wider than what it joins there");
                seams.push(Seam { closed, wide: true, what, on: chain, middle: Vec::new(), run: Vec::new(), whole: 0.0 });
                continue;
            }
            let mut run = vec![0.0];
            for pair in middle.windows(2) {
                run.push(run.last().unwrap() + (pair[1] - pair[0]).norm());
            }
            let whole = run[run.len() - 1] + if closed { (middle[0] - middle[middle.len() - 1]).norm() } else { 0.0 };
            println!("    {what}; its middle curve {whole:.0} mm");
            seams.push(Seam { closed, wide: false, what, on: chain, middle, run, whole });
        }
        (seams, lost)
    }

    /// The blend's surface along one seam: a grid of points solved on its zero set, and the
    /// bicubic sheet through them.
    ///
    /// **What the spec's section 5.4 claims.** The blend's zero set is a function of its two
    /// operands' values alone, so across the seam it is one known curve in `(a, b)`. From each
    /// station the points where the operands read that curve are solved for directly -- no
    /// search over the surface, no fit -- and a sheet is put through the grid.
    fn strip(&self, site: &BlendSite, a: &GraphField, b: &GraphField, seam: &Seam, stations: usize, arcs: usize) -> Result<Strip, String> {
        let started = std::time::Instant::now();
        let k = site.radius;
        let whole = seam.whole;
        let t: Vec<f64> = (0..arcs).map(|j| j as f64 / (arcs - 1) as f64).collect();
        let (half_a, half_b) = site.section(0.5);
        // One row of the grid: from the middle of the section out to each rail, each point
        // found from the one before.
        let row_at = |s: f64, t: &[f64]| -> Option<Vec<Point3<f64>>> {
            let arcs = t.len();
            let centre = where_they_read(a, b, seam.at(s), half_a, half_b, k * 0.5)?;
            let mut row = vec![centre; arcs];
            for side in [-1i64, 1] {
                let mut from = centre;
                let mut j = (arcs / 2) as i64 + side;
                while j >= 0 && (j as usize) < arcs {
                    // Finer than the grid, so the walk stays on one sheet.
                    let (before, here) = (t[(j - side) as usize], t[j as usize]);
                    for part in 1..=4 {
                        let (wa, wb) = site.section(before + (here - before) * part as f64 / 4.0);
                        from = where_they_read(a, b, from, wa, wb, k * 0.5)?;
                    }
                    row[j as usize] = from;
                    j += side;
                }
            }
            Some(row)
        };
        let why_not = |at: &[f64], rows: &[Option<Vec<Point3<f64>>>]| {
            // Why, at the first station that would not solve.
            let lost = rows.iter().filter(|r| r.is_none()).count();
            let r = rows.iter().position(|r| r.is_none()).unwrap_or(0);
            let p = seam.at(at[r]);
            if self.debug {
                // The walk again, said: where it stopped and what it read on the way.
                let lost_at: Vec<usize> = rows.iter().enumerate().filter(|(_, r)| r.is_none()).map(|(i, _)| i).collect();
                println!("        stations that did not solve: {lost_at:?} of {}", rows.len());
                let arcs = t.len();
                match where_they_read(a, b, p, half_a, half_b, k * 0.5) {
                    None => println!("        the middle of the section was not found from ({:.3}, {:.3}, {:.3})", p.x, p.y, p.z),
                    Some(centre) => {
                        'sides: for side in [-1i64, 1] {
                            let mut from = centre;
                            let mut j = (arcs / 2) as i64 + side;
                            while j >= 0 && (j as usize) < arcs {
                                let (before, here) = (t[(j - side) as usize], t[j as usize]);
                                for part in 1..=4 {
                                    let at = before + (here - before) * part as f64 / 4.0;
                                    let (wa, wb) = site.section(at);
                                    match where_they_read(a, b, from, wa, wb, k * 0.5) {
                                        Some(next) => from = next,
                                        None => {
                                            println!("        side {side}: stopped {at:.4} of the way across, wanting ({wa:.5}, {wb:.5}), from ({:.4}, {:.4}, {:.4})", from.x, from.y, from.z);
                                            let mut q = from;
                                            for step in 0..40 {
                                                let (fa, fb) = (a.distance(q) - wa, b.distance(q) - wb);
                                                let (ga, gb) = (gradient(a, q), gradient(b, q));
                                                if step < 6 || step > 33 {
                                                    println!(
                                                        "          step {step}: at ({:.5}, {:.5}, {:.5}) off by ({fa:.3e}, {fb:.3e}); slopes {:.4} and {:.4}, {:.2} degrees apart",
                                                        q.x, q.y, q.z, ga.norm(), gb.norm(), ga.angle(&gb).to_degrees()
                                                    );
                                                }
                                                let (aa, ab, bb) = (ga.dot(&ga), ga.dot(&gb), gb.dot(&gb));
                                                let det = aa * bb - ab * ab;
                                                if det.abs() < 1e-9 * aa * bb {
                                                    println!("          the two slopes are one direction");
                                                    break;
                                                }
                                                let (la, lb) = ((-fa * bb + fb * ab) / det, (-fb * aa + fa * ab) / det);
                                                let mut step = ga * la + gb * lb;
                                                let length = step.norm();
                                                if length > k * 0.5 {
                                                    step *= k * 0.5 / length;
                                                }
                                                q += step;
                                            }
                                            continue 'sides;
                                        }
                                    }
                                }
                                j += side;
                            }
                        }
                    }
                }
            }
            let (ga, gb) = (gradient(a, p), gradient(b, p));
            format!(
                "{lost} of {} stations did not solve; at ({:.2}, {:.2}, {:.2}) the operands read {:.4} and {:.4}, {:.1} degrees apart",
                rows.len(), p.x, p.y, p.z, a.distance(p), b.distance(p), ga.angle(&gb).to_degrees()
            )
        };
        if !seam.closed {
            let s: Vec<f64> = (0..stations).map(|i| whole * i as f64 / (stations - 1) as f64).collect();
            let rows: Vec<Option<Vec<Point3<f64>>>> = parallel(s.len(), |r| row_at(s[r], &t));
            if rows.iter().any(Option::is_none) {
                return Err(why_not(&s, &rows));
            }
            let grid: Vec<Vec<Point3<f64>>> = rows.into_iter().flatten().collect();
            let sheet = Sheet::through(&grid, &s, &t).ok_or_else(|| "the sheet through its points did not solve".to_string())?;
            let patch = Patch { closed: false, s, from: 0.0, to: whole, grid, sheet };
            return Ok(Strip { stations, arcs, t: t.clone(), fans: 0, patches: vec![patch], solved_in: started.elapsed().as_secs_f64() });
        }
        // Whether the seam can be followed at all, and why not, before anything is built on it.
        {
            let s: Vec<f64> = (0..stations).map(|i| whole * i as f64 / stations as f64).collect();
            let rows: Vec<Option<Vec<Point3<f64>>>> = parallel(s.len(), |r| row_at(s[r], &t));
            if rows.iter().any(Option::is_none) {
                return Err(why_not(&s, &rows));
            }
        }
        // Where an edge of the strip could turn a corner: either operand's own direction, at
        // each end of a row.
        let marks = |row: &[Point3<f64>]| {
            let (first, last) = (row[0], row[row.len() - 1]);
            vec![unit(a, first), unit(b, first), unit(a, last), unit(b, last)]
        };
        let (patches, t, corners) = sheets_round(whole, stations, &t, &row_at, &marks)?;
        Ok(Strip { stations, arcs: t.len(), t, fans: corners, patches, solved_in: started.elapsed().as_secs_f64() })
    }

    /// The blend's surface where it is wider than what it joins: a cap, not a strip.
    ///
    /// **A bore three millimetres across, met by a blend of twenty-five.** Inside the bore the
    /// one operand never reads as much as the radius, so the blend's section cannot run from
    /// one operand to the other: it leaves the bore's wall, where the other operand reads the
    /// radius, and stops where the bore's own field has its ridge -- the axis, the farthest
    /// from the wall there is. Every row stops at the same point of it, and the blend's surface
    /// is a cup across the bore with that point at its middle. So the rows are solved from
    /// the one edge the strip does have, as far along the section as they go, and the sheet is
    /// the same sheet with its far side drawn to a point.
    fn cap(&self, site: &BlendSite, a: &GraphField, b: &GraphField, seam: &Seam, stations: usize, arcs: usize) -> Result<Strip, String> {
        let started = std::time::Instant::now();
        let k = site.radius;
        if !seam.closed {
            return Err("open, and wider than what it joins".into());
        }
        let loop_of = |points: &[Point3<f64>]| {
            let mut run = vec![0.0];
            for pair in points.windows(2) {
                run.push(run.last().unwrap() + (pair[1] - pair[0]).norm());
            }
            let whole = run[run.len() - 1] + (points[0] - points[points.len() - 1]).norm();
            (run, whole)
        };
        let on_loop = |points: &[Point3<f64>], run: &[f64], whole: f64, d: f64| {
            let d = d.rem_euclid(whole);
            let i = run.partition_point(|l| *l <= d).clamp(1, points.len()) - 1;
            let (from, to) = (points[i], points[(i + 1) % points.len()]);
            let span = (to - from).norm().max(1e-12);
            from + (to - from) * ((d - run[i]) / span).clamp(0.0, 1.0)
        };
        let (seam_run, seam_whole) = loop_of(&seam.on);
        let mut why = String::new();
        // From whichever edge the strip has: the one on the first operand, or on the second.
        for (start, way) in [(0.0f64, 1.0f64), (1.0, -1.0)] {
            let (wa, wb) = site.section(start);
            let dense = 256usize;
            let found: Vec<Option<Point3<f64>>> = parallel(dense, |i| {
                let mut from = where_they_read(a, b, on_loop(&seam.on, &seam_run, seam_whole, seam_whole * i as f64 / dense as f64), 0.0, 0.0, k)?;
                for part in 1..=8 {
                    let w = part as f64 / 8.0;
                    from = where_they_read(a, b, from, wa * w, wb * w, k * 0.5)?;
                }
                Some(from)
            });
            let edge: Vec<Point3<f64>> = found.into_iter().flatten().collect();
            if edge.len() < dense * 9 / 10 {
                why = "neither edge of the blend could be found from the seam".into();
                continue;
            }
            // The seam's points reach the edge in no order: a seam that is a long thin loop
            // down a bore sends both its long sides to the same few places on a ring round it.
            let edge = in_order_round(edge);
            let (edge_run, edge_whole) = loop_of(&edge);
            // One row: along the section from the edge, by `count` equal steps of `reach`.
            let walk = |s: f64, reach: f64, count: usize| -> Option<Vec<Point3<f64>>> {
                let mut from = where_they_read(a, b, on_loop(&edge, &edge_run, edge_whole, s), wa, wb, k * 0.5)?;
                let mut row = vec![from];
                for j in 1..=count {
                    for part in 1..=4 {
                        let t = start + way * reach * ((j - 1) as f64 + part as f64 / 4.0) / count as f64;
                        let (ta, tb) = site.section(t);
                        from = where_they_read(a, b, from, ta, tb, k * 0.25)?;
                    }
                    row.push(from);
                }
                Some(row)
            };
            // How far along the section a row goes before the operand has no more to read.
            let lap = 3i64;
            let at: Vec<f64> = (-lap..stations as i64 + lap + 1).map(|i| edge_whole * i as f64 / stations as f64).collect();
            let reaches: Vec<f64> = parallel(at.len(), |r| {
                let (mut lo, mut hi) = (0.0, 1.0);
                for _ in 0..24 {
                    let mid = 0.5 * (lo + hi);
                    if walk(at[r], mid, 16).is_some() { lo = mid } else { hi = mid }
                }
                lo
            });
            let reach = reaches.iter().copied().fold(f64::INFINITY, f64::min);
            if reach > 0.999 {
                why = "its section runs the whole way from this edge, so it is not a cap".into();
                continue;
            }
            if reach < 1e-3 {
                why = "its section does not leave this edge".into();
                continue;
            }
            let reach = reach * (1.0 - 1e-4);
            let t: Vec<f64> = (0..arcs).map(|j| j as f64 / (arcs - 1) as f64).collect();
            // Where the rows stop: one point, or this is not a cap.
            let ends: Vec<Option<Vec<Point3<f64>>>> = parallel(stations, |i| walk(edge_whole * i as f64 / stations as f64, reach, arcs - 1));
            if ends.iter().any(Option::is_none) {
                why = "a row of the cap did not solve".into();
                continue;
            }
            let ends: Vec<Vec<Point3<f64>>> = ends.into_iter().flatten().collect();
            let tip = Point3::from(ends.iter().fold(Vector3::zeros(), |sum, row| sum + row[arcs - 1].coords) / ends.len() as f64);
            let spread = ends.iter().map(|row| (row[arcs - 1] - tip).norm()).fold(0.0, f64::max);
            let width = ends.iter().map(|row| (row[0] - tip).norm()).fold(0.0, f64::max);
            if spread > 0.02 * width {
                why = format!("its rows stop {spread:.3} mm apart, along a ridge and not at a point");
                continue;
            }
            // **Each row in a plane through the cap's own axis** -- the line from the point it
            // comes to, to the middle of its edge. Rows that follow the two fields' gradients,
            // as a strip's do, are swept sideways by the one operand's as they close on the
            // point: on the first wing's bore they fanned away from the mirror's plane and
            // left the sheet nothing to go by beside it. In a plane there are two readings to
            // meet and two ways to move, so each row is its own curve from the edge to the
            // point, and a crease that lies in such a plane is a row.
            let middle = {
                let mut sum = Vector3::zeros();
                for i in 0..edge.len() {
                    let (p, q) = (edge[i], edge[(i + 1) % edge.len()]);
                    sum += (p.coords + q.coords) * 0.5 * (q - p).norm();
                }
                Point3::from(sum / edge_whole)
            };
            let Some(axis) = (middle - tip).try_normalize(1e-9) else {
                why = "the cap comes to a point in the middle of its own edge".into();
                continue;
            };
            let across = |s: f64, t: &[f64], tip: Option<Point3<f64>>| -> Option<Vec<Point3<f64>>> {
                let mut from = where_they_read(a, b, on_loop(&edge, &edge_run, edge_whole, s), wa, wb, k * 0.5)?;
                let out = from - middle;
                let out = (out - axis * out.dot(&axis)).try_normalize(1e-9)?;
                let mut row = vec![from];
                for pair in t.windows(2) {
                    for part in 1..=4 {
                        let to = site.section(start + way * reach * (pair[0] + (pair[1] - pair[0]) * part as f64 / 4.0));
                        from = where_they_read_in(a, b, from, to, (axis, out), k * 0.25)?;
                    }
                    row.push(from);
                }
                if let (Some(tip), Some(last)) = (tip, row.last_mut()) {
                    *last = tip;
                }
                Some(row)
            };
            println!(
                "      a cap from the edge on the {} operand: its section stops {:.1}% of the way across, where every row comes to ({:.2}, {:.2}, {:.2}) within {spread:.1e} mm",
                if start == 0.0 { "first" } else { "second" },
                reach * 100.0,
                tip.x, tip.y, tip.z
            );
            let row_at = |s: f64, t: &[f64]| across(s, t, Some(tip));
            // The cap's one edge can turn a corner where either operand's field has a crease:
            // a mirrored wing's has one all down the mirror's plane.
            let marks = |row: &[Point3<f64>]| vec![unit(a, row[0]), unit(b, row[0])];
            match sheets_round(edge_whole, stations, &t, &row_at, &marks) {
                Ok((patches, t, corners)) => {
                    return Ok(Strip { stations, arcs: t.len(), t, fans: corners, patches, solved_in: started.elapsed().as_secs_f64() });
                }
                Err(e) => why = e,
            }
        }
        Err(why)
    }

    /// A strip's sheet as faces. **In four lengths when it is a loop, not as one tube**: a
    /// tube's two edges are each one closed edge, and the kernel's sewing would not join a
    /// closed edge to the run of edges on the solid's skin, at any tolerance. An open one it
    /// will.
    fn strip_faces(&self, strip: &Strip) -> Option<Vec<Shape>> {
        let mut faces = Vec::new();
        for patch in &strip.patches {
            let sheet = &patch.sheet;
            let (ns, nt) = (sheet.along.count, sheet.across.count);
            let pole = |i: usize, j: usize| dvec3(sheet.poles[0][(i, j)], sheet.poles[1][(i, j)], sheet.poles[2][(i, j)]);
            let poles: Vec<DVec3> = (0..ns).flat_map(|i| (0..nt).map(move |j| pole(i, j))).collect();
            let lengths = if patch.closed { 4 } else { 1 };
            for q in 0..lengths {
                let span = patch.to - patch.from;
                let part = Some((patch.from + span * q as f64 / lengths as f64, patch.from + span * (q + 1) as f64 / lengths as f64));
                faces.push(Shape::nurbs_face(3, 3, ns, nt, &poles, &[], &sheet.along.knots, &sheet.across.knots, part)?);
            }
        }
        Some(faces)
    }

    /// Each face of a shape read in a field: which faces a disagreement is on.
    fn read_faces(&self, shape: &Shape, field: &GraphField) {
        for (at, face) in shape.faces().enumerate() {
            let face: Shape = face.into();
            let Some(points) = self.points_on(&face) else { continue };
            if points.is_empty() {
                continue;
            }
            let reads: Vec<f64> = parallel(points.len(), |i| field.distance(points[i]));
            let mean = reads.iter().sum::<f64>() / reads.len() as f64;
            let worst_at = (0..reads.len()).max_by(|x, y| reads[*x].abs().total_cmp(&reads[*y].abs())).unwrap_or(0);
            let census = face.surface_census();
            let kind = SURFACE_KINDS.iter().zip(census).find(|(_, n)| *n > 0).map_or("?", |(k, _)| *k);
            let centre = points.iter().fold(Vector3::zeros(), |sum, p| sum + p.coords) / points.len() as f64;
            println!(
                "    face {at} ({kind}, {:.0} mm2, {} points, about ({:.0}, {:.0}, {:.0})): mean {mean:+.5}, worst {:+.5} at ({:.2}, {:.2}, {:.2})",
                face.area(), points.len(), centre.x, centre.y, centre.z, reads[worst_at], points[worst_at].x, points[worst_at].y, points[worst_at].z
            );
        }
    }

    /// The volume a block's field holds, read over a grid: each cell counted by how far inside
    /// its centre reads, so a cell the surface runs through counts for part.
    fn volume_in(&self, node: NodeId, field: &GraphField) -> Option<f64> {
        let Extent::Bounded { lo, hi } = graph_extent(self.doc, self.graph, node) else { return None };
        let size = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
        if size.iter().any(|s| !s.is_finite() || *s <= 0.0) {
            return None;
        }
        let h = (size[0] * size[1] * size[2] / 6e6).cbrt().max(1e-3);
        let n: Vec<usize> = size.iter().map(|s| (s / h).ceil() as usize + 2).collect();
        let slabs: Vec<f64> = parallel(n[0], |i| {
            let mut sum = 0.0;
            for j in 0..n[1] {
                for l in 0..n[2] {
                    let c = Point3::new(lo[0] + (i as f64 - 0.5) * h, lo[1] + (j as f64 - 0.5) * h, lo[2] + (l as f64 - 0.5) * h);
                    sum += (0.5 - field.distance(c) / h).clamp(0.0, 1.0);
                }
            }
            sum
        });
        Some(slabs.iter().sum::<f64>() * h * h * h)
    }

    /// Faces sewn into the solid they enclose. With the solid, the tolerance it was sewn at.
    ///
    /// **Sewn at up to four tolerances -- a thirtieth of what is allowed, a tenth, a third, all
    /// of it -- and the best kept**: the first solid the kernel's checker passes whose loosest
    /// joint is no looser than it was sewn at, or failing that, of those the checker passes,
    /// the one whose loosest joint is tightest. A looser tolerance is not a safer one: at
    /// 0.1 mm the sewing closed a wing's root with one joint let out to 0.33, where 0.3 mm had
    /// needed 0.10. Nor is it tried once a tight one has done, since the kernel's healing of a
    /// solid sewn too loosely to be right has been seen to run for minutes. If the checker
    /// passes none, the tightest that closed is returned, for the caller to say what was held
    /// against it.
    fn sewn<'a>(&self, faces: impl Iterator<Item = &'a Shape> + Clone) -> Option<(Shape, f64)> {
        self.sewn_within(faces, &[self.sew / 30.0, self.sew * 0.1, self.sew / 3.0, self.sew])
    }

    /// As [`Export::sewn`], trying each of `ladder` in turn as how near two sides must be.
    fn sewn_within<'a>(&self, faces: impl Iterator<Item = &'a Shape> + Clone, ladder: &[f64]) -> Option<(Shape, f64)> {
        let mut best: Option<(Shape, f64, f64)> = None;
        let mut refused: Option<(Shape, f64)> = None;
        for rung in ladder {
            let within = (rung * 1e6).round() / 1e6;
            let solid = Shape::solid_from_faces(faces.clone(), within);
            if self.debug {
                match &solid {
                    None => println!("        sewn within {within} mm: not closed, {} sides unshared", Shape::last_count()),
                    Some(solid) if solid.is_valid() => println!("        sewn within {within} mm: closed, loosest joint {:.4} mm", solid.loosest_tolerance()),
                    Some(solid) => println!("        sewn within {within} mm: closed, and refused by the checker ({})", solid.complaints()),
                }
            }
            let Some(solid) = solid else { continue };
            if solid.is_valid() {
                let loosest = solid.loosest_tolerance();
                if best.as_ref().map_or(true, |(_, _, held)| loosest < *held) {
                    best = Some((solid, within, loosest));
                }
                if loosest <= within * 1.5 {
                    break;
                }
            } else if refused.is_none() {
                refused = Some((solid, within));
            }
        }
        best.map(|(solid, within, _)| (solid, within)).or(refused)
    }

    /// **A blend against a body joined to its mirror image is followed against one of the two at
    /// a time**, each kept to its own side of the mirror.
    ///
    /// The pair's field is the lesser of the body's and its image's, and a field that is a lower
    /// bound and not a distance can be the lesser a long way from what it is of. A leaning
    /// loft's reads everything past its end as the distance to the end's plane over its
    /// stretch, so the wing on the left reads 27 mm at a point over the wing on the right that
    /// is 61 mm from it, and less than the right wing's own reading there. Where that is under
    /// the blend's radius it is in the blend: a film of a hundredth of a millimetre on the
    /// fuselage ahead of each wing, bounded by a crease that runs across the blend's edge. A
    /// station whose point is wanted on the crease has none -- the two readings wanted are met
    /// on neither side of it -- and the kernel parts the skin along the film's outline and not
    /// the fillet's.
    ///
    /// **As solids the blend is exactly the two blends joined**: a blend only ever falls as an
    /// operand's reading does, so against the lesser of two it is the lesser of the blend
    /// against each. What is left out by keeping each to its own side is the film, which is
    /// the field's own allowance and not a shape anyone drew; the part read back in its field
    /// says how much that is.
    ///
    /// `None` unless it is a union, one operand is such a pair, and every seam lies wholly on
    /// one side of the mirror and on one of the two.
    fn halves(&self, site: &BlendSite, seams: &[Seam]) -> Option<Halves> {
        if !matches!(site.kind, BooleanKind::Union) || seams.is_empty() {
            return None;
        }
        let doc = self.doc;
        let resolve = |r: &ParamRef| doc.resolve(r);
        let field_of =
            |graph: &Graph, root: NodeId| graph.subtree(root).and_then(|alone| GraphField::compile_graph(self.doc, &alone, self.compile).ok());
        for (second, pair) in [(true, site.b), (false, site.a)] {
            let Some(Node::Mirror { input, frame, join: true }) = self.graph.node(pair) else { continue };
            let Some(inner) = input.source() else { continue };
            let Ok((origin, turn)) = resolve_frame(self.doc, self.graph, frame, &resolve) else { continue };
            let normal = turn * Vector3::z();
            // The pair as its image alone, and the blend against the body alone.
            let mut imaged = self.graph.clone();
            if let Some(Node::Mirror { join, .. }) = imaged.node_mut(pair) {
                *join = false;
            }
            let mut plain = self.graph.clone();
            if let Some(Node::Blend { inputs, .. }) = plain.node_mut(site.node) {
                for slot in inputs.iter_mut().filter(|slot| slot.source() == Some(pair)) {
                    *slot = *input;
                }
            }
            let (Some(of_input), Some(of_image), Some(with_input), Some(with_image)) =
                (field_of(self.graph, inner), field_of(&imaged, pair), field_of(&plain, site.node), field_of(&imaged, site.node))
            else {
                continue;
            };
            let mut input_ahead: Option<bool> = None;
            let mut apart = true;
            for seam in seams {
                let side: Vec<f64> = seam.on.iter().map(|p| normal.dot(&(p.coords - origin))).collect();
                let ahead = side.iter().all(|s| *s > 1e-6);
                let worst = |f: &GraphField| seam.on.iter().map(|p| f.distance(*p).abs()).fold(0.0f64, f64::max);
                let (on_input, on_image) = (worst(&of_input), worst(&of_image));
                let says = (on_input < on_image) == ahead;
                if !(ahead || side.iter().all(|s| *s < -1e-6)) || on_input.min(on_image) > 0.1 || input_ahead.is_some_and(|was| was != says) {
                    apart = false;
                    break;
                }
                input_ahead = Some(says);
            }
            let (true, Some(input_ahead)) = (apart, input_ahead) else { continue };
            let (of_input, of_image) = (Half { field: of_input, blend: with_input }, Half { field: of_image, blend: with_image });
            let (ahead, behind) = if input_ahead { (of_input, of_image) } else { (of_image, of_input) };
            return Some(Halves { second, origin, normal, input: inner, input_ahead, ahead, behind });
        }
        None
    }

    /// A mirrored pair grown, each of the two kept to its own side of the mirror ([`Self::halves`]).
    fn grown_halves(&mut self, site: &BlendSite, halves: &Halves, d: f64) -> Result<Shape, String> {
        let failed = |what: &str| format!("the kernel could not {what}");
        let Some(input) = self.grown(site.node, halves.input, d).map_err(|r| r.why)? else {
            return Err("an operand grown by the radius is nothing".into());
        };
        let n = halves.normal;
        let flip = Matrix3::identity() - n * n.transpose() * 2.0;
        let image = input.moved(&rows(&flip, &(n * (2.0 * n.dot(&halves.origin))))).ok_or_else(|| failed("place a mirror image"))?;
        let (ahead, behind) = if halves.input_ahead { (input, image) } else { (image, input) };
        let u = if n.x.abs() < 0.9 { Vector3::x() } else { Vector3::y() };
        let u = (u - n * u.dot(&n)).normalize();
        let basis = Matrix3::from_columns(&[u, n.cross(&u), n]);
        let w = self.far;
        let side = |from: f64, to: f64| Shape::box_from_corners(dvec3(-w, -w, from), dvec3(w, w, to)).moved(&rows(&basis, &halves.origin));
        let (Some(front), Some(back)) = (side(0.0, w), side(-w, 0.0)) else {
            return Err(failed("place the mirror's two sides"));
        };
        let ahead = ahead.combined(&front, BooleanKind::Intersection, self.fuzz()).ok_or_else(|| failed("keep a mirrored body to its own side"))?;
        let behind = behind.combined(&back, BooleanKind::Intersection, self.fuzz()).ok_or_else(|| failed("keep a mirrored body to its own side"))?;
        ahead.combined(&behind, BooleanKind::Union, self.fuzz()).ok_or_else(|| failed("join the two sides of a mirrored pair"))
    }

    /// A two-operand blend as the field has it: the plain boolean of the two, with each seam's
    /// hard corner replaced by the blend's own surface.
    ///
    /// **The skin the blend moves is found with the kernel's own offsets, and nothing cuts the
    /// strip.** A blend differs from the plain boolean only where both operands read less than
    /// its radius, which is a solid the kernel can build exactly: what the two operands grown
    /// by the radius have in common. The plain boolean's skin inside that solid is what the
    /// blend replaces, and its edge is where the strip meets each operand -- the curve on one
    /// where the *other* reads the radius -- as the kernel's own intersection, square to the
    /// surface, corners and all. Each seam's strip is first sewn to the skin under it, which
    /// closes into the fillet's own material if and only if the strip's edges are that curve;
    /// then the solid is sewn again from the skin the blend leaves alone and the strips.
    ///
    /// A seam whose strip cannot be built is left hard, by name, and the rest go in.
    fn constructed(&mut self, site: &BlendSite, sa: &Shape, sb: &Shape) -> Result<Shape, String> {
        let started = std::time::Instant::now();
        let k = site.radius;
        let (a, b, blend) = {
            let field_of = |node: NodeId| {
                self.graph.subtree(node).and_then(|alone| GraphField::compile_graph(self.doc, &alone, self.compile).ok())
            };
            match (field_of(site.a), field_of(site.b), field_of(site.node)) {
                (Some(a), Some(b), Some(blend)) => (a, b, blend),
                _ => return Err("its operands do not compile to fields of their own".into()),
            }
        };
        let Some(hard) = sa.combined(sb, site.kind, self.fuzz()) else {
            return Err("the kernel's plain boolean of the two failed".into());
        };
        let failed = |what: &str| format!("the kernel could not {what}");
        let (seams, mut left) = self.seams(site, &a, &b, sa, sb);
        let halves = self.halves(site, &seams);
        if let Some(halves) = &halves {
            println!(
                "    its {} operand is a body joined to its mirror image: each seam is followed against the one of the two it is on, each kept to its own side of the mirror",
                if halves.second { "second" } else { "first" }
            );
        }
        // **A sphere the blend swallows whole, on a block.** Then the skin the blend moves is
        // all of the sphere's and what of the block's is nearer the sphere than the blend is
        // wide, and the sphere grown by the radius parts it. (The two grown operands'
        // intersection would too, and the kernel answered nothing at all for a box with its
        // edges rounded and a sphere centred on one of its corners.)
        let over = if site.kind == BooleanKind::Union && halves.is_none() { self.swallowed(site, &a, &b) } else { None };
        // Sides this near are one side. A surface built over a block comes to the block's
        // edges in faces a hair wide, and a looser joint would close one of those up.
        let tight = [1e-5, 1e-4, 1e-3, self.sew / 30.0, self.sew * 0.1];
        let usual = [self.sew / 30.0, self.sew * 0.1, self.sew / 3.0, self.sew];
        let ladder: &[f64] = if over.is_some() { &tight } else { &usual };
        // What parts the skin the blend moves from the skin it leaves, and which side of it
        // each is on.
        let mut grow = |node: NodeId, d: f64| self.grown(site.node, node, d).map_err(|r| r.why);
        let (tool, moved_is, kept_is) = match site.kind {
            BooleanKind::Union if over.is_some() => {
                let ball = over.as_ref().map(|over| over.ball).unwrap_or(site.b);
                let Some(reach) = grow(ball, k)? else {
                    return Err("the sphere grown by the radius is nothing".into());
                };
                (reach, BooleanKind::Intersection, BooleanKind::Difference)
            }
            BooleanKind::Union => {
                let mut grown = [None, None];
                for (second, node) in [(false, site.a), (true, site.b)] {
                    grown[second as usize] = match &halves {
                        Some(halves) if halves.second == second => Some(self.grown_halves(site, halves, k)?),
                        _ => self.grown(site.node, node, k).map_err(|r| r.why)?,
                    };
                }
                let [Some(ga), Some(gb)] = grown else {
                    return Err("an operand grown by the radius is nothing".into());
                };
                let support = ga.combined(&gb, BooleanKind::Intersection, self.fuzz()).ok_or_else(|| failed("intersect the two grown operands"))?;
                if self.debug {
                    for (name, shape) in [("first", &ga), ("second", &gb), ("both", &support)] {
                        println!(
                            "    grown by the radius, {name}: {} faces ({}), {}, {:.1} mm3",
                            shape.faces().count(),
                            census_words(&shape.surface_census()),
                            if shape.is_valid() { "valid" } else { "NOT VALID" },
                            shape.volume()
                        );
                    }
                    let _ = ga.write_step(format!("{}.grown-a.step", self.out));
                    let _ = gb.write_step(format!("{}.grown-b.step", self.out));
                }
                (support, BooleanKind::Intersection, BooleanKind::Difference)
            }
            BooleanKind::Difference => {
                let Some(gb) = grow(site.b, k)? else {
                    return Err("the operand taken away, grown by the radius, is nothing".into());
                };
                let support = match grow(site.a, -k)? {
                    Some(core) => gb.combined(&core, BooleanKind::Difference, self.fuzz()).ok_or_else(|| failed("take the shrunk operand from the grown one"))?,
                    None => gb,
                };
                (support, BooleanKind::Intersection, BooleanKind::Difference)
            }
            BooleanKind::Intersection => {
                let untouched = match (grow(site.a, -k)?, grow(site.b, -k)?) {
                    (Some(x), Some(y)) => x.combined(&y, BooleanKind::Union, self.fuzz()).ok_or_else(|| failed("join the two shrunk operands"))?,
                    (Some(x), None) | (None, Some(x)) => x,
                    (None, None) => return Err("the blend is wider than both its operands".into()),
                };
                (untouched, BooleanKind::Difference, BooleanKind::Intersection)
            }
        };
        if self.debug {
            let _ = hard.write_step(format!("{}.hard.step", self.out));
            let _ = tool.write_step(format!("{}.support.step", self.out));
        }
        // **A solid at a time.** The plain boolean may be several solids that only touch -- a
        // revolve whose profile crosses its own axis is three -- and each is its own closed
        // skin.
        let mut parts: Vec<Shape> = hard.solids().map(Shape::from).collect();
        if parts.is_empty() {
            parts.push(hard.share());
        }
        let mut kept: Vec<Option<Shape>> = Vec::new();
        let mut groups: Vec<(usize, Shape, Vec<Point3<f64>>)> = Vec::new();
        for (at, part) in parts.iter().enumerate() {
            let moved = part.skin_after(&tool, moved_is, self.fuzz()).ok_or_else(|| failed("part the skin the blend moves from the rest"))?;
            if moved.faces().count() == 0 {
                kept.push(None);
                continue;
            }
            kept.push(Some(part.skin_after(&tool, kept_is, self.fuzz()).ok_or_else(|| failed("part the skin the blend leaves from the rest"))?));
            for group in moved.face_groups() {
                let points = Mesher::try_new_angular(&group, k * 0.05, 0.5, false)
                    .ok()
                    .and_then(|m| m.mesh().ok())
                    .map_or_else(Vec::new, |mesh| mesh.vertices.iter().map(|v| Point3::new(v.x, v.y, v.z)).collect());
                groups.push((at, group, points));
            }
        }
        println!(
            "    the plain boolean is {} solids; the skin the blend moves is {} faces in {} pieces; {} seams to follow ({:.1} s)",
            parts.len(),
            groups.iter().map(|(_, g, _)| g.faces().count()).sum::<usize>(),
            groups.len(),
            seams.len(),
            started.elapsed().as_secs_f64()
        );
        let mut strips: Vec<Option<Vec<Shape>>> = (0..groups.len()).map(|_| None).collect();
        // Strips whose own fillet solid the checker faulted, and the seams they are for.
        let mut trial: Vec<(usize, String)> = Vec::new();
        let mut built = 0usize;
        let mut lumps = 0.0f64;
        let mut sheets = (0.0f64, 0.0f64);
        let followed: &[Seam] = if over.is_some() { &[] } else { &seams };
        for seam in followed {
            let name = &seam.what;
            if !seam.closed {
                left.push(format!("{name}: open, which this does not yet close"));
                continue;
            }
            // Each operand as the seam is followed against it, and the blend that makes.
            let (fa, fb, blend_here) = match &halves {
                Some(halves) if halves.second => (&a, &halves.at(seam).field, &halves.at(seam).blend),
                Some(halves) => (&halves.at(seam).field, &b, &halves.at(seam).blend),
                None => (&a, &b, &blend),
            };
            let made = if seam.wide { self.cap(site, fa, fb, seam, 48, 13) } else { self.strip(site, fa, fb, seam, self.trim_stations, 13) };
            let strip = match made {
                Ok(strip) => strip,
                Err(why) => {
                    left.push(format!("{name}: {why}"));
                    continue;
                }
            };
            let (on_blend, p99, worst) = strip.read_in(blend_here);
            println!(
                "      {} x {} in {} sheets round {} corners, solved in {:.2} s: on the blend's own zero set to {on_blend:.1e} mm; the sheets between p99 {p99:.5}, worst {worst:.5} mm",
                strip.stations, strip.arcs, strip.patches.len(), strip.fans, strip.solved_in
            );
            // The piece of moved skin this seam lies in.
            let probe: Vec<Point3<f64>> = seam.on.iter().step_by((seam.on.len() / 16).max(1)).copied().collect();
            let apart = |g: usize| {
                let mut d: Vec<f64> =
                    probe.iter().map(|p| groups[g].2.iter().map(|q| (q - p).norm()).fold(f64::INFINITY, f64::min)).collect();
                d.sort_by(f64::total_cmp);
                d[d.len() / 2]
            };
            let nearest = (0..groups.len()).filter(|g| strips[*g].is_none() && !groups[*g].2.is_empty()).min_by(|x, y| apart(*x).total_cmp(&apart(*y)));
            let Some(g) = nearest.filter(|g| apart(*g) < k) else {
                left.push(format!("{name}: the skin under it was not among what the kernel parted off"));
                continue;
            };
            let Some(strip_faces) = self.strip_faces(&strip) else {
                left.push(format!("{name}: the kernel would not take the strip's faces"));
                continue;
            };
            if self.debug {
                for (patch, face) in strip.patches.iter().zip(&strip_faces) {
                    let (first, last) = (&patch.grid[0], &patch.grid[patch.grid.len() - 1]);
                    let at = |p: &Point3<f64>| format!("({:.3}, {:.3}, {:.3})", p.x, p.y, p.z);
                    println!(
                        "        a sheet of {} rows from {} .. {} to {} .. {}: {:.2} mm2, {} edges, {}",
                        patch.grid.len(),
                        at(&first[0]),
                        at(&first[first.len() - 1]),
                        at(&last[0]),
                        at(&last[last.len() - 1]),
                        face.area(),
                        face.edges().count(),
                        if face.is_valid() { "passes the checker".to_string() } else { face.complaints() }
                    );
                }
                let loose: Vec<&Shape> = strip_faces.iter().collect();
                let _ = Shape::write_all_step(loose, format!("{}.strip-{g}.step", self.out));
            }
            // **The strip and the skin under it, sewn: the fillet's own material.** It closes
            // only if the strip's two edges are the curves the kernel parted the skin along.
            let under: Vec<Shape> = groups[g].1.faces().map(Shape::from).collect();
            let Some((fillet, within)) = self.sewn(under.iter().chain(strip_faces.iter())) else {
                left.push(format!(
                    "{name}: the strip and the {} faces of skin under it did not sew into a closed solid within {} mm; {} sides left unshared",
                    under.len(),
                    self.sew,
                    Shape::last_count()
                ));
                if self.debug {
                    let loose: Vec<&Shape> = under.iter().chain(strip_faces.iter()).collect();
                    let _ = Shape::write_all_step(loose, format!("{}.unsewn-{}.step", self.out, left.len()));
                }
                continue;
            };
            // **Closing is the test; the checker's verdict on this solid is not.** The skin under
            // a strip is often the worst geometry in the part -- two faces coming to a point
            // where a wing's surface runs out through the wall of a bore -- and none of it is
            // in what is exported: the strip replaces it. A fillet that closes and that the
            // checker faults goes in on trial, and the whole solid's check decides.
            if fillet.is_valid() {
                println!(
                    "      sewn to the {} faces of skin under it within {within} mm (loosest joint {:.4} mm): a fillet of {:.1} mm3",
                    under.len(),
                    fillet.loosest_tolerance(),
                    fillet.volume()
                );
                lumps += fillet.volume();
            } else {
                println!(
                    "      sewn to the {} faces of skin under it within {within} mm, into a solid the kernel's checker faults ({}); in on trial",
                    under.len(),
                    fillet.complaints()
                );
                if self.debug {
                    let _ = fillet.write_step(format!("{}.faulted-{g}.step", self.out));
                    for (at, face) in fillet.faces().enumerate() {
                        let face: Shape = face.into();
                        let census = face.surface_census();
                        let kind = SURFACE_KINDS.iter().zip(census).find(|(_, n)| *n > 0).map_or("?", |(k, _)| *k);
                        println!(
                            "        its face {at}: {kind}, {:.2} mm2, {} edges, loosest {:.4} mm, {}",
                            face.area(),
                            face.edges().count(),
                            face.loosest_tolerance(),
                            if face.is_valid() { "passes alone".to_string() } else { face.complaints() }
                        );
                    }
                    for (at, face) in under.iter().enumerate() {
                        let census = face.surface_census();
                        let kind = SURFACE_KINDS.iter().zip(census).find(|(_, n)| *n > 0).map_or("?", |(k, _)| *k);
                        println!(
                            "        the skin's face {at}, before sewing: {kind}, {:.2} mm2, {} edges, loosest {:.4} mm, {}",
                            face.area(),
                            face.edges().count(),
                            face.loosest_tolerance(),
                            if face.is_valid() { "passes alone".to_string() } else { face.complaints() }
                        );
                    }
                }
                trial.push((g, name.clone()));
            }
            strips[g] = Some(strip_faces);
            built += 1;
            sheets = (sheets.0.max(p99), sheets.1.max(worst));
        }
        if let Some(over) = &over {
            let made = self.over_block(site, over, if over.first { &b } else { &a }, &blend).and_then(|(faces, p99, worst)| {
                // Everything the blend moves is under this one surface.
                if groups.len() != 1 {
                    return Err(format!("the skin under the blend is {} pieces where one surface over the block covers one", groups.len()));
                }
                let under: Vec<Shape> = groups[0].1.faces().map(Shape::from).collect();
                let Some((fillet, within)) = self.sewn_within(under.iter().chain(faces.iter()), ladder) else {
                    if self.debug {
                        let loose: Vec<&Shape> = under.iter().chain(faces.iter()).collect();
                        let _ = Shape::write_all_step(loose, format!("{}.unsewn-over.step", self.out));
                    }
                    return Err(format!(
                        "the blend's {} faces over the block and the {} faces of skin under them did not sew into a closed solid; {} sides left unshared",
                        faces.len(),
                        under.len(),
                        Shape::last_count()
                    ));
                };
                println!(
                    "      sewn to the {} faces of skin under it within {within} mm (loosest joint {:.6} mm): what the blend adds, {:.1} mm3{}",
                    under.len(),
                    fillet.loosest_tolerance(),
                    fillet.volume(),
                    if fillet.is_valid() { String::new() } else { format!("; the kernel's checker faults it ({})", fillet.complaints()) }
                );
                lumps += fillet.volume();
                sheets = (p99, worst);
                Ok(faces)
            });
            match made {
                Ok(faces) => {
                    strips[0] = Some(faces);
                    built += 1;
                }
                Err(why) => left.push(why),
            }
        }
        for why in &left {
            println!("    left hard: {why}");
        }
        if built == 0 {
            return Err(if left.is_empty() { "no seam was found".into() } else { left.join(" | ") });
        }
        // Each solid again, from the skin the blend leaves alone, the strips, and the skin
        // under whatever seam was left hard. If it will not close into a solid the checker
        // passes with the strips on trial in it, it is sewn again without them.
        let mut rebuilt: Vec<Shape> = Vec::new();
        let mut failed: Option<String> = None;
        for attempt in 0..2 {
            rebuilt.clear();
            failed = None;
            for (at, part) in parts.iter().enumerate() {
                let Some(outside) = &kept[at] else {
                    rebuilt.push(part.share());
                    continue;
                };
                let mut faces: Vec<Shape> = outside.faces().map(Shape::from).collect();
                for (g, (of, group, _)) in groups.iter().enumerate() {
                    if *of == at {
                        match &strips[g] {
                            Some(strip) => faces.extend(strip.iter().map(Shape::share)),
                            None => faces.extend(group.faces().map(Shape::from)),
                        }
                    }
                }
                match self.sewn_within(faces.iter(), ladder) {
                    Some((solid, _)) if solid.is_valid() => rebuilt.push(solid),
                    Some((solid, within)) => {
                        failed = Some(format!("with its strips in, the solid sewed shut within {within} mm but the kernel's checker refuses it ({})", solid.complaints()));
                    }
                    None => {
                        if self.debug {
                            let loose: Vec<&Shape> = faces.iter().collect();
                            let _ = Shape::write_all_step(loose, format!("{}.unsewn-whole.step", self.out));
                        }
                        failed = Some(format!(
                            "with its strips in, the solid's {} faces did not sew shut within {} mm; {} sides left unshared",
                            faces.len(),
                            self.sew,
                            Shape::last_count()
                        ));
                    }
                }
                if failed.is_some() {
                    break;
                }
            }
            if failed.is_none() || trial.is_empty() || attempt == 1 {
                break;
            }
            for (g, name) in trial.drain(..) {
                strips[g] = None;
                built -= 1;
                let why = format!("{name}: its strip closed over the skin under it, but the solid would not take it ({})", failed.clone().unwrap_or_default());
                println!("    left hard: {why}");
                left.push(why);
            }
        }
        if let Some(why) = failed {
            return Err(why);
        }
        if built == 0 {
            return Err(left.join(" | "));
        }
        let solid: Shape = if rebuilt.len() == 1 { rebuilt.remove(0) } else { Compound::from_shapes(rebuilt.iter()).into() };
        if self.debug {
            println!("    the solids sewn again with their strips in ({:.1} s)", started.elapsed().as_secs_f64());
            for (at, face) in solid.faces().enumerate() {
                let face: Shape = face.into();
                let clock = std::time::Instant::now();
                let points = self.points_on(&face).map_or(0, |p| p.len());
                let took = clock.elapsed().as_secs_f64();
                if took > 0.5 || points > 20000 {
                    println!("      face {at}, {:.1} mm2: {points} points in its mesh, {took:.1} s", face.area());
                }
            }
        }
        // The fillets' material is what the blend adds, or takes away.
        let change = (solid.volume() - hard.volume()) * if site.kind == BooleanKind::Union { 1.0 } else { -1.0 };
        if (change - lumps).abs() > 0.05 * lumps + 1e-3 * hard.volume() {
            return Err(format!("with its strips in, the solid's volume changed by {change:.0} mm3 where the fillets hold {lumps:.0}"));
        }
        // Read in the blend's own field, and weighed against it.
        let mut record = Built {
            node: site.node,
            what: format!("{:?} blend, exponent {}, {k} mm", site.kind, site.exponent),
            built,
            left,
            sheet_p99: sheets.0,
            sheet_worst: sheets.1,
            reads: None,
            volumes: None,
            seconds: 0.0,
        };
        if let Some(r) = self.read_in(&solid, &blend) {
            record.reads = Some((r.points, r.mean, r.p99, r.worst, r.place));
        }
        if self.debug {
            println!("    read in the blend's field ({:.1} s)", started.elapsed().as_secs_f64());
        }
        if let Some(held) = self.volume_in(site.node, &blend) {
            record.volumes = Some((solid.volume(), held));
        }
        if self.debug {
            self.read_faces(&solid, &blend);
        }
        record.seconds = started.elapsed().as_secs_f64();
        record.print();
        self.built.push(record);
        Ok(solid)
    }

    /// How a strip's sheet converges on the blend's own surface as its grid is refined: the
    /// price of a given number of stations.
    fn converge(&self) {
        for site in &self.blends {
            let field_of = |node: NodeId| {
                self.graph.subtree(node).and_then(|alone| GraphField::compile_graph(self.doc, &alone, self.compile).ok())
            };
            let (Some(a), Some(b), Some(blend)) = (field_of(site.a), field_of(site.b), field_of(site.node)) else { continue };
            let (Some(sa), Some(sb)) = (self.done.get(&site.a), self.done.get(&site.b)) else { continue };
            let (seams, lost) = self.seams(site, &a, &b, sa, sb);
            for why in lost {
                println!("    not followed: {why}");
            }
            for (which, seam) in seams.iter().enumerate().filter(|(_, seam)| !seam.wide) {
                for (stations, arcs) in [(24usize, 5usize), (48, 7), (96, 9), (192, 13), (384, 17)] {
                    match self.strip(site, &a, &b, seam, stations, arcs) {
                        Ok(strip) => {
                            let (on_blend, p99, worst) = strip.read_in(&blend);
                            println!(
                                "      {stations} x {arcs} solved in {:.2} s: on the blend's own zero set to {on_blend:.1e} mm; the sheet between them p99 {p99:.5}, worst {worst:.5} mm",
                                strip.solved_in
                            );
                            println!(
                                "STRIP\t{}\t{which}\t{:?}\t{}\t{}\t{}\t{}\t{stations}\t{arcs}\t{:.3}\t{on_blend:.2e}\t{p99:.6}\t{worst:.6}",
                                site.node.raw(), site.kind, site.exponent, site.radius, seam.whole.round(), seam.closed, strip.solved_in
                            );
                        }
                        Err(why) => println!("      {stations} x {arcs}: {why}"),
                    }
                }
            }
        }
    }

    /// Every block that was lowered, read in the field of its own subtree: which block a
    /// disagreement is in, where the whole part's reading only says that there is one.
    fn check_blocks(&self) {
        let mut ids: Vec<&NodeId> = self.done.keys().collect();
        ids.sort_by_key(|id| id.raw());
        for id in ids {
            let Some(node) = self.graph.node(*id) else { continue };
            let Some(alone) = self.graph.subtree(*id) else { continue };
            // A half-space is cut to a box here and is not one there.
            if alone.nodes().any(|(_, n)| matches!(n, Node::Plane { .. })) {
                continue;
            }
            let Ok(field) = GraphField::compile_graph(self.doc, &alone, self.compile) else { continue };
            let Some(r) = self.read_in(&self.done[id], &field) else { continue };
            println!(
                "  check {} {}: {} points, mean {:.5}, p99 {:.5}, worst {:.5} mm at ({:.2}, {:.2}, {:.2})",
                kind_of(node),
                id.raw(),
                r.points,
                r.mean,
                r.p99,
                r.worst,
                r.place.x,
                r.place.y,
                r.place.z
            );
        }
    }

    /// Each kernel substitute read in the field of its own subtree.
    fn measure_substitutes(&mut self) {
        for i in 0..self.kernel.len() {
            let node = self.kernel[i].node;
            let Some(shape) = self.done.get(&node).map(Shape::share) else { continue };
            let Some(alone) = self.graph.subtree(node) else { continue };
            let Ok(field) = GraphField::compile_graph(self.doc, &alone, self.compile) else { continue };
            let Some(r) = self.read_in(&shape, &field) else { continue };
            self.kernel[i].worst = Some(r.worst);
            self.kernel[i].p99 = Some(r.p99);
        }
    }
}

/// One curve of a loft's section as the kernel takes a curve, walked the way the section goes
/// round: its poles, its weights where it has any, and its knots in full from nought to one.
#[derive(Clone)]
struct Run {
    degree: usize,
    poles: Vec<Point3<f64>>,
    /// Empty where every weight is one.
    weights: Vec<f64>,
    knots: Vec<f64>,
}

/// De Boor's evaluation of a B-spline in homogeneous coordinates.
fn de_boor(degree: usize, knots: &[f64], ctrl: &[Vector4<f64>], u: f64) -> Vector4<f64> {
    let n = ctrl.len();
    let u = u.clamp(knots[degree], knots[n]);
    let mut k = degree;
    while k + 1 < n && u >= knots[k + 1] {
        k += 1;
    }
    let mut d: Vec<Vector4<f64>> = (0..=degree).map(|j| ctrl[j + k - degree]).collect();
    for r in 1..=degree {
        for j in (r..=degree).rev() {
            let (lo, hi) = (knots[j + k - degree], knots[j + 1 + k - r]);
            let alpha = if hi > lo { (u - lo) / (hi - lo) } else { 0.0 };
            d[j] = d[j - 1] * (1.0 - alpha) + d[j] * alpha;
        }
    }
    d[degree]
}

impl Run {
    /// A curve's runs: itself, or its sides where it is a polyline, since a corner is where
    /// one face of the loft ends and the next begins.
    fn of(curve: &fieldform_scene::Curve) -> Vec<Run> {
        let poles = curve.control_points();
        if curve.degree() == 1 {
            return poles
                .windows(2)
                .filter(|pair| (pair[1] - pair[0]).norm() > 1e-9)
                .map(|pair| Run { degree: 1, poles: pair.to_vec(), weights: Vec::new(), knots: vec![0.0, 0.0, 1.0, 1.0] })
                .collect();
        }
        let knots = curve.knots();
        let (lo, hi) = (knots[0], knots[knots.len() - 1]);
        let weights = if curve.is_rational() { curve.weights().to_vec() } else { Vec::new() };
        vec![Run {
            degree: curve.degree(),
            poles: poles.to_vec(),
            weights,
            knots: knots.iter().map(|k| (k - lo) / (hi - lo)).collect(),
        }]
    }

    fn reversed(&self) -> Run {
        Run {
            degree: self.degree,
            poles: self.poles.iter().rev().copied().collect(),
            weights: self.weights.iter().rev().copied().collect(),
            knots: self.knots.iter().rev().map(|k| 1.0 - k).collect(),
        }
    }

    /// Whether two curves are the same kind of curve, pole for pole, so that the surface
    /// ruled between them is one the kernel holds exactly.
    fn like(&self, other: &Run) -> bool {
        self.degree == other.degree
            && self.poles.len() == other.poles.len()
            && self.weights.len() == other.weights.len()
            && self.knots.iter().zip(&other.knots).all(|(a, b)| (a - b).abs() < 1e-9)
            && self.weights.iter().zip(&other.weights).all(|(a, b)| (a - b).abs() < 1e-9)
    }

    fn ends(&self) -> (Point3<f64>, Point3<f64>) {
        (self.poles[0], self.poles[self.poles.len() - 1])
    }

    /// The point at `u` and how fast it moves there.
    fn at(&self, u: f64) -> (Point3<f64>, Vector3<f64>) {
        let p = self.degree;
        let ctrl: Vec<Vector4<f64>> = self
            .poles
            .iter()
            .enumerate()
            .map(|(i, q)| {
                let w = self.weights.get(i).copied().unwrap_or(1.0);
                Vector4::new(q.x * w, q.y * w, q.z * w, w)
            })
            .collect();
        let c = de_boor(p, &self.knots, &ctrl, u);
        let slopes: Vec<Vector4<f64>> = (0..ctrl.len() - 1)
            .map(|i| {
                let span = self.knots[i + p + 1] - self.knots[i + 1];
                if span > 0.0 { (ctrl[i + 1] - ctrl[i]) * (p as f64 / span) } else { Vector4::zeros() }
            })
            .collect();
        let dc = de_boor(p - 1, &self.knots[1..self.knots.len() - 1], &slopes, u);
        let at = Vector3::new(c.x, c.y, c.z) / c.w;
        let moving = (Vector3::new(dc.x, dc.y, dc.z) - at * dc.w) / c.w;
        (Point3::from(at), moving)
    }
}

/// The wall between two sections at `u` along a run and `v` of the way from one to the other:
/// the point, and the way the section there runs.
fn between(a: &Run, b: &Run, u: f64, v: f64) -> (Point3<f64>, Vector3<f64>) {
    let ((pa, ta), (pb, tb)) = (a.at(u), b.at(u));
    (pa + (pb - pa) * v, ta + (tb - ta) * v)
}

/// Where along a run a sheet's columns go: no further apart than `turn` degrees of the
/// curve's turning or `length` millimetres of it.
fn columns_along(a: &Run, b: &Run, turn: f64, length: f64) -> Vec<f64> {
    let fine = 400usize;
    let mut cost = vec![0.0f64];
    let mut before = between(a, b, 0.0, 0.5);
    for i in 1..=fine {
        let here = between(a, b, i as f64 / fine as f64, 0.5);
        let angle = if before.1.norm() > 1e-12 && here.1.norm() > 1e-12 { before.1.angle(&here.1).to_degrees() } else { 0.0 };
        cost.push(cost[i - 1] + angle / turn + (here.0 - before.0).norm() / length);
        before = here;
    }
    let total = cost[fine];
    let count = (total.ceil() as usize).max(3);
    (0..=count)
        .map(|c| {
            let target = total * c as f64 / count as f64;
            let i = cost.partition_point(|x| *x < target).clamp(1, fine);
            let (lo, hi) = (cost[i - 1], cost[i]);
            let share = if hi > lo { ((target - lo) / (hi - lo)).clamp(0.0, 1.0) } else { 0.0 };
            ((i - 1) as f64 + share) / fine as f64
        })
        .collect()
}

/// A sheet through a grid of points, columns first: the columns spaced by how far apart they
/// stand, the rows evenly, so that two sheets sharing a column have the same curve along it.
fn sheet_through(grid: &[Vec<Point3<f64>>]) -> Option<Sheet> {
    sheet_through_at(grid, false)
}

/// As [`sheet_through`], with the columns spaced evenly where `evenly` is set: for a sheet
/// whose columns were put where something that runs evenly across it asked, so that another
/// sheet through the same row of points, spaced the same, has the same curve along that row.
fn sheet_through_at(grid: &[Vec<Point3<f64>>], evenly: bool) -> Option<Sheet> {
    let (ns, nt) = (grid.len(), grid.first()?.len());
    if ns < 4 || nt < 4 {
        return None;
    }
    if evenly {
        let s: Vec<f64> = (0..ns).map(|i| i as f64 / (ns - 1) as f64).collect();
        let t: Vec<f64> = (0..nt).map(|j| j as f64 / (nt - 1) as f64).collect();
        return Sheet::through(grid, &s, &t);
    }
    let gaps: Vec<f64> = (1..ns).map(|i| (0..nt).map(|j| (grid[i][j] - grid[i - 1][j]).norm()).sum::<f64>() / nt as f64).collect();
    let total: f64 = gaps.iter().sum();
    if !(total > 0.0) {
        return None;
    }
    let mut s = vec![0.0f64];
    for gap in &gaps {
        s.push(s[s.len() - 1] + gap.max(1e-7 * total));
    }
    let whole = s[ns - 1];
    s.iter_mut().for_each(|x| *x /= whole);
    let t: Vec<f64> = (0..nt).map(|j| j as f64 / (nt - 1) as f64).collect();
    Sheet::through(grid, &s, &t)
}

fn sheet_face(sheet: &Sheet) -> Option<Shape> {
    let (ns, nt) = (sheet.along.count, sheet.across.count);
    let pole = |i: usize, j: usize| dvec3(sheet.poles[0][(i, j)], sheet.poles[1][(i, j)], sheet.poles[2][(i, j)]);
    let poles: Vec<DVec3> = (0..ns).flat_map(|i| (0..nt).map(move |j| pole(i, j))).collect();
    Shape::nurbs_face(3, 3, ns, nt, &poles, &[], &sheet.along.knots, &sheet.across.knots, None)
}

/// The edge of a sheet along one of its two outer rows: the sheet's own curve there.
fn sheet_edge(sheet: &Sheet, row: usize) -> Option<Shape> {
    let ns = sheet.along.count;
    let poles: Vec<DVec3> = (0..ns).map(|i| dvec3(sheet.poles[0][(i, row)], sheet.poles[1][(i, row)], sheet.poles[2][(i, row)])).collect();
    Shape::nurbs_edge(3, &poles, &vec![1.0; ns], &sheet.along.knots)
}

/// One section of a loft: the curve its profile is found from, its runs in the order and the
/// direction they pair with the other sections', and how far along the sections' normal it
/// stands from the first.
struct LoftSection {
    seed: CurveId,
    runs: Vec<Run>,
    height: f64,
}

/// A loft read as the field reads it. See [`Export::lofting`].
struct Lofting {
    sections: Vec<LoftSection>,
    /// The sections' common normal, from the first toward the last.
    normal: Vector3<f64>,
    /// One where the material is to the left of the way the runs go round, seen against the
    /// normal, and minus one where it is to the right.
    inward: f64,
    /// The rims: how far they reach, the exponent of their shape, and which ends have one.
    reach: f64,
    exponent: f64,
    ends: RimEnds,
    /// What the field divides its reading by.
    stretch: f64,
    /// The most any section's curve stands off the polygon the field walks, which is how far
    /// short the field may read a depth where two parts of a section are equally near.
    curve_reach: f64,
    spine: Option<CurveId>,
}

impl Lofting {
    /// The way into the material from the wall, in the section's own plane, where the section
    /// runs along `tangent`.
    fn inside(&self, tangent: &Vector3<f64>) -> Vector3<f64> {
        let across = self.normal.cross(tangent) * self.inward;
        if across.norm() > 1e-12 { across.normalize() } else { Vector3::zeros() }
    }
}

/// What a rim's sheet runs out to from the wall: the flat of the end, or a ridge where the
/// rounding from another stretch of the section's boundary meets it -- another run's, or this
/// run's own further along (`1`) or further back (`-1`).
#[derive(Clone, Copy, PartialEq, Debug)]
enum Far {
    Cap,
    Ridge(usize, i8),
}

/// The rounded end of a loft, where its side meets its first or its last section.
///
/// **The field's own surface, built from its formula.** A rimmed loft reads the larger-normed
/// join of two numbers: how far inside the section a point is, in the section's plane, and how
/// far inside the end. Its surface is where `(k - d)^n + (k - h)^n = k^n`, `d` the depth in
/// from the wall and `h` the depth in from the end -- so at each height it is the section there
/// drawn in by `d`, and the rim is that family of curves stacked. Followed from one point of
/// the wall it is a curve in the plane through that point's normal: `d` in along the normal,
/// `h` up, round the arc by the angle `phi`. That gives a sheet a run of the section.
///
/// **And it stops where another run's sheet meets it**, which is where the point is as near
/// some other part of the boundary as the part it was followed from: a ridge along the middle
/// of a thin section, running out to the end's flat if the section is deep enough to leave
/// one. So each run's sheet is cut into stretches by what it runs out to, and each stretch is
/// a four-sided sheet from the wall to its ridge or to the flat.
struct Roof<'a> {
    loft: &'a Lofting,
    a: &'a [Run],
    b: &'a [Run],
    heights: (f64, f64),
    /// The end's own height, and which way the material lies from it.
    plane: f64,
    sign: f64,
    /// Each run sampled closely at both sections, for how near the boundary a point is.
    dense: Vec<Dense>,
    /// The longest any side of those samples is.
    longest: f64,
    /// Whether the section turns a corner where each run ends and the next begins.
    turns: Vec<bool>,
    /// Whether each stretch is said as it is built.
    talk: bool,
}

/// One run sampled closely at the two sections of a span.
struct Dense {
    a: Vec<[f64; 3]>,
    b: Vec<[f64; 3]>,
}

impl Dense {
    fn at(&self, m: usize, v: f64) -> [f64; 3] {
        let (p, q) = (&self.a[m], &self.b[m]);
        [p[0] + (q[0] - p[0]) * v, p[1] + (q[1] - p[1]) * v, p[2] + (q[2] - p[2]) * v]
    }
}

/// Where a stretch of a rim closes to a point: the end of the rim followed from `u` along run
/// `r`, `phi` round.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Pole {
    r: usize,
    u: f64,
    phi: f64,
}

/// How one column of a rim's sheet is put up from the wall: straight in, so far round; or
/// toward a pole.
#[derive(Clone, Copy)]
enum Column {
    Straight(f64),
    Toward(Pole),
}

/// One run's rim, laid out: where its stretches begin and end, what each runs out to, which
/// close to a pole, and how the column at each bound is put up.
struct Plan {
    bounds: Vec<f64>,
    kinds: Vec<Far>,
    poles: Vec<Option<Pole>>,
    columns: Vec<Column>,
}

/// What a roof is made of, and how it was built.
struct RoofFaces {
    faces: Vec<Shape>,
    sheets: usize,
    /// How many of the sheets close to a point.
    poles: usize,
    flat: bool,
    /// The sheets' own points, the points between them, and the points on a ridge or at a
    /// pole, for reading in the field.
    on: Vec<Point3<f64>>,
    off: Vec<Point3<f64>>,
    ridge: Vec<Point3<f64>>,
}

impl<'a> Roof<'a> {
    const ROWS: usize = 12;

    fn new(loft: &'a Lofting, span: usize, at_start: bool, talk: bool) -> Self {
        let (a, b) = (&loft.sections[span], &loft.sections[span + 1]);
        let dense: Vec<Dense> = a
            .runs
            .iter()
            .zip(&b.runs)
            .map(|(ra, rb)| {
                let count = if ra.degree == 1 { 64 } else { 6000 };
                let sample = |run: &Run| {
                    (0..=count)
                        .map(|m| {
                            let p = run.at(m as f64 / count as f64).0;
                            [p.x, p.y, p.z]
                        })
                        .collect::<Vec<_>>()
                };
                Dense { a: sample(ra), b: sample(rb) }
            })
            .collect();
        let side = |s: &[[f64; 3]], m: usize| ((s[m + 1][0] - s[m][0]).powi(2) + (s[m + 1][1] - s[m][1]).powi(2) + (s[m + 1][2] - s[m][2]).powi(2)).sqrt();
        let longest = dense.iter().flat_map(|d| (0..d.a.len() - 1).map(move |m| side(&d.a, m).max(side(&d.b, m)))).fold(0.0f64, f64::max);
        let plane = if at_start { a.height } else { b.height };
        let v = (plane - a.height) / (b.height - a.height);
        let turns = (0..a.runs.len())
            .map(|r| {
                let next = (r + 1) % a.runs.len();
                let (_, leaving) = between(&a.runs[r], &b.runs[r], 1.0, v);
                let (_, arriving) = between(&a.runs[next], &b.runs[next], 0.0, v);
                leaving.norm() >= 1e-12 && arriving.norm() >= 1e-12 && leaving.angle(&arriving).to_degrees() >= 1.0
            })
            .collect();
        Roof {
            loft,
            a: &a.runs,
            b: &b.runs,
            heights: (a.height, b.height),
            plane,
            sign: if at_start { 1.0 } else { -1.0 },
            dense,
            longest,
            turns,
            talk,
        }
    }

    /// How far in from the wall and from the end the rim is, `phi` round its arc from the wall.
    fn arc(&self, phi: f64) -> (f64, f64) {
        let (k, n) = (self.loft.reach, self.loft.exponent);
        let (s, c) = (phi.sin().max(0.0), phi.cos().max(0.0));
        let norm = (c.powf(n) + s.powf(n)).powf(1.0 / n);
        (k * (1.0 - c / norm), k * (1.0 - s / norm))
    }

    /// The point of the rim followed from `u` along run `r`, `phi` round: where it is, how far
    /// in from the wall, and how far from one section toward the other its height is.
    fn point(&self, r: usize, u: f64, phi: f64) -> (Point3<f64>, f64, f64) {
        let (d, h) = self.arc(phi);
        let v = (self.plane + self.sign * h - self.heights.0) / (self.heights.1 - self.heights.0);
        let (c, t) = between(&self.a[r], &self.b[r], u, v);
        (c + self.loft.inside(&t) * d, d, v)
    }

    /// How much further the rim's point `phi` round from `u` is from the rest of the section's
    /// boundary than from the place on the wall it was followed from, and which run and where
    /// along it that nearest other place is. Less than nought where the rim has run past the
    /// loft's surface: another part of the boundary is nearer, or the rim has folded through
    /// itself and the boundary right beside its own place is.
    ///
    /// **Its own stretch is walked out from its own place, not looked for.** The boundary's
    /// samples are measured once for how far each is from the point. From the two either side
    /// of the place it was followed from, each way, the samples that keep getting further are
    /// its own, as far as a corner of the section at most, and the rest are measured side by
    /// side. The distance to its own place is the depth itself, exactly, so a ridge is where
    /// the two are equal and nothing is allowed for the sampling on that side.
    ///
    /// Looking for the bottom of the hollow about its own place, a sample or three either way,
    /// went wrong beside a corner: nearer the corner than the samples are spaced, the bottom
    /// that was found was the next run's, round the corner, and its own run was then measured
    /// as the other and found no nearer. Every sheet that closed to a corner had its first few
    /// columns a fifth of the way round when they should have been a tenth of that.
    fn clear(&self, r: usize, u: f64, phi: f64) -> Option<(f64, usize, f64)> {
        let (p, d, v) = self.point(r, u, phi);
        let p = [p.x, p.y, p.z];
        let mut places: Vec<[f64; 3]> = Vec::new();
        let mut labels: Vec<(usize, f64)> = Vec::new();
        let mut own = 0usize;
        for (run, dense) in self.dense.iter().enumerate() {
            let count = dense.a.len() - 1;
            if run == r {
                own = labels.len() + ((u * count as f64).floor() as usize).min(count - 1);
            }
            for m in 0..count {
                places.push(dense.at(m, v));
                labels.push((run, m as f64 / count as f64));
            }
        }
        let total = places.len();
        let away: Vec<f64> = places.iter().map(|q| ((q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2) + (q[2] - p[2]).powi(2)).sqrt()).collect();
        let step = |i: usize, by: isize| ((i as isize + by).rem_euclid(total as isize)) as usize;
        // A corner of the section ends it whatever the samples say: nearer a corner than
        // they are spaced, the next run's nearest place is before its first sample, and the
        // samples only get further from there on.
        let runs = self.dense.len();
        let corner = |i: usize| labels[i].1 == 0.0 && self.turns[(labels[i].0 + runs - 1) % runs];
        let (mut left, mut right, mut taken) = (own, step(own, 1), 2usize);
        while taken < total && !corner(left) && away[step(left, -1)] >= away[left] {
            left = step(left, -1);
            taken += 1;
        }
        while taken < total && !corner(right) && away[step(right, 1)] >= away[right] {
            right = step(right, 1);
            taken += 1;
        }
        if taken >= total {
            return Some((f64::INFINITY, r, u));
        }
        // The rest, side by side, from where its own stretch ends round to where it began.
        let (mut least, mut at) = (f64::INFINITY, right);
        let mut i = right;
        while i != left {
            let next = step(i, 1);
            if away[i].min(away[next]) - self.longest <= least {
                let (q, w) = (&places[i], &places[next]);
                let side = [w[0] - q[0], w[1] - q[1], w[2] - q[2]];
                let to_p = [p[0] - q[0], p[1] - q[1], p[2] - q[2]];
                let square = side[0] * side[0] + side[1] * side[1] + side[2] * side[2];
                let along = ((to_p[0] * side[0] + to_p[1] * side[1] + to_p[2] * side[2]) / square.max(1e-300)).clamp(0.0, 1.0);
                let off = [to_p[0] - side[0] * along, to_p[1] - side[1] * along, to_p[2] - side[2] * along];
                let far = (off[0] * off[0] + off[1] * off[1] + off[2] * off[2]).sqrt();
                if far < least {
                    (least, at) = (far, if along > 0.5 { next } else { i });
                }
            }
            i = next;
        }
        Some((least - d, labels[at].0, labels[at].1))
    }

    /// Whether the rim followed from `u` is still the loft's surface `phi` round.
    fn holds(&self, r: usize, u: f64, phi: f64) -> bool {
        self.clear(r, u, phi).is_some_and(|(room, _, _)| room >= 0.0)
    }

    /// How far round the rim followed from `u` is the loft's surface -- a quarter turn where it
    /// runs out to the end's flat, less where a ridge cuts it short -- and, at a ridge, which
    /// run the rim on the other side of it was followed from, and where along that run.
    ///
    /// **Found among the samples, then solved.** The samples say which stretch of the boundary
    /// is on the other side and roughly where the ridge is; where the two places stand close
    /// together, near where a ridge begins, roughly is a few hundredths of a millimetre, and
    /// the two sheets that meet there would each stop at its own guess. So the ridge point is
    /// then solved for: the one point that is the rim followed from here and the rim followed
    /// from there at once, by Newton's method in how far round and where along the other run.
    /// Both sheets solve the same two equations and end on the same curve.
    fn limit(&self, r: usize, u: f64) -> (f64, Option<(usize, f64)>) {
        let top = std::f64::consts::FRAC_PI_2;
        let (steps, mut lo, mut hi) = (24, 0.0, None);
        for i in 1..=steps {
            let phi = top * i as f64 / steps as f64;
            if self.holds(r, u, phi) {
                lo = phi;
            } else {
                hi = Some(phi);
                break;
            }
        }
        let Some(mut hi) = hi else { return (top, None) };
        for _ in 0..30 {
            let mid = 0.5 * (lo + hi);
            if self.holds(r, u, mid) { lo = mid } else { hi = mid }
        }
        // Who is on the other side: seen at the limit, or a hair past it.
        let mut other = None;
        for past in [0.0, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3] {
            match self.clear(r, u, lo + past) {
                Some((room, run, at)) if room.abs() < 1e-3 => {
                    other = Some((run, at));
                    break;
                }
                None => break,
                _ => {}
            }
        }
        let Some((run, at)) = other else { return (lo, None) };
        match self.meeting(r, u, lo, run, at) {
            Some((phi, at)) => (phi, Some((run, at))),
            None => (lo, Some((run, at))),
        }
    }

    /// The ridge point between the rim followed from `u` on run `r` and the rim followed from
    /// about `at` on run `other`, from a guess of how far round it is: how far round, and
    /// where along the other run. `None` where the solve does not settle near the guess.
    fn meeting(&self, r: usize, u: f64, phi: f64, other: usize, at: f64) -> Option<(f64, f64)> {
        if other == r && (at - u).abs() < 1e-7 {
            return None;
        }
        let n = self.loft.normal;
        let seed = if n.x.abs() < 0.9 { Vector3::x() } else { Vector3::y() };
        let e1 = n.cross(&seed).normalize();
        let e2 = n.cross(&e1);
        let apart = |phi: f64, at: f64| {
            let gap = self.point(r, u, phi).0 - self.point(other, at, phi).0;
            (gap.dot(&e1), gap.dot(&e2))
        };
        let (mut x, mut y) = (phi, at);
        for _ in 0..12 {
            let (g1, g2) = apart(x, y);
            if g1.hypot(g2) < 1e-10 {
                break;
            }
            let (h, k) = (1e-6, 1e-6);
            let (a1, a2) = apart(x + h, y);
            let (b1, b2) = apart(x, y + k);
            let (j11, j12, j21, j22) = ((a1 - g1) / h, (b1 - g1) / k, (a2 - g2) / h, (b2 - g2) / k);
            let det = j11 * j22 - j12 * j21;
            if det.abs() < 1e-12 {
                return None;
            }
            x -= (g1 * j22 - g2 * j12) / det;
            y -= (g2 * j11 - g1 * j21) / det;
            if !(x.is_finite() && y.is_finite()) || (x - phi).abs() > 0.03 || !(-1e-6..=1.0 + 1e-6).contains(&y) {
                return None;
            }
        }
        let (g1, g2) = apart(x, y);
        (g1.hypot(g2) < 1e-8 && x > 0.0 && x <= std::f64::consts::FRAC_PI_2).then_some((x, y.clamp(0.0, 1.0)))
    }

    fn reach(&self, r: usize, u: f64) -> f64 {
        self.limit(r, u).0
    }

    fn far(&self, r: usize, u: f64) -> Far {
        match self.limit(r, u) {
            (phi, _) if phi >= std::f64::consts::FRAC_PI_2 - 1e-9 => Far::Cap,
            (_, Some((run, at))) if run == r => Far::Ridge(run, if at > u { 1 } else { -1 }),
            (_, Some((run, _))) => Far::Ridge(run, 0),
            // Folded with nobody else in sight: the very start of a ridge.
            (_, None) => Far::Ridge(r, 0),
        }
    }

    /// Where between two places along a run what the rim runs out to changes.
    fn changes(&self, r: usize, lo: f64, at_lo: Far, hi: f64, at_hi: Far, found: &mut Vec<f64>) {
        if at_lo == at_hi {
            return;
        }
        if hi - lo < 1e-9 {
            found.push(0.5 * (lo + hi));
            return;
        }
        let mid = 0.5 * (lo + hi);
        let at_mid = self.far(r, mid);
        self.changes(r, lo, at_lo, mid, at_mid, found);
        self.changes(r, mid, at_mid, hi, at_hi, found);
    }

    /// Whether the section turns a corner where run `r` ends and the next begins, and refuses
    /// one turned inward, whose rounding is a fan this does not build.
    fn corner_after(&self, r: usize) -> Result<bool, String> {
        let next = (r + 1) % self.a.len();
        let v = (self.plane - self.heights.0) / (self.heights.1 - self.heights.0);
        let (_, leaving) = between(&self.a[r], &self.b[r], 1.0, v);
        let (_, arriving) = between(&self.a[next], &self.b[next], 0.0, v);
        if leaving.norm() < 1e-12 || arriving.norm() < 1e-12 || leaving.angle(&arriving).to_degrees() < 1.0 {
            return Ok(false);
        }
        if leaving.cross(&arriving).dot(&self.loft.normal) * self.loft.inward < 0.0 {
            return Err("a section with a corner turned inward, whose rim fans round it".into());
        }
        Ok(true)
    }

    /// How near the section's boundary a point of its plane is, `v` of the way from one
    /// section to the other: every run, side by side.
    fn depth(&self, p: Point3<f64>, v: f64) -> f64 {
        const STRIDE: usize = 32;
        let p = [p.x, p.y, p.z];
        let away = |q: [f64; 3]| ((q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2) + (q[2] - p[2]).powi(2)).sqrt();
        let mut best = f64::INFINITY;
        let mut coarse: Vec<(usize, usize, f64)> = Vec::new();
        for (run, dense) in self.dense.iter().enumerate() {
            let count = dense.a.len() - 1;
            let mut m = 0;
            loop {
                let d = away(dense.at(m, v));
                best = best.min(d);
                coarse.push((run, m, d));
                if m == count {
                    break;
                }
                m = (m + STRIDE).min(count);
            }
        }
        // A sample this much further than the nearest has nothing nearer beside it.
        let slack = STRIDE as f64 * self.longest;
        let mut least = best;
        for (run, m, d) in coarse {
            if d > best + slack {
                continue;
            }
            let dense = &self.dense[run];
            let count = dense.a.len() - 1;
            for i in m.saturating_sub(STRIDE)..(m + STRIDE).min(count) {
                let (q, w) = (dense.at(i, v), dense.at(i + 1, v));
                let side = [w[0] - q[0], w[1] - q[1], w[2] - q[2]];
                let to_p = [p[0] - q[0], p[1] - q[1], p[2] - q[2]];
                let square = side[0] * side[0] + side[1] * side[1] + side[2] * side[2];
                let along = ((to_p[0] * side[0] + to_p[1] * side[1] + to_p[2] * side[2]) / square.max(1e-300)).clamp(0.0, 1.0);
                let off = [to_p[0] - side[0] * along, to_p[1] - side[1] * along, to_p[2] - side[2] * along];
                least = least.min((off[0] * off[0] + off[1] * off[1] + off[2] * off[2]).sqrt());
            }
        }
        least
    }

    /// Where a pole is.
    fn pole_point(&self, pole: Pole) -> Point3<f64> {
        self.point(pole.r, pole.u, pole.phi).0
    }

    /// One column of a sheet, from the wall up: [`Self::ROWS`] steps.
    ///
    /// **A column toward a pole is on the rim's surface at every step, like one straight in.**
    /// Each step is at the height and the depth the rim has that share of the way round to the
    /// pole, which is a curve round the section at that depth; the column takes the point of
    /// it on the straight line, in that section's plane, from its own place on the wall to
    /// the pole's place. Depth rises all the way along that line -- the section bulges
    /// outward there, or no ridge would end in it -- so there is one such point.
    fn column(&self, r: usize, u: f64, how: Column) -> Vec<Point3<f64>> {
        let pole = match how {
            Column::Straight(round) => return (0..=Self::ROWS).map(|j| self.point(r, u, round * j as f64 / Self::ROWS as f64).0).collect(),
            Column::Toward(pole) => pole,
        };
        let deep = self.arc(pole.phi).0;
        (0..=Self::ROWS)
            .map(|j| {
                let (d, h) = self.arc(pole.phi * j as f64 / Self::ROWS as f64);
                let v = (self.plane + self.sign * h - self.heights.0) / (self.heights.1 - self.heights.0);
                let (at, along) = between(&self.a[pole.r], &self.b[pole.r], pole.u, v);
                let target = at + self.loft.inside(&along) * deep;
                if j == Self::ROWS {
                    return target;
                }
                let wall = between(&self.a[r], &self.b[r], u, v).0;
                if j == 0 {
                    return wall;
                }
                let (mut lo, mut hi) = (0.0, 1.0);
                for _ in 0..48 {
                    let mid = 0.5 * (lo + hi);
                    if self.depth(wall + (target - wall) * mid, v) < d { lo = mid } else { hi = mid }
                }
                wall + (target - wall) * (0.5 * (lo + hi))
            })
            .collect()
    }

    /// What the rim runs out to along one run, and where that changes: the bounds of its
    /// stretches, what each runs out to, and which close to a pole.
    ///
    /// **Looked at closely beside a corner and not beside a smooth join.** Beside a corner the
    /// rim runs out to a ridge within a millimetre, and that stretch has to be found. Beside a
    /// smooth join the two places a ridge point is nearest stand closer together than the
    /// boundary is sampled, and which is which is noise.
    ///
    /// **A ridge too short to be a face's edge is closed to a point.** Where a section's
    /// boundary bends tightest -- a wing's nose -- the rounding from either side of that place
    /// meets itself along a ridge that starts there, at the centre the boundary bends about. A
    /// nose drawn as two curves bends tightest twice, a little way back on each, so two such
    /// ridges run a few tenths of a millimetre to where they join the ridge between the wing's
    /// two sides. The sheets either side of one would be faces with an edge that short, meeting
    /// at an angle too small to find reliably: the places a point of it is nearest differ in
    /// distance by less than the boundary is sampled to. So a stretch whose rim meets its own
    /// run's, every end of it within a millimetre of where it joins the rest, is one sheet
    /// whose far side is that one point.
    fn plan(&self, r: usize, corners: &[bool]) -> Plan {
        let quarter = std::f64::consts::FRAC_PI_2;
        let runs = self.a.len();
        let before = (r + runs - 1) % runs;
        let (lead, tail) = (if corners[before] { 2e-4 } else { 5e-3 }, if corners[r] { 2e-4 } else { 5e-3 });
        let mut marks: Vec<f64> = (0..=64).map(|i| lead + (1.0 - lead - tail) * i as f64 / 64.0).collect();
        for j in 1..7 {
            let near = 2e-4 * f64::powi(2.0, j);
            if corners[before] {
                marks.push(near);
            }
            if corners[r] {
                marks.push(1.0 - near);
            }
        }
        marks.sort_by(f64::total_cmp);
        marks.dedup_by(|x, y| (*x - *y).abs() < 1e-12);
        let kinds: Vec<Far> = parallel(marks.len(), |i| self.far(r, marks[i]));
        let mut found: Vec<f64> = Vec::new();
        for i in 1..marks.len() {
            self.changes(r, marks[i - 1], kinds[i - 1], marks[i], kinds[i], &mut found);
        }
        found.sort_by(f64::total_cmp);
        // Changes within a tenth of a millimetre of one another are one change.
        let start = (self.plane + self.sign * self.loft.reach - self.heights.0) / (self.heights.1 - self.heights.0);
        let on_wall = |u: f64| between(&self.a[r], &self.b[r], u, start).0;
        found.dedup_by(|x, y| (on_wall(*x) - on_wall(*y)).norm() < 0.1);
        found.retain(|u| (on_wall(*u) - on_wall(0.0)).norm() > 0.1 && (on_wall(*u) - on_wall(1.0)).norm() > 0.1);
        let mut bounds = vec![0.0];
        bounds.extend(found);
        bounds.push(1.0);
        let mut kinds: Vec<Far> = parallel(bounds.len() - 1, |i| self.far(r, 0.5 * (bounds[i] + bounds[i + 1])));
        let mut poles: Vec<Option<Pole>> = vec![None; kinds.len()];

        // Stretches whose rim meets its own run's, and what stands between two of them.
        let own = |kind: Far| matches!(kind, Far::Ridge(run, side) if run == r && side != 0);
        let wall_between = |ua: f64, ub: f64| (0..8).map(|c| (on_wall(ua + (ub - ua) * (c + 1) as f64 / 8.0) - on_wall(ua + (ub - ua) * c as f64 / 8.0)).norm()).sum::<f64>();
        let mut i = 0;
        while i < kinds.len() {
            if !own(kinds[i]) {
                i += 1;
                continue;
            }
            let mut last = i;
            loop {
                if last + 1 < kinds.len() && own(kinds[last + 1]) {
                    last += 1;
                } else if last + 2 < kinds.len() && own(kinds[last + 2]) && wall_between(bounds[last + 1], bounds[last + 2]) < 1.0 {
                    last += 2;
                } else {
                    break;
                }
            }
            let (ua, ub) = (bounds[i], bounds[last + 1]);
            // The pole: where the rim from an end of the stretch runs out, which is where its
            // ridges join the rest. An end at a smooth join is named from the run before the
            // join, so the stretch the other side of it names the same one.
            let pole = if ua == 0.0 && !corners[before] {
                Pole { r: before, u: 1.0, phi: self.reach(before, 1.0) }
            } else if ub == 1.0 && !corners[r] {
                Pole { r, u: 1.0, phi: self.reach(r, 1.0) }
            } else {
                Pole { r, u: ua, phi: self.reach(r, ua) }
            };
            let at = self.pole_point(pole);
            let spread = parallel(17, |c| {
                let u = ua + (ub - ua) * c as f64 / 16.0;
                (self.point(r, u, self.reach(r, u)).0 - at).norm()
            })
            .into_iter()
            .fold(0.0f64, f64::max);
            if self.talk {
                println!(
                    "        rim at {}, run {r} from {ua:.6} to {ub:.6}: meets its own run's, every end within {spread:.4} mm of ({:.4}, {:.4}, {:.4}){}",
                    self.plane,
                    at.x,
                    at.y,
                    at.z,
                    if spread <= 1.0 { ": closed to that point" } else { "" }
                );
            }
            if spread <= 1.0 {
                bounds.drain(i + 1..=last);
                kinds.drain(i + 1..=last);
                poles.drain(i + 1..=last);
                kinds[i] = Far::Ridge(r, 1);
                poles[i] = Some(pole);
                i += 1;
            } else {
                // Left as its ridges; what stood between two of its stretches is shared out.
                let mut j = i + 1;
                while j < last {
                    if !own(kinds[j]) {
                        let middle = 0.5 * (bounds[j] + bounds[j + 1]);
                        bounds[j] = middle;
                        bounds.remove(j + 1);
                        kinds.remove(j);
                        poles.remove(j);
                        last -= 1;
                    } else {
                        j += 1;
                    }
                }
                i = last + 1;
            }
        }

        // How the column at each bound is put up, the same for the stretches either side.
        let columns: Vec<Column> = parallel(bounds.len(), |i| {
            let beside = [i.checked_sub(1), (i < kinds.len()).then_some(i)];
            if let Some(pole) = beside.iter().flatten().find_map(|s| poles[*s]) {
                return Column::Toward(pole);
            }
            Column::Straight(if i == 0 {
                if corners[before] { 0.0 } else { self.reach(r, 0.0) }
            } else if i + 1 == bounds.len() {
                if corners[r] { 0.0 } else { self.reach(r, 1.0) }
            } else if kinds[i - 1] == Far::Cap || kinds[i] == Far::Cap {
                quarter
            } else {
                self.reach(r, bounds[i])
            })
        });
        Plan { bounds, kinds, poles, columns }
    }

    fn build(&self) -> Result<RoofFaces, String> {
        let quarter = std::f64::consts::FRAC_PI_2;
        let runs = self.a.len();
        let mut corners = Vec::new();
        for r in 0..runs {
            corners.push(self.corner_after(r)?);
        }
        let mut plans: Vec<Plan> = (0..runs).map(|r| self.plan(r, &corners)).collect();
        // Across a smooth join the last column of one run is the first of the next.
        for r in 0..runs {
            let next = (r + 1) % runs;
            if corners[r] || next == r {
                continue;
            }
            let (last, first) = (*plans[r].columns.last().unwrap(), plans[next].columns[0]);
            let shared = match (last, first) {
                (Column::Toward(pole), _) | (_, Column::Toward(pole)) => Column::Toward(pole),
                _ => last,
            };
            *plans[r].columns.last_mut().unwrap() = shared;
            plans[next].columns[0] = shared;
        }
        let mut made = RoofFaces { faces: Vec::new(), sheets: 0, poles: 0, flat: false, on: Vec::new(), off: Vec::new(), ridge: Vec::new() };
        let mut flat_edges: Vec<Shape> = Vec::new();
        let mut sides: Vec<(String, bool, Vec<Point3<f64>>)> = Vec::new();
        for (r, plan) in plans.iter().enumerate() {
            let bounds = &plan.bounds;
            for i in 0..bounds.len() - 1 {
                let (ua, ub, kind, pole) = (bounds[i], bounds[i + 1], plan.kinds[i], plan.poles[i]);
                let round_of = |how: Column| match how {
                    Column::Straight(round) => round,
                    Column::Toward(pole) => pole.phi,
                };
                let (ra, rb) = (round_of(plan.columns[i]), round_of(plan.columns[i + 1]));
                let v = (self.plane + self.sign * self.loft.reach - self.heights.0) / (self.heights.1 - self.heights.0);
                let length: f64 = (0..8)
                    .map(|c| {
                        let at = |c: usize| between(&self.a[r], &self.b[r], ua + (ub - ua) * c as f64 / 8.0, v).0;
                        (at(c + 1) - at(c)).norm()
                    })
                    .sum();
                // Where one end of a stretch closes to a point, its columns are put by how far
                // round they go and not by where along the run they start: the depth a ridge
                // leaves the wall at goes as the cube of how far round, or the square.
                let closing = pole.is_none() && kind != Far::Cap && (ra < 0.02) != (rb < 0.02);
                let count = if closing { 12 } else { ((length / 2.5) as usize + 6).clamp(8, 36) };
                let grid: Vec<Vec<Point3<f64>>> = parallel(count + 1, |c| {
                    let share = c as f64 / count as f64;
                    if c == 0 {
                        return self.column(r, ua, plan.columns[i]);
                    }
                    if c == count {
                        return self.column(r, ub, plan.columns[i + 1]);
                    }
                    if let Some(pole) = pole {
                        return self.column(r, ua + (ub - ua) * share, Column::Toward(pole));
                    }
                    if kind == Far::Cap {
                        return self.column(r, ua + (ub - ua) * share, Column::Straight(quarter));
                    }
                    if !closing {
                        let u = ua + (ub - ua) * share;
                        return self.column(r, u, Column::Straight(self.reach(r, u)));
                    }
                    let target = ra + (rb - ra) * share;
                    let (mut lo, mut hi) = (ua, ub);
                    for _ in 0..36 {
                        let mid = 0.5 * (lo + hi);
                        if (self.reach(r, mid) < target) == (ra < rb) { lo = mid } else { hi = mid }
                    }
                    let u = 0.5 * (lo + hi);
                    self.column(r, u, Column::Straight(self.reach(r, u)))
                });
                // **A sheet that closes to a corner is spaced by how far round its columns go,
                // which is what they were put by.** Its far side is a ridge it shares with the
                // sheet round the corner, through the same points: one for each share of the
                // way round. Spaced by how far apart the columns stand, which for these is next
                // to nothing at the wall and a millimetre at the ridge, the two sheets' curves
                // through those points stood 0.19 mm apart between them.
                let Some(sheet) = sheet_through_at(&grid, closing) else {
                    return Err(format!("a rim's sheet along run {r} from {ua:.6} to {ub:.6} could not be put through its points"));
                };
                let Some(face) = sheet_face(&sheet) else {
                    return Err("the kernel would not take a rim's sheet".into());
                };
                if kind == Far::Cap {
                    match sheet_edge(&sheet, Self::ROWS) {
                        Some(side) => flat_edges.push(side),
                        None => return Err("the kernel would not take the edge of an end's flat".into()),
                    }
                }
                // Between the points: halfway along each pair of columns, at a few places up.
                for pair in sheet.along.knots.windows(2) {
                    if pair[1] - pair[0] > 1e-12 {
                        for t in [0.125, 0.375, 0.625, 0.875] {
                            made.off.push(sheet.at(0.5 * (pair[0] + pair[1]), t));
                        }
                    }
                }
                let what = match (pole, kind) {
                    (Some(_), _) => "closed to a point".to_string(),
                    (None, Far::Cap) => "out to the flat".to_string(),
                    (None, Far::Ridge(run, _)) => format!("out to a ridge with run {run}'s"),
                };
                if self.talk {
                    let (from, to) = (grid[0][Self::ROWS], grid[count][Self::ROWS]);
                    println!(
                        "        rim at {}, run {r} from {ua:.6} to {ub:.6}: {what}, {:.3} to {:.3} degrees round, {} columns{}, {length:.3} mm of wall; far edge from ({:.4}, {:.4}, {:.4}) to ({:.4}, {:.4}, {:.4})",
                        self.plane,
                        ra.to_degrees(),
                        rb.to_degrees(),
                        count + 1,
                        if closing { " put by how far round" } else { "" },
                        from.x, from.y, from.z, to.x, to.y, to.z
                    );
                    // The sheet's own sides, for how well each meets another sheet's.
                    let (s0, s1) = (sheet.along.knots[0], sheet.along.knots[sheet.along.knots.len() - 1]);
                    let walk = |f: &dyn Fn(f64) -> Point3<f64>| (0..=48).map(|m| f(m as f64 / 48.0)).collect::<Vec<_>>();
                    sides.push((format!("run {r} {ua:.6}..{ub:.6} ({what}), the side at {ua:.6}"), true, walk(&|x| sheet.at(s0, x))));
                    sides.push((format!("run {r} {ua:.6}..{ub:.6} ({what}), the side at {ub:.6}"), true, walk(&|x| sheet.at(s1, x))));
                    sides.push((format!("run {r} {ua:.6}..{ub:.6} ({what}), the far side"), kind != Far::Cap, walk(&|x| sheet.at(s0 + (s1 - s0) * x, 1.0))));
                }
                for column in &grid {
                    let rows = if kind == Far::Cap { column.len() } else { Self::ROWS };
                    made.on.extend(column[..rows].iter().copied());
                    made.ridge.extend(column[rows..].iter().copied());
                }
                made.faces.push(face);
                made.sheets += 1;
                made.poles += pole.is_some() as usize;
            }
        }
        // How far each side of a sheet that should meet another's stands from the nearest.
        for (i, (name, wanted, side)) in sides.iter().enumerate() {
            let long: f64 = side.windows(2).map(|w| (w[1] - w[0]).norm()).sum();
            if !*wanted || long < 1e-6 {
                continue;
            }
            let mut worst = 0.0f64;
            for p in side {
                let mut least = f64::INFINITY;
                for (j, (_, _, other)) in sides.iter().enumerate() {
                    if j == i {
                        continue;
                    }
                    for w in other.windows(2) {
                        let ab = w[1] - w[0];
                        let t = if ab.norm_squared() > 0.0 { ((p - w[0]).dot(&ab) / ab.norm_squared()).clamp(0.0, 1.0) } else { 0.0 };
                        least = least.min((p - (w[0] + ab * t)).norm());
                    }
                }
                worst = worst.max(least);
            }
            if worst > 2e-3 {
                println!("        rim at {}: {name}, {long:.3} mm long, stands {worst:.4} mm off any other sheet's side", self.plane);
            }
        }
        if !flat_edges.is_empty() {
            match Shape::profile_face(flat_edges.iter(), 2e-3) {
                Some(flat) => {
                    made.faces.push(flat);
                    made.flat = true;
                }
                None => return Err("the edges of an end's flat do not close".into()),
            }
        }
        Ok(made)
    }
}

impl Export<'_> {
    /// A loft read as the field reads it: its sections' own curves, paired the way the field
    /// pairs them, in parallel planes along a straight path.
    ///
    /// **The drawn curves, not the field's vertices, wherever the two agree.** The field walks
    /// each section into a polygon of corresponding vertices and reads the curve through them
    /// (`fieldform_field::Lofted`); between two sections every vertex runs straight to the one
    /// it was matched with. Where two sections are drawn with the same curves in the same
    /// order, the surface ruled between each pair of curves, the same share along both, is
    /// that surface with nothing walked -- so it is built on the curves, and the field is asked
    /// whether the pairing is its own before anything is made of it.
    fn lofting(&self, id: NodeId, node: &Node) -> Result<Lofting, Refusal> {
        let Node::Loft { sections, spine, smooth, rims } = node else {
            return self.refuse(id, "not a loft");
        };
        if sections.len() < 2 {
            return self.refuse(id, "fewer than two sections");
        }
        if sections.len() > 2 && matches!(smooth, LoftSmooth::G1) {
            return self.refuse(id, "more than two sections on smooth rails, which is a skin and not a ruled surface");
        }
        let Some(built) = fieldform_field::loft_built(self.doc, sections, *spine, *smooth) else {
            return self.refuse(id, "a loft its own field does not build");
        };
        if built.lean().is_some_and(|lean| lean.turn.is_some()) {
            return self.refuse(id, "sections in planes that turn from one to the next");
        }
        let path = built.spine.points();
        let along = (path[path.len() - 1] - path[0]).normalize();
        if path.iter().any(|p| ((p - path[0]) - along * (p - path[0]).dot(&along)).norm() > 1e-6) {
            return self.refuse(id, "a centerline that bends");
        }
        let join = 2.0 * fieldform_scene::JOINED_MM;
        let mut laid: Vec<LoftSection> = Vec::new();
        let mut normals: Vec<Vector3<f64>> = Vec::new();
        let mut middles: Vec<Point3<f64>> = Vec::new();
        for outline in sections {
            let Outline::Closed { profile } = outline else {
                return self.refuse(id, "a wall for a section");
            };
            let Some(seed) = profile.source() else {
                return self.refuse(id, "an empty section slot");
            };
            let members = match loop_from(self.doc, seed, *spine) {
                Ok(members) => members,
                Err(e) => return self.refuse(id, format!("a section's profile: {e}")),
            };
            let mut groups: Vec<Vec<Run>> = Vec::new();
            for member in members {
                let Some(curve) = self.doc.curves.get(&member) else {
                    return self.refuse(id, "a curve that is not in the document");
                };
                if curve.is_closed() {
                    return self.refuse(id, "a section that is one closed curve");
                }
                groups.push(Run::of(curve));
            }
            if groups.len() < 2 || groups.iter().any(Vec::is_empty) {
                return self.refuse(id, "a section of fewer than two curves");
            }
            // Each curve turned to start where the one before it ends.
            let turned = |group: &Vec<Run>| -> Vec<Run> { group.iter().rev().map(Run::reversed).collect() };
            let ends = |group: &Vec<Run>| (group[0].ends().0, group[group.len() - 1].ends().1);
            let (second_start, second_end) = ends(&groups[1]);
            let first_end = ends(&groups[0]).1;
            if (first_end - second_start).norm() > join && (first_end - second_end).norm() > join {
                groups[0] = turned(&groups[0]);
            }
            for g in 1..groups.len() {
                let reached = ends(&groups[g - 1]).1;
                if (ends(&groups[g]).0 - reached).norm() > join {
                    groups[g] = turned(&groups[g]);
                }
                if (ends(&groups[g]).0 - reached).norm() > join {
                    return self.refuse(id, "a section whose curves do not follow on from one another");
                }
            }
            let runs: Vec<Run> = groups.into_iter().flatten().collect();
            // Its plane, from points round it.
            let round: Vec<Point3<f64>> = runs.iter().flat_map(|run| (0..16).map(move |i| run.at(i as f64 / 16.0).0)).collect();
            let middle = Point3::from(round.iter().map(|p| p.coords).sum::<Vector3<f64>>() / round.len() as f64);
            let area: Vector3<f64> = (0..round.len()).map(|i| (round[i] - middle).cross(&(round[(i + 1) % round.len()] - middle))).sum();
            if area.norm() < 1e-9 {
                return self.refuse(id, "a section with no area");
            }
            let normal = area.normalize();
            if runs.iter().flat_map(|run| run.poles.iter()).any(|p| (p - middle).dot(&normal).abs() > 1e-5) {
                return self.refuse(id, "a section that is not flat");
            }
            normals.push(normal);
            middles.push(middle);
            laid.push(LoftSection { seed, runs, height: 0.0 });
        }
        // One normal, from the first section toward the last, and each section's height on it.
        let toward = middles[middles.len() - 1] - middles[0];
        let normal = if normals[0].dot(&toward) < 0.0 { -normals[0] } else { normals[0] };
        if normals.iter().any(|n| n.cross(&normal).norm() > 1e-7) {
            return self.refuse(id, "sections in planes that are not parallel");
        }
        if built.lean().is_none() && along.cross(&normal).norm() > 1e-7 {
            return self.refuse(id, "sections that are not square to its path, which its field reads as their shadows");
        }
        let inward = if normals[0].dot(&normal) > 0.0 { 1.0 } else { -1.0 };
        for k in 0..laid.len() {
            laid[k].height = (middles[k] - middles[0]).dot(&normal);
            if k > 0 && laid[k].height - laid[k - 1].height < 1e-6 {
                return self.refuse(id, "sections that do not follow one another along its path");
            }
        }
        // The pairing: the same curves in the same order, and the field agreeing.
        let field = self.graph.subtree(id).and_then(|alone| GraphField::compile_graph(self.doc, &alone, self.compile).ok());
        let Some(field) = field else {
            return self.refuse(id, "a loft whose own field does not compile");
        };
        for k in 1..laid.len() {
            let count = laid[k].runs.len();
            if count != laid[k - 1].runs.len() {
                return self.refuse(id, "sections drawn with different numbers of curves, which pair by the field's own vertices: not built yet");
            }
            let mut nearest = f64::INFINITY;
            let mut found: Option<Vec<Run>> = None;
            'pairing: for turned in [false, true] {
                for shift in 0..count {
                    let runs: Vec<Run> = (0..count)
                        .map(|i| if turned { laid[k].runs[(shift + count - i) % count].reversed() } else { laid[k].runs[(shift + i) % count].clone() })
                        .collect();
                    if !runs.iter().zip(&laid[k - 1].runs).all(|(x, y)| x.like(y)) {
                        continue;
                    }
                    let mut off = 0.0f64;
                    for (x, y) in laid[k - 1].runs.iter().zip(&runs) {
                        for u in [0.15, 0.5, 0.85] {
                            off = off.max(field.distance(between(x, y, u, 0.5).0).abs());
                        }
                    }
                    nearest = nearest.min(off);
                    if off <= 0.05 {
                        found = Some(runs);
                        break 'pairing;
                    }
                }
            }
            match found {
                Some(runs) => laid[k].runs = runs,
                None if nearest.is_finite() => {
                    return self.refuse(
                        id,
                        format!("sections whose curves, paired share for share, stand {nearest:.3} mm from where its field pairs them: built on the field's own vertices, not yet"),
                    );
                }
                None => return self.refuse(id, "sections drawn with different curves, which pair by the field's own vertices: not built yet"),
            }
        }
        let reach = self.number(id, &rims.radius)?.max(0.0);
        if reach > 0.0 && rims.fillet().second_leg().is_some() {
            return self.refuse(id, "chamfered rims of two legs");
        }
        Ok(Lofting { sections: laid, normal, inward, reach, exponent: rims.exponent(), ends: rims.at, stretch: built.stretch(), curve_reach: built.curve_reach(), spine: *spine })
    }

    /// A loft's solid: a face ruled between each pair of its sections' curves, and at each end
    /// the section's own flat face or, where the end is rimmed, the rim ([`Roof`]).
    fn loft_solid(&mut self, id: NodeId, loft: &Lofting) -> Result<Shape, Refusal> {
        let started = std::time::Instant::now();
        let last = loft.sections.len() - 1;
        let rimmed = |at_start: bool| loft.reach > 0.0 && (loft.ends == RimEnds::Both || (loft.ends == RimEnds::Start) == at_start);
        let mut faces: Vec<Shape> = Vec::new();
        for span in 0..last {
            let (a, b) = (&loft.sections[span], &loft.sections[span + 1]);
            let rise = b.height - a.height;
            let lo = if span == 0 && rimmed(true) { loft.reach / rise } else { 0.0 };
            let hi = if span + 1 == last && rimmed(false) { 1.0 - loft.reach / rise } else { 1.0 };
            if hi - lo < 1e-6 {
                return self.refuse(id, "rims that take the whole of the run between two sections");
            }
            for (ra, rb) in a.runs.iter().zip(&b.runs) {
                let poles: Vec<DVec3> = ra.poles.iter().zip(&rb.poles).flat_map(|(p, q)| [at(p + (q - p) * lo), at(p + (q - p) * hi)]).collect();
                let weights: Vec<f64> = ra.weights.iter().flat_map(|w| [*w, *w]).collect();
                match Shape::nurbs_face(ra.degree, 1, ra.poles.len(), 2, &poles, &weights, &ra.knots, &[0.0, 0.0, 1.0, 1.0], None) {
                    Some(face) => faces.push(face),
                    None => return self.refuse(id, "the kernel would not take the surface ruled between two of its curves"),
                }
            }
        }
        let wall = faces.len();
        let mut said: Vec<String> = Vec::new();
        let (mut on, mut off, mut ridge): (Vec<Point3<f64>>, Vec<Point3<f64>>, Vec<Point3<f64>>) = (Vec::new(), Vec::new(), Vec::new());
        for at_start in [true, false] {
            let which = if at_start { "first" } else { "last" };
            if !rimmed(at_start) {
                let seed = loft.sections[if at_start { 0 } else { last }].seed;
                faces.push(self.profile_face(id, seed, loft.spine)?);
                said.push(format!("its {which} section's own face"));
                continue;
            }
            let roof = Roof::new(loft, if at_start { 0 } else { last - 1 }, at_start, self.debug);
            match roof.build() {
                Ok(made) => {
                    said.push(format!(
                        "a rim of {} sheets at its {which} section{}{}",
                        made.sheets,
                        if made.poles > 0 { format!(", {} of them closed to a point where a ridge was too short to be an edge", made.poles) } else { String::new() },
                        if made.flat { ", round a flat" } else { ", which leave no flat" }
                    ));
                    faces.extend(made.faces);
                    on.extend(made.on);
                    off.extend(made.off);
                    ridge.extend(made.ridge);
                }
                Err(why) => return self.refuse(id, why),
            }
        }
        if self.debug {
            let loose: Shape = Compound::from_shapes(faces.iter()).into();
            let _ = loose.write_step(format!("{}.loft-{}.faces.step", self.out, id.raw()));
        }
        let Some((solid, within)) = self.sewn(faces.iter()) else {
            return self.refuse(id, format!("faces that do not close into a solid ({} sides unshared)", Shape::last_count()));
        };
        if !solid.is_valid() {
            return self.refuse(id, format!("faces the kernel's checker refuses once sewn ({})", solid.complaints()));
        }
        println!(
            "  loft at block {}: {wall} faces ruled between its sections' own curves; {}; sewn within {within} mm, loosest joint {:.4} mm, in {:.1} s",
            id.raw(),
            said.join("; "),
            solid.loosest_tolerance(),
            started.elapsed().as_secs_f64()
        );
        if let Some(field) = self.graph.subtree(id).and_then(|alone| GraphField::compile_graph(self.doc, &alone, self.compile).ok()) {
            if !on.is_empty() {
                let worst = |points: &[Point3<f64>]| points.iter().map(|p| field.distance(*p).abs()).fold(0.0f64, f64::max);
                let mut between: Vec<f64> = off.iter().map(|p| field.distance(*p).abs()).collect();
                between.sort_by(f64::total_cmp);
                println!(
                    "    its rims' sheets in its own field: worst {:.5} mm at the points they were put through; between them p99 {:.5}, worst {:.5} mm",
                    worst(&on),
                    between[(between.len() - 1) * 99 / 100],
                    between[between.len() - 1]
                );
                if !ridge.is_empty() {
                    // The field's own account of itself where two parts of a section are
                    // equally near (`Lofted::section_distance`): short by twice the most a
                    // section's curve stands off its polygon, at most, and never over.
                    println!(
                        "    and on its ridges, {} points: worst {:.5} mm, where the field reads a section's depth short by up to {:.5} mm by its own account, which is {:.5} mm of reading",
                        ridge.len(),
                        worst(&ridge),
                        2.0 * loft.curve_reach,
                        2.0 * loft.curve_reach / loft.stretch
                    );
                }
            }
            if let Some(read) = self.read_in(&solid, &field) {
                println!(
                    "    read in its own field, {} points, weighed by area: mean {:.5}  p99 {:.5}  worst {:.5} mm at ({:.2}, {:.2}, {:.2})",
                    read.points, read.mean, read.p99, read.worst, read.place.x, read.place.y, read.place.z
                );
            }
        }
        Ok(solid)
    }

    /// Where a loft's field reads `d`, for `d` outward: every section grown in its own plane by
    /// `d` times what the field divides by, the corners of the section fanned round.
    ///
    /// **Right between the two end sections and wrong past them**, where the field rounds the
    /// grown end and this carries the grown side straight on by as much again and stops it
    /// flat. What asks for it is a blend, which needs it only where the other operand is
    /// within the blend's radius; a blend that reaches a loft's end finds its strip's edges
    /// are not this solid's, and is left hard by name.
    fn loft_grown(&self, id: NodeId, loft: &Lofting, d: f64) -> Result<Shape, String> {
        let by = d * loft.stretch;
        self.offsets.set(true);
        let last = loft.sections.len() - 1;
        let rows = 7usize;
        let mut faces: Vec<Shape> = Vec::new();
        let mut ends: [Vec<Shape>; 2] = [Vec::new(), Vec::new()];
        let mut read: Vec<Point3<f64>> = Vec::new();
        for span in 0..last {
            let (a, b) = (&loft.sections[span], &loft.sections[span + 1]);
            let rise = b.height - a.height;
            let lo = if span == 0 { -by / rise } else { 0.0 };
            let hi = if span + 1 == last { 1.0 + by / rise } else { 1.0 };
            let heights: Vec<f64> = (0..rows).map(|j| lo + (hi - lo) * j as f64 / (rows - 1) as f64).collect();
            let count = a.runs.len();
            let mut keep = |grid: Vec<Vec<Point3<f64>>>, faces: &mut Vec<Shape>| -> Result<(), String> {
                let Some(sheet) = sheet_through(&grid) else {
                    return Err("a grown loft's sheet could not be put through its points".into());
                };
                faces.push(sheet_face(&sheet).ok_or("the kernel would not take a grown loft's sheet")?);
                if span == 0 {
                    ends[0].push(sheet_edge(&sheet, 0).ok_or("the kernel would not take a grown loft's edge")?);
                }
                if span + 1 == last {
                    ends[1].push(sheet_edge(&sheet, rows - 1).ok_or("the kernel would not take a grown loft's edge")?);
                }
                for pair in sheet.along.knots.windows(2) {
                    if pair[1] - pair[0] > 1e-12 {
                        read.push(sheet.at(0.5 * (pair[0] + pair[1]), 0.5));
                    }
                }
                Ok(())
            };
            for r in 0..count {
                let (ra, rb) = (&a.runs[r], &b.runs[r]);
                let grid: Vec<Vec<Point3<f64>>> = columns_along(ra, rb, 5.0, 10.0)
                    .iter()
                    .map(|u| {
                        heights
                            .iter()
                            .map(|v| {
                                let (c, t) = between(ra, rb, *u, *v);
                                c - loft.inside(&t) * by
                            })
                            .collect()
                    })
                    .collect();
                keep(grid, &mut faces)?;
                // The corner after this run, fanned round from one run's way out to the next's.
                let next = (r + 1) % count;
                let (_, leaving) = between(ra, rb, 1.0, 0.5);
                let (_, arriving) = between(&a.runs[next], &b.runs[next], 0.0, 0.5);
                if leaving.norm() < 1e-12 || arriving.norm() < 1e-12 {
                    continue;
                }
                let turn = leaving.angle(&arriving);
                if turn.to_degrees() < 0.05 {
                    continue;
                }
                if leaving.cross(&arriving).dot(&loft.normal) * loft.inward < 0.0 {
                    return Err("a loft whose section has a corner turned inward, grown".into());
                }
                let steps = ((turn.to_degrees() / 10.0).ceil() as usize).max(3);
                let grid: Vec<Vec<Point3<f64>>> = (0..=steps)
                    .map(|c| {
                        let share = c as f64 / steps as f64;
                        heights
                            .iter()
                            .map(|v| {
                                let (corner, leaving) = between(ra, rb, 1.0, *v);
                                let (_, arriving) = between(&a.runs[next], &b.runs[next], 0.0, *v);
                                let (out, onward) = (-loft.inside(&leaving), -loft.inside(&arriving));
                                let angle = out.angle(&onward);
                                let way = if angle < 1e-9 { out } else { (out * ((1.0 - share) * angle).sin() + onward * (share * angle).sin()) / angle.sin() };
                                corner + way * by
                            })
                            .collect()
                    })
                    .collect();
                keep(grid, &mut faces)?;
            }
        }
        for rim in &ends {
            faces.push(Shape::profile_face(rim.iter(), 2e-3).ok_or("a grown loft's end does not close")?);
        }
        let Some((solid, _)) = self.sewn(faces.iter()) else {
            return Err(format!("a grown loft's faces do not close ({} sides unshared)", Shape::last_count()));
        };
        if !solid.is_valid() {
            return Err(format!("a grown loft the kernel's checker refuses ({})", solid.complaints()));
        }
        // The field says whether this is its level: between the sections, away from the ends.
        if let Some(field) = self.graph.subtree(id).and_then(|alone| GraphField::compile_graph(self.doc, &alone, self.compile).ok()) {
            let worst = read.iter().map(|p| (field.distance(*p) - d).abs()).fold(0.0f64, f64::max);
            if self.debug {
                println!("        a loft grown by {d} mm reads within {worst:.5} mm of {d} in its own field, halfway along");
            }
            if worst > 0.05 {
                return Err(format!("a loft grown by {d} mm that reads {worst:.3} mm from that in its own field"));
            }
        }
        Ok(solid)
    }
}

/// A cuboid with sharp edges, as a blend over it needs it: where it stands, how it is turned,
/// and half its size along each of its own axes.
struct Block {
    centre: Point3<f64>,
    turn: Rotation3<f64>,
    half: Vector3<f64>,
}

impl Block {
    /// The point that is `q` from the block's centre, along its own axes.
    fn out(&self, q: Vector3<f64>) -> Point3<f64> {
        self.centre + self.turn * q
    }
}

/// A blend's two operands where one is a block and the other a sphere the blend swallows.
struct Over {
    block: Block,
    ball: NodeId,
    centre: Point3<f64>,
    radius: f64,
    /// Whether the block is the blend's first operand, and the sphere its second.
    first: bool,
}

/// An edge along the cubic through `points`, spaced by the chords between them.
fn edge_through(points: &[Vector3<f64>]) -> Option<Shape> {
    let n = points.len();
    if n < 4 {
        return None;
    }
    let mut u = vec![0.0f64];
    for pair in points.windows(2) {
        u.push(u[u.len() - 1] + (pair[1] - pair[0]).norm());
    }
    let whole = u[n - 1];
    if !(whole > 1e-12) || u.windows(2).any(|pair| pair[1] - pair[0] <= 1e-12 * whole) {
        return None;
    }
    u.iter_mut().for_each(|x| *x /= whole);
    let spline = Spline::through(&u);
    let q = nalgebra::DMatrix::from_fn(n, 3, |i, k| points[i][k]);
    let poles = spline.collocation(&u).lu().solve(&q)?;
    let poles: Vec<DVec3> = (0..n).map(|i| dvec3(poles[(i, 0)], poles[(i, 1)], poles[(i, 2)])).collect();
    Shape::nurbs_edge(3, &poles, &vec![1.0; n], &spline.knots)
}

/// `count` points of a curve that one number runs along, evenly spaced along the curve itself,
/// its two ends among them. `None` if any of them could not be found, or it has no length.
fn evenly(at: &(impl Fn(f64) -> Option<Vector3<f64>> + Sync), from: f64, to: f64, count: usize) -> Option<Vec<Vector3<f64>>> {
    let dense = 8 * count;
    let rough: Option<Vec<Vector3<f64>>> = parallel(dense + 1, |i| at(from + (to - from) * i as f64 / dense as f64)).into_iter().collect();
    let rough = rough?;
    let mut run = vec![0.0f64];
    for pair in rough.windows(2) {
        run.push(run[run.len() - 1] + (pair[1] - pair[0]).norm());
    }
    let whole = run[dense];
    if !(whole > 1e-9) {
        return None;
    }
    let places: Vec<f64> = (0..count)
        .map(|i| {
            if i == 0 {
                return from;
            }
            if i == count - 1 {
                return to;
            }
            let want = whole * i as f64 / (count - 1) as f64;
            let j = run.partition_point(|l| *l <= want).clamp(1, dense) - 1;
            let part = (want - run[j]) / (run[j + 1] - run[j]).max(1e-300);
            from + (to - from) * (j as f64 + part.clamp(0.0, 1.0)) / dense as f64
        })
        .collect();
    parallel(count, |i| at(places[i])).into_iter().collect()
}

impl Export<'_> {
    /// How a block's own turn turns it.
    fn turn_of(&self, turn: &fieldform_scene::Turn) -> Rotation3<f64> {
        let resolve = |r: &ParamRef| self.doc.resolve(r);
        fieldform_field::turn_rotation(self.doc, self.graph, turn, &resolve)
    }

    /// The cuboid a block is, if it is one with sharp edges.
    fn block_of(&self, id: NodeId) -> Option<Block> {
        let Some(Node::Cuboid { centre, size, turn, edge }) = self.graph.node(id) else {
            return None;
        };
        if self.number(id, &edge.radius).ok()? > 0.0 {
            return None;
        }
        let (centre, half) = (self.place(id, centre).ok()?, self.triple(id, size).ok()?.abs() * 0.5);
        (half.min() > 1e-9).then(|| Block { centre, turn: self.turn_of(turn), half })
    }

    /// A union blend's operands, if one is a block with sharp edges and the other a sphere
    /// that the blend swallows: every point of the sphere nearer the block than the blend is
    /// wide. `a` and `b` are the operands' own fields.
    fn swallowed(&self, site: &BlendSite, a: &GraphField, b: &GraphField) -> Option<Over> {
        for (first, block, ball, field) in [(true, site.a, site.b, a), (false, site.b, site.a, b)] {
            let Some(found) = self.block_of(block) else { continue };
            let Some(Node::Sphere { centre, radius }) = self.graph.node(ball) else { continue };
            let (Ok(centre), Ok(radius)) = (self.place(ball, centre), self.number(ball, radius)) else { continue };
            if radius <= 1e-9 {
                continue;
            }
            let count = 4000usize;
            let golden = std::f64::consts::PI * (3.0 - 5f64.sqrt());
            let furthest = (0..count)
                .map(|i| {
                    let z = 1.0 - 2.0 * (i as f64 + 0.5) / count as f64;
                    let (r, turn) = ((1.0 - z * z).sqrt(), golden * i as f64);
                    field.distance(centre + Vector3::new(r * turn.cos(), r * turn.sin(), z) * radius)
                })
                .fold(f64::NEG_INFINITY, f64::max);
            if furthest < site.radius * (1.0 - 1e-6) {
                return Some(Over { block: found, ball, centre, radius, first });
            }
        }
        None
    }

    /// **A blend over a block that swallows the sphere it joins to it: the blend's own surface,
    /// one face to each face, edge and corner of the block it stands over.**
    ///
    /// A sphere nowhere as far from the block as the blend is wide never shows through: the
    /// blend's section does not run from one operand to the other, there is no edge on the
    /// sphere to follow a strip from, and what the part shows is one cap over the sphere that
    /// comes down to the block all round. A strip marched along a seam has nothing to march
    /// on. The block's own field says what the cap is instead.
    ///
    /// **Outside a block every point is nearest one face, one edge or one corner of it**, and
    /// its distance from the block is its distance from that. So space outside is 26 parts,
    /// and in each the blend's surface is where a formula of two plain distances is nought:
    /// one to a plane, a line or a point, and one to the sphere's centre. Every point of the
    /// surface is some point of the block's skin moved straight out from it, by a distance one
    /// number along that ray finds -- there is nothing to march and nothing to converge on.
    ///
    /// **And two such distances very often share an axis.** A plane and a point: everything
    /// turns about the line through the point square to the plane. A point and a point: about
    /// the line through both. A line and a point on it: about the line. There the surface is
    /// a surface of revolution, exactly, and it is built as one: its profile solved in the
    /// plane through the axis, a curve put through that, and the curve turned by the kernel.
    /// Only an edge of the block whose line misses the sphere's centre has no axis, and the
    /// surface over it is a sheet through points solved on a grid: along the edge by round it.
    /// A corner the sphere is centred on has a sphere over it, which is built as a sphere.
    ///
    /// A part of space is a box in the block's own axes, some of its sides at infinity. A side
    /// the axis lies in is a plane through the axis, and the surface is simply not turned past
    /// it; a side square to the axis is where the profile stops; any other side cuts the
    /// turned surface, and the kernel does that.
    ///
    /// With the faces, the worst they read in the blend's own field: at 99 points in 100 by
    /// area, and anywhere.
    fn over_block(&self, site: &BlendSite, over: &Over, other: &GraphField, blend: &GraphField) -> Result<(Vec<Shape>, f64, f64), String> {
        use std::f64::consts::{FRAC_PI_2, PI, TAU};
        let started = std::time::Instant::now();
        let (k, n) = (site.radius, site.exponent);
        let (block, h) = (&over.block, over.block.half);
        // The sphere's centre in the block's own axes, and how near it a point of the block's
        // skin has to be for the blend to stand over it.
        let c: Vector3<f64> = block.turn.inverse() * (over.centre - block.centre);
        let reach = over.radius + k;
        let top = k.powf(n);
        let far = 8.0 * (h.norm() + c.norm() + reach);
        let inf = f64::INFINITY;
        // How far out along a ray from the block's skin the blend's surface is: nought where
        // the blend does not reach the skin, `None` where the ray leaves the blend and comes
        // back into it, or never leaves -- then it is not one surface over the block.
        let height = |foot: Vector3<f64>, way: Vector3<f64>| -> Option<f64> {
            let inside = |d: f64| (k - d).max(0.0).powf(n) + (k - other.distance(block.out(foot + way * d))).max(0.0).powf(n) - top;
            if inside(0.0) <= 0.0 {
                return Some(0.0);
            }
            let steps = 24;
            let mut crossed: Option<(f64, f64)> = None;
            let mut before = 0.0;
            for i in 1..=steps {
                let d = k * i as f64 / steps as f64;
                match (crossed.is_some(), inside(d) > 0.0) {
                    (false, false) => crossed = Some((before, d)),
                    (true, true) => return None,
                    _ => {}
                }
                before = d;
            }
            let (mut lo, mut hi) = crossed?;
            for _ in 0..64 {
                let mid = 0.5 * (lo + hi);
                if inside(mid) > 0.0 { lo = mid } else { hi = mid }
            }
            Some(0.5 * (lo + hi))
        };
        let at = |foot: Vector3<f64>, way: Vector3<f64>| height(foot, way).map(|d| foot + way * d);
        // How far round an axis a part of space goes: where to start, and how far to turn
        // from there. With it, the sides that neither hold the axis nor are square to it,
        // each as which of the block's axes it is across and whether it is the upper one.
        let sector = |o: Vector3<f64>, axis: Vector3<f64>, lo: Vector3<f64>, hi: Vector3<f64>| -> Option<(Vector3<f64>, f64, Vec<(usize, bool)>)> {
            let mut holding: Vec<Vector3<f64>> = Vec::new();
            let mut cuts: Vec<(usize, bool)> = Vec::new();
            for m in 0..3 {
                for (upper, bound) in [(false, lo[m]), (true, hi[m])] {
                    if !bound.is_finite() {
                        continue;
                    }
                    if axis[m].abs() < 1e-9 && (o[m] - bound).abs() < 1e-7 {
                        holding.push(Vector3::ith(m, if upper { -1.0 } else { 1.0 }));
                    } else if axis[m].abs() < 1.0 - 1e-12 {
                        cuts.push((m, upper));
                    }
                }
            }
            let any = if axis.x.abs() < 0.9 { Vector3::x() } else { Vector3::y() };
            let (start, sweep) = match holding.as_slice() {
                [] => ((any - axis * any.dot(&axis)).normalize(), TAU),
                [inward] => (inward.cross(&axis), PI),
                [one, two] if one.dot(two).abs() < 1e-9 => (if one.cross(two).dot(&axis) > 0.0 { *one } else { *two }, FRAC_PI_2),
                _ => return None,
            };
            Some((start, sweep, cuts))
        };
        // A profile turned about its axis, and cut by whichever of `cuts` it reaches.
        let turned = |edge: &Shape, points: &[Vector3<f64>], o: Vector3<f64>, axis: Vector3<f64>, sweep: f64, cuts: &[(usize, bool)], lo: Vector3<f64>, hi: Vector3<f64>| -> Result<Vec<Shape>, String> {
            let face = edge.revolution(dir(o), dir(axis), sweep).ok_or("the kernel would not turn a profile about its axis")?;
            let reaches = |m: usize, upper: bool| {
                points.iter().any(|p| {
                    let on_axis = o + axis * (p - o).dot(&axis);
                    let spread = (p - on_axis).norm() * (1.0 - axis[m] * axis[m]).max(0.0).sqrt();
                    if upper { on_axis[m] + spread > hi[m] - 1e-6 } else { on_axis[m] - spread < lo[m] + 1e-6 }
                })
            };
            let needed: Vec<(usize, bool)> = cuts.iter().copied().filter(|(m, upper)| reaches(*m, *upper)).collect();
            if needed.is_empty() {
                return Ok(face.faces().map(Shape::from).collect());
            }
            let (mut from, mut to) = (Vector3::repeat(-far), Vector3::repeat(far));
            for (m, upper) in needed {
                if upper { to[m] = hi[m] } else { from[m] = lo[m] }
            }
            let cutter = Shape::box_from_corners(dir(from), dir(to));
            let kept = face
                .combined(&cutter, BooleanKind::Intersection, self.fuzz())
                .ok_or("the kernel would not cut a turned surface to the part of the block it is over")?;
            Ok(kept.faces().map(Shape::from).collect())
        };
        let profile = 97usize;
        let margin = 1.0f64;
        let mut faces: Vec<Shape> = Vec::new();
        let (mut over_faces, mut over_edges, mut over_corners, mut sheets, mut spheres) = (0usize, 0usize, 0usize, 0usize, 0usize);

        // Over each face: about the line through the sphere's centre square to the face.
        for i in 0..3 {
            for sign in [-1.0f64, 1.0] {
                let (j, l) = ((i + 1) % 3, (i + 2) % 3);
                let normal = Vector3::ith(i, sign);
                let lift = sign * c[i] - h[i];
                if lift.abs() >= reach {
                    continue;
                }
                let seam = (reach * reach - lift * lift).sqrt();
                let mut o = c;
                o[i] = sign * h[i];
                let nearest = (o[j].abs() - h[j]).max(0.0).hypot((o[l].abs() - h[l]).max(0.0));
                if nearest >= seam - 1e-6 {
                    continue;
                }
                let farthest = (o[j].abs() + h[j]).hypot(o[l].abs() + h[l]);
                let (mut lo, mut hi) = (-h, h);
                if sign > 0.0 {
                    (lo[i], hi[i]) = (h[i], inf);
                } else {
                    (lo[i], hi[i]) = (-inf, -h[i]);
                }
                let Some((start, sweep, cuts)) = sector(o, normal, lo, hi) else { continue };
                let (from, to) = ((nearest - margin).max(0.0), (farthest + margin).min(seam));
                let ends_on_skin = to >= seam;
                let point = |r: f64| if ends_on_skin && r >= to { Some(o + start * r) } else { at(o + start * r, normal) };
                let points = evenly(&point, from, to, profile).ok_or("a ray from a face of the block does not meet the blend's surface once")?;
                let edge = edge_through(&points).ok_or("a profile over a face of the block would not take a curve")?;
                let made = turned(&edge, &points, o, normal, sweep, &cuts, lo, hi)?;
                over_faces += made.len();
                faces.extend(made);
            }
        }

        // Over each edge: about the edge's own line where the sphere's centre is on it, and a
        // sheet where it is not.
        for l in 0..3 {
            let (i, j) = ((l + 1) % 3, (l + 2) % 3);
            for (si, sj) in [(-1.0f64, -1.0f64), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)] {
                let off = (c[i] - si * h[i]).hypot(c[j] - sj * h[j]);
                if off >= reach {
                    continue;
                }
                let half_run = (reach * reach - off * off).sqrt();
                let (w0, w1) = ((c[l] - half_run).max(-h[l]), (c[l] + half_run).min(h[l]));
                if w1 - w0 < 1e-6 {
                    continue;
                }
                let (ni, nj) = (Vector3::ith(i, si), Vector3::ith(j, sj));
                let foot = |w: f64| {
                    let mut q = Vector3::zeros();
                    (q[i], q[j], q[l]) = (si * h[i], sj * h[j], w);
                    q
                };
                // An end of the run that is not an end of the edge is where the blend comes
                // down to the edge itself: a point, for every way round it.
                let (pointed0, pointed1) = (w0 > -h[l] + 1e-9, w1 < h[l] - 1e-9);
                let on = |w: f64, way: Vector3<f64>| {
                    if (pointed0 && w <= w0) || (pointed1 && w >= w1) { Some(foot(w)) } else { at(foot(w), way) }
                };
                if off < 1e-7 {
                    let point = |w: f64| on(w, ni);
                    let points = evenly(&point, w0, w1, profile).ok_or("a ray from an edge of the block does not meet the blend's surface once")?;
                    let edge = edge_through(&points).ok_or("a profile over an edge of the block would not take a curve")?;
                    let made = turned(&edge, &points, foot(w0), ni.cross(&nj), FRAC_PI_2, &[], -h, h)?;
                    over_edges += made.len();
                    faces.extend(made);
                } else {
                    let (rows, columns) = (65usize, 17usize);
                    let w_at = |r: usize| w0 + (w1 - w0) * r as f64 / (rows - 1) as f64;
                    let found: Vec<Option<Vector3<f64>>> = parallel(rows * columns, |at_| {
                        let (r, q) = (at_ / columns, at_ % columns);
                        let turn = FRAC_PI_2 * q as f64 / (columns - 1) as f64;
                        on(w_at(r), ni * turn.cos() + nj * turn.sin())
                    });
                    let found: Option<Vec<Vector3<f64>>> = found.into_iter().collect();
                    let found = found.ok_or("a ray from an edge of the block does not meet the blend's surface once")?;
                    let grid: Vec<Vec<Point3<f64>>> = (0..rows).map(|r| (0..columns).map(|q| Point3::from(found[r * columns + q])).collect()).collect();
                    let s: Vec<f64> = (0..rows).map(|r| r as f64 / (rows - 1) as f64).collect();
                    let t: Vec<f64> = (0..columns).map(|q| q as f64 / (columns - 1) as f64).collect();
                    let sheet = Sheet::through(&grid, &s, &t).ok_or("the points over an edge of the block would not take a sheet")?;
                    faces.push(sheet_face(&sheet).ok_or("the kernel would not take the sheet over an edge of the block")?);
                    sheets += 1;
                }
            }
        }

        // Over each corner: about the line from it to the sphere's centre, and a sphere where
        // that is no line because the sphere is centred on the corner.
        for sx in [-1.0f64, 1.0] {
            for sy in [-1.0f64, 1.0] {
                for sz in [-1.0f64, 1.0] {
                    let s = Vector3::new(sx, sy, sz);
                    let corner = s.component_mul(&h);
                    let to_centre = c - corner;
                    if to_centre.norm() >= reach {
                        continue;
                    }
                    let (mut lo, mut hi) = (Vector3::repeat(-inf), Vector3::repeat(inf));
                    for m in 0..3 {
                        if s[m] > 0.0 { lo[m] = corner[m] } else { hi[m] = corner[m] }
                    }
                    if to_centre.norm() < 1e-7 {
                        let Some(d) = height(corner, s.normalize()) else {
                            return Err("a ray from a corner of the block does not meet the blend's surface once".into());
                        };
                        let same = [Vector3::x() * sx, Vector3::y() * sy, Vector3::z() * sz, Vector3::new(sx, sy, 0.0).normalize()]
                            .iter()
                            .all(|way| height(corner, *way).is_some_and(|also| (also - d).abs() < 1e-9));
                        if !same || d < 1e-9 {
                            return Err("the blend over a corner the sphere is centred on is not a sphere about it".into());
                        }
                        // A quarter of a circle from the corner's level up to its pole, turned
                        // a quarter of the way round: an eighth of a sphere.
                        let (ex, ey, ez) = (Vector3::x() * sx, Vector3::y() * sy, Vector3::z() * sz);
                        let arc: Shape = Edge::arc(dir(corner + ex * d), dir(corner + (ex + ez).normalize() * d), dir(corner + ez * d)).into();
                        let made = turned(&arc, &[], corner, ex.cross(&ey), FRAC_PI_2, &[], lo, hi)?;
                        spheres += made.len();
                        faces.extend(made);
                        continue;
                    }
                    let axis = to_centre.normalize();
                    let Some((start, sweep, cuts)) = sector(corner, axis, lo, hi) else { continue };
                    // How far from the axis the ways out of this corner lean, least and most.
                    let along = s.component_mul(&axis);
                    let up = along.map(|x| x.max(0.0)).norm();
                    let down = along.map(|x| (-x).max(0.0)).norm();
                    let mut least = (if up > 1e-12 { up } else { along.max() }).clamp(-1.0, 1.0).acos();
                    let mut most = (if down > 1e-12 { -down } else { along.min() }).clamp(-1.0, 1.0).acos();
                    if !cuts.is_empty() {
                        (least, most) = ((least - 0.02).max(0.0), (most + 0.02).min(PI));
                    }
                    for m in 0..3 {
                        if axis[m].abs() >= 1.0 - 1e-12 {
                            if along[m] > 0.0 { most = most.min(FRAC_PI_2) } else { least = least.max(FRAC_PI_2) }
                        }
                    }
                    if most - least < 1e-9 {
                        continue;
                    }
                    let point = |lean: f64| at(corner, axis * lean.cos() + start * lean.sin());
                    let points = evenly(&point, least, most, profile).ok_or("a ray from a corner of the block does not meet the blend's surface once")?;
                    let edge = edge_through(&points).ok_or("a profile over a corner of the block would not take a curve")?;
                    let made = turned(&edge, &points, corner, axis, sweep, &cuts, lo, hi)?;
                    over_corners += made.len();
                    faces.extend(made);
                }
            }
        }
        if faces.is_empty() {
            return Err("the blend stands over no part of the block".into());
        }
        // Out of the block's own axes, to where the block is.
        if block.turn.angle() > 1e-12 || block.centre.coords.norm() > 1e-12 {
            let placed: Option<Vec<Shape>> = faces.iter().map(|face| face.moved(&rows(block.turn.matrix(), &block.centre.coords))).collect();
            faces = placed.ok_or("the kernel would not place the blend's faces where the block is")?;
        }
        // The field is the referee: every face read in the blend's own.
        let (mut p99, mut worst) = (0.0f64, 0.0f64);
        for (at, face) in faces.iter().enumerate() {
            let Some(reading) = self.read_in(face, blend) else {
                return Err(format!("face {at} of the blend's surface over the block gave no points to read"));
            };
            if self.debug {
                println!(
                    "        face {at}: {}, {:.3} mm2, {} edges; read in the blend's field at {} points: p99 {:.6}, worst {:.6} mm",
                    census_words(&face.surface_census()),
                    face.area(),
                    face.edges().count(),
                    reading.points,
                    reading.p99,
                    reading.worst
                );
            }
            (p99, worst) = (p99.max(reading.p99), worst.max(reading.worst));
        }
        println!(
            "      the blend swallows the sphere, and is built over the block: {} faces -- {over_faces} turned about an axis over its faces, {over_edges} over its edges, {over_corners} over its corners, {spheres} of a sphere about a corner, {sheets} sheets where there is no axis -- in {:.2} s",
            faces.len(),
            started.elapsed().as_secs_f64()
        );
        println!("      read in the blend's own field, face by face: p99 {p99:.6}, worst {worst:.6} mm");
        if worst > 0.05 {
            return Err(format!("the blend's surface as built over the block reads {worst:.4} mm off the blend's own field"));
        }
        Ok((faces, p99, worst))
    }
}

/// A count of faces by the kind of surface each is on, in words.
fn census_words(census: &[usize; 11]) -> String {
    SURFACE_KINDS.iter().zip(census).filter(|(_, n)| **n > 0).map(|(k, n)| format!("{k} {n}")).collect::<Vec<_>>().join(", ")
}

fn main() {
    // A deep graph is a deep recursion here -- sixty-four blends nested one in the next ran off
    // the end of the main thread's stack -- so the work has a stack of its own.
    let work = std::thread::Builder::new().stack_size(1 << 30).spawn(run).expect("a thread starts");
    work.join().expect("the export finished");
}

fn run() {
    let mut paths = Vec::new();
    let (mut linear, mut angular, mut compile, mut fuzzy) = (0.02f64, 0.1f64, 1e-3f64, 0.0f64);
    let (mut strips, mut dump, mut check, mut converge, mut debug, mut seams) = (false, false, false, false, false, false);
    let mut patches = false;
    let (mut sew, mut trim_stations) = (0.3f64, 192usize);
    let mut only: Option<u64> = None;
    for arg in std::env::args().skip(1) {
        match arg.split_once('=') {
            Some(("linear", v)) => linear = v.parse().expect("`linear` is a number"),
            Some(("angular", v)) => angular = v.parse().expect("`angular` is a number"),
            Some(("compile", v)) => compile = v.parse().expect("`compile` is a number"),
            Some(("fuzzy", v)) => fuzzy = v.parse().expect("`fuzzy` is a number"),
            Some(("strips", v)) => strips = v != "0",
            Some(("dump", v)) => dump = v != "0",
            Some(("check", v)) => check = v != "0",
            Some(("converge", v)) => converge = v != "0",
            Some(("debug", v)) => debug = v != "0",
            Some(("seams", v)) => seams = v != "0",
            Some(("patches", v)) => patches = v != "0",
            Some(("sew", v)) => sew = v.parse().expect("`sew` is a number"),
            Some(("trim", v)) => trim_stations = v.parse().expect("`trim` is a count"),
            Some(("block", v)) => only = Some(v.parse().expect("`block` is a block's number")),
            _ => paths.push(arg),
        }
    }
    let [part_path, out_path] = paths.as_slice() else {
        eprintln!("usage: export_step <part.fform> <out.step> [linear=0.02] [angular=0.1] [compile=0.001] [fuzzy=0] [strips=1] [trim=192] [sew=0.3] [check=1] [debug=1] [seams=1] [patches=1] [converge=1] [dump=1] [block=<number>]");
        std::process::exit(2);
    };
    let name = Path::new(part_path).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    // One line a table can be made of, whatever happens below.
    let result = |status: &str, rest: String| println!("RESULT\t{name}\t{status}\t{rest}");

    let (doc, _archive) = match fieldform_io::open(Path::new(part_path)) {
        Ok(opened) => opened,
        Err(e) => {
            println!("the document does not open: {e}");
            result("unreadable", String::new());
            return;
        }
    };
    let Some((_, part)) = doc.parts.iter().next() else {
        result("no-part", String::new());
        return;
    };
    let started = std::time::Instant::now();

    // The graph the field is compiled from, by the same two rewrites.
    let lowered = with_infills_lowered(&doc, &part.graph).ok().flatten();
    let numbers = |r: &ParamRef| doc.resolve(r);
    let graph = with_turns_flattened(&doc, lowered.as_ref().unwrap_or(&part.graph), &numbers);

    let mut reach = 0.0f64;
    let mut kinds: BTreeMap<&'static str, usize> = BTreeMap::new();
    for (id, node) in graph.nodes() {
        *kinds.entry(kind_of(node)).or_default() += 1;
        if matches!(node, Node::Plane { .. }) {
            continue;
        }
        if let Extent::Bounded { lo, hi } = graph_extent(&doc, &graph, id) {
            for k in 0..3 {
                if lo[k].is_finite() && hi[k].is_finite() {
                    reach = reach.max(lo[k].abs()).max(hi[k].abs());
                }
            }
        }
    }
    let census = |map: &BTreeMap<&'static str, usize>| {
        map.iter().map(|(k, n)| format!("{k} {n}")).collect::<Vec<_>>().join(", ")
    };
    println!("{name}: {} blocks ({})", graph.nodes().count(), census(&kinds));
    if dump {
        // Every block as the document holds it, with the numbers its parameters resolve to
        // left for the reader to look up: what a refusal is about, before writing its rule.
        for (id, node) in graph.nodes() {
            let text = format!("{node:?}");
            println!("  [{}] {}", id.raw(), text.chars().take(1800).collect::<String>());
        }
        for body in doc.folded_bodies(&graph) {
            println!("  body: {}", body.raw());
        }
        for (id, curve) in doc.curves.iter() {
            let points = curve.tessellate(0.01);
            let (mut lo, mut hi) = (Point3::from([f64::INFINITY; 3]), Point3::from([f64::NEG_INFINITY; 3]));
            for p in &points {
                lo = lo.inf(p);
                hi = hi.sup(p);
            }
            let (from, to) = curve.ends();
            println!(
                "  curve {:?}: degree {}, {} poles, closed {}, from ({:.3}, {:.3}, {:.3}) to ({:.3}, {:.3}, {:.3}), box ({:.2}, {:.2}, {:.2})..({:.2}, {:.2}, {:.2})",
                id, curve.degree(), curve.control_points().len(), curve.is_closed(), from.x, from.y, from.z, to.x, to.y, to.z, lo.x, lo.y, lo.z, hi.x, hi.y, hi.z
            );
        }
    }

    let mut export = Export {
        doc: &doc,
        graph: &graph,
        done: HashMap::new(),
        exact: BTreeMap::new(),
        kernel: Vec::new(),
        blends: Vec::new(),
        strips,
        built: Vec::new(),
        out: out_path.clone(),
        debug,
        far: (reach * 8.0).max(1000.0),
        fuzzy,
        offsets: std::cell::Cell::new(false),
        sew,
        trim_stations,
        linear,
        angular,
        compile,
    };

    // One block alone, where one is asked for: what it is before anything is built on it.
    let bodies = match only {
        Some(raw) => graph.nodes().map(|(id, _)| id).filter(|id| id.raw() == raw).collect(),
        None => doc.folded_bodies(&graph),
    };
    let mut solids: Vec<Shape> = Vec::new();
    let mut refusals: Vec<Refusal> = Vec::new();
    for body in &bodies {
        match export.lower(*body) {
            Ok(shape) => solids.push(shape),
            Err(refusal) => refusals.push(refusal),
        }
    }
    let lowered_in = started.elapsed().as_secs_f64();
    for r in &refusals {
        println!("  refused: {} (block {}): {}", r.kind, r.node.raw(), r.why);
    }
    let refused = refusals.iter().map(|r| format!("{}: {}", r.kind, r.why)).collect::<Vec<_>>().join(" | ");
    println!("  bodies: {} lowered, {} refused, in {lowered_in:.2} s", solids.len(), refusals.len());
    println!("  the kernel's own surface for: {}", census(&export.exact));
    if solids.is_empty() {
        result("refused", format!("{}\t{}\t{refused}", bodies.len(), census(&kinds)));
        return;
    }

    // A part's field is the union of its bodies, so the file holds their union too.
    let mut whole = solids[0].share();
    let mut apart = false;
    for next in &solids[1..] {
        match whole.combined(next, BooleanKind::Union, export.fuzz()) {
            Some(joined) => whole = joined,
            None => apart = true,
        }
    }
    if let Some(tidy) = whole.unified().filter(Shape::is_valid) {
        whole = tidy;
    }
    let valid = whole.is_valid();
    let volume = whole.volume();
    let faces = whole.surface_census();
    let face_list = SURFACE_KINDS
        .iter()
        .zip(faces)
        .filter(|(_, n)| *n > 0)
        .map(|(k, n)| format!("{k} {n}"))
        .collect::<Vec<_>>()
        .join(", ");
    println!("  faces: {} ({face_list})", faces.iter().sum::<usize>());
    println!("  the kernel's checker: {}   volume {volume:.3} mm3", if valid { "valid" } else { "NOT VALID" });

    export.measure_substitutes();
    if check {
        export.check_blocks();
    }
    if converge {
        export.converge();
    }
    if let Some(held) = GraphField::compile(&doc, part, compile).ok().and_then(|field| {
        // Over the whole part's box: its bodies' boxes together.
        let mut sum = None;
        if let [body] = bodies.as_slice() {
            sum = export.volume_in(*body, &field);
        }
        sum
    }) {
        println!("  the field's volume, over a grid: {held:.1} mm3; the solid's is {:+.3}% of that", (volume / held - 1.0) * 100.0);
    }
    for m in &export.kernel {
        match (m.worst, m.p99) {
            (Some(worst), Some(p99)) => println!(
                "  substitute at block {}: {}; off its own field by p99 {p99:.4}, worst {worst:.4} mm",
                m.node.raw(),
                m.what
            ),
            _ => println!("  substitute at block {}: {}; not measured", m.node.raw(), m.what),
        }
    }

    // What goes in the file: the same solid, with no face left meeting itself along a seam.
    let mut written = whole.share();
    if !seams {
        let cut = whole.closed_faces_halved().filter(|cut| cut.is_valid() && (cut.volume() - volume).abs() <= 1e-5 * volume.abs().max(1.0));
        match cut {
            Some(cut) => {
                let (before, after) = (whole.faces().count(), cut.faces().count());
                if after != before {
                    println!("  for the file, each face that closes on itself is cut in two: {before} faces become {after}");
                }
                written = cut;
            }
            None => println!("  the faces that close on themselves could not be cut in two, and are written whole"),
        }
    }
    // **A half of a revolution as a patch of its own.** Cut in two, a fuselage's face is
    // still a piece of a surface that goes the whole way round and closes on itself, with
    // the face's own side lying on the surface's seam. One reader drew such a face with its
    // trim astray along that side where the kernel's own viewer drew it right. Asked for,
    // each such face is written on a rational B-spline patch that ends where the face does:
    // the same shape, and nothing for a reader to decide.
    if patches && !seams {
        let before = written.surface_census();
        let laid = written.revolutions_as_patches().filter(|laid| laid.is_valid() && (laid.volume() - volume).abs() <= 1e-5 * volume.abs().max(1.0));
        match laid {
            Some(laid) => {
                let after = laid.surface_census();
                if after != before {
                    println!("  for the file, each part of a turn is laid on a patch of its own: {} become {}", census_words(&before), census_words(&after));
                }
                written = laid;
            }
            None => println!("  the parts of a turn could not be laid on patches of their own, and are written as revolutions"),
        }
    }
    if let Err(e) = written.write_step(out_path) {
        // Which face the writer would not take, one at a time.
        for (at, face) in written.faces().enumerate() {
            let face: Shape = face.into();
            if face.write_step(format!("{out_path}.face.step")).is_err() {
                let census = face.surface_census();
                let kind = SURFACE_KINDS.iter().zip(census).find(|(_, n)| *n > 0).map_or("?", |(k, _)| *k);
                println!("  the writer refuses face {at}: {kind}, {:.1} mm2, {} edges", face.area(), face.edges().count());
            }
        }
        let _ = std::fs::remove_file(format!("{out_path}.face.step"));
        println!("  the STEP file was not written: {e}");
        result("unwritten", String::new());
        return;
    }
    let bytes = std::fs::metadata(out_path).map(|m| m.len()).unwrap_or(0);
    let exported_in = started.elapsed().as_secs_f64();
    println!("  wrote {out_path}, {bytes} bytes, {exported_in:.2} s from opening the document");

    // **What is judged is the file.** It is read back from the disk and that is what is put
    // to the field: not the solid as it stood before it was cut for the file and written. The
    // two are the same shape, but the one in hand shares its edges with the one that was cut,
    // and after the cut the kernel meshed a face of it past its own boundary -- a point two
    // and a half millimetres off a part whose file was right to a millionth.
    let back = Shape::read_step(out_path).ok();
    match &back {
        Some(back) => println!(
            "  read back from the file: {} faces ({}), {}, volume {:.3} mm3",
            back.faces().count(),
            census_words(&back.surface_census()),
            if back.is_valid() { "valid" } else { "NOT VALID" },
            back.volume()
        ),
        None => println!("  the file would not read back: what is read below is the solid as it stood before it was written"),
    }
    let judged = back.as_ref().unwrap_or(&whole);

    // The referee, only when the whole part came through: a part with a body left out reads
    // far from its field wherever that body was, which says nothing about what was exported.
    let mut read = String::from("\t\t\t");
    if refusals.is_empty() {
        match GraphField::compile(&doc, part, compile) {
            Ok(field) => match export.read_in(judged, &field) {
                Some(r) => {
                    println!("  the file's surface read in the field, {} points on it, weighed by area:", r.points);
                    println!(
                        "    mean {:.5}  p99 {:.5}  worst {:.5} mm at ({:.2}, {:.2}, {:.2})",
                        r.mean, r.p99, r.worst, r.place.x, r.place.y, r.place.z
                    );
                    read = format!("{}\t{:.5}\t{:.5}\t{:.5}", r.points, r.mean, r.p99, r.worst);
                }
                None => println!("  the kernel would not mesh the result"),
            },
            Err(e) => println!("  the part does not compile to a field: {e}"),
        }
    }
    let status = match (refusals.is_empty(), valid) {
        (true, true) => "exported",
        (true, false) => "exported-invalid",
        (false, _) => "partial",
    };
    let substitutes = export
        .kernel
        .iter()
        .map(|m| format!("{} [worst {}]", m.what, m.worst.map_or("?".into(), |w| format!("{w:.4}"))))
        .chain(export.built.iter().map(Built::line))
        .collect::<Vec<_>>()
        .join(" | ");
    result(
        status,
        format!(
            "{}\t{}\t{refused}\t{}\t{face_list}\t{volume:.3}\t{bytes}\t{exported_in:.2}\t{read}\t{substitutes}\t{}",
            bodies.len(),
            census(&kinds),
            faces.iter().sum::<usize>(),
            if apart { "bodies-not-joined" } else { "" },
        ),
    );
}

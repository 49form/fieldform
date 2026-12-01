// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! Sections passed through in turn along a centerline — the loft. the loft-spec design note.
//!
//! # Correspondence, not value mixing (ruled by the owner 2026-10-04, spec §13)
//!
//! A loft interpolates *boundaries*, vertex to vertex, the way a NURBS loft does. Every section
//! is resampled to one vertex count with its corners matched to the other sections' corners
//! ([`correspond`]), and the section at a station between two listed ones is the one whose
//! vertex `j` lies between their vertex `j`s — straight between them at G0, on a Hermite rail
//! through every listed position at G1. The field is the signed distance to the curve through
//! those vertices, read in the frame of the query's own station.
//!
//! **Why not mix the two sections' distance values**, which is what this leaf did first:
//! mixing two distance fields does not carry a shape from one to the other, it shrinks it where
//! the two do not overlap (the morph spec §2); the creases left by two sections' corners run
//! across the surface without meeting each other, which is the first thing anyone lofting a
//! drawn profile sees; and a smooth mix bulges past the sections it passes through. A polygon
//! whose vertices travel does none of those: a corner runs to the corner it was matched with,
//! the section is a real section the whole way, and its distance is exact in the plane, so what
//! the field is divided by is the sweep's own bound rather than one that doubled the viewport's
//! steps — measured in `fieldform-gpu/examples/loft_cost.rs` before the change and again after.
//!
//! # Read as a curve, not as the polygon of its vertices
//!
//! The vertices are what travels; the section they stand for is the curve through them. Read as
//! the polygon, the wall between two neighbouring vertices' paths is flat and turns a corner at
//! each one -- five and a half degrees on a circle resampled to sixty-four, a strip some 4 mm
//! wide the length of a 100 mm loft, and the first thing anyone lofting a drawn curve sees. So
//! each side of the polygon is read as a cubic that leaves and arrives along the curve's own
//! direction at its two vertices ([`joint_slopes`]), and a corner is left only where a section
//! was drawn with one ([`Loop::corners`], carried beside each vertex). Measured round a circle
//! of 40 lofted to one of 20 by `examples/loft_facets.rs`: the wall's facing stepped 5.5 degrees
//! at each of sixty-four vertices and steps at none; it stood 0.047 mm off the cone and stands
//! 0.0004; it faced 2.7 degrees off and faces 0.004.
//!
//! **What it does not smooth is a corner the correspondence makes.** Where one section has a
//! corner, or a straight meeting an arc, and the next has none at that vertex, the section
//! between them has a real corner there that fades along the loft; among the strips it did not
//! show, and now it is the one edge left. That is the matching of the sections and not their
//! reading -- and where two sections have as many corners as each other they are matched corner
//! to corner whatever a third has ([`by_kind`]), so that such an edge is one a section was
//! drawn with and runs to the corner it was drawn to meet.
//!
//! [`Lofted::section_distance`] has how the reading is made, and what the other ways of making
//! it that were tried cost a frame.
//!
//! **And along the path the section is read from the cubic through the centerline's walk**, as a
//! sweep's is (`crate::swept::leg_bulge`): read from the walk's legs the wall is flat along each
//! and turns a corner at every joint, a band across the loft on a bend. A ring lofted to itself
//! round a quarter turn of 40 cut ten degrees a joint stood 0.15 mm off its torus at the middle
//! of each leg and stands 0.0005. The centerline's own corners stay corners, and one built from
//! bare points is all corners, as it was.
//!
//! # The centerline
//!
//! Every section is read in the query's own station frame, relative to the spine point — the
//! sweep's arrangement, so a loft bends with its path and its sections turn with the frame. The
//! centerline is also where the correspondence is decided: corners are matched in frame
//! coordinates, where "no twist" means what a person means by it.
//!
//! # What it shares with a sweep
//!
//! Everything but the section: the spine, the rotation-minimising [`crate::SpineFrame`], the
//! slab at the ends, and the bend's own stretch.
//!
//! # A thin loft is the same interpolation, read as a band
//!
//! A loft whose sections are walls ([`LoftWallKind`]) interpolates the very same polygon and
//! asks it a different question. Round a closed loop the band is the loop's own signed distance
//! moved and folded, `|d − m| − r`, which is exactly what a thin extrude reads (`Wall::closed`),
//! so the tube between two rings is the rings' walls carried along. Along an open chain there is
//! no inside to fold, and the band is the union of its pieces: a rectangle along each segment and
//! a disc at each joint -- at the two ends too where the ends are round -- which is the centred
//! wall `Wall::open` builds, made here from vertices that travel. Each section's band is its own,
//! two offsets across its curve, and runs straight from one section to the next, so a wall can
//! thicken along the loft; what it adds to the reading's rate along the path is in the stretch.

use crate::{Normalization, ScalarField, Spine, SpineFrame};
use nalgebra::{Point2, Point3, Vector2, Vector3};

/// The most vertices a section is resampled to, and so the most segments one reading of a
/// loft walks whatever the sections were drawn with.
///
/// **A number the field depends on, so it is one number, and it was chosen by measurement**,
/// when a section was read as the polygon of its vertices: a circle resampled to `N` sits
/// inside its arc by `r(1 − cos(π/N))`, at sixty-four 0.05 mm on a 40 mm radius and 0.11 mm on
/// a 90 mm one — under the quarter millimetre the viewport draws at, and far under what the
/// sections' own tessellation at a degree of turn was costing: three hundred and sixty points,
/// walked two or four times a step. **Read as the curve through them, sixty-four vertices are
/// more than a round section needs** -- thirty-two put the same wall within 0.0003 mm of its
/// cone (`examples/loft_facets.rs`) -- and the count has not been lowered, which would move
/// every loft's vertices; it is the next thing to take if a loft's frame has to cost less. The cost is linear in the count;
/// on the owner's three-section loft (`fieldform-gpu/examples/document_cost.rs`, draft frame at
/// 720², still at 1600×900): 96 → 39.1 / 74.5 ms, **64 → 27.9 / 56.9 ms**, 48 → 23.1 / 47.7 ms.
/// Sixty-four is where the shape is still the drawn shape to the eye and the frame is a third
/// cheaper. **Since 2026-10-25 it is a ceiling**: where every section has the same corners, the
/// vertices follow the boundary's turn rather than its length ([`run_counts`]), so two squares
/// are four vertices and a curved run gets what keeps its chords within [`LOFT_SAG_MM`]. Sections
/// whose corner counts differ still spread this many, since a square lofted into a circle needs
/// its runs met by points at the same share of the way round. Corners are kept exactly whatever
/// the count, and so are the ends of long straight runs, or the fillets between them are lost
/// ([`Loop::corners`]).
pub(crate) const LOFT_SAMPLES: usize = 64;

/// The turn at a vertex that makes it a corner the correspondence keeps and matches, in degrees.
///
/// A curve tessellated at [`crate::PROFILE_TURN_DEGREES`] turns a degree or so at every joint;
/// a drawn corner turns tens. Twenty is well clear of both.
pub(crate) const CORNER_DEGREES: f64 = 20.0;

/// How a loft gets from one section to the next.
///
/// **Its own type rather than [`fieldform_scene::RampShape`]**, which spells a *law's* easing
/// along a path. This is the continuity of an interpolation *between sections*, which is a
/// different question with the same two answers' names; sharing the type would be D9 applied
/// to two things that merely sound alike. `fieldform_scene::LoftSmooth` is its half.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Smooth {
    /// Each vertex runs straight from one section to the next. Creased at every interior
    /// section, which is sometimes exactly what was wanted.
    #[default]
    Linear,
    /// Each vertex runs on a Hermite rail through every listed position, so the solid passes
    /// through each section without a crease. The rails' slopes are one-sided at the two ends.
    Hermite,
}

/// Why a loft could not be built.
#[derive(Clone, Debug, PartialEq)]
pub enum LoftError {
    /// Fewer than two sections is not an interpolation.
    TooFewSections(usize),
    /// Two sections station at the same place or out of the order they are listed in, by index.
    ///
    /// The station is the arc of the spine point nearest the section's centroid, so this is how
    /// a section dragged past its neighbour — or a spine reshaped under them — reports itself.
    /// Named by index rather than refused silently, because which two crossed is the whole of
    /// what the person needs to know.
    SectionsOutOfOrder {
        /// The index, in the block's order, of the section listed first of the two.
        earlier: usize,
        /// The index of the section listed next, which stations at or before it.
        later: usize,
    },
    /// A spine with fewer than two distinct points has nothing to station along.
    SpineHasNoLength,
    /// The sections reach further from the spine than its tightest bend is wide, so the solid
    /// would fold through itself. The sweep's own refusal, for the same reason.
    FoldsThroughItself {
        /// The spine's tightest curvature, per millimetre.
        curvature: f64,
        /// The furthest the sections, or a smooth loft's rails between them, reach from the
        /// spine, in millimetres. A thin loft's band is not in this figure, though the refusal
        /// counts it.
        reach: f64,
    },
}

impl std::fmt::Display for LoftError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LoftError::TooFewSections(n) => write!(
                f,
                "a loft needs two sections to interpolate between and has {n}"
            ),
            LoftError::SectionsOutOfOrder { earlier, later } => write!(
                f,
                "section {later} stations before section {earlier} along the centerline, so the \
                 solid would double back on itself \u{2014} reorder them, or move one along the \
                 path"
            ),
            LoftError::SpineHasNoLength => {
                write!(f, "the centerline has no length, so there is nowhere to station the sections")
            }
            LoftError::FoldsThroughItself { curvature, reach } => write!(
                f,
                "the sections reach {reach:.2} mm from the centerline and its tightest bend has \
                 a radius of {:.2} mm, so the loft would fold through itself \u{2014} shrink the \
                 sections or ease the bend",
                1.0 / curvature
            ),
        }
    }
}

impl std::error::Error for LoftError {}

/// One section, placed: where it sits along the spine and its vertices in the frame there.
#[derive(Clone, Debug)]
struct Station {
    /// Arc length along the spine, in millimetres.
    at: f64,
    /// The section resampled to [`LOFT_SAMPLES`] vertices in correspondence with every other
    /// station's — vertex `j` here runs to vertex `j` there — in the plane square to the spine
    /// at `at`, relative to the spine point, counter-clockwise.
    vertices: Vec<Point2<f64>>,
    /// Which of the vertices the section's own curve turns a corner at, in step with
    /// `vertices`: the ones the correspondence kept exactly ([`Loop::corners`]), and both ends
    /// of an open chain. The curve the section is read as bends smoothly through every other
    /// vertex and breaks at these.
    corners: Vec<bool>,
    /// Each vertex's rail slope here, per millimetre of arc: central over the neighbouring
    /// stations, one-sided at the ends. Empty for a linear loft, which has no rails.
    slopes: Vec<Vector2<f64>>,
    /// Where a thin loft's material lies across the section here, as two offsets -- outward
    /// positive round a loop, as its distance is signed; about the curve along an open chain.
    /// Nought and nought for a solid loft, which reads none.
    band: (f64, f64),
}

/// What kind of band a thin loft's sections are, which every section of one loft agrees on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoftWallKind {
    /// Round closed loops: each loop's distance moved and folded about its band.
    Loop,
    /// Along open chains, centred on the curve, its two ends cut square or rounded.
    Open {
        /// Whether the ends are rounded rather than cut square.
        round: bool,
    },
}

/// A loft whose sections are held as they were drawn, in planes that lean to its path, rather
/// than square to it: a straight path through sections that lie in parallel planes, such as a
/// swept wing's root and tip.
///
/// **A shear, and nothing else.** Slide every plane parallel to the sections along itself, in
/// proportion to how far it stands along their normal, and the leaning path stands upright with
/// every section square to it -- each still in its own plane and its own shape. That upright
/// loft is the one this file already builds. So a leaning loft is that one read at the point
/// slid back ([`Lean::upright`]) and divided by the most the slide lengthens anything
/// ([`Lean::stretch`]). Its ends are the sections' own planes, which is what lofting two parallel
/// sections means; read square to a path they lean to, each end was cut across its section at the
/// path's angle instead.
///
/// The owner, 2026-11-28, of the root and the tip section of one wing, the tip swept back: "it
/// should be able to do that". It could not: with no centerline named the path was the cubic that
/// leaves each section along its normal, which between two parallel sections set 45 degrees
/// apart is an S tighter than the sections are wide, and was refused as folding through itself.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lean {
    /// A point of the path, which the slide leaves where it is.
    pub origin: Point3<f64>,
    /// The sections' common normal, a unit vector pointing the way the path runs.
    pub normal: Vector3<f64>,
    /// How far a plane slides, along itself, for each millimetre it stands along `normal` from
    /// `origin`: the path's direction over its part along the normal, less the normal. Square
    /// to `normal`, and as long as the tangent of the lean. Nought for a turned lean.
    pub slide: Vector3<f64>,
    /// Where the two sections' planes are not parallel, how the planes between them turn from
    /// the first's to the last's ([`Turn`]); `None` for sections in parallel planes, which the
    /// slide above holds. `origin` is then the first section's middle and `normal` its plane's.
    pub turn: Option<Turn>,
}

/// How a two-section loft's in-between planes turn, where the sections' planes are not parallel:
/// a straight path from one section's middle to the other's, and at each place along it a plane
/// through it turned about one axis from the first section's plane to the last's in even steps,
/// each in-between section held in its own such plane.
///
/// **The parallel lean with its planes turning.** A point is read in the plane through it of
/// that family -- found by Newton's method on `n(s)·(p − c(s)) = 0`, whose rate in `s` is the
/// rate the planes advance at, `D` -- and carried to the upright loft by where it is in that
/// plane and how far along: `s` becomes a height, the plane's own two axes the upright section's.
/// With no turn that is the slide, exactly. Its Jacobian, in the plane's own axes, is the
/// identity across the plane and one column along its normal, `(−axis·run, −m·run, height)/D`,
/// so it stretches nothing by more than the larger root of a quadratic in those
/// ([`Lean::stretch`]), taken where `D` is least over the region read.
///
/// **Only where the planes do not cross.** Planes turning about an axis meet on a line `D = 0`,
/// at a distance from the path of how far they advance over how fast they turn, across the turn
/// on the side it turns toward. So the region read is all of space but for that side and beyond
/// either end: three planes that hold the solid with room -- one along the run, leaning as it
/// leans ([`Turn::wide`]), and one past each section ([`Turn::back`], [`Turn::front`]) -- and
/// the stretch is worked out where the planes advance least for a point of the region in its own
/// plane ([`Turn::least`]), or there is no turned hold and the loft is read square to a curved
/// path as before. A point past the region is read at the nearest point of it ([`Lean::held`])
/// as `sqrt(g² + f(q)²)`, `g` the gap: the solid lies in the region, which is convex, so every
/// way from the point to the solid passes the gap and then `f(q)` at least. It never dips, and
/// changes no faster than a distance.
///
/// Two bounds came first, measured on the owner's wing (`document_cost`, `FIELDFORM_HITS`). A box
/// on all six sides, read past as `max(g, f(q) − g)`, which falls before it rises: the fuselage
/// blended to the wing crossed its faces and shaded a ring 14.5 degrees off at the 90th
/// percentile. And a bound across the turn fixed at the first section, which the wing's sweep of
/// 283 mm over 326 of span left 414 mm out where the wing reaches 171: its stretch was 3.47,
/// where the slide's on the same wing untouched is 1.64.
///
/// The owner, 2026-11-29, of the same wing with its tip section turned about the vertical: "we
/// need to be able to loft between" them. Read square to the curved path the two sections set,
/// a 250 mm chord over 330 mm of span folded through itself and was refused.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Turn {
    /// The line the planes turn about, a unit vector lying in both sections' planes.
    pub axis: Vector3<f64>,
    /// How far the last section's plane is turned from the first's about `axis`, in radians,
    /// the way that takes the first's normal to the last's.
    pub angle: f64,
    /// From the first section's middle to the last's.
    pub run: Vector3<f64>,
    /// How long the upright loft is: the mean of how far the run advances along each end's
    /// normal.
    pub height: f64,
    /// The least the planes advance per unit along the run where a point of the region read is
    /// found, in its own plane: what the stretch is worked out at.
    pub least: f64,
    /// How far the region reaches across the turn, toward the side the planes cross on, from
    /// the straight path: `w − sweep·h` at most, `w` a point's place along `axis × normal` from
    /// the first section's middle, `h` along its normal, and `sweep` how far the run goes across
    /// for each millimetre along. The solid's furthest, grown.
    pub wide: f64,
    /// How far behind the first section's plane the region reaches, along its normal from its
    /// middle: the solid's least, grown, and so below nought.
    pub back: f64,
    /// How far past the last section the region reaches, along the first's normal: the solid's
    /// most, grown.
    pub front: f64,
}

/// Where a point stands among a turned lean's planes: how far along the run, that plane's normal
/// and its other axis square to the turn's, the point from the plane's place on the path, and
/// how fast the planes advance there.
#[derive(Clone, Copy, Debug)]
struct TurnedAt {
    s: f64,
    normal: Vector3<f64>,
    across: Vector3<f64>,
    from: Vector3<f64>,
    advance: f64,
}

/// The sine of the angle under which two sections' planes count as parallel and a path as
/// straight: a twentieth of a degree. Sections copied and moved are parallel exactly; this is for
/// the ones placed by numbers that round.
const PARALLEL: f64 = 1e-3;

/// Whether every section lies in a plane parallel to the first's, and that plane's normal.
/// `None` for a section too thin to have a plane, which is parallel to nothing.
fn common_normal(sections: &[Vec<Point3<f64>>]) -> Option<Vector3<f64>> {
    let mut normal: Option<Vector3<f64>> = None;
    for points in sections {
        let (_, n) = crate::plane_of(without_seam(points))?;
        match normal {
            None => normal = Some(n),
            Some(first) if first.cross(&n).norm() > PARALLEL => return None,
            Some(_) => {}
        }
    }
    normal
}

impl Lean {
    /// The lean of a straight `path` through `sections` that all lie in parallel planes, or
    /// `None` where there is none to hold: sections not parallel, a path that bends, a path
    /// lying in the sections' planes, or one already square to them.
    pub fn of(sections: &[Vec<Point3<f64>>], path: &[Point3<f64>]) -> Option<Self> {
        let (first, last) = (*path.first()?, *path.last()?);
        let run = last - first;
        let length = run.norm();
        if length <= 1e-9 {
            return None;
        }
        let along = run / length;
        // Straight: no point of the walk further off its chord than rounding puts one.
        if path.iter().any(|p| (p - first).cross(&along).norm() > PARALLEL * length) {
            return None;
        }
        let normal = common_normal(sections)?;
        let rise = normal.dot(&along);
        // A path within the sections' own planes has no height to slide by.
        if rise.abs() < PARALLEL {
            return None;
        }
        let normal = if rise < 0.0 { -normal } else { normal };
        let slide = along / rise.abs() - normal;
        (slide.norm() > PARALLEL).then_some(Lean { origin: first, normal, slide, turn: None })
    }

    /// The turned lean of two sections whose planes are not parallel ([`Turn`]), or `None`:
    /// not two sections, planes parallel (the slide holds those), a run lying in either plane,
    /// or planes that cross too near the loft for their turning to be read.
    pub fn turned(sections: &[Vec<Point3<f64>>]) -> Option<Self> {
        let [first, last] = sections else { return None };
        let (first, last) = (without_seam(first), without_seam(last));
        let (_, n0) = crate::plane_of(first)?;
        let (_, n1) = crate::plane_of(last)?;
        let (c0, c1) = (centroid_of(first), centroid_of(last));
        let run = c1 - c0;
        let length = run.norm();
        if length <= 1e-9 {
            return None;
        }
        let n0 = if n0.dot(&run) < 0.0 { -n0 } else { n0 };
        let n1 = if n1.dot(&run) < 0.0 { -n1 } else { n1 };
        if n0.dot(&run) < PARALLEL * length || n1.dot(&run) < PARALLEL * length {
            return None;
        }
        let cross = n0.cross(&n1);
        if cross.norm() <= PARALLEL {
            return None;
        }
        let axis = cross.normalize();
        let angle = cross.norm().atan2(n0.dot(&n1));
        // A plane turned a right angle or more has its across axis facing back along the run,
        // and the region's bound below is worked out for less.
        if angle >= 0.45 * std::f64::consts::PI {
            return None;
        }
        // The region the solid lies in, grown by a quarter of the furthest any point is from its
        // section's middle and by how far a point carried round the turn can stand off the
        // straight between its ends.
        let reach = first
            .iter()
            .map(|p| (p - c0).norm())
            .chain(last.iter().map(|p| (p - c1).norm()))
            .fold(0.0f64, f64::max);
        let grow = 0.25 * reach + reach * (1.0 - (0.5 * angle).cos()) + 1e-3;
        let across0 = axis.cross(&n0);
        let sweep = across0.dot(&run) / n0.dot(&run);
        let (mut wide, mut back, mut front) = (f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
        for p in first.iter().chain(last.iter()) {
            let (w, h) = (across0.dot(&(p - c0)), n0.dot(&(p - c0)));
            wide = wide.max(w - sweep * h);
            back = back.min(h);
            front = front.max(h);
        }
        let turned = Lean {
            origin: c0,
            normal: n0,
            slide: Vector3::zeros(),
            turn: Some(Turn {
                axis,
                angle,
                run,
                height: 0.5 * (n0.dot(&run) + n1.dot(&run)),
                least: 0.0,
                wide: wide + grow * (1.0 + sweep * sweep).sqrt(),
                back: back - grow,
                front: front + grow,
            }),
        };
        // Room to spare: planes that cross within a fifth of the run's own advance of the region
        // would stretch the reading past use.
        turned.settled(0.0, 0.2 * n0.dot(&run).min(n1.dot(&run)))
    }

    /// The same turned lean with its region grown by `by` on both bounded sides -- a thin loft's band,
    /// which puts material past the sections' own curves -- or `None` if the planes then cross
    /// inside it. A slide is returned as it is. The decision whether two sections are turned is
    /// made without it, as the derived centerline's is ([`derived_centerline_cubic`]), so the
    /// two never disagree about whether the path is straight.
    pub fn grown(self, by: f64) -> Option<Self> {
        if self.turn.is_none() || by <= 0.0 {
            return Some(self);
        }
        self.settled(by, 0.0)
    }

    /// A turned lean's region grown by `by`, and the least its planes advance over it, read in
    /// 65 planes along the run with the reach across taken a tenth again for between them. Two
    /// leasts, because a point is found in one plane and searched for through all of them:
    ///
    /// - **In its own plane**, which is what stretches the reading. A point `u` across the plane
    ///   `s` along stands at `w − sweep·h = u·(cos + sweep·sin)` and `h = s·run_h − u·sin`, so
    ///   the region holds it to `u ≤ wide / (cos + sweep·sin)` and `u ≤ (s·run_h − back) / sin`,
    ///   and the plane advances there by `n·run − α·u` at least.
    /// - **In every plane**, which keeps one plane through each point: the reach across the plane
    ///   `s` of any point of the region, `cos·(w − s·run_w) − sin·(h − s·run_h)`, is largest on
    ///   the leaning bound at one end of `h`'s range. Above nought, the search's function is
    ///   monotone.
    ///
    /// `None` unless the first is above `floor` and the second above nought, or where the leaning
    /// bound would turn to face back along the run.
    fn settled(mut self, by: f64, floor: f64) -> Option<Self> {
        let mut turn = self.turn?;
        let across0 = turn.axis.cross(&self.normal);
        let (run_w, run_h) = (across0.dot(&turn.run), self.normal.dot(&turn.run));
        let sweep = run_w / run_h;
        turn.wide += by * (1.0 + sweep * sweep).sqrt();
        turn.back -= by;
        turn.front += by;
        self.turn = Some(turn);
        let (mut least, mut anywhere) = (f64::INFINITY, f64::INFINITY);
        for i in 0..=64 {
            let s = f64::from(i) / 64.0;
            let (sin, cos) = (turn.angle * s).sin_cos();
            let advance = self.turned_axes(s).0.dot(&turn.run);
            let lean = cos + sweep * sin;
            if lean < 0.1 {
                return None;
            }
            let mut reach = turn.wide / lean;
            if sin > 1e-12 {
                reach = reach.min((s * run_h - turn.back) / sin);
            }
            least = least.min(advance - turn.angle * (1.1 * reach.max(0.0) + 1e-3));
            let across = |h: f64| cos * (turn.wide + sweep * h - s * run_w) - sin * (h - s * run_h);
            let most = across(turn.back).max(across(turn.front));
            anywhere = anywhere.min(advance - turn.angle * (1.1 * most.max(0.0) + 1e-3));
        }
        if !(least > floor) || !(anywhere > 0.0) {
            return None;
        }
        turn.least = least;
        self.turn = Some(turn);
        Some(self)
    }

    /// The normal and the across axis of a turned lean's plane `s` along the run: the first
    /// section's turned by `s` of the angle, and held at either end's past it.
    fn turned_axes(&self, s: f64) -> (Vector3<f64>, Vector3<f64>) {
        let Some(turn) = &self.turn else { return (self.normal, Vector3::zeros()) };
        let across0 = turn.axis.cross(&self.normal);
        let (sin, cos) = (turn.angle * s.clamp(0.0, 1.0)).sin_cos();
        (self.normal * cos + across0 * sin, across0 * cos - self.normal * sin)
    }

    /// Which of a turned lean's planes `p` lies on: Newton's method on how far `p` stands off
    /// the plane `s` along, from where the two end planes put it, its step taken at no less
    /// than half the least advance so that a point beyond the region still settles.
    fn turned_at(&self, p: Point3<f64>) -> TurnedAt {
        let turn = self.turn.expect("a turned lean");
        let d0 = self.normal.dot(&(p - self.origin));
        let (n1, _) = self.turned_axes(1.0);
        let d1 = n1.dot(&(p - self.origin - turn.run));
        let mut s = if (d0 - d1).abs() > 1e-12 { d0 / (d0 - d1) } else { 0.5 };
        let floor = 0.5 * turn.least.max(1e-9);
        let at = |s: f64| {
            let (normal, across) = self.turned_axes(s);
            let from = p - (self.origin + turn.run * s);
            let turning = if s > 0.0 && s < 1.0 { turn.angle * across.dot(&from) } else { 0.0 };
            TurnedAt { s, normal, across, from, advance: normal.dot(&turn.run) - turning }
        };
        for _ in 0..16 {
            let here = at(s);
            let step = here.normal.dot(&here.from) / here.advance.max(floor);
            s += step;
            if step.abs() <= 1e-13 * (1.0 + s.abs()) {
                break;
            }
        }
        at(s)
    }

    /// `p` slid back to where it stands in the upright loft. For a turned lean `p` is a point
    /// of its region ([`Lean::held`]), where one plane passes through it.
    pub fn upright(&self, p: Point3<f64>) -> Point3<f64> {
        let Some(turn) = &self.turn else {
            return p - self.slide * self.normal.dot(&(p - self.origin));
        };
        let at = self.turned_at(p);
        let across0 = turn.axis.cross(&self.normal);
        self.origin
            + turn.axis * turn.axis.dot(&at.from)
            + across0 * at.across.dot(&at.from)
            + self.normal * (turn.height * at.s)
    }

    /// A point of the upright loft, slid out to where the leaning loft has it: [`Lean::upright`]
    /// undone.
    pub fn slid(&self, q: Point3<f64>) -> Point3<f64> {
        let Some(turn) = &self.turn else {
            return q + self.slide * self.normal.dot(&(q - self.origin));
        };
        let across0 = turn.axis.cross(&self.normal);
        let s = self.normal.dot(&(q - self.origin)) / turn.height;
        let (_, across) = self.turned_axes(s);
        self.origin
            + turn.run * s
            + turn.axis * turn.axis.dot(&(q - self.origin))
            + across * across0.dot(&(q - self.origin))
    }

    /// A gradient of the upright loft's field at `q`, a point of the upright loft, as the
    /// leaning loft's is where `q` was slid from: the transpose of the slide back, or of the
    /// turned map's Jacobian. Asked at the upright point so that the shader, which has it, need
    /// not search for the plane again: its height is how far along, its across part how far
    /// across the turn. Not a unit vector.
    pub fn leant(&self, q: Point3<f64>, gradient: Vector3<f64>) -> Vector3<f64> {
        let Some(turn) = &self.turn else {
            return gradient - self.normal * self.slide.dot(&gradient);
        };
        let across0 = turn.axis.cross(&self.normal);
        let s = self.normal.dot(&(q - self.origin)) / turn.height;
        let (normal, across) = self.turned_axes(s);
        let turning = if s > 0.0 && s < 1.0 { turn.angle * across0.dot(&(q - self.origin)) } else { 0.0 };
        let advance = normal.dot(&turn.run) - turning;
        let (ga, gw, gz) = (gradient.dot(&turn.axis), gradient.dot(&across0), gradient.dot(&self.normal));
        let along = turn.height * gz - ga * turn.axis.dot(&turn.run) - gw * across.dot(&turn.run);
        turn.axis * ga + across * gw + normal * (along / advance.max(turn.least))
    }

    /// Where a point is read from and how far it was moved there: for a turned lean the nearest
    /// point of the region its planes are read in and the gap, and the point itself for a slide,
    /// which reads everywhere. A reading `f` at the point held stands for `sqrt(gap² + f²)` at
    /// the point itself ([`Turn`]).
    pub fn held(&self, p: Point3<f64>) -> (Point3<f64>, f64) {
        let Some(turn) = &self.turn else { return (p, 0.0) };
        let across0 = turn.axis.cross(&self.normal);
        let (w, h) = (across0.dot(&(p - self.origin)), self.normal.dot(&(p - self.origin)));
        let sweep = across0.dot(&turn.run) / self.normal.dot(&turn.run);
        if w - sweep * h <= turn.wide && h >= turn.back && h <= turn.front {
            return (p, 0.0);
        }
        // The region across the turn's two axes is a strip between the two ends' planes, cut by
        // the leaning bound; the nearest point of it is the nearest of its three edges'.
        let corner = |h: f64| (turn.wide + sweep * h, h);
        let ray = |h: f64| (w.min(corner(h).0), h);
        let slope = (1.0 + sweep * sweep).sqrt();
        let (dw, dh) = (sweep / slope, 1.0 / slope);
        let (w0, h0) = corner(turn.back);
        let t = ((w - w0) * dw + (h - h0) * dh).clamp(0.0, (turn.front - turn.back) * slope);
        let (wn, hn) = [ray(turn.back), ray(turn.front), (w0 + dw * t, h0 + dh * t)]
            .into_iter()
            .min_by(|a, b| (a.0 - w).hypot(a.1 - h).total_cmp(&(b.0 - w).hypot(b.1 - h)))
            .expect("three edges");
        (p + across0 * (wn - w) + self.normal * (hn - h), (wn - w).hypot(hn - h))
    }

    /// What a reading of the upright loft is divided by to stay a lower bound once it is read
    /// at a point slid back: the most the slide lengthens anything, which is the larger
    /// singular value of a shear by `k`, `(k + sqrt(k^2 + 4)) / 2`.
    ///
    /// A plain wall owes only `sqrt(1 + k^2)`, as a leaning extrude's does. A section that
    /// changes along the path, or a rim, has a slope along the normal too, and the larger figure
    /// is the one that covers every direction a reading can change in.
    ///
    /// **Turned, the same figure for the turned map**: across the plane it is the identity and
    /// along its normal the column `(a, b, c) = (−axis·run, −across·run, height)/advance`, whose
    /// larger singular value squared is `(T + sqrt(T² − 4c²))/2` with `T = 1 + a² + b² + c²` --
    /// the slide's when nothing turns -- and grows with each of the three, so it is taken at their
    /// largest: where the planes advance least, and `across·run` at its largest along the run.
    pub fn stretch(&self) -> f64 {
        let Some(turn) = &self.turn else {
            let k = self.slide.norm();
            return 0.5 * (k + (k * k + 4.0).sqrt());
        };
        let a = turn.axis.dot(&turn.run).abs() / turn.least;
        let b = (0..=32)
            .map(|i| self.turned_axes(i as f64 / 32.0).1.dot(&turn.run).abs())
            .fold(0.0f64, f64::max)
            / turn.least;
        let c = turn.height / turn.least;
        let t = 1.0 + a * a + b * b + c * c;
        (0.5 * (t + (t * t - 4.0 * c * c).max(0.0).sqrt())).sqrt()
    }
}

/// Sections passed through in turn along a centerline.
#[derive(Clone, Debug)]
pub struct Lofted {
    stations: Vec<Station>,
    /// The centerline the sections are stationed along, as a polyline in millimetres.
    pub spine: Spine,
    frame: SpineFrame,
    smooth: Smooth,
    /// `√(1 + along²) / (1 − κ·ρ)`: see [`Lofted::stretch`].
    stretch: f64,
    /// How far each section's own plane is from square to the spine at its station, in
    /// degrees -- the **tilt reading** of the loft spec §3, one per section.
    tilts: Vec<f64>,
    /// How far past the furthest vertex of any listed section a smooth rail can bulge between
    /// two stations. See [`Lofted::overshoot`].
    overshoot: f64,
    /// How far along toward folding through itself the loft is: the spine's tightest curvature
    /// times the furthest the interpolated section reaches, which is refused at one.
    bend: f64,
    /// The most any section's curve stands off the polygon of its vertices, anywhere along the
    /// loft, in millimetres: see [`Lofted::curve_reach`]. Nought for sections read as chains.
    curve_reach: f64,
    /// How the rims are cut where the side meets the first and the last section. Hard unless
    /// [`Lofted::with_rims`] says otherwise; kept apart from the build, which is shared by every
    /// reader of the same sections and does not depend on it.
    rims: crate::graph_field::Rim,
    /// What a thin loft's sections are, or `None` for a solid one.
    wall: Option<LoftWallKind>,
    /// How the loft leans, where its sections are held as drawn rather than square to its path:
    /// everything above is then the upright loft's, and a point is slid back before it is read.
    /// See [`Lean`].
    lean: Option<Lean>,
}

/// The centerline a loft builds for itself when it is given none: a cubic from the first
/// section's centroid to the last's, setting off along each one's own plane normal.
///
/// **Unless the sections all lie in parallel planes, and then it is the straight line between
/// those two centroids** (2026-11-28), each section held in its own plane along it ([`Lean`]).
/// Setting off along the normals of two parallel sections that are not in line makes an S, and
/// nobody lofting a wing's root to its swept tip means an S: they mean the straight wing, and
/// the S between sections wider than it is long folds and was refused. Sections in line are
/// joined by the same straight line either way.
///
/// **Derived at compile from the sections, and never stored.** A stored spine would be a
/// second description of where the sections are, and the two would drift the moment one was
/// edited — the rule a sweep's frame and an extrude's plane already follow. Handle lengths are
/// a third of the chord, which is the usual choice and keeps the curve inside the hull of the
/// two tangents.
///
/// The normals are oriented first-to-last, so a section drawn the other way round does not
/// send the path backwards; a normal square to the chord has nothing to say about direction
/// and the chord is used instead.
///
/// **It is a guess, and the panel says so** by drawing it dashed and offering to make it a
/// real curve. The loft spec §3 carries the ruling and the trade-off.
pub(crate) fn derived_centerline(sections: &[Vec<Point3<f64>>], samples: usize) -> Option<Vec<Point3<f64>>> {
    let [a, c0, c1, b] = derived_centerline_cubic(sections)?;
    let n = samples.max(2);
    Some(
        (0..=n)
            .map(|i| {
                let t = i as f64 / n as f64;
                let (u, t2, u2) = (1.0 - t, t * t, (1.0 - t) * (1.0 - t));
                Point3::from(
                    a.coords * (u2 * u)
                        + c0.coords * (3.0 * u2 * t)
                        + c1.coords * (3.0 * u * t2)
                        + b.coords * (t2 * t),
                )
            })
            .collect(),
    )
}

/// The derived centerline as the four control points of the cubic it is, in order -- what
/// "make it a real curve" writes into the document, so that the curve a person then drags is
/// the very path the loft was following and not a fit to it.
pub fn derived_centerline_cubic(sections: &[Vec<Point3<f64>>]) -> Option<[Point3<f64>; 4]> {
    let first = sections.first()?;
    let last = sections.last()?;
    let centroid = |points: &Vec<Point3<f64>>| centroid_of(without_seam(points));
    let (a, b) = (centroid(first), centroid(last));
    let chord = b - a;
    let span = chord.norm();
    if span <= 1e-9 {
        return None;
    }
    let along = chord / span;
    // **Straight where the sections are held in their own planes**: parallel ones, which the
    // slide holds, and two whose planes turn, where they turn evenly along the run without
    // crossing near it ([`Lean::turned`]). Only planes that turn too sharply for that, or more
    // than two sections, set off square to each.
    if common_normal(sections).is_some() || Lean::turned(sections).is_some() {
        let handle = along * (span / 3.0);
        return Some([a, a + handle, b - handle, b]);
    }
    // Each end's own plane normal, turned to point the way the path travels. A section whose
    // normal is square to the chord says nothing about direction, so the chord answers.
    let facing = |points: &Vec<Point3<f64>>| {
        crate::plane_of(points)
            .map(|(_, n)| n)
            .filter(|n| n.dot(&along).abs() > 1e-6)
            .map(|n| if n.dot(&along) < 0.0 { -n } else { n })
            .unwrap_or(along)
    };
    let handle = span / 3.0;
    Some([a, a + facing(first) * handle, b - facing(last) * handle, b])
}

/// A closed polyline without the point a closed curve's tessellation repeats at its seam --
/// `Profile::new`'s own rule, so the centroid a section is stationed by is the centroid of the
/// boundary the section is read as. A rational circle begins and ends on one control point,
/// and counting it twice pulled every such section's station a little toward that point.
/// Found in review.
fn without_seam(points: &[Point3<f64>]) -> &[Point3<f64>] {
    match (points.first(), points.last()) {
        (Some(a), Some(b)) if points.len() > 1 && (a - b).norm() <= 1e-12 => {
            &points[..points.len() - 1]
        }
        _ => points,
    }
}

fn centroid_of(points: &[Point3<f64>]) -> Point3<f64> {
    Point3::from(
        points.iter().fold(Vector3::zeros(), |sum, p| sum + p.coords) / points.len().max(1) as f64,
    )
}

/// How many even spacings a straight run has to span before its two ends are kept exactly.
///
/// One would do in principle: a chord longer than the spacing has nothing inside it to sample,
/// and it is its ends that hold the shape. It is one and a half so that a polygon of
/// [`LOFT_SAMPLES`] sides, whose every side *is* the spacing, is not decided by rounding.
const STRAIGHT_RUN_SPACINGS: f64 = 1.5;

/// The turn in radians below which a vertex lies on a straight: a line tessellated into pieces
/// has these, and a curve at a degree of turn does not.
const FLAT_TURN: f64 = 1e-6;

/// The turn in radians a span has to hold before turn is worth reading at all, which keeps a
/// straight span with rounding noise in it from being spaced by the noise.
const SOME_TURN: f64 = 1e-3;

/// A closed polygon, read by arc length.
struct Loop {
    points: Vec<Point2<f64>>,
    /// Arc length from vertex 0 to each vertex, and the whole perimeter last.
    arc: Vec<f64>,
    /// The absolute turn at each vertex, in radians.
    turns: Vec<f64>,
}

impl Loop {
    /// Counter-clockwise, with no repeated points. Orientation is normalised so that vertex
    /// `j` of every section travels the same way round, which the correspondence depends on.
    fn new(points: &[Point2<f64>]) -> Self {
        let mut kept: Vec<Point2<f64>> = Vec::with_capacity(points.len());
        for p in points {
            if kept.last().is_none_or(|q| (p - q).norm() > 1e-12) {
                kept.push(*p);
            }
        }
        if kept.len() > 1 && (kept[0] - kept[kept.len() - 1]).norm() <= 1e-12 {
            kept.pop();
        }
        let area: f64 = (0..kept.len())
            .map(|i| {
                let (a, b) = (kept[i], kept[(i + 1) % kept.len()]);
                a.x * b.y - b.x * a.y
            })
            .sum();
        if area < 0.0 {
            kept.reverse();
        }
        let mut arc = Vec::with_capacity(kept.len() + 1);
        let mut total = 0.0;
        for i in 0..kept.len() {
            arc.push(total);
            total += (kept[(i + 1) % kept.len()] - kept[i]).norm();
        }
        arc.push(total);
        let n = kept.len();
        let turns = (0..n)
            .map(|i| {
                let before = kept[i] - kept[(i + n - 1) % n];
                let after = kept[(i + 1) % n] - kept[i];
                (before.x * after.y - before.y * after.x).atan2(before.dot(&after)).abs()
            })
            .collect();
        Self { points: kept, arc, turns }
    }

    fn perimeter(&self) -> f64 {
        *self.arc.last().unwrap_or(&0.0)
    }

    /// The vertices the correspondence keeps exactly, in order: where the boundary turns by more
    /// than [`CORNER_DEGREES`], and **where a long straight run ends, however gently.**
    ///
    /// The second half is what a rounded corner needs. A 3 mm fillet on a metre of outline turns
    /// a degree a vertex, so none of its vertices is a corner by the first test, and the even
    /// spacing then stepped over it: at sixty-four points, 14 mm apart, a 90 degree arc 5 mm long
    /// came out as whatever chord the spacing happened to land on, a chamfer of a different size
    /// at each corner of the same shape, with nothing anywhere to say so. A straight run has
    /// nothing inside it to sample, so the shape is held by its two ends, and keeping those
    /// makes every fillet a run of its own that [`run_counts`] can spend on.
    fn corners(&self) -> Vec<usize> {
        let n = self.points.len();
        let limit = CORNER_DEGREES.to_radians();
        let mut kept: Vec<bool> = self.turns.iter().map(|t| *t > limit).collect();
        // Consecutive bent vertices bound a straight run, through any flat ones between them.
        let bent: Vec<usize> = (0..n).filter(|&i| self.turns[i] > FLAT_TURN).collect();
        let total = self.perimeter();
        let long = STRAIGHT_RUN_SPACINGS * total / LOFT_SAMPLES as f64;
        for w in 0..bent.len() {
            let (a, b) = (bent[w], bent[(w + 1) % bent.len()]);
            if (self.arc[b] - self.arc[a]).rem_euclid(total) > long {
                kept[a] = true;
                kept[b] = true;
            }
        }
        (0..n).filter(|&i| kept[i]).collect()
    }

    /// The turn segment `i` carries for spacing: half of each end's, since a turn sits at a
    /// vertex and the spacing reads along segments. A kept corner gives none, because it has its
    /// vertex already and is no reason to crowd the runs either side of it.
    fn segment_turn(&self, i: usize) -> f64 {
        let n = self.points.len();
        let limit = CORNER_DEGREES.to_radians();
        let soft = |t: f64| if t > limit { 0.0 } else { t };
        (soft(self.turns[i]) + soft(self.turns[(i + 1) % n])) * 0.5
    }

    /// Where the given shares of the `length` millimetres from `from` fall, as arc positions, for
    /// `shares` ascending in `0..=1`.
    ///
    /// **Length and turn count half each**, so a run or a whole boundary gets its vertices where
    /// it curves without its long sides going bare: a uniform arc reads the same either way and
    /// comes out evenly spaced, and a tight fillet between two gentle curves, which no test for a
    /// straight can find, gets half the budget's share of its turn however short it is.
    fn spaced(&self, from: f64, length: f64, shares: &[f64]) -> Vec<f64> {
        let n = self.points.len();
        let total = self.perimeter();
        if n == 0 || total <= 0.0 || length <= 0.0 {
            return shares.iter().map(|_| from).collect();
        }
        // The span cut into its pieces of segment, each with its length and the turn it holds.
        let start = from.rem_euclid(total);
        let mut i = match self.arc[..n].binary_search_by(|a| a.total_cmp(&start)) {
            Ok(i) => i,
            Err(i) => i.saturating_sub(1),
        };
        let mut pieces: Vec<(f64, f64)> = Vec::with_capacity(n + 1);
        let (mut left, mut into) = (length, start - self.arc[i]);
        while left > 1e-12 && pieces.len() <= n {
            let run = self.arc[i + 1] - self.arc[i];
            let piece = (run - into).min(left);
            pieces.push((piece, if run > 0.0 { self.segment_turn(i) * piece / run } else { 0.0 }));
            left -= piece;
            into = 0.0;
            i = (i + 1) % n;
        }
        let spanned: f64 = pieces.iter().map(|p| p.0).sum();
        let turned: f64 = pieces.iter().map(|p| p.1).sum();
        let weight = |p: &(f64, f64)| {
            p.0 / spanned.max(1e-12) + if turned > SOME_TURN { p.1 / turned } else { 0.0 }
        };
        let whole: f64 = pieces.iter().map(weight).sum();
        // One walk along the pieces, since the shares ascend.
        let (mut p, mut before, mut walked) = (0, 0.0, 0.0);
        shares
            .iter()
            .map(|share| {
                let wanted = share * whole;
                while p + 1 < pieces.len() && before + weight(&pieces[p]) < wanted {
                    before += weight(&pieces[p]);
                    walked += pieces[p].0;
                    p += 1;
                }
                let here = weight(&pieces[p]);
                let t = if here > 0.0 { ((wanted - before) / here).clamp(0.0, 1.0) } else { 0.0 };
                from + walked + pieces[p].0 * t
            })
            .collect()
    }

    /// The point `s` millimetres of arc round from vertex 0, wrapping.
    fn at(&self, s: f64) -> Point2<f64> {
        let n = self.points.len();
        let total = self.perimeter();
        if n == 0 || total <= 0.0 {
            return self.points.first().copied().unwrap_or_else(Point2::origin);
        }
        let s = s.rem_euclid(total);
        // The segment holding `s`: the last vertex whose arc is not past it.
        let i = match self.arc[..n].binary_search_by(|a| a.partial_cmp(&s).expect("finite")) {
            Ok(i) => i,
            Err(i) => i.saturating_sub(1),
        };
        let (a, b) = (self.points[i], self.points[(i + 1) % n]);
        let run = self.arc[i + 1] - self.arc[i];
        let t = if run > 0.0 { (s - self.arc[i]) / run } else { 0.0 };
        a + (b - a) * t
    }
}

/// A section resampled: its vertices, and which of them its own curve turns a corner at -- the
/// ones kept exactly, where the curve the section is read as breaks rather than bends.
#[derive(Clone, Debug)]
struct Resampled {
    points: Vec<Point2<f64>>,
    corners: Vec<bool>,
}

impl Resampled {
    /// The same section with its vertex `turn` first.
    fn turned(mut self, turn: usize) -> Self {
        let turn = turn % self.points.len().max(1);
        self.points.rotate_left(turn);
        self.corners.rotate_left(turn);
        self
    }
}

/// Every section resampled to one vertex count, vertex `j` of each in correspondence with
/// vertex `j` of the others — the whole of what makes this a loft rather than a morph.
///
/// **Corners to corners between the sections that have as many, arc length otherwise**, which
/// is the rule a NURBS loft follows. Where every section has the same number of corners,
/// corner `j` of each is matched to corner `j` of the next — the cyclic shift chosen so the
/// matched corners move least in frame coordinates, so nothing twists that was not drawn
/// twisted — and the run between two corners is sampled at the same shares of its own length
/// and turn in every section ([`Loop::spaced`]), so corners land on corners and straight runs
/// stay straight. A section with no like -- the only one with its number of corners, or with
/// none -- keeps its own corners exactly and spreads the rest of the budget round its perimeter
/// by the same measure, with its start chosen to move least against the section before it; a
/// corner then runs to whatever lies at the same share of the way round, which is what lofting
/// a square into a circle means. "Corner" here is [`Loop::corners`]' word, which takes in the
/// ends of long straight runs.
///
/// **And where only some of the sections have as many, those are matched to each other**
/// ([`by_kind`], 2026-11-27). It was all or nothing: of three profiles, two with three corners
/// and one round, all three were matched by arc, and the two with corners did not send theirs
/// to each other -- the owner's first loft of drawn profiles, each of whose three edges ran
/// from a corner to a smooth place one to three vertices from the corner it was drawn to meet.
///
/// Frame coordinates throughout: the frame is rotation-minimising, so "the same place" at two
/// stations is the place a person would point at.
fn correspond(sections: &[Vec<Point2<f64>>]) -> Vec<Resampled> {
    let loops: Vec<Loop> = sections.iter().map(|s| Loop::new(s)).collect();
    let corners: Vec<Vec<usize>> = loops.iter().map(Loop::corners).collect();
    let most = corners.iter().map(Vec::len).max().unwrap_or(0);
    // No denser than the densest section was drawn, no sparser than twice the corners, and
    // never under four -- the count a polygon needs to be walked at all.
    let drawn = loops.iter().map(|l| l.points.len()).max().unwrap_or(0);
    let samples = LOFT_SAMPLES.min(drawn).max(2 * most).max(4);
    let c = corners[0].len();
    if c > 0 && corners.iter().all(|k| k.len() == c) {
        let all: Vec<usize> = (0..loops.len()).collect();
        by_corners(&loops, &corners, &all, Vertices::AsTheyTurn(samples))
    } else {
        by_kind(&loops, &corners, samples)
    }
}

/// How many vertices sections matched corner to corner are given.
#[derive(Clone, Copy)]
enum Vertices {
    /// What each run between two corners needs for how much it turns, and no more than this
    /// many in all ([`run_counts`]): every section is matched, and the count is theirs to set.
    AsTheyTurn(usize),
    /// This many exactly, shared among the runs by their length and turn ([`run_shares`]): what
    /// sections matched beside others that are not must have, to have as many as they.
    Exactly(usize),
}

/// The sections `members` of `loops`, which have as many corners as each other, matched corner
/// to corner in the order given, each shifted to move least against the one before it.
fn by_corners(loops: &[Loop], corners: &[Vec<usize>], members: &[usize], vertices: Vertices) -> Vec<Resampled> {
    let c = corners[members[0]].len();
    // Which of each section's corners is corner 0, chained from the member before.
    let mut shifts = vec![0usize; members.len()];
    for i in 1..members.len() {
        let (k, before) = (members[i], members[i - 1]);
        let previous = |j: usize| loops[before].points[corners[before][(j + shifts[i - 1]) % c]];
        let cost = |s: usize| -> f64 {
            (0..c).map(|j| (loops[k].points[corners[k][(j + s) % c]] - previous(j)).norm_squared()).sum()
        };
        shifts[i] = (0..c).min_by(|a, b| cost(*a).total_cmp(&cost(*b))).unwrap_or(0);
    }
    // Run `j` of member `i`, as the two vertices of its own section it runs between.
    let ends = |i: usize, j: usize| {
        let own = &corners[members[i]];
        (own[(j + shifts[i]) % c], own[(j + 1 + shifts[i]) % c])
    };
    let run_length = |i: usize, j: usize| -> f64 {
        let l = &loops[members[i]];
        let (from, to) = ends(i, j);
        (l.arc[to] - l.arc[from]).rem_euclid(l.perimeter().max(1e-12)).max(if c == 1 { l.perimeter() } else { 0.0 })
    };
    // The turn inside a run: the absolute turn at every vertex strictly between its two corners.
    let run_turn = |i: usize, j: usize| -> f64 {
        let l = &loops[members[i]];
        let n = l.points.len();
        let (from, to) = ends(i, j);
        let mut at = (from + 1) % n;
        let (mut total, mut guard) = (0.0, 0);
        while at != to && guard < n {
            total += l.turns[at];
            at = (at + 1) % n;
            guard += 1;
        }
        total
    };
    let counts = match vertices {
        Vertices::AsTheyTurn(ceiling) => run_counts(members.len(), c, &run_length, &run_turn, ceiling),
        Vertices::Exactly(total) => run_shares(members.len(), c, &run_length, &run_turn, total),
    };
    (0..members.len())
        .map(|i| {
            let l = &loops[members[i]];
            let total: usize = counts.iter().sum();
            let (mut points, mut marks) = (Vec::with_capacity(total), Vec::with_capacity(total));
            for j in 0..c {
                let from = l.arc[ends(i, j).0];
                let shares: Vec<f64> = (0..counts[j]).map(|s| s as f64 / counts[j] as f64).collect();
                points.extend(l.spaced(from, run_length(i, j), &shares).into_iter().map(|s| l.at(s)));
                // Each run starts on its corner; the rest of it is the curve between two.
                marks.extend((0..counts[j]).map(|s| s == 0));
            }
            Resampled { points, corners: marks }
        })
        .collect()
}

/// The chord sag a loft's resampling is held to where its sections turn, in millimetres: what
/// [`LOFT_SAMPLES`] vertices round a 40 mm circle give, `40·(1 − cos(π/64))` = 0.048 mm.
const LOFT_SAG_MM: f64 = 0.05;

/// How many vertices each run between two corners gets, of `sections` matched corner to corner
/// with `c` corners each: **by how much it turns, not by how long it is.** A run that is straight
/// in every section needs only its corner -- the polygon through the matched corners is the drawn
/// shape exactly, so two squares are four vertices -- and a curved one needs enough that its
/// chords sit within [`LOFT_SAG_MM`] of it: an arc of turn `θ` and length `L` has radius `L/θ`,
/// and `N` chords sag `(L/θ)(1 − cos(θ/2N)) ≈ θL/(8N²)`, so `N = ⌈√(θL / 8·sag)⌉`, the most any
/// section asks. A full circle of 40 mm radius asks 63, the figure [`LOFT_SAMPLES`] was measured
/// at; a loft that asks more than the ceiling `samples` is scaled down to it, every run keeping
/// at least its corner, and one under four is made up on its longest run so the polygon can be
/// walked.
fn run_counts(
    sections: usize,
    c: usize,
    run_length: &dyn Fn(usize, usize) -> f64,
    run_turn: &dyn Fn(usize, usize) -> f64,
    samples: usize,
) -> Vec<usize> {
    let mut counts: Vec<usize> = (0..c)
        .map(|j| {
            (0..sections)
                .map(|k| (run_turn(k, j) * run_length(k, j) / (8.0 * LOFT_SAG_MM)).sqrt().ceil() as usize)
                .max()
                .unwrap_or(0)
                .max(1)
        })
        .collect();
    let wanted: usize = counts.iter().sum();
    if wanted > samples {
        // Scaled to the ceiling, each run keeping its corner, the rest to the runs least served.
        let extra: Vec<f64> = counts.iter().map(|&n| (n - 1) as f64).collect();
        let spare = samples.saturating_sub(c) as f64;
        let scale = spare / extra.iter().sum::<f64>().max(1.0);
        counts = extra.iter().map(|e| 1 + (e * scale).floor() as usize).collect();
        let mut left = samples.saturating_sub(counts.iter().sum());
        while left > 0 {
            let j = (0..c)
                .max_by(|a, b| (extra[*a] / counts[*a] as f64).total_cmp(&(extra[*b] / counts[*b] as f64)))
                .unwrap_or(0);
            counts[j] += 1;
            left -= 1;
        }
    }
    while counts.iter().sum::<usize>() < 4 {
        let longest = (0..c)
            .max_by(|a, b| {
                let len = |j: usize| (0..sections).map(|k| run_length(k, j)).fold(0.0, f64::max);
                len(*a).total_cmp(&len(*b))
            })
            .unwrap_or(0);
        counts[longest] += 1;
    }
    counts
}

/// How many vertices each run between two matched corners gets when the sections are to have
/// `total` between them: its corner, and of the rest a share by the measure a section matched
/// by arc is spread by -- its length and its turn, half each ([`Loop::spaced`]) -- taken where
/// that is largest among the sections. So a section matched to its like has its vertices about
/// where a section beside it that has no like has them, as near as whole vertices allow, and
/// the two meet vertex for vertex without one crowding where the other is sparse.
fn run_shares(
    sections: usize,
    c: usize,
    run_length: &dyn Fn(usize, usize) -> f64,
    run_turn: &dyn Fn(usize, usize) -> f64,
    total: usize,
) -> Vec<usize> {
    let measures: Vec<Vec<f64>> = (0..sections)
        .map(|k| {
            let lengths: Vec<f64> = (0..c).map(|j| run_length(k, j)).collect();
            let turns: Vec<f64> = (0..c).map(|j| run_turn(k, j)).collect();
            let (length, turn) = (lengths.iter().sum::<f64>().max(1e-12), turns.iter().sum::<f64>());
            (0..c)
                .map(|j| {
                    let by_length = lengths[j] / length;
                    if turn > SOME_TURN { 0.5 * by_length + 0.5 * turns[j] / turn } else { by_length }
                })
                .collect()
        })
        .collect();
    let weights: Vec<f64> = (0..c).map(|j| measures.iter().map(|m| m[j]).fold(0.0, f64::max)).collect();
    let whole = weights.iter().sum::<f64>().max(1e-12);
    let spare = total.saturating_sub(c) as f64;
    let wanted: Vec<f64> = weights.iter().map(|w| spare * w / whole).collect();
    let mut counts: Vec<usize> = wanted.iter().map(|w| 1 + w.floor() as usize).collect();
    // What rounding down left over, to the runs it cost most.
    let mut left = total.saturating_sub(counts.iter().sum());
    while left > 0 {
        let short = |j: usize| wanted[j] - (counts[j] - 1) as f64;
        let j = (0..c).max_by(|a, b| short(*a).total_cmp(&short(*b))).unwrap_or(0);
        counts[j] += 1;
        left -= 1;
    }
    counts
}

/// A section's vertices from a start `s0` millimetres round: its corners where they are, and
/// the rest at even shares of the perimeter from the start by [`Loop::spaced`]'s measure, all in
/// arc order from it.
fn sampled_by_arc(l: &Loop, corners: &[usize], samples: usize, s0: f64) -> Resampled {
    let total = l.perimeter().max(1e-12);
    let even = samples - corners.len();
    let shares: Vec<f64> = (0..even).map(|i| (i as f64 + 0.5) / even as f64).collect();
    let mut at: Vec<(f64, bool)> = corners
        .iter()
        .map(|&i| ((l.arc[i] - s0).rem_euclid(total), true))
        .chain(l.spaced(s0, total, &shares).into_iter().map(|s| (s - s0, false)))
        .collect();
    at.sort_by(|a, b| a.0.total_cmp(&b.0));
    Resampled {
        points: at.iter().map(|(s, _)| l.at(s0 + s)).collect(),
        corners: at.iter().map(|(_, corner)| *corner).collect(),
    }
}

/// Where the first section of a loft starts when it is matched by arc: where it crosses its own
/// `+u` axis, or the nearest vertex to it -- a start that depends on the frame and not on where
/// the curve happened to begin.
fn first_start(l: &Loop) -> f64 {
    let n = l.points.len();
    let best = (0..n)
        .max_by(|a, b| {
            let dir = |i: usize| {
                let d = l.points[i].coords;
                d.x / d.norm().max(1e-12)
            };
            dir(*a).total_cmp(&dir(*b))
        })
        .unwrap_or(0);
    l.arc[best]
}

/// The start that moves a section's vertices least from the section `before` it, out of twice
/// as many candidates as vertices.
fn nearest_start(l: &Loop, corners: &[usize], samples: usize, before: &Resampled) -> f64 {
    let total = l.perimeter();
    let candidates = 2 * samples;
    (0..candidates)
        .map(|n| total * n as f64 / candidates as f64)
        .min_by(|a, b| {
            let cost = |s0: f64| -> f64 {
                sampled_by_arc(l, corners, samples, s0)
                    .points
                    .iter()
                    .zip(&before.points)
                    .map(|(p, q)| (p - q).norm_squared())
                    .sum()
            };
            cost(*a).total_cmp(&cost(*b))
        })
        .unwrap_or(0.0)
}

/// How many vertices on `section` is to be turned for its vertices to move least from those of
/// the section `before` it.
fn least_turn(section: &Resampled, before: &Resampled) -> usize {
    let n = section.points.len();
    let cost = |turn: usize| -> f64 {
        (0..n).map(|j| (section.points[(j + turn) % n] - before.points[j % before.points.len()]).norm_squared()).sum()
    };
    (0..n).min_by(|a, b| cost(*a).total_cmp(&cost(*b))).unwrap_or(0)
}

/// [`correspond`] where the sections do not all have as many corners: **those that have as many
/// as each other are matched corner to corner, and each of the rest by arc**, with all of them
/// given the same number of vertices and each laid to move least against the section before it.
///
/// Sections are taken in the order they are listed. One that has a like later in the list is
/// laid with every such like at once, corner to corner ([`by_corners`]), and the set of them
/// turned as one against the section before the first, so that their corners stay on the same
/// vertices in all of them whatever stands between; one that has none keeps its own corners and
/// spreads the rest by [`Loop::spaced`], starting where it moves least against the section before.
fn by_kind(loops: &[Loop], corners: &[Vec<usize>], samples: usize) -> Vec<Resampled> {
    let mut laid: Vec<Option<Resampled>> = loops.iter().map(|_| None).collect();
    for k in 0..loops.len() {
        if laid[k].is_some() {
            continue;
        }
        let before = k.checked_sub(1).and_then(|b| laid[b].clone());
        let like: Vec<usize> = (k..loops.len()).filter(|m| corners[*m].len() == corners[k].len()).collect();
        if !corners[k].is_empty() && like.len() > 1 {
            let matched = by_corners(loops, corners, &like, Vertices::Exactly(samples));
            let turn = before.as_ref().map_or(0, |b| least_turn(&matched[0], b));
            for (m, section) in like.iter().zip(matched) {
                laid[*m] = Some(section.turned(turn));
            }
        } else {
            let start = match &before {
                None => first_start(&loops[k]),
                Some(b) => nearest_start(&loops[k], &corners[k], samples, b),
            };
            laid[k] = Some(sampled_by_arc(&loops[k], &corners[k], samples, start));
        }
    }
    laid.into_iter().flatten().collect()
}

/// An open polyline, read by arc length from its first point.
struct Strand {
    points: Vec<Point2<f64>>,
    /// Arc length from the first point to each point.
    arc: Vec<f64>,
    /// The absolute turn at each point, in radians; nought at the two ends, which have none.
    turns: Vec<f64>,
}

impl Strand {
    fn new(points: &[Point2<f64>]) -> Self {
        let mut kept: Vec<Point2<f64>> = Vec::with_capacity(points.len());
        for p in points {
            if kept.last().is_none_or(|q| (p - q).norm() > 1e-12) {
                kept.push(*p);
            }
        }
        let n = kept.len();
        let mut arc = Vec::with_capacity(n);
        let mut total = 0.0;
        for i in 0..n {
            if i > 0 {
                total += (kept[i] - kept[i - 1]).norm();
            }
            arc.push(total);
        }
        let turns = (0..n)
            .map(|i| {
                if i == 0 || i + 1 == n {
                    return 0.0;
                }
                let (before, after) = (kept[i] - kept[i - 1], kept[i + 1] - kept[i]);
                (before.x * after.y - before.y * after.x).atan2(before.dot(&after)).abs()
            })
            .collect();
        Self { points: kept, arc, turns }
    }

    fn length(&self) -> f64 {
        self.arc.last().copied().unwrap_or(0.0)
    }

    fn reversed(&self) -> Self {
        let mut points = self.points.clone();
        points.reverse();
        Self::new(&points)
    }

    /// The interior points the correspondence keeps exactly, by [`Loop::corners`]' rule: a
    /// turn past [`CORNER_DEGREES`], and the ends of a long straight run. The two ends are kept
    /// whatever, and are not listed.
    fn corners(&self) -> Vec<usize> {
        let n = self.points.len();
        if n < 3 {
            return Vec::new();
        }
        let limit = CORNER_DEGREES.to_radians();
        let mut kept: Vec<bool> = self.turns.iter().map(|t| *t > limit).collect();
        let mut bounds: Vec<usize> = vec![0];
        bounds.extend((1..n - 1).filter(|&i| self.turns[i] > FLAT_TURN));
        bounds.push(n - 1);
        let long = STRAIGHT_RUN_SPACINGS * self.length() / LOFT_SAMPLES as f64;
        for w in bounds.windows(2) {
            if self.arc[w[1]] - self.arc[w[0]] > long {
                kept[w[0]] = true;
                kept[w[1]] = true;
            }
        }
        (1..n - 1).filter(|&i| kept[i]).collect()
    }

    /// The point `s` millimetres along, held to the ends.
    fn at(&self, s: f64) -> Point2<f64> {
        let n = self.points.len();
        if n < 2 {
            return self.points.first().copied().unwrap_or_else(Point2::origin);
        }
        let s = s.clamp(0.0, self.length());
        let i = match self.arc.binary_search_by(|a| a.total_cmp(&s)) {
            Ok(i) => i.min(n - 2),
            Err(i) => i.saturating_sub(1).min(n - 2),
        };
        let run = self.arc[i + 1] - self.arc[i];
        let t = if run > 0.0 { (s - self.arc[i]) / run } else { 0.0 };
        self.points[i] + (self.points[i + 1] - self.points[i]) * t
    }
}

/// [`correspond`] for open chains: each turned to run the way the one before it runs, then
/// matched end to end -- **corner to corner among the chains that have as many corners as each
/// other**, each run between two of them given vertices by how much it turns as [`run_counts`]
/// gives a loop's, and at the same shares of its own length in each such chain; a chain with no
/// like keeps its own corners and spreads the rest evenly along itself. An open chain has a first
/// point, so there is no start to search for, only a direction.
///
/// **By kind, as a loop's sections are** ([`by_kind`], backlog item 166). Until 2026-12-01 the
/// rule was all or nothing: one chain with a corner more and every chain was spread by length,
/// so two that matched corner for corner were lofted with their corners sliding past each other.
/// Where every chain has as many corners nothing changes: the counts are the same ones.
fn correspond_open(sections: &[Vec<Point2<f64>>]) -> Vec<Resampled> {
    let mut strands: Vec<Strand> = Vec::with_capacity(sections.len());
    for s in sections {
        let strand = Strand::new(s);
        let flipped = strands.last().is_some_and(|before: &Strand| {
            let (b0, b1) = (before.points[0], *before.points.last().expect("two points"));
            let (a0, a1) = (strand.points[0], *strand.points.last().expect("two points"));
            (a1 - b0).norm_squared() + (a0 - b1).norm_squared()
                < (a0 - b0).norm_squared() + (a1 - b1).norm_squared()
        });
        strands.push(if flipped { strand.reversed() } else { strand });
    }
    let corners: Vec<Vec<usize>> = strands.iter().map(Strand::corners).collect();
    let most = corners.iter().map(Vec::len).max().unwrap_or(0);
    let drawn = strands.iter().map(|s| s.points.len()).max().unwrap_or(0);
    let samples = LOFT_SAMPLES.min(drawn).max(2 * most + 2).max(2);
    let c = corners[0].len();
    if corners.iter().all(|k| k.len() == c) {
        let every: Vec<usize> = (0..strands.len()).collect();
        return open_by_corners(&strands, &corners, &every, samples, false);
    }
    let mut laid: Vec<Option<Resampled>> = strands.iter().map(|_| None).collect();
    for k in 0..strands.len() {
        if laid[k].is_some() {
            continue;
        }
        let like: Vec<usize> = (k..strands.len()).filter(|m| corners[*m].len() == corners[k].len()).collect();
        if !corners[k].is_empty() && like.len() > 1 {
            // Every chain is given `samples` vertices here, so these meet the ones spread by
            // length vertex for vertex.
            for (m, section) in like.iter().zip(open_by_corners(&strands, &corners, &like, samples, true)) {
                laid[*m] = Some(section);
            }
        } else {
            laid[k] = Some(open_by_length(&strands[k], &corners[k], samples));
        }
    }
    laid.into_iter().flatten().collect()
}

/// Open chains `members`, all with as many corners, matched corner to corner: the runs between
/// their ends and corners each given vertices by how much it turns, the most any member's asks,
/// and laid at the same shares of each member's own run. `exactly` gives them `samples` vertices
/// whatever the runs ask, to meet chains laid otherwise; without it they take what the runs ask,
/// up to `samples`, which is what every chain having as many corners has always done.
fn open_by_corners(strands: &[Strand], corners: &[Vec<usize>], members: &[usize], samples: usize, exactly: bool) -> Vec<Resampled> {
    let c = corners[members[0]].len();
    // The runs between the ends and the corners, `c + 1` of them in every member.
    let breaks = |k: usize| -> Vec<usize> {
        let mut b = vec![0];
        b.extend(corners[k].iter().copied());
        b.push(strands[k].points.len() - 1);
        b
    };
    let all: Vec<Vec<usize>> = members.iter().map(|&k| breaks(k)).collect();
    let run_length = |j: usize| -> f64 {
        members
            .iter()
            .zip(&all)
            .map(|(&k, b)| strands[k].arc[b[j + 1]] - strands[k].arc[b[j]])
            .fold(0.0, f64::max)
    };
    let mut counts: Vec<usize> = (0..=c)
        .map(|j| {
            members
                .iter()
                .zip(&all)
                .map(|(&k, b)| {
                    let (a, e) = (b[j], b[j + 1]);
                    let turn: f64 = strands[k].turns[a + 1..e].iter().sum();
                    let length = strands[k].arc[e] - strands[k].arc[a];
                    (turn * length / (8.0 * LOFT_SAG_MM)).sqrt().ceil() as usize
                })
                .max()
                .unwrap_or(0)
                .max(1)
        })
        .collect();
    let budget = samples.saturating_sub(1).max(c + 1);
    while counts.iter().sum::<usize>() > budget {
        let j = (0..counts.len()).max_by_key(|&j| counts[j]).unwrap_or(0);
        if counts[j] <= 1 {
            break;
        }
        counts[j] -= 1;
    }
    if exactly {
        // What is left over goes where a vertex covers the most length.
        while counts.iter().sum::<usize>() < budget {
            let j = (0..counts.len())
                .max_by(|a, b| (run_length(*a) / counts[*a] as f64).total_cmp(&(run_length(*b) / counts[*b] as f64)))
                .unwrap_or(0);
            counts[j] += 1;
        }
    }
    members
        .iter()
        .zip(&all)
        .map(|(&k, b)| {
            let total = counts.iter().sum::<usize>() + 1;
            let (mut points, mut marks) = (Vec::with_capacity(total), Vec::with_capacity(total));
            for j in 0..=c {
                let (from, to) = (strands[k].arc[b[j]], strands[k].arc[b[j + 1]]);
                for i in 0..counts[j] {
                    points.push(strands[k].at(from + (to - from) * i as f64 / counts[j] as f64));
                    // Each run starts on a corner, or on the chain's own first point.
                    marks.push(i == 0);
                }
            }
            points.push(*strands[k].points.last().expect("two points"));
            marks.push(true);
            Resampled { points, corners: marks }
        })
        .collect()
}

/// One open chain with no like: its own corners kept, the rest of `samples` spread evenly along
/// it by length.
fn open_by_length(strand: &Strand, kept: &[usize], samples: usize) -> Resampled {
    let total = strand.length();
    let even = samples - 2 - kept.len();
    let mut at: Vec<(f64, bool)> = kept
        .iter()
        .map(|&i| (strand.arc[i], true))
        .chain((0..even).map(|i| (total * (i as f64 + 1.0) / (even as f64 + 1.0), false)))
        .collect();
    at.sort_by(|a, b| a.0.total_cmp(&b.0));
    Resampled {
        points: std::iter::once(strand.points[0])
            .chain(at.iter().map(|(s, _)| strand.at(*s)))
            .chain(std::iter::once(*strand.points.last().expect("two points")))
            .collect(),
        corners: std::iter::once(true)
            .chain(at.iter().map(|(_, corner)| *corner))
            .chain(std::iter::once(true))
            .collect(),
    }
}

/// The most a piece of a section's curve may slope off its own chord at either end.
///
/// A vertex the curve bends smoothly through turns under [`CORNER_DEGREES`] where its section
/// was drawn, so the slopes there are a few hundredths; between two sections the vertices
/// travel, and nothing says what the polygon they make turns. Held to this a piece is always a
/// graph over its chord that leans less than its own length, which is what its reading and its
/// reach are worked out for.
const SLOPE_LIMIT: f64 = 0.5;

/// The slopes of a section's curve at a vertex it bends smoothly through, off the chord that
/// arrives there and off the one that leaves: `(arrive, leave)`, each the tangent of the angle
/// the curve makes with that chord, positive to the chord's left.
///
/// The curve's direction at the vertex is that of the parabola through it and its two
/// neighbours, each chord weighted by the other's length squared: `|after|² before + |before|²
/// after`. For even chords that is the bisector, and for uneven ones it leans as a circle
/// through the three points does, which is the reading that is right for a curve sampled
/// unevenly. Where a straight meets an arc it would bend the straight, which is why the end of
/// a long straight run is kept as a corner ([`Loop::corners`]) and never comes here. Written
/// without a square root: the slope off `before` is `before × after` over `|after|² + before ·
/// after`, and off `after` the same cross over `|before|² + before · after` with its sign
/// turned. The shader's `loft_joint_slopes`.
fn joint_slopes(before: Vector2<f64>, after: Vector2<f64>) -> (f64, f64) {
    (arriving_slope(before, after), leaving_slope(before, after))
}

/// [`joint_slopes`]' first: the curve's slope off `before` where it arrives at the vertex
/// between the two chords. The shader's `loft_arriving_slope`.
fn arriving_slope(before: Vector2<f64>, after: Vector2<f64>) -> f64 {
    let cross = before.x * after.y - before.y * after.x;
    (cross / (after.norm_squared() + before.dot(&after)).max(1e-300)).clamp(-SLOPE_LIMIT, SLOPE_LIMIT)
}

/// [`joint_slopes`]' second: the curve's slope off `after` where it leaves the vertex between
/// the two chords. The shader's `loft_leaving_slope`.
fn leaving_slope(before: Vector2<f64>, after: Vector2<f64>) -> f64 {
    let cross = before.x * after.y - before.y * after.x;
    -(cross / (before.norm_squared() + before.dot(&after)).max(1e-300)).clamp(-SLOPE_LIMIT, SLOPE_LIMIT)
}

/// The slopes a piece is read with at its two ends, given the ones the curve would leave its
/// first vertex and arrive at its second on were both smooth. A corner has no neighbour to
/// share a direction with, so the piece takes there the slope that makes it a parabola from its
/// other end -- equal and opposite -- and lies along its chord where both its ends are corners,
/// which is what keeps a straight side straight.
fn piece_slopes(leave: f64, arrive: f64, from_corner: bool, to_corner: bool) -> (f64, f64) {
    match (from_corner, to_corner) {
        (false, false) => (leave, arrive),
        (true, false) => (-arrive, arrive),
        (false, true) => (leave, -leave),
        (true, true) => (0.0, 0.0),
    }
}

/// How far a piece's curve stands off its chord a share `s` along it, in chord lengths and to
/// the chord's left: the cubic `m1 h10(s) + m2 h11(s)` that leaves on slope `m1` and arrives on
/// `m2`, nought at both ends.
fn piece_height(m1: f64, m2: f64, s: f64) -> f64 {
    s * (1.0 - s) * (m1 - (m1 + m2) * s)
}

/// The slope of [`piece_height`] there.
fn piece_slope(m1: f64, m2: f64, s: f64) -> f64 {
    (1.0 - 2.0 * s) * (m1 - (m1 + m2) * s) - s * (1.0 - s) * (m1 + m2)
}

/// The most a piece whose chord is `len2` long, squared, stands off that chord, squared:
/// `4/27` is the most either of the cubic's two terms reaches.
fn piece_reach2(len2: f64, m1: f64, m2: f64) -> f64 {
    let most = 4.0 / 27.0 * (m1.abs() + m2.abs());
    most * most * len2
}

/// Where a point lands on one piece of a section's curve.
#[derive(Clone, Copy)]
struct Foot {
    /// The distance from the point to the place, squared, in millimetres.
    d2: f64,
    /// The place, as a share of the way along the piece's chord.
    s: f64,
    /// The point from the place, along the chord and to its left, in chord lengths.
    dx: f64,
    dy: f64,
    /// The piece's two slopes, for the curve's direction at the place.
    m1: f64,
    m2: f64,
    /// Whether the place is a corner of the section, which has no one direction to be left of.
    at_corner: bool,
    /// The most the piece stands off its chord, squared ([`piece_reach2`]).
    reach2: f64,
}

impl Foot {
    /// Whether the point is to the left of the curve's own direction at the place: inside,
    /// since a section runs counter-clockwise.
    fn left(&self) -> bool {
        self.dy - piece_slope(self.m1, self.m2, self.s) * self.dx > 0.0
    }
}

/// The nearest place on a piece to a point that is `along` its chord and `left` of it, in chord
/// lengths, the chord's own foot a share `s0` along it and the chord `len2` long, squared --
/// between the chord `before` it and the chord `after` it, which give it its slopes. The
/// shader's `loft_piece_foot`, line for line.
///
/// **One Newton step from the chord's own foot, and the nearer of the two.** In the chord's
/// coordinates the piece is the graph of a cubic, so the squared distance to it along the chord
/// has a first and a second derivative in closed form, and from the foot of the perpendicular
/// to the chord -- which is the curve's own foot wherever the point is on the curve -- one step
/// lands within the square of how far off that was. Held to the piece's two ends, so a point
/// past either is read against the vertex there, where the next piece takes over at the same
/// distance; and where the second derivative gives out, on the far side of the piece's centre of
/// curvature, the step goes the whole way to the end it points at. Whichever of the two places
/// is nearer is kept, so a step that went astray is never worse than the chord's foot, and
/// every reading is the distance to a point of the curve -- continuous, and the least of them
/// over a section's pieces never less than the distance to the section.
#[allow(clippy::too_many_arguments)]
fn piece_foot(
    along: f64,
    left: f64,
    s0: f64,
    len2: f64,
    before: Vector2<f64>,
    ab: Vector2<f64>,
    after: Vector2<f64>,
    from_corner: bool,
    to_corner: bool,
) -> Foot {
    let (m1, m2) = piece_slopes(leaving_slope(before, ab), arriving_slope(ab, after), from_corner, to_corner);
    let sum = m1 + m2;
    let lean = m1 - sum * s0;
    let (dx0, dy0) = (along - s0, left - s0 * (1.0 - s0) * lean);
    let slope = (1.0 - 2.0 * s0) * lean - s0 * (1.0 - s0) * sum;
    let bend = 6.0 * sum * s0 - 4.0 * m1 - 2.0 * m2;
    let s1 = (s0 + (dx0 + dy0 * slope) / (1.0 + slope * slope - dy0 * bend).max(1e-6)).clamp(0.0, 1.0);
    let (dx1, dy1) = (along - s1, left - piece_height(m1, m2, s1));
    let (r0, r1) = (dx0 * dx0 + dy0 * dy0, dx1 * dx1 + dy1 * dy1);
    let (s, dx, dy, r) = if r1 <= r0 { (s1, dx1, dy1, r1) } else { (s0, dx0, dy0, r0) };
    Foot {
        d2: r * len2,
        s,
        dx,
        dy,
        m1,
        m2,
        at_corner: (s <= 0.0 && from_corner) || (s >= 1.0 && to_corner),
        reach2: piece_reach2(len2, m1, m2),
    }
}

/// The distance from `q` to the chord from `a` to `b`, squared. The shader's
/// `loft_chord_distance2`.
fn chord_distance2(q: Point2<f64>, a: Point2<f64>, b: Point2<f64>) -> f64 {
    let ab = b - a;
    let len2 = ab.norm_squared();
    let s = if len2 > 0.0 { ((q - a).dot(&ab) / len2).clamp(0.0, 1.0) } else { 0.0 };
    (q - (a + ab * s)).norm_squared()
}

/// [`piece_foot`] for the piece between the second and third of four vertices in a row, each
/// with whether the section's curve turns a corner at it. The shader's `loft_window_foot`.
fn window_foot(q: Point2<f64>, four: &[(Point2<f64>, bool)]) -> Foot {
    let (a, b) = (four[1].0, four[2].0);
    let ab = b - a;
    let len2 = ab.norm_squared();
    let w = q - a;
    if len2 <= 1e-20 {
        // Two vertices in one place: a piece with no chord is a point, with no direction.
        return Foot { d2: w.norm_squared(), s: 0.0, dx: 0.0, dy: 0.0, m1: 0.0, m2: 0.0, at_corner: true, reach2: 0.0 };
    }
    let along = w.dot(&ab) / len2;
    let left = (ab.x * w.y - ab.y * w.x) / len2;
    piece_foot(along, left, along.clamp(0.0, 1.0), len2, a - four[0].0, ab, four[3].0 - b, four[1].1, four[2].1)
}

/// Vertex `j` of the section at `t` through span `i` of `stations`: on the straight run between
/// its two listed positions, or on the Hermite rail through them with the slopes the stations
/// hold.
fn rail_vertex(stations: &[Station], smooth: Smooth, i: usize, t: f64, j: usize) -> Point2<f64> {
    let (a, b) = (stations[i].vertices[j], stations[i + 1].vertices[j]);
    match smooth {
        Smooth::Linear => a + (b - a) * t,
        Smooth::Hermite => {
            let h = stations[i + 1].at - stations[i].at;
            let (m0, m1) = (stations[i].slopes[j], stations[i + 1].slopes[j]);
            let (t2, t3) = (t * t, t * t * t);
            let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
            let h10 = t3 - 2.0 * t2 + t;
            let h01 = -2.0 * t3 + 3.0 * t2;
            let h11 = t3 - t2;
            Point2::from(a.coords * h00 + m0 * (h10 * h) + b.coords * h01 + m1 * (h11 * h))
        }
    }
}

/// The section at `t` through span `i`, as its curve stands off its vertices' polygon: the most
/// any piece does, in millimetres, and each piece's curve off its chord a third and two thirds
/// of the way along it, as vectors in the section's plane.
fn curve_off_the_chords(stations: &[Station], smooth: Smooth, i: usize, t: f64, open: bool) -> (f64, Vec<Vector2<f64>>) {
    let n = stations[i].vertices.len();
    // An open chain's two ends are corners whatever was marked: there is nothing beyond them to
    // share a direction with.
    let corner = |j: usize| stations[i].corners[j] || stations[i + 1].corners[j] || (open && (j == 0 || j + 1 == n));
    let at: Vec<Point2<f64>> = (0..n).map(|j| rail_vertex(stations, smooth, i, t, j)).collect();
    let mut most = 0.0f64;
    let mut off = Vec::with_capacity(2 * n);
    // A loop has a piece a vertex; an open chain one fewer, none closing it.
    for j in 0..if open { n.saturating_sub(1) } else { n } {
        let (before, a, b, next) = (at[(j + n - 1) % n], at[j], at[(j + 1) % n], at[(j + 2) % n]);
        let ab = b - a;
        let leave = joint_slopes(a - before, ab).1;
        let arrive = joint_slopes(ab, next - b).0;
        let (m1, m2) = piece_slopes(leave, arrive, corner(j), corner((j + 1) % n));
        most = most.max(piece_reach2(ab.norm_squared(), m1, m2).sqrt());
        let across = Vector2::new(-ab.y, ab.x);
        off.push(across * piece_height(m1, m2, 1.0 / 3.0));
        off.push(across * piece_height(m1, m2, 2.0 / 3.0));
    }
    (most, off)
}

/// What reading a loft's sections as curves adds to its two bounds: how far the curve stands
/// outside the polygon of its vertices at most, in millimetres, and how fast that standing-off
/// moves along the path at most, in millimetres a millimetre of arc.
///
/// **Sampled, nine sections a span, and the one part of the loft's bound that is.** A piece's
/// reach is in closed form at any one section ([`piece_reach2`]); what is sampled is where
/// between two listed sections it is largest, and how fast it changes there, which for sections
/// that keep their shape is nothing and for a square lofted into a circle is a twentieth of a
/// millimetre over the whole span.
fn curves_off_their_polygons(stations: &[Station], smooth: Smooth, open: bool) -> (f64, f64) {
    let (mut most, mut fastest) = (0.0f64, 0.0f64);
    for i in 0..stations.len().saturating_sub(1) {
        let h = stations[i + 1].at - stations[i].at;
        for step in 0..=8 {
            most = most.max(curve_off_the_chords(stations, smooth, i, step as f64 / 8.0, open).0);
        }
        if h > 0.0 {
            let d = 1.0 / 64.0;
            for step in 0..8 {
                let t = (step as f64 + 0.5) / 8.0;
                let before = curve_off_the_chords(stations, smooth, i, t - d, open).1;
                let after = curve_off_the_chords(stations, smooth, i, t + d, open).1;
                for (a, b) in before.iter().zip(&after) {
                    fastest = fastest.max((b - a).norm() / (2.0 * d * h));
                }
            }
        }
    }
    (most, fastest)
}

impl Lofted {
    /// A loft, or the reason there cannot be one.
    ///
    /// `sections` are the world-space polylines in the order the block lists them; `seed` is
    /// the direction the first section's own `+u` axis should point, as the sweep's is.
    #[cfg(test)]
    pub(crate) fn new(
        sections: &[Vec<Point3<f64>>],
        spine: Spine,
        seed: Vector3<f64>,
        smooth: Smooth,
    ) -> Result<Self, LoftError> {
        Self::walled(sections, spine, seed, smooth, None)
    }

    /// A loft whose sections are walls, each with its band, or a solid one for `None`. Open
    /// chains are read as chains: oriented to run the same way, and matched end to end.
    pub(crate) fn walled(
        sections: &[Vec<Point3<f64>>],
        spine: Spine,
        seed: Vector3<f64>,
        smooth: Smooth,
        wall: Option<(&[(f64, f64)], LoftWallKind)>,
    ) -> Result<Self, LoftError> {
        let open = matches!(wall, Some((_, LoftWallKind::Open { .. })));
        if sections.len() < 2 {
            return Err(LoftError::TooFewSections(sections.len()));
        }
        if spine.length() <= 0.0 {
            return Err(LoftError::SpineHasNoLength);
        }
        let frame = SpineFrame::along(&spine, seed).ok_or(LoftError::SpineHasNoLength)?;

        // **Each section stations where the spine passes nearest its centroid**, and is then
        // read in the plane square to the spine there. A section whose own plane is tilted from
        // that one is read as its projection; how far it is tilted is a reading the panel
        // shows, never a tolerance.
        let mut ats: Vec<f64> = Vec::with_capacity(sections.len());
        let mut flats: Vec<Vec<Point2<f64>>> = Vec::with_capacity(sections.len());
        let mut tilts: Vec<f64> = Vec::with_capacity(sections.len());
        for points in sections {
            let points = if open { points.as_slice() } else { without_seam(points) };
            if points.len() < if open { 2 } else { 3 } {
                return Err(LoftError::TooFewSections(0));
            }
            let near = spine.nearest(centroid_of(points)).ok_or(LoftError::SpineHasNoLength)?;
            let (tangent, normal) = frame.at(&spine, near.arc);
            let binormal = tangent.cross(&normal);
            flats.push(
                points
                    .iter()
                    .map(|p| {
                        let d = p - near.point;
                        Point2::new(d.dot(&normal), d.dot(&binormal))
                    })
                    .collect(),
            );
            ats.push(near.arc);
            // The angle between the section's own plane normal and the path, either way round:
            // nought is square, and a section drawn flat across a tilted path reads its tilt.
            // A section too thin to have a plane reads as square, which is what its
            // projection is.
            tilts.push(
                crate::plane_of(points)
                    .map(|(_, n)| n.dot(&tangent).abs().clamp(0.0, 1.0).acos().to_degrees())
                    .unwrap_or(0.0),
            );
        }

        // Strictly increasing, in the order the block lists them. A section that stations
        // before its predecessor is a solid that doubles back, and which two crossed is what
        // the message says.
        for i in 1..ats.len() {
            if ats[i] <= ats[i - 1] {
                return Err(LoftError::SectionsOutOfOrder { earlier: i - 1, later: i });
            }
        }

        let resampled = if open { correspond_open(&flats) } else { correspond(&flats) };
        let mut stations: Vec<Station> = ats
            .iter()
            .zip(resampled)
            .enumerate()
            .map(|(k, (at, section))| Station {
                at: *at,
                vertices: section.points,
                corners: section.corners,
                slopes: Vec::new(),
                band: wall.and_then(|(bands, _)| bands.get(k).copied()).unwrap_or((0.0, 0.0)),
            })
            .collect();
        if smooth == Smooth::Hermite {
            let last = stations.len() - 1;
            for k in 0..=last {
                let (lo, hi) = if k == 0 { (0, 1) } else if k == last { (last - 1, last) } else { (k - 1, k + 1) };
                let h = stations[hi].at - stations[lo].at;
                let slopes: Vec<Vector2<f64>> = (0..stations[k].vertices.len())
                    .map(|j| {
                        let d = stations[hi].vertices[j] - stations[lo].vertices[j];
                        if h > 0.0 { d / h } else { Vector2::zeros() }
                    })
                    .collect();
                stations[k].slopes = slopes;
            }
        }

        // **The tube the solid lies inside, rails included.** A listed vertex is where it is;
        // a smooth rail between two stations lies inside the hull of its Bézier points, so the
        // furthest the surface can get from the spine is the furthest of those -- exact for a
        // linear loft and a bound for a smooth one, and what the extent and the fold test read.
        let reach = stations
            .iter()
            .flat_map(|s| s.vertices.iter().map(|v| v.coords.norm()))
            .fold(0.0f64, f64::max);
        let mut hull = reach;
        let mut along: f64 = 0.0;
        for i in 0..stations.len() - 1 {
            let h = stations[i + 1].at - stations[i].at;
            for j in 0..stations[i].vertices.len() {
                let (a, b) = (stations[i].vertices[j], stations[i + 1].vertices[j]);
                match smooth {
                    Smooth::Linear => along = along.max((b - a).norm() / h),
                    Smooth::Hermite => {
                        let (b1, b2) = (
                            a + stations[i].slopes[j] * (h / 3.0),
                            b - stations[i + 1].slopes[j] * (h / 3.0),
                        );
                        hull = hull.max(b1.coords.norm()).max(b2.coords.norm());
                        // The rail's speed is bounded by its hodograph's control points.
                        along = along
                            .max(3.0 * (b1 - a).norm() / h)
                            .max(3.0 * (b2 - b1).norm() / h)
                            .max(3.0 * (b - b2).norm() / h);
                    }
                }
            }
        }
        // **A section is read as the curve through its vertices, which stands outside their
        // polygon** by up to a twentieth of a millimetre where it is round, and moves along the
        // path as the vertices do and a little of its own besides. The tube and the rate both
        // take it, so the extent, the fold test and the divisor are the curve's. An open chain
        // is read as its curve too since 2026-12-01 (backlog item 166), its two ends corners.
        // **And the path it is read from is the cubic through the centerline's walk**, which
        // stands off the legs every bound here is taken against ([`crate::swept::walk_bulge`]):
        // nought for a centerline built from points, whose every joint is a corner.
        hull += crate::swept::walk_bulge(&spine, frame.tangents());
        let (off, moving) = curves_off_their_polygons(&stations, smooth, open);
        // A quarter over what was sampled, since the reading leans on it between samples.
        let curve_reach = 1.25 * off;
        hull += curve_reach;
        along += moving;
        let overshoot = (hull - reach).max(0.0);
        // **A band reaches past its curve, and moves along the path at a rate of its own.** Round
        // a loop only the outward offset puts material further out; along an open chain either
        // side does. Each offset runs straight between two stations, and a reading of
        // `|d − m| − r` changes with them at most as fast as the faster of the two moves, which
        // adds to what the vertices' travel already costs.
        let outer = stations
            .iter()
            .map(|s| if open { s.band.0.abs().max(s.band.1.abs()) } else { s.band.1.max(0.0) })
            .fold(0.0f64, f64::max);
        let mut band_rate: f64 = 0.0;
        for w in stations.windows(2) {
            let h = w[1].at - w[0].at;
            let moved = (w[1].band.0 - w[0].band.0).abs().max((w[1].band.1 - w[0].band.1).abs());
            if h > 0.0 {
                band_rate = band_rate.max(moved / h);
            }
        }
        let along = along + band_rate;
        let curvature = crate::max_curvature(spine.points());
        let product = curvature * (hull + outer);
        if product >= 1.0 {
            return Err(LoftError::FoldsThroughItself { curvature, reach: hull });
        }
        // **The sweep's bound, for the landing a sweep under a law makes.** In the plane the
        // reading is a true distance to the section, rate one; along the path the section's
        // vertices move at most `along` millimetres per millimetre of arc, and a distance to a
        // thing whose every point moves that fast changes that fast. Landed on its own plane,
        // the reading owes the polyline what [`crate::swept::LandingBend`] reads within each
        // leg -- the planes' turn, the frame's lean off the leg and its twist -- where the
        // first landing owed the bend at the joints. No grid is sampled and nothing is
        // estimated.
        //
        // **Where a leg's own bend is tighter than the section reaches, the divisor it always
        // had stands**, for the reason a sweep's does: inside such a corner the short leg's
        // planes cross within the section, and no divisor bounds a reading there.
        let stretch = crate::swept::LandingBend::of(spine.points(), &frame)
            .stretch(along, hull + outer)
            .unwrap_or((1.0 + along * along).sqrt() / (1.0 - product));
        Ok(Self {
            stations,
            spine,
            frame,
            smooth,
            stretch,
            tilts,
            overshoot,
            bend: product,
            curve_reach,
            rims: crate::graph_field::Rim::default(),
            wall: wall.map(|(_, kind)| kind),
            lean: None,
        })
    }

    /// What a thin loft's sections are, or `None` for a solid loft.
    pub fn wall(&self) -> Option<LoftWallKind> {
        self.wall
    }

    /// Section `k`'s band: the two offsets across its curve its material lies between. Nought
    /// and nought for a solid loft.
    pub fn band(&self, k: usize) -> (f64, f64) {
        self.stations[k].band
    }

    /// The band at `t` through span `i`, as its middle and its half-width: straight between the
    /// two listed ones whatever the smoothness, which is what the stretch is bounded for.
    fn band_at(&self, i: usize, t: f64) -> (f64, f64) {
        let (a, b) = (self.stations[i].band, self.stations[i + 1].band);
        let lo = a.0 + (b.0 - a.0) * t;
        let hi = a.1 + (b.1 - a.1) * t;
        (0.5 * (lo + hi), 0.5 * (hi - lo))
    }

    /// The same loft with its rims cut as told. A copy, because the build it starts from is the
    /// one every reader of these sections shares (`build_loft`'s memo), and rims are the block's.
    pub fn with_rims(&self, rims: crate::graph_field::Rim) -> Self {
        Lofted { rims, ..self.clone() }
    }

    /// The same loft read leaning: one built upright, from sections and a path slid back
    /// ([`Lean::upright`]), and read at each point slid back the same way. Its bound takes what
    /// the slide can lengthen, so it is asked once, of the upright build.
    pub fn leaning(&self, lean: Lean) -> Self {
        Lofted { lean: Some(lean), stretch: self.stretch * lean.stretch(), ..self.clone() }
    }

    /// How the loft leans, or `None` for one read square to its path. Every polyline and number
    /// this hands out -- the path, the frame, the sections, the stations -- is the upright
    /// loft's, and a reader that takes them reads at the point slid back, as the shader does.
    pub fn lean(&self) -> Option<Lean> {
        self.lean
    }

    /// The centerline where it was drawn or derived, in world millimetres: [`Lofted::spine`]
    /// itself for a loft read square to its path, and slid out to where it leans for one that
    /// leans. What a reader draws. The shader is handed `spine`, the upright one, and slides its
    /// point back to it.
    pub fn path_as_drawn(&self) -> Vec<Point3<f64>> {
        match &self.lean {
            Some(lean) => self.spine.points().iter().map(|p| lean.slid(*p)).collect(),
            None => self.spine.points().to_vec(),
        }
    }

    /// How deep the material goes in the first and the last section, the shallower of the two --
    /// what a rim at either end is held to (the round chamfer spec §4). `Footprint::depth`, the
    /// sampled inradius, of each end's own polygon.
    pub fn end_depth(&self) -> f64 {
        // A wall's depth is half its own thickness, at either end, whatever its curve encloses.
        if self.wall.is_some() {
            let half = |k: usize| 0.5 * (self.stations[k].band.1 - self.stations[k].band.0);
            return half(0).min(half(self.stations.len() - 1));
        }
        let depth = |k: usize| {
            crate::Profile::new(self.stations[k].vertices.clone())
                .map(|p| crate::Footprint::Closed(p).depth())
                .unwrap_or(0.0)
        };
        depth(0).min(depth(self.stations.len() - 1))
    }

    /// What the reading is divided by to stay a lower bound.
    pub fn stretch(&self) -> f64 {
        self.stretch
    }

    /// Where each section sits along the spine, in millimetres of arc.
    pub fn stations(&self) -> Vec<f64> {
        self.stations.iter().map(|s| s.at).collect()
    }

    /// How far outside every listed section the surface can lie, in the plane.
    ///
    /// **Nought for G0 and not for G1.** A vertex running straight between two stations is
    /// never further out than at one of them. A smooth rail through a small section, two large
    /// ones and a small one overshoots the large pair -- the ordinary bottle -- and the extent
    /// grows by this, or the per-tile cull would clip the bulge. Found in review on the value-
    /// mixing loft and kept across the change to rails, which bulge the same way: radii 10, 30,
    /// 30, 10 over 10, 100 and 10 mm reach 34.55 mm. Bounded by the rails' Bézier hulls.
    pub fn overshoot(&self) -> f64 {
        self.overshoot
    }

    /// How far toward folding through itself the loft is, as a share of the refusal: the
    /// spine's tightest curvature times the furthest the interpolated section reaches from it.
    /// Nought is straight; one is refused. The bend's part of [`Lofted::stretch`] is
    /// `1 / (1 - bend_share)`.
    pub fn bend_share(&self) -> f64 {
        self.bend
    }

    /// How many sections it passes through.
    pub fn section_count(&self) -> usize {
        self.stations.len()
    }

    /// How far each section's own plane is from square to the path at its station, in degrees
    /// and in the order the sections are listed. A reading the panel shows, never a tolerance:
    /// the section is read as its projection whatever the angle.
    pub fn tilts(&self) -> &[f64] {
        &self.tilts
    }

    /// Where section `k` sits, in millimetres of arc along the spine.
    pub fn station(&self, k: usize) -> f64 {
        self.stations[k].at
    }

    /// Section `k` as the leaf reads it: projected square to the spine at its own station,
    /// relative to the spine point there, and resampled into correspondence with the others.
    /// What the shader is handed, so that it walks the very vertices the field walks.
    pub fn section_points(&self, k: usize) -> &[Point2<f64>] {
        &self.stations[k].vertices
    }

    /// The most any section's curve stands off the polygon of its vertices, anywhere along the
    /// loft, in millimetres -- what a reading takes off a chord's distance to say how near the
    /// curve on it can be, and what the shader is handed for the same ([`Lofted::section_distance`]).
    /// Nought where every side is straight.
    pub fn curve_reach(&self) -> f64 {
        self.curve_reach
    }

    /// Which of section `k`'s vertices its own curve turns a corner at, in the vertices' order.
    pub fn section_corners(&self, k: usize) -> &[bool] {
        &self.stations[k].corners
    }

    /// Section `k` as the shader is handed it: each vertex in `x` and `y`, and in `z` one where
    /// the section's curve turns a corner there and nought where it bends through -- so that
    /// the shader breaks the curve where the field does. One packing for every caller that
    /// uploads a loft, as a wall's `packed` is.
    pub fn section_packed(&self, k: usize) -> Vec<Point3<f64>> {
        let station = &self.stations[k];
        station
            .vertices
            .iter()
            .zip(&station.corners)
            .map(|(q, corner)| Point3::new(q.x, q.y, if *corner { 1.0 } else { 0.0 }))
            .collect()
    }

    /// Each vertex's rail slope at section `k`, per millimetre of arc, in the vertices' order
    /// -- what the shader is handed beside the section at G1, so a vertex on a rail is two
    /// points and two slopes read rather than four points and two stations computed. Empty
    /// for a linear loft, which has no rails.
    pub fn section_slopes(&self, k: usize) -> &[Vector2<f64>] {
        &self.stations[k].slopes
    }

    /// The rotation-minimising normal at each sample of the spine, in order, computed on the
    /// very polyline the shader is handed as the spine.
    pub fn frame_normals(&self) -> &[Vector3<f64>] {
        self.frame.normals()
    }

    /// The frame as the shader is handed it, laid out as a sweep's is
    /// (`crate::graph_field::sweep_frame`) so that the one landing reads both: the normal at
    /// each sample; three entries a sweep's lean, twist and flush landing fill, of which a loft
    /// sends only what its walk's cubic stands off a leg at most; a plane a sample, which only
    /// a flush sweep reads; and one entry a leg saying which of its two joints are the
    /// centerline's own corners, where the cubic the sections are read from leaves along the
    /// leg itself.
    pub fn frame_packed(&self) -> Vec<Point3<f64>> {
        let n = self.spine.points().len();
        let mark = |i: usize| if self.spine.is_corner(i) { 1.0 } else { 0.0 };
        let bulge = crate::swept::walk_bulge(&self.spine, self.frame.tangents());
        self.frame
            .normals()
            .iter()
            .map(|normal| Point3::from(*normal))
            .chain([Point3::new(0.0, -1.0, 1e30), Point3::new(0.0, 0.0, bulge), Point3::new(1.0, 1e30, 1e30)])
            .chain(std::iter::repeat_n(Point3::origin(), n))
            .chain((0..n).map(|i| Point3::new(mark(i), mark((i + 1).min(n - 1)), 0.0)))
            .collect()
    }

    /// The least area the section has between two listed ones, as a share of the smaller of
    /// the two — the **neck reading** of the loft spec §6, as §13 reads it.
    ///
    /// **A reading, not a refusal and not a knob.** A section whose vertices travel keeps its
    /// area where a mix of distances lost it, so this no longer fires for two sections apart;
    /// what it reports now is a correspondence that crosses itself on the way -- a section
    /// twisted against its neighbour further than its corners can be matched -- whose polygon
    /// pinches to a bow tie between them. Under a half the panel says so in a sentence.
    pub fn neck(&self) -> Option<(usize, f64)> {
        // An open chain encloses nothing, so it has no area to pinch.
        if matches!(self.wall, Some(LoftWallKind::Open { .. })) {
            return None;
        }
        let mut worst: Option<(usize, f64)> = None;
        for i in 0..self.stations.len().saturating_sub(1) {
            let ends = self.area(i, 0.0).min(self.area(i, 1.0));
            if ends <= 0.0 {
                continue;
            }
            let least = (1..8).map(|s| self.area(i, s as f64 / 8.0)).fold(f64::INFINITY, f64::min);
            let share = least / ends;
            if worst.is_none_or(|(_, w)| share < w) {
                worst = Some((i, share));
            }
        }
        worst
    }

    /// The area the section at `t` through span `i` encloses, by the shoelace -- signed, so a
    /// polygon that crosses itself counts its two lobes against each other, which is what a
    /// neck is.
    fn area(&self, i: usize, t: f64) -> f64 {
        let n = self.stations[i].vertices.len();
        let mut twice = 0.0;
        let mut a = self.vertex(i, t, n - 1);
        for j in 0..n {
            let b = self.vertex(i, t, j);
            twice += a.x * b.y - b.x * a.y;
            a = b;
        }
        0.5 * twice
    }

    /// Which span an arc falls in, and how far along it: `(i, t)` with `t` in `[0, 1]`.
    ///
    /// Clamped at both ends, so past the last section the interpolation holds that section —
    /// the slab is what cuts the solid, not this.
    fn span_at(&self, arc: f64) -> (usize, f64) {
        let last = self.stations.len() - 1;
        if arc <= self.stations[0].at {
            return (0, 0.0);
        }
        if arc >= self.stations[last].at {
            return (last - 1, 1.0);
        }
        let i = self
            .stations
            .windows(2)
            .position(|w| arc >= w[0].at && arc <= w[1].at)
            .unwrap_or(last - 1);
        let (a, b) = (self.stations[i].at, self.stations[i + 1].at);
        let h = b - a;
        (i, if h > 0.0 { (arc - a) / h } else { 0.0 })
    }

    /// Vertex `j` of the section at `t` through span `i`: on the straight run between its two
    /// listed positions, or on the Hermite rail through them with the slopes the stations hold.
    fn vertex(&self, i: usize, t: f64, j: usize) -> Point2<f64> {
        rail_vertex(&self.stations, self.smooth, i, t, j)
    }

    /// The signed distance from `q` to the section at `t` through span `i`, **read as the curve
    /// through its vertices and not as their polygon**: each side of the polygon a cubic that
    /// leaves and arrives along the curve's own direction at its two vertices ([`joint_slopes`],
    /// [`piece_foot`]). The shader's `loft_section_distance` is this, line for line.
    ///
    /// **The walk is the polygon's own, and the curve is read after it.** Over vertices made on
    /// the way rather than stored, the walk takes each chord's distance and the crossing parity,
    /// as it always did, and keeps which chord was nearest and the second least distance. Then
    /// the six vertices about that chord are made again, and its piece and the one either side
    /// of it read as curves. Other ways were built and timed first, four of them here and all
    /// of them in `fieldform-gpu/examples/loft_cost.rs`: every piece read as a curve cost a
    /// frame half as much again; reading only the pieces that could be the nearest cost as
    /// much, since on a graphics card a branch one point of a group takes is paid for by all of
    /// them; a walk that carried the six vertices with it, to save making them twice, cost a
    /// third more; and one that carried seven numbers, to know the nearest chord beyond the
    /// three exactly, a fifth more. What the walk carries is what costs, so it carries three
    /// numbers.
    ///
    /// **What the three cannot answer for is bounded where the walk can say what it is.** A
    /// piece further round is no nearer than its chord less the most any curve of this loft
    /// stands off its polygon ([`Lofted::curve_reach`]). Where the second least chord is none of
    /// the three -- it is nearer than both chords beside the nearest -- it is the nearest chord
    /// outside them, and the reading is the lesser of the three pieces' own distance and that
    /// bound: the curve's beside the surface, the bound where two parts of a section are equally
    /// near, short by twice that reach at most and never over. **Where the second least is one
    /// of the three there is nothing to bound by, and the reading is the three pieces' own.**
    /// That is over, by twice the reach at most, only where a far part of the section is as near
    /// as the nearest chord *and* the chord beside it, all three to within that reach: spots a
    /// tenth of a millimetre across on the lines where two parts of a section are equally near.
    ///
    /// **Where no side of any section is curved the polygon is the curve**, the reach is nought,
    /// and the reading is the walk's alone.
    ///
    /// **The sign is the polygon's crossing parity wherever the two agree, and the curve's own
    /// side where they may not.** The curve and the polygon part only in the slivers between a
    /// chord and its piece, and a point in one is no further from the curve than the piece
    /// stands off its chord; so past the furthest the pieces read do, parity -- `Profile`'s own
    /// half-open rule, which no rounding of a foot can turn -- is the curve's answer too. Nearer
    /// than that, the point is inside where it is to the left of the curve's direction at its
    /// foot, a section running counter-clockwise; and at a corner, which has no one direction,
    /// parity again, since nothing that lands on a corner is in a sliver.
    fn section_distance(&self, i: usize, t: f64, q: Point2<f64>) -> f64 {
        let n = self.stations[i].vertices.len();
        // Chord `j` runs from vertex `j - 1` to vertex `j`; distances are squared.
        let (mut least, mut second, mut nearest) = (f64::INFINITY, f64::INFINITY, 0usize);
        let mut crossed = false;
        let mut a = self.vertex(i, t, n - 1);
        for j in 0..n {
            let b = self.vertex(i, t, j);
            let d2 = chord_distance2(q, a, b);
            if d2 < least {
                second = least;
                least = d2;
                nearest = j;
            } else {
                second = second.min(d2);
            }
            if (a.y > q.y) != (b.y > q.y) {
                let x = a.x + (q.y - a.y) / (b.y - a.y) * (b.x - a.x);
                if q.x < x {
                    crossed = !crossed;
                }
            }
            a = b;
        }
        if self.curve_reach <= 0.0 {
            return if crossed { -least.sqrt() } else { least.sqrt() };
        }
        // The six vertices about the nearest chord, which runs from the third to the fourth,
        // each with whether the curve turns a corner there; and its piece and the one either
        // side of it, as curves.
        let marked = |j: usize| {
            let j = j % n;
            (self.vertex(i, t, j), self.stations[i].corners[j] || self.stations[i + 1].corners[j])
        };
        let about = [
            marked(nearest + 2 * n - 3),
            marked(nearest + 2 * n - 2),
            marked(nearest + n - 1),
            marked(nearest),
            marked(nearest + 1),
            marked(nearest + 2),
        ];
        let mut foot = window_foot(q, &about[1..5]);
        let mut reach2 = foot.reach2;
        for beside in [&about[0..4], &about[2..6]] {
            let other = window_foot(q, beside);
            reach2 = reach2.max(other.reach2);
            if other.d2 < foot.d2 {
                foot = other;
            }
        }
        // The second least chord, where it is none of those three: nearer than both chords
        // beside the nearest, by more than their own rounding.
        let beside2 = chord_distance2(q, about[1].0, about[2].0).min(chord_distance2(q, about[3].0, about[4].0));
        let beyond = if second < beside2 * (1.0 - 1e-4) { (second.sqrt() - self.curve_reach).max(0.0) } else { f64::INFINITY };
        let d = foot.d2.sqrt().min(beyond);
        let inside = if foot.d2 > reach2 || foot.at_corner { crossed } else { foot.left() };
        if inside { -d } else { d }
    }

    /// The distance from `q` to a centred band of half-width `r` along the open chain at `t`
    /// through span `i`, **read about the curve through the chain's vertices and not its
    /// polygon** (backlog item 166), as a loop's section is ([`Self::section_distance`]): the walk
    /// finds the nearest chord and the second least, and that chord's piece and the one either
    /// side of it are read as curves ([`window_foot`]), each leaving and arriving on the curve's
    /// own slope, its corners and its two ends kept as corners. A far piece is bounded by its
    /// chord less [`Lofted::curve_reach`], as a loop's is. The band is that distance less `r`,
    /// and **cut square at an end across the curve's own direction there** when the end piece
    /// is the nearest -- never against a plane through the far end of a chain that bends back
    /// on itself. The shader's `loft_open_distance` is this, line for line.
    ///
    /// Read from its chords, as it was until then, the sheet was flat between two neighbouring
    /// vertices' paths and turned a corner at each: a strip a vertex. A chain whose every vertex
    /// is a corner has no reach and is read so still ([`Self::open_chord_distance`]).
    fn open_distance(&self, i: usize, t: f64, q: Point2<f64>, r: f64, round: bool) -> f64 {
        let n = self.stations[i].vertices.len();
        if self.curve_reach <= 0.0 || n < 2 {
            return self.open_chord_distance(i, t, q, r, round);
        }
        // Chord `j` runs from vertex `j - 1` to vertex `j`, for `j` from one; squared.
        let (mut least, mut second, mut nearest) = (f64::INFINITY, f64::INFINITY, 1usize);
        let mut a = self.vertex(i, t, 0);
        for j in 1..n {
            let b = self.vertex(i, t, j);
            let d2 = chord_distance2(q, a, b);
            if d2 < least {
                second = least;
                least = d2;
                nearest = j;
            } else {
                second = second.min(d2);
            }
            a = b;
        }
        // The six vertices about the nearest chord, which runs from the third to the fourth; one
        // past an end is that end again, and an end is a corner.
        let marked = |j: isize| {
            let at = j.clamp(0, n as isize - 1) as usize;
            let corner = at == 0 || at + 1 == n || self.stations[i].corners[at] || self.stations[i + 1].corners[at];
            (self.vertex(i, t, at), corner)
        };
        let k = nearest as isize;
        let about = [marked(k - 3), marked(k - 2), marked(k - 1), marked(k), marked(k + 1), marked(k + 2)];
        let mut foot = window_foot(q, &about[1..5]);
        let mut piece = nearest;
        let mut beside2 = f64::INFINITY;
        if nearest >= 2 {
            let behind = window_foot(q, &about[0..4]);
            beside2 = beside2.min(chord_distance2(q, about[1].0, about[2].0));
            if behind.d2 < foot.d2 {
                foot = behind;
                piece = nearest - 1;
            }
        }
        if nearest + 1 < n {
            let onward = window_foot(q, &about[2..6]);
            beside2 = beside2.min(chord_distance2(q, about[3].0, about[4].0));
            if onward.d2 < foot.d2 {
                foot = onward;
                piece = nearest + 1;
            }
        }
        let beyond = if second < beside2 * (1.0 - 1e-4) { (second.sqrt() - self.curve_reach).max(0.0) } else { f64::INFINITY };
        let mut reading = foot.d2.sqrt().min(beyond) - r;
        if !round {
            // The end piece's own direction at its end, outward: `(1, slope)` in its chord's
            // coordinates, the slope the piece leaves or arrives on.
            let cap = |from: Point2<f64>, to: Point2<f64>, slope: f64, outward: f64| {
                let ab = to - from;
                let len = ab.norm();
                if len <= 1e-12 {
                    return f64::NEG_INFINITY;
                }
                let along = ab / len;
                let dir = (along + Vector2::new(-along.y, along.x) * slope).normalize() * outward;
                let end = if outward > 0.0 { to } else { from };
                (q - end).dot(&dir)
            };
            if piece == 1 {
                reading = reading.max(cap(self.vertex(i, t, 0), self.vertex(i, t, 1), foot.m1, -1.0));
            }
            if piece + 1 == n {
                reading = reading.max(cap(self.vertex(i, t, n - 2), self.vertex(i, t, n - 1), foot.m2, 1.0));
            }
        }
        reading
    }

    /// [`Self::open_distance`] read from the chain's chords: the union of a rectangle along each
    /// segment and a disc at each joint, and at the two ends when they are round. **Exact
    /// outside, a bound inside**: the least of the pieces' own distances is the distance to their
    /// union out of it, and within it says no more than how deep the deepest piece is.
    fn open_chord_distance(&self, i: usize, t: f64, q: Point2<f64>, r: f64, round: bool) -> f64 {
        let n = self.stations[i].vertices.len();
        let mut a = self.vertex(i, t, 0);
        let mut best = if round { (q - a).norm() - r } else { f64::INFINITY };
        for j in 1..n {
            let b = self.vertex(i, t, j);
            let ab = b - a;
            let length = ab.norm();
            if length > 0.0 {
                let dir = ab / length;
                let d = q - a;
                let u = (d.dot(&dir) - 0.5 * length).abs() - 0.5 * length;
                let v = (dir.x * d.y - dir.y * d.x).abs() - r;
                best = best.min(Vector2::new(u.max(0.0), v.max(0.0)).norm() + u.max(v).min(0.0));
            }
            if j + 1 < n || round {
                best = best.min((q - b).norm() - r);
            }
            a = b;
        }
        best
    }
}

impl ScalarField for Lofted {
    fn distance(&self, p: Point3<f64>) -> f64 {
        // A leaning loft is the upright one read at the point slid back; its divisor is in the
        // stretch already (`Lofted::leaning`). A turned one is read at the nearest point of the
        // region its planes are read in, and a point past it as the gap and that reading square
        // to each other, the solid being inside the region ([`Turn`]).
        match &self.lean {
            None => self.upright_distance(p),
            Some(lean) => {
                let (q, gap) = lean.held(p);
                let read = self.upright_distance(lean.upright(q));
                if gap > 0.0 { gap.hypot(read.max(0.0)) } else { read }
            }
        }
    }

    fn normalization(&self) -> Normalization {
        // A section travelling along a path is read in planes the bend stretches, and its own
        // travel adds a rate of its own; both are divided out, and what is left is a bound.
        // A blend against a loft is marked approximate, as one against a sweep is.
        Normalization::LowerBound
    }

    fn lipschitz(&self) -> f64 {
        1.0
    }
}

impl Lofted {
    /// The upright loft's reading at `p`, a point of it: [`ScalarField::distance`] for a loft
    /// read square to its path, and what a leaning one reads at the point slid back.
    fn upright_distance(&self, p: Point3<f64>) -> f64 {
        let Some(near) = self.spine.nearest(p) else {
            return f64::INFINITY;
        };
        // **Read in the section that contains the point**, as a sweep held square under a law is
        // (`land_square_on`): the plane through it among the frame's own, found in closed form on
        // the leg the nearest place is on or the one beside it, and read from the cubic through
        // the centerline's walk rather than from the leg -- or the wall is flat along each leg
        // and turns a corner at each joint, which on a bend is a band across the loft a joint. The first landing slid along the
        // nearest place's tangent and read about a place beside the path on a bend, and a section
        // that changes along the path -- which a loft's does by definition -- stepped where two
        // nearest places met at a joint: 0.271 mm at worst on a section lofted to a third its size.
        //
        // **The arc, unclamped**, past either end: the landing slides along the end leg, which is
        // what gives a cap its distance. Without it the slab read nought everywhere beyond the
        // solid, and a point ten millimetres under the base measured only its distance across the
        // section.
        let landed = crate::swept::land_square_on(&self.spine, &self.frame, p, &near);
        let q = Point2::new(landed.from.dot(&landed.u), landed.from.dot(&landed.v));
        let w = landed.w;
        let (i, t) = self.span_at(w);
        let section = match self.wall {
            None => self.section_distance(i, t, q),
            Some(LoftWallKind::Loop) => {
                let (m, r) = self.band_at(i, t);
                (self.section_distance(i, t, q) - m).abs() - r
            }
            Some(LoftWallKind::Open { round }) => self.open_distance(i, t, q, self.band_at(i, t).1, round),
        };

        // The slab over the stretch the sections occupy, as a sweep's is over its window.
        let (first, last) = (
            self.stations[0].at,
            self.stations[self.stations.len() - 1].at,
        );
        let slab = (w - 0.5 * (first + last)).abs() - 0.5 * (last - first);
        // A rim through the blend's bound, which needs no divisor the loft did not already take
        // (`Rim::join`) -- the section's rate along the path is in the stretch already.
        let combined = if !self.rims.is_hard() {
            self.rims.join_ends(section, slab, w - 0.5 * (first + last))
        } else if section > 0.0 && slab > 0.0 {
            section.hypot(slab)
        } else {
            section.max(slab)
        };
        combined / self.stretch
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sections' vertices as the correspondence leaves them, without the corner marks.
    fn resampled(sections: &[Vec<Point2<f64>>]) -> Vec<Vec<Point2<f64>>> {
        correspond(sections).into_iter().map(|section| section.points).collect()
    }
    use crate::{Cone, Depth, Extrusion, Profile};
    use std::f64::consts::TAU;

    /// A circle of `r` about the origin in the z = `at` plane, as world points.
    fn circle(r: f64, at: f64, n: usize) -> Vec<Point3<f64>> {
        (0..n)
            .map(|i| {
                let a = TAU * i as f64 / n as f64;
                Point3::new(r * a.cos(), r * a.sin(), at)
            })
            .collect()
    }

    fn square(half: f64, at: f64) -> Vec<Point3<f64>> {
        vec![
            Point3::new(-half, -half, at),
            Point3::new(half, -half, at),
            Point3::new(half, half, at),
            Point3::new(-half, half, at),
        ]
    }

    /// **Vertices follow the turn, not the length.** Two squares -- a big and a small, drawn with
    /// extra points along their sides -- are four vertices, the corners alone. A D of radius 20
    /// (a half circle closed by its diameter, two corners) gives its straight side one vertex and
    /// its arc `⌈√(π·20π / 0.4)⌉` = 23, the count that keeps the chords within the sag; and the
    /// resampled arc sits within that sag of the true one.
    #[test]
    fn a_loft_spends_its_vertices_where_the_sections_turn() {
        let side = |half: f64| -> Vec<Point2<f64>> {
            let mut out = Vec::new();
            let corners = [(-half, -half), (half, -half), (half, half), (-half, half)];
            for i in 0..4 {
                let (a, b) = (corners[i], corners[(i + 1) % 4]);
                for s in 0..5 {
                    let t = s as f64 / 5.0;
                    out.push(Point2::new(a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t));
                }
            }
            out
        };
        let squares = resampled(&[side(20.0), side(8.0)]);
        assert_eq!(squares[0].len(), 4, "{:?}", squares[0]);
        assert_eq!(squares[1].len(), 4);

        let d = |r: f64| -> Vec<Point2<f64>> {
            let mut out: Vec<Point2<f64>> = (0..=180)
                .map(|i| {
                    let a = std::f64::consts::PI * i as f64 / 180.0;
                    Point2::new(r * a.cos(), r * a.sin())
                })
                .collect();
            out.push(Point2::new(0.0, 0.0));
            out
        };
        let ds = resampled(&[d(20.0), d(20.0)]);
        let wanted = ((std::f64::consts::PI * 20.0 * std::f64::consts::PI) / (8.0 * LOFT_SAG_MM)).sqrt().ceil() as usize;
        assert_eq!(wanted, 23);
        // The arc's vertices, the straight side's one corner, and the D's other corner.
        assert_eq!(ds[0].len(), wanted + 1, "{}", ds[0].len());
        for pair in ds[0].windows(2) {
            let mid = (pair[0].coords + pair[1].coords) * 0.5;
            if mid.y > 1e-6 {
                assert!(20.0 - mid.norm() <= LOFT_SAG_MM + 1e-9, "sag {}", 20.0 - mid.norm());
            }
        }
    }

    /// A rectangle with its corners rounded, as a drawn outline arrives: each side one long
    /// segment, each corner a degree of turn a vertex.
    fn rounded(half_x: f64, half_y: f64, radius: f64) -> Vec<Point2<f64>> {
        let centres = [(1.0, -1.0), (1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0)];
        let mut out = Vec::new();
        for (c, (sx, sy)) in centres.into_iter().enumerate() {
            let at = (half_x - radius) * sx;
            let bt = (half_y - radius) * sy;
            for step in 0..=90 {
                let a = (c as f64 * 90.0 - 90.0 + step as f64).to_radians();
                out.push(Point2::new(at + radius * a.cos(), bt + radius * a.sin()));
            }
        }
        out
    }

    /// The farthest any point of `drawn` lies from the closed polygon `kept`.
    fn furthest_from(drawn: &[Point2<f64>], kept: &[Point2<f64>]) -> f64 {
        drawn
            .iter()
            .map(|p| {
                (0..kept.len())
                    .map(|i| {
                        let (a, b) = (kept[i], kept[(i + 1) % kept.len()]);
                        let d = b - a;
                        let t = ((p - a).dot(&d) / d.norm_squared().max(1e-18)).clamp(0.0, 1.0);
                        (a + d * t - p).norm()
                    })
                    .fold(f64::INFINITY, f64::min)
            })
            .fold(0.0, f64::max)
    }

    /// **A rounded corner survives however long the sides beside it are.** A 305 x 216 mm
    /// outline with 3 mm fillets, which is a corner 5 mm long on 900 mm of boundary. Even spacing
    /// stepped over all four: they came out as chamfers up to 3.9 mm deep and no two alike.
    /// Each fillet is a run of its own now, so the outline stays within the sag and costs a
    /// third of the ceiling rather than all of it.
    #[test]
    fn a_rounded_corner_survives_however_long_the_sides_beside_it_are() {
        let (big, small) = (rounded(152.6, 108.2, 3.0), rounded(150.3, 105.8, 3.0));
        let out = resampled(&[big.clone(), small.clone()]);
        assert_eq!(out[0].len(), out[1].len());
        assert!(out[0].len() <= 32, "four sides and four fillets are not sixty-four vertices: {}", out[0].len());
        for (drawn, kept) in [(&big, &out[0]), (&small, &out[1])] {
            let worst = furthest_from(drawn, kept);
            assert!(worst <= LOFT_SAG_MM, "the outline sits {worst} mm off what was drawn");
        }
        // Every corner of one section runs to the same corner of the other.
        for (a, b) in out[0].iter().zip(&out[1]) {
            assert!((a - b).norm() < 4.0, "{a:?} runs to {b:?}");
        }
    }

    /// **And when the corner counts differ.** A rounded outline lofted into a circle has nothing
    /// to match its fillets to, so it takes the arc path, and that path has to find them too. The
    /// control is the circle, which must come out as evenly as it always did.
    #[test]
    fn a_rounded_corner_survives_a_loft_into_a_circle() {
        let outline = rounded(152.6, 108.2, 3.0);
        let ring: Vec<Point2<f64>> = (0..720)
            .map(|i| {
                let a = TAU * i as f64 / 720.0;
                Point2::new(100.0 * a.cos(), 100.0 * a.sin())
            })
            .collect();
        let out = resampled(&[outline.clone(), ring.clone()]);
        assert_eq!(out[0].len(), out[1].len());
        let worst = furthest_from(&outline, &out[0]);
        assert!(worst <= 0.1, "the outline sits {worst} mm off what was drawn");
        let chords: Vec<f64> = (0..out[1].len())
            .map(|i| (out[1][(i + 1) % out[1].len()] - out[1][i]).norm())
            .collect();
        let (short, long) = (chords.iter().cloned().fold(f64::INFINITY, f64::min), chords.iter().cloned().fold(0.0, f64::max));
        assert!(long / short < 1.05, "a circle stays even: {short} to {long}");
    }

    /// **A fillet between two curves has no straight to give it away.** Two gentle arcs of 300 mm
    /// joined tangentially by a 2 mm one: nothing here is a corner, and only the turn says the
    /// tight arc is there.
    #[test]
    fn a_tight_arc_between_gentle_ones_is_kept_without_a_straight_to_find_it_by() {
        let leaf = |gentle: f64, tight: f64| -> Vec<Point2<f64>> {
            let half = 30.0f64.to_radians();
            let mut out = Vec::new();
            let centre = (gentle - tight) * half.cos();
            for (sign, base) in [(1.0, 0.0_f64), (-1.0, 180.0)] {
                for step in 0..60 {
                    let a = (-30.0 + step as f64).to_radians() + base.to_radians();
                    out.push(Point2::new(
                        gentle * a.cos() - sign * centre,
                        gentle * a.sin(),
                    ));
                }
                for step in 0..120 {
                    let a = (30.0 + step as f64).to_radians() + base.to_radians();
                    out.push(Point2::new(
                        tight * a.cos(),
                        tight * a.sin() + sign * (gentle - tight) * half.sin(),
                    ));
                }
            }
            out
        };
        let a = leaf(300.0, 2.0);
        let out = resampled(&[a.clone(), leaf(290.0, 2.0)]);
        let worst = furthest_from(&a, &out[0]);
        assert!(worst <= 0.15, "the outline sits {worst} mm off what was drawn");
    }

    /// **The field shows it, not only the polygon.** Through a whole loft of two rounded outlines
    /// the four corners of a section read within the sag of nought, where the true point of each
    /// fillet was left 1.2 to 3.9 mm outside the solid.
    #[test]
    fn a_lofted_rounded_rectangle_keeps_all_four_corners_alike() {
        let lift = |points: Vec<Point2<f64>>, z: f64| -> Vec<Point3<f64>> {
            points.into_iter().map(|p| Point3::new(p.x, p.y, z)).collect()
        };
        let lofted = Lofted::new(
            &[lift(rounded(152.6, 108.2, 3.0), 0.0), lift(rounded(150.3, 105.8, 3.0), 133.0)],
            straight(133.0),
            Vector3::x(),
            Smooth::Linear,
        )
        .expect("two outlines loft");
        let inset = 3.0 * (1.0 - std::f64::consts::FRAC_1_SQRT_2);
        for (sx, sy) in [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)] {
            let p = Point3::new(sx * (152.6 - inset), sy * (108.2 - inset), 0.001);
            let d = lofted.distance(p);
            assert!(d.abs() <= LOFT_SAG_MM, "the fillet at ({sx}, {sy}) reads {d}");
        }
    }

    /// **The fold test counts the bulge.** The bottle of radii 10, 30, 30, 10 bent round a
    /// 33 mm radius: its listed sections reach 30, inside the bend's centre, but the Hermite
    /// between the two 30s reaches past 34 and folds through it -- refused, where the sections'
    /// own reach would have let it build. At 40 mm it is clear of the fold either way. Found
    /// in review, measured by its probe.
    #[test]
    fn the_fold_test_counts_a_smooth_lofts_bulge() {
        let bent = |radius: f64| {
            // An arc in the xz-plane setting off along +z, with each section square to it.
            let at = |s: f64| {
                let theta = s / radius;
                (
                    Point3::new(radius - radius * theta.cos(), 0.0, radius * theta.sin()),
                    Vector3::new(theta.cos(), 0.0, -theta.sin()),
                )
            };
            let sections: Vec<Vec<Point3<f64>>> = [(10.0, 0.0), (30.0, 10.0), (30.0, 110.0), (10.0, 120.0)]
                .into_iter()
                .map(|(r, s): (f64, f64)| {
                    let (centre, u) = at(s);
                    (0..64)
                        .map(|i| {
                            let a = TAU * i as f64 / 64.0;
                            centre + u * (r * a.cos()) + Vector3::y() * (r * a.sin())
                        })
                        .collect()
                })
                .collect();
            let spine = Spine::new((0..=240).map(|i| at(120.0 * i as f64 / 240.0).0).collect());
            Lofted::new(&sections, spine, Vector3::x(), Smooth::Hermite)
        };
        assert!(
            matches!(bent(33.0), Err(LoftError::FoldsThroughItself { .. })),
            "the bulge reaches past the bend's centre"
        );
        let clear = bent(40.0).expect("clear of the fold");
        assert!(clear.overshoot() > 4.0 && clear.overshoot() < 7.0, "a bound on a 4.55 mm bulge: {}", clear.overshoot());
        assert!(clear.bend_share() < 1.0 && clear.bend_share() > 0.8, "{}", clear.bend_share());
    }

    fn straight(length: f64) -> Spine {
        Spine::new(vec![Point3::origin(), Point3::new(0.0, 0.0, length)])
    }

    /// **Two concentric circles along a straight spine are a cone**, which is the acceptance
    /// that checks the stationing, the projection, the interpolation and the slab at once
    /// against a shape this code did not produce.
    ///
    /// Exactly a cone, in fact, and that is worth saying: for two circles centred on the spine
    /// the interpolated reading `(1-t)(|q| - r0) + t(|q| - r1)` is `|q| - ((1-t) r0 + t r1)`,
    /// which is the circle of the interpolated radius. Linear radius against height is a cone.
    #[test]
    fn two_concentric_circles_along_a_straight_spine_are_a_cone() {
        let lofted = Lofted::new(
            &[circle(30.0, 0.0, 720), circle(10.0, 80.0, 720)],
            straight(80.0),
            Vector3::x(),
            Smooth::Linear,
        )
        .expect("two circles loft");
        let cone = Cone {
            base: Point3::origin(),
            top: Point3::new(0.0, 0.0, 80.0),
            base_radius: 30.0,
            top_radius: 10.0,
        };
        let mut worst: f64 = 0.0;
        for i in 0..500 {
            let p = Point3::new(
                -45.0 + (i % 19) as f64 * 5.0,
                -45.0 + (i % 23) as f64 * 4.1,
                -12.0 + (i % 29) as f64 * 3.7,
            );
            let want = cone.distance(p);
            let got = lofted.distance(p) * lofted.stretch();
            if want.abs() > 0.3 {
                assert_eq!(
                    got < 0.0,
                    want < 0.0,
                    "at {p:?} the loft reads {got} and the cone {want}"
                );
            }
            // Never further from the surface than the cone is: the contract, before the
            // division as well as after it.
            assert!(
                lofted.distance(p).abs() <= want.abs() + 0.3,
                "at {p:?} the loft overstates: {} against {want}",
                lofted.distance(p)
            );
            worst = worst.max((got - want).abs());
        }
        // The surface itself, along a radial at three heights.
        for z in [10.0, 40.0, 70.0] {
            let r = 30.0 - 20.0 * z / 80.0;
            assert!(lofted.distance(Point3::new(r - 0.2, 0.0, z)) < 0.0, "inside at {z}");
            assert!(lofted.distance(Point3::new(r + 0.2, 0.0, z)) > 0.0, "outside at {z}");
        }
    }

    /// **Two equal squares along a straight spine are an extrude**, which says the
    /// interpolation does nothing when there is nothing to interpolate -- and that the slab and
    /// the corner are the sweep's own.
    #[test]
    fn two_equal_squares_along_a_straight_spine_are_an_extrude() {
        let lofted = Lofted::new(
            &[square(10.0, 0.0), square(10.0, 50.0)],
            straight(50.0),
            Vector3::x(),
            Smooth::Linear,
        )
        .expect("two squares loft");
        assert!(
            (lofted.stretch() - 1.0).abs() < 1e-9,
            "nothing varies, so nothing is divided: {}",
            lofted.stretch()
        );
        let extrude = Extrusion { rims: Default::default(),
            footprint: Profile::new(vec![
                Point2::new(-10.0, -10.0),
                Point2::new(10.0, -10.0),
                Point2::new(10.0, 10.0),
                Point2::new(-10.0, 10.0),
            ])
            .expect("a square")
            .into(),
            start: 0.0,
            height: 50.0,
            depth: Depth::One,
            draft_tangent: 0.0,
            corners: Default::default(),
        };
        for x in -3..=3 {
            for y in -3..=3 {
                for z in -2..=12 {
                    let p = Point3::new(x as f64 * 6.0, y as f64 * 6.0, z as f64 * 5.0);
                    let (a, b) = (lofted.distance(p), extrude.distance(p));
                    assert!((a - b).abs() < 1e-9, "at {p:?}: loft {a}, extrude {b}");
                }
            }
        }
    }

    /// **Two equal squares lofted with rounded rims are the extrude with the same rims**, to the
    /// bit, at every shape -- the loft's rim is the extrude's join over the same two readings,
    /// and with nothing varying along the path neither divides by anything.
    #[test]
    fn two_equal_squares_lofted_with_rims_are_the_rimmed_extrude() {
        use crate::graph_field::Rim;
        let plain = Lofted::new(
            &[square(10.0, 0.0), square(10.0, 50.0)],
            straight(50.0),
            Vector3::x(),
            Smooth::Linear,
        )
        .expect("two squares loft");
        for exponent in [2.0, 3.0, 1.0] {
            let rims = Rim { reach: 3.0, exponent, ends: Default::default(), square: None, second: None };
            let lofted = plain.with_rims(rims);
            let extrude = Extrusion {
                rims,
                footprint: Profile::new(vec![
                    Point2::new(-10.0, -10.0),
                    Point2::new(10.0, -10.0),
                    Point2::new(10.0, 10.0),
                    Point2::new(-10.0, 10.0),
                ])
                .expect("a square")
                .into(),
                start: 0.0,
                height: 50.0,
                depth: Depth::One,
                draft_tangent: 0.0,
                corners: Default::default(),
            };
            for x in -3..=3 {
                for y in -3..=3 {
                    for z in -2..=12 {
                        let p = Point3::new(x as f64 * 3.7, y as f64 * 3.3, z as f64 * 4.3);
                        let (a, b) = (lofted.distance(p), extrude.distance(p));
                        assert!((a - b).abs() < 1e-9, "n = {exponent} at {p:?}: loft {a}, extrude {b}");
                    }
                }
            }
            assert!(lofted.distance(Point3::new(9.9, 0.0, 49.9)) > 0.0, "n = {exponent}: the rim is cut");
        }
        // The end sections are ten deep, from the middle to an edge.
        assert!((plain.end_depth() - 10.0).abs() < 0.5, "{}", plain.end_depth());
    }

    /// **A section stationed before its predecessor is refused by name**, saying which two
    /// crossed -- a solid that doubles back is not a loft, and which pair did it is the whole
    /// of what the person needs.
    #[test]
    fn a_section_out_of_order_is_refused_by_name() {
        let out = Lofted::new(
            &[circle(10.0, 0.0, 64), circle(10.0, 60.0, 64), circle(10.0, 30.0, 64)],
            straight(80.0),
            Vector3::x(),
            Smooth::Linear,
        );
        assert_eq!(
            out.expect_err("the third section is behind the second"),
            LoftError::SectionsOutOfOrder { earlier: 1, later: 2 }
        );
        // And in order it is ordinary.
        Lofted::new(
            &[circle(10.0, 0.0, 64), circle(10.0, 30.0, 64), circle(10.0, 60.0, 64)],
            straight(80.0),
            Vector3::x(),
            Smooth::Linear,
        )
        .expect("in order, three sections loft");
        // Two sections are the fewest there can be.
        assert_eq!(
            Lofted::new(&[circle(10.0, 0.0, 64)], straight(50.0), Vector3::x(), Smooth::Linear)
                .expect_err("one section is not an interpolation"),
            LoftError::TooFewSections(1)
        );
    }

    /// **Hermite passes through its interior sections without a crease, and G0 does not.**
    /// Differenced as the section's own half-width along the spine either side of the middle
    /// station: a crease is a step in that rate, and a smooth pass is not.
    #[test]
    fn hermite_has_no_crease_at_an_interior_section_where_linear_does() {
        let sections = [circle(20.0, 0.0, 360), circle(10.0, 50.0, 360), circle(20.0, 100.0, 360)];
        let half_width = |l: &Lofted, z: f64| {
            (0..4000)
                .map(|i| i as f64 * 0.01)
                .find(|x| l.distance(Point3::new(*x, 0.0, z)) > 0.0)
                .unwrap_or(0.0)
        };
        let rate = |l: &Lofted, z: f64| (half_width(l, z + 1.0) - half_width(l, z - 1.0)) / 2.0;
        for (smooth, creased) in [(Smooth::Linear, true), (Smooth::Hermite, false)] {
            let l = Lofted::new(&sections, straight(100.0), Vector3::x(), smooth)
                .expect("three circles loft");
            // The rate a little either side of the middle station at 50.
            // **Close to the station, because a crease is a *step* in the rate and this
            // shape turns its rate through zero there either way.** Five millimetres out
            // the smooth pass already reads +/-0.075 for the shape's own curvature, which
            // is not a crease and the first draft of this test called one.
            let (before, after) = (rate(&l, 49.0), rate(&l, 51.0));
            let step = (after - before).abs();
            if creased {
                assert!(
                    step > 0.3,
                    "G0 should crease at its middle section: the rate goes {before} -> {after}"
                );
            } else {
                assert!(
                    step < 0.08,
                    "G1 should pass through smoothly: the rate goes {before} -> {after}"
                );
            }
        }
    }

    /// **A section carried across the spine keeps its area**, which mixing two distance
    /// fields could not do (the morph spec §2) and vertex correspondence does by
    /// construction: the circle travels. The neck reading, which fired for this under the
    /// first design, is quiet -- and the surface really is there in the middle.
    #[test]
    fn a_section_carried_across_the_spine_no_longer_necks() {
        let apart: Vec<Vec<Point3<f64>>> = vec![
            circle(12.0, 0.0, 180).iter().map(|p| p + Vector3::new(-16.0, 0.0, 0.0)).collect(),
            circle(12.0, 60.0, 180).iter().map(|p| p + Vector3::new(16.0, 0.0, 0.0)).collect(),
        ];
        let split = Lofted::new(&apart, straight(60.0), Vector3::x(), Smooth::Linear)
            .expect("lofts");
        let (_, share) = split.neck().expect("a span to measure");
        assert!(share > 0.95, "a travelling circle keeps its area: {share}");
        // Half way the circle is centred on the spine, radius 12.
        assert!(split.distance(Point3::new(0.0, 0.0, 30.0)) < 0.0, "solid at the middle");
        assert!(split.distance(Point3::new(11.0, 0.0, 30.0)) < 0.0, "inside its radius");
        assert!(split.distance(Point3::new(13.0, 0.0, 30.0)) > 0.0, "and outside it");
    }

    /// **Corners run to corners.** A square lofted to a square turned forty degrees about
    /// the spine: each corner is matched to the corner it is nearest, so half way the section
    /// is the square turned twenty degrees -- a corner is still a corner -- and not the
    /// rounded blur a mix of the two distances gives, whose creases miss each other. The
    /// owner's report that opened §13.
    #[test]
    fn corners_run_to_corners_and_stay_corners_between() {
        let turned = |half: f64, at: f64, degrees: f64| -> Vec<Point3<f64>> {
            let a = degrees.to_radians();
            square(half, at)
                .iter()
                .map(|p| Point3::new(p.x * a.cos() - p.y * a.sin(), p.x * a.sin() + p.y * a.cos(), p.z))
                .collect()
        };
        let lofted = Lofted::new(
            &[turned(20.0, 0.0, 0.0), turned(20.0, 60.0, 40.0)],
            straight(60.0),
            Vector3::x(),
            Smooth::Linear,
        )
        .expect("two squares loft");
        // The section half way: each corner is half way along the chord between its two
        // listed positions, so it sits on the diagonal turned twenty degrees at the chord's
        // radius, 20√2·cos 20° -- a square turned twenty degrees and scaled by cos 20°, which
        // is what a NURBS loft of the same two squares gives too.
        let scale = 20.0f64.to_radians().cos();
        let diagonal = (45.0f64 + 20.0).to_radians();
        let reach = 28.28 * scale;
        let corner = Point3::new(reach * diagonal.cos(), reach * diagonal.sin(), 30.0);
        assert!(lofted.distance(corner * 0.98) < 0.0, "just inside the corner");
        assert!(lofted.distance(corner * 1.03) > 0.0, "just outside it");
        let side = 20.0f64.to_radians();
        let mid = Point3::new(20.0 * scale * side.cos(), 20.0 * scale * side.sin(), 30.0);
        assert!(lofted.distance(mid * 0.98) < 0.0 && lofted.distance(mid * 1.03) > 0.0, "the side's middle");
        // And it is exactly that square: its edges' midpoints read nought.
        let twenty = turned(20.0 * scale, 30.0, 20.0);
        for (k, v) in twenty.iter().enumerate() {
            let next = twenty[(k + 1) % 4];
            let on_edge = Point3::from((v.coords + next.coords) * 0.5);
            assert!(lofted.distance(on_edge).abs() * lofted.stretch() < 0.05, "on the edge: {}", lofted.distance(on_edge));
        }
    }

    /// **Never overstates**, which is the contract everything else rests on: along a bent
    /// spine, Hermite, four dissimilar sections, in six directions.
    #[test]
    fn a_loft_never_overstates_the_room_before_its_surface() {
        let bend: Vec<Point3<f64>> = (0..=60)
            .map(|i| {
                let a = 0.9 * std::f64::consts::PI * i as f64 / 60.0;
                Point3::new(40.0 * a.sin(), 6.0 * a.sin() * a.sin(), 40.0 * (1.0 - a.cos()))
            })
            .collect();
        let spine = Spine::new(bend);
        // Four sections placed along it by eye, each a different shape.
        let at_station = |k: usize| {
            let n = spine.points().len();
            spine.points()[(n - 1) * k / 3]
        };
        let ring = |c: Point3<f64>, r: f64, n: usize| -> Vec<Point3<f64>> {
            (0..n)
                .map(|i| {
                    let a = TAU * i as f64 / n as f64;
                    c + Vector3::new(r * a.cos(), r * a.sin(), 0.0)
                })
                .collect()
        };
        let sections = [
            ring(at_station(0), 9.0, 48),
            ring(at_station(1), 5.0, 4),
            ring(at_station(2), 8.0, 48),
            ring(at_station(3), 6.0, 6),
        ];
        let lofted = Lofted::new(&sections, spine, Vector3::y(), Smooth::Hermite)
            .expect("four sections loft");
        let dirs = [
            Vector3::x(),
            Vector3::y(),
            Vector3::z(),
            -Vector3::x(),
            -Vector3::y(),
            -Vector3::z(),
        ];
        for x in -4..=8 {
            for y in -3..=3 {
                for z in -2..=10 {
                    let from = Point3::new(x as f64 * 8.0, y as f64 * 5.0, z as f64 * 9.0);
                    let claimed = lofted.distance(from);
                    if claimed <= 0.0 {
                        continue;
                    }
                    for d in dirs {
                        for step in 1..=12 {
                            let at = from + d * (claimed * step as f64 / 12.0);
                            assert!(
                                lofted.distance(at) > -1e-9,
                                "from {from:?} along {d:?}: crossed the surface inside a \
                                 claimed {claimed}",
                            );
                        }
                    }
                }
            }
        }
    }

    /// A ring lofted to one a third its size along a bend in two planes, and the spine it is on.
    fn shrinking_along_a_bend() -> (Lofted, Spine) {
        let bend: Vec<Point3<f64>> = (0..=60)
            .map(|i| {
                let a = 0.9 * std::f64::consts::PI * i as f64 / 60.0;
                Point3::new(40.0 * a.sin(), 6.0 * a.sin() * a.sin(), 40.0 * (1.0 - a.cos()))
            })
            .collect();
        let spine = Spine::new(bend);
        let n = spine.points().len();
        let square_ring = |k: usize, r: f64| -> Vec<Point3<f64>> {
            // Drawn square to the spine at its own sample, so the section is one shape all the
            // way and only its size changes.
            let c = spine.points()[k];
            let t = (spine.points()[(k + 1).min(n - 1)] - spine.points()[k.saturating_sub(1)]).normalize();
            let u = t.cross(&Vector3::y()).normalize();
            let v = t.cross(&u);
            (0..48)
                .map(|i| {
                    let a = TAU * i as f64 / 48.0;
                    c + (u * a.cos() + v * a.sin()) * r
                })
                .collect()
        };
        let sections = [square_ring(6, 9.0), square_ring(n - 7, 3.0)];
        let lofted = Lofted::new(&sections, spine.clone(), Vector3::y(), Smooth::Linear).expect("the two rings loft");
        (lofted, spine)
    }

    /// **A loft reads one section either side of every joint of its path.** Its section changes
    /// along the path by definition, so a point read in the section beside the path -- the first
    /// landing, which slid along the nearest place's tangent -- stepped where two nearest places
    /// met at a joint: 18 of 61 joints, 0.271 mm at worst, on a 120 mm ring lofted to a third its
    /// size (`examples/sweep_joint_steps.rs -- loft`). Landed in the plane that contains it, a
    /// point a hair either side of a joint's bisector reads what the other side does.
    #[test]
    fn a_loft_reads_one_section_either_side_of_each_joint() {
        let (lofted, spine) = shrinking_along_a_bend();
        let pts = spine.points();
        let mut checked = 0;
        for j in 8..pts.len() - 8 {
            let (before, after) = ((pts[j] - pts[j - 1]).normalize(), (pts[j + 1] - pts[j]).normalize());
            let n = (before + after).normalize();
            let e1 = n.cross(&Vector3::y()).normalize();
            let e2 = n.cross(&e1);
            for k in 0..24 {
                let phi = TAU * k as f64 / 24.0;
                for step in 1..=24 {
                    let p = pts[j] + (e1 * phi.cos() + e2 * phi.sin()) * (0.5 * step as f64);
                    let (front, back) = (p + n * 1e-6, p - n * 1e-6);
                    let gap = (lofted.distance(front) - lofted.distance(back)).abs();
                    assert!(gap < 1e-5, "joint {j}, {:.1} mm out at {phi:.2}: the two sides read {gap} apart", 0.5 * step as f64);
                    checked += 1;
                }
            }
        }
        assert!(checked > 10_000, "{checked}");
    }

    /// **And it never overstates on the same loft**: from every probe that reads outside, the
    /// ball the reading claims is empty along twenty-six directions -- the faces, edges and
    /// corners of a cube -- inside the bend, outside it and past both caps.
    #[test]
    fn a_loft_landed_on_its_own_planes_never_overstates() {
        let (lofted, _) = shrinking_along_a_bend();
        let mut dirs = Vec::new();
        for x in -1..=1 {
            for y in -1..=1 {
                for z in -1..=1 {
                    if (x, y, z) != (0, 0, 0) {
                        dirs.push(Vector3::new(x as f64, y as f64, z as f64).normalize());
                    }
                }
            }
        }
        let mut walked = 0;
        for x in -6..=12 {
            for y in -4..=4 {
                for z in -3..=12 {
                    let from = Point3::new(x as f64 * 5.0, y as f64 * 4.0, z as f64 * 6.0);
                    let claimed = lofted.distance(from);
                    if claimed <= 0.0 {
                        continue;
                    }
                    walked += 1;
                    for d in &dirs {
                        for step in 1..=16 {
                            let at = from + d * (claimed * step as f64 / 16.0);
                            assert!(
                                lofted.distance(at) > -1e-9,
                                "from {from:?} along {d:?}: crossed the surface inside a claimed {claimed}",
                            );
                        }
                    }
                }
            }
        }
        assert!(walked > 1000, "{walked}");
    }

    /// **The derived centerline sets off along each end section's own normal**, which is what
    /// makes two circles that face different ways produce a bend rather than a straight line
    /// through them. The loft spec §3's acceptance.
    ///
    /// **And two in parallel planes are joined by the straight line**, each held in its own
    /// plane along it (§16): that was this test's own case, an S between two level circles set
    /// apart sideways, until the owner lofted a wing's root to its swept tip and the S between
    /// those was refused as folding.
    #[test]
    fn a_derived_centerline_leaves_each_section_along_its_own_normal() {
        // Two circles offset in x and z, the second turned 70 degrees about Y: the path has to
        // leave the first going up and arrive at the second the way it faces. Turned that far
        // the planes cross within reach of the run, so the sections are not held in turning
        // planes along a straight one (`Lean::turned`) but set off square to each.
        let a = circle(10.0, 0.0, 64);
        let turn = 70f64.to_radians();
        let facing = Vector3::new(turn.sin(), 0.0, turn.cos());
        let b: Vec<Point3<f64>> = circle(10.0, 0.0, 64)
            .iter()
            .map(|p| Point3::new(40.0 + p.x * turn.cos(), p.y, 60.0 - p.x * turn.sin()))
            .collect();
        let path = derived_centerline(&[a.clone(), b], 48).expect("two sections give a path");
        let n = path.len();
        let start = (path[1] - path[0]).normalize();
        let end = (path[n - 1] - path[n - 2]).normalize();
        // Both ends run along the sections' own normals, to within the sampling.
        assert!(start.dot(&Vector3::z()) > 0.999, "it leaves along the first normal: {start:?}");
        assert!(end.dot(&facing) > 0.999, "and arrives along the last: {end:?}");
        // Which is not the way from one to the other: it bends.
        let chord = Vector3::new(40.0, 0.0, 60.0).normalize();
        assert!(start.dot(&chord) < 0.9, "it does not set off toward the other section: {start:?}");
        // It starts and ends at the two centroids.
        assert!((path[0] - Point3::origin()).norm() < 1e-9);
        assert!((path[n - 1] - Point3::new(40.0, 0.0, 60.0)).norm() < 1e-9);

        // The same two level: every leg runs straight from one middle to the other, and the
        // sections lean along it by 40 mm across for 60 mm up.
        let level: Vec<Point3<f64>> =
            circle(10.0, 60.0, 64).iter().map(|p| p + Vector3::new(40.0, 0.0, 0.0)).collect();
        let sections = [a, level];
        let path = derived_centerline(&sections, 48).expect("two sections give a path");
        for leg in path.windows(2) {
            let way = (leg[1] - leg[0]).normalize();
            assert!(way.dot(&chord) > 1.0 - 1e-12, "a straight line between parallel sections: {way:?}");
        }
        let lean = Lean::of(&sections, &path).expect("parallel and out of line");
        assert!((lean.normal - Vector3::z()).norm() < 1e-9, "{:?}", lean.normal);
        assert!((lean.slide - Vector3::new(40.0 / 60.0, 0.0, 0.0)).norm() < 1e-9, "{:?}", lean.slide);
        // Slid back, the far section stands over the near one and the path stands up.
        let over = lean.upright(Point3::new(40.0, 0.0, 60.0));
        assert!((over - Point3::new(0.0, 0.0, 60.0)).norm() < 1e-9, "{over:?}");
        assert!((lean.slid(over) - Point3::new(40.0, 0.0, 60.0)).norm() < 1e-9, "and out again");
    }

    /// **A turned lean leaves the first section where it is, stands the last level over it, and
    /// undoes itself** -- and as its turn goes to nothing it is the slide: two circles, the second
    /// moved up and across and turned about Y.
    #[test]
    fn a_turned_lean_stands_the_last_section_over_the_first_and_tends_to_the_slide() {
        let a = circle(10.0, 0.0, 64);
        let turned_by = |turn: f64| -> Vec<Point3<f64>> {
            circle(10.0, 0.0, 64)
                .iter()
                .map(|p| Point3::new(40.0 + p.x * turn.cos(), p.y, 60.0 - p.x * turn.sin()))
                .collect()
        };
        let b = turned_by(0.25);
        let lean = Lean::turned(&[a.clone(), b.clone()]).expect("turned a quarter radian, held");
        let turn = lean.turn.expect("turned");
        assert!((turn.angle - 0.25).abs() < 1e-9 && turn.axis.cross(&Vector3::y()).norm() < 1e-9, "{turn:?}");
        for p in &a {
            let q = lean.upright(*p);
            assert!((q - p).norm() < 1e-9, "the first section stays where it is: {p:?} to {q:?}");
        }
        for p in &b {
            let q = lean.upright(*p);
            assert!((lean.normal.dot(&(q - lean.origin)) - turn.height).abs() < 1e-9, "level over the first: {q:?}");
            assert!((lean.slid(q) - p).norm() < 1e-9, "and back: {q:?}");
        }
        for k in 0..200 {
            let t = f64::from(k);
            let p = Point3::new(20.0 + 25.0 * (0.37 * t).sin(), 9.0 * (0.61 * t).cos(), 30.0 + 35.0 * (0.23 * t).sin());
            // Anywhere in its region.
            let (p, _) = lean.held(p);
            let q = lean.upright(p);
            assert!((lean.slid(q) - p).norm() < 1e-8, "undone at {p:?}");
        }
        // Turned by a tenth of a degree, just past where two planes count as parallel, it reads
        // as the slide between the same two level, to within the turn's own reach.
        let nearly = Lean::turned(&[a.clone(), turned_by(0.1f64.to_radians())]).expect("held");
        let level: Vec<Point3<f64>> = circle(10.0, 60.0, 64).iter().map(|p| p + Vector3::new(40.0, 0.0, 0.0)).collect();
        let path = derived_centerline(&[a.clone(), level.clone()], 48).expect("a path");
        let slide = Lean::of(&[a, level], &path).expect("parallel and out of line");
        for k in 0..50 {
            let t = f64::from(k);
            let p = Point3::new(20.0 + 15.0 * (0.37 * t).sin(), 8.0 * (0.61 * t).cos(), 30.0 + 25.0 * (0.23 * t).sin());
            let (turned, slid) = (nearly.upright(p), slide.upright(p));
            assert!((turned - slid).norm() < 0.2, "{turned:?} against the slide's {slid:?}");
        }
        assert!((nearly.stretch() - slide.stretch()).abs() < 0.02, "{} against {}", nearly.stretch(), slide.stretch());
    }

    /// A loft on its own derived centerline is an ordinary loft: the two circles above station
    /// in order and build.
    #[test]
    fn a_loft_can_stand_on_the_centerline_it_derives() {
        let a = circle(12.0, 0.0, 120);
        let b: Vec<Point3<f64>> =
            circle(6.0, 60.0, 120).iter().map(|p| p + Vector3::new(30.0, 0.0, 0.0)).collect();
        let path = derived_centerline(&[a.clone(), b.clone()], 64).expect("a path");
        let lofted = Lofted::new(&[a, b], Spine::new(path), Vector3::x(), Smooth::Linear)
            .expect("it lofts on its own path");
        // Solid just inside both ends, which is what "passes through each section" means.
        // **Just inside, not on them**: a section sits on its own cap, where the slab reads
        // nought and the solid is not negative — the same thing an extrude does at its plane.
        assert!(lofted.distance(Point3::new(0.0, 0.0, 2.0)) < 0.0, "inside the first section");
        assert!(
            lofted.distance(Point3::new(30.0, 0.0, 58.0)) < 0.0,
            "and inside the last"
        );
        // And the neck reading is healthy: a derived centerline keeps the sections overlapping,
        // which is the whole argument for having one (the morph spec section 2).
        let (_, share) = lofted.neck().expect("a span");
        assert!(share > 0.5, "its own centerline should not neck: {share}");
    }

    /// Sections wider than the bend are refused by name, as a sweep's section is.
    #[test]
    fn sections_wider_than_the_bend_are_refused() {
        let arc: Vec<Point3<f64>> = (0..=40)
            .map(|i| {
                let a = 0.5 * std::f64::consts::PI * i as f64 / 40.0;
                Point3::new(10.0 * a.cos(), 0.0, 10.0 * a.sin())
            })
            .collect();
        let spine = Spine::new(arc);
        let wide = [
            circle(14.0, 0.0, 64).iter().map(|p| Point3::new(p.x + 10.0, p.z, p.y)).collect(),
            circle(14.0, 0.0, 64).iter().map(|p| Point3::new(p.x, p.z, p.y + 10.0)).collect(),
        ];
        let err = Lofted::new(&wide, spine, Vector3::y(), Smooth::Linear)
            .expect_err("sections wider than the bend fold");
        assert!(
            matches!(err, LoftError::FoldsThroughItself { .. }),
            "refused as {err:?} rather than for folding"
        );
        assert!(err.to_string().contains("fold"), "{err}");
    }

    fn line(half: f64, at: f64) -> Vec<Point3<f64>> {
        (0..=4).map(|i| Point3::new(-half + half * 0.5 * i as f64, 0.0, at)).collect()
    }

    /// **A thin loft between two equal rings is the tube a thin extrude makes**: the wall
    /// centred on the ring, a thickness across, open at both ends, and read as a distance.
    #[test]
    fn a_thin_loft_between_equal_rings_is_a_tube_open_at_both_ends() {
        let lofted = Lofted::walled(
            &[circle(20.0, 0.0, 720), circle(20.0, 50.0, 720)],
            straight(50.0),
            Vector3::x(),
            Smooth::Linear,
            Some((&[(-1.0, 1.0), (-1.0, 1.0)], LoftWallKind::Loop)),
        )
        .expect("two rings loft thin");
        assert!((lofted.stretch() - 1.0).abs() < 1e-9, "nothing moves, so nothing is divided");
        let at = |x: f64, z: f64| lofted.distance(Point3::new(x, 0.0, z));
        assert!((at(20.0, 25.0) + 1.0).abs() < 0.05, "the middle of the wall is a half-thickness deep");
        assert!((at(23.0, 25.0) - 2.0).abs() < 0.05, "outside the wall: {}", at(23.0, 25.0));
        assert!((at(15.0, 25.0) - 4.0).abs() < 0.05, "inside the tube is outside the wall: {}", at(15.0, 25.0));
        assert!(at(0.0, 25.0) > 18.0, "the bore is empty");
        assert!((at(20.0, -3.0) - 3.0).abs() < 0.05, "the ends are open and cut square: {}", at(20.0, -3.0));
        assert_eq!(lofted.end_depth(), 1.0, "a wall's depth is half its thickness");
        assert!(lofted.neck().is_some(), "a ring still encloses an area");

        let points: Vec<Point3<f64>> = (0..60)
            .map(|i| {
                let r = [13.0, 17.0, 23.0, 27.0][i % 4];
                let a = TAU * (i % 7) as f64 / 7.0;
                Point3::new(r * a.cos(), r * a.sin(), 10.0 + (i % 5) as f64 * 7.0)
            })
            .collect();
        let deviation = crate::gradient_deviation(&lofted, &points, 1e-4);
        assert!(deviation < 1e-3, "a thin loft between equal rings is a distance: {deviation}");
    }

    /// **The band runs straight from one section's to the next's**, and the rate it changes at
    /// is in the bound: a wall 2 mm thick at one ring and 6 mm at the other is 4 mm half way.
    #[test]
    fn a_thin_loft_thickens_straight_between_its_sections_and_divides_by_it() {
        let lofted = Lofted::walled(
            &[circle(20.0, 0.0, 720), circle(20.0, 50.0, 720)],
            straight(50.0),
            Vector3::x(),
            Smooth::Linear,
            Some((&[(-1.0, 1.0), (-3.0, 3.0)], LoftWallKind::Loop)),
        )
        .expect("two rings loft thin");
        let raw = |x: f64, z: f64| lofted.distance(Point3::new(x, 0.0, z)) * lofted.stretch();
        assert!(raw(22.0, 25.0).abs() < 0.05, "half way the outer face is 2 mm out: {}", raw(22.0, 25.0));
        assert!(raw(18.0, 25.0).abs() < 0.05, "and the inner 2 mm in: {}", raw(18.0, 25.0));
        let rate: f64 = 2.0 / 50.0;
        assert!((lofted.stretch() - (1.0 + rate * rate).sqrt()).abs() < 1e-9, "{}", lofted.stretch());
        let points: Vec<Point3<f64>> =
            (0..40).map(|i| Point3::new(26.0 + (i % 5) as f64, (i % 3) as f64 - 1.0, 4.0 + i as f64)).collect();
        let over = crate::overstatement(&lofted, &points, &crate::probe_directions(), 0.02, 1.5);
        assert!(over < 1e-6, "a thickening wall never claims room it lacks: {over}");
    }

    /// **Two open lines are a sheet between them**: a rectangle across each segment, square at
    /// the ends unless they are round, and a chain drawn the other way round is turned to run
    /// the way the one before it does rather than twisting the sheet through itself.
    #[test]
    fn a_thin_loft_between_two_lines_is_a_sheet_whichever_way_each_was_drawn() {
        let mut reversed = line(10.0, 50.0);
        reversed.reverse();
        for second in [line(10.0, 50.0), reversed] {
            for round in [false, true] {
                let lofted = Lofted::walled(
                    &[line(10.0, 0.0), second.clone()],
                    straight(50.0),
                    Vector3::x(),
                    Smooth::Linear,
                    Some((&[(-1.0, 1.0), (-1.0, 1.0)], LoftWallKind::Open { round })),
                )
                .expect("two lines loft thin");
                assert!((lofted.stretch() - 1.0).abs() < 1e-9, "the sheet does not twist: {}", lofted.stretch());
                let at = |p: Point3<f64>| lofted.distance(p);
                // Across the sheet, whichever way the frame laid it.
                let across = at(Point3::new(0.0, 3.0, 25.0)).min(at(Point3::new(3.0, 0.0, 25.0)));
                assert!(at(Point3::new(0.0, 0.0, 25.0)) < -0.99, "the middle of the sheet is inside");
                assert!((across - 2.0).abs() < 0.01 || (at(Point3::new(0.0, 3.0, 25.0)) - 2.0).abs() < 0.01,
                    "3 mm off the sheet's middle is 2 mm off its face");
                assert!(lofted.neck().is_none(), "an open chain encloses nothing to neck");
                let past = at(Point3::new(12.0, 0.0, 25.0)).min(at(Point3::new(0.0, 12.0, 25.0)));
                let want = if round { 1.0 } else { 2.0 };
                assert!((past - want).abs() < 0.01, "2 mm past an end reads {past}, round {round}");
            }
        }
    }

    /// **A thin loft between two arcs is one curved sheet, not a strip a vertex** (backlog item
    /// 166): two equal half-circles of 40 a hundred apart, lofted as a centred sheet 2 thick,
    /// read on rays a tenth of a degree apart at three heights clear of its ends. Its outer face
    /// stands on the cylinder of 41 and faces as that cylinder does, and between two neighbouring
    /// rays its facing turns by what a round sheet turns. Read from its chords it stood off the
    /// cylinder by each chord's sagitta and turned the vertex's angle at every vertex.
    #[test]
    fn a_thin_loft_between_two_arcs_is_one_curved_sheet_and_not_a_strip_a_vertex() {
        let arc = |at: f64| -> Vec<Point3<f64>> {
            // A degree a joint, as a curve's walk is: drawn coarser, each leg is a straight run
            // longer than the correspondence's spacing, and every vertex rightly a corner.
            (0..=180)
                .map(|i| {
                    let a = std::f64::consts::PI * i as f64 / 180.0;
                    Point3::new(40.0 * a.cos(), 40.0 * a.sin(), at)
                })
                .collect()
        };
        for round in [true, false] {
            let lofted = Lofted::walled(
                &[arc(0.0), arc(100.0)],
                straight(100.0),
                Vector3::x(),
                Smooth::Linear,
                Some((&[(-1.0, 1.0), (-1.0, 1.0)], LoftWallKind::Open { round })),
            )
            .expect("two arcs loft thin");
            assert!(lofted.curve_reach() > 0.01, "an arc's curve stands off its chords: {}", lofted.curve_reach());
            let rays = 1500;
            let (mut off, mut turned, mut step) = (0.0f64, 0.0f64, 0.0f64);
            for z in [12.0, 50.0, 88.0] {
                let mut before: Option<Vector3<f64>> = None;
                for k in 0..=rays {
                    // From 15 to 165 degrees: clear of the two ends and their caps.
                    let a = (15.0 + 150.0 * k as f64 / rays as f64).to_radians();
                    let dir = Vector3::new(a.cos(), a.sin(), 0.0);
                    let (mut inside, mut outside) = (40.0, 50.0);
                    for _ in 0..60 {
                        let mid = 0.5 * (inside + outside);
                        if lofted.distance(Point3::new(0.0, 0.0, z) + dir * mid) > 0.0 {
                            outside = mid;
                        } else {
                            inside = mid;
                        }
                    }
                    let r = 0.5 * (inside + outside);
                    off = off.max((r - 41.0).abs());
                    let n = facing(&lofted, Point3::new(0.0, 0.0, z) + dir * r);
                    turned = turned.max(n.dot(&dir).clamp(-1.0, 1.0).acos().to_degrees());
                    if let Some(b) = before {
                        step = step.max(n.dot(&b).clamp(-1.0, 1.0).acos().to_degrees());
                    }
                    before = Some(n);
                }
            }
            assert!(off < 0.01, "round {round}: the sheet's face stands {off} mm off the cylinder");
            assert!(turned < 0.3, "round {round}: it faces {turned} degrees off the cylinder's");
            assert!(step < 0.5, "round {round}: between two rays a tenth of a degree apart its facing turns {step} degrees");
        }
    }

    /// **Open chains are matched corner to corner by kind, as loops are** (backlog item 166):
    /// two chains with one corner each are laid with that corner on the same vertex, though a
    /// third between them has none and is spread by its length.
    #[test]
    fn open_chains_with_as_many_corners_are_matched_corner_to_corner_whatever_stands_between() {
        let bent = |at: f64, knee: f64| -> Vec<Point2<f64>> {
            let _ = at;
            vec![Point2::new(0.0, 0.0), Point2::new(knee, 0.0), Point2::new(knee, 20.0)]
        };
        let straight_chain: Vec<Point2<f64>> = (0..=8).map(|i| Point2::new(i as f64 * 5.0, 0.0)).collect();
        let laid = correspond_open(&[bent(0.0, 10.0), straight_chain, bent(0.0, 30.0)]);
        assert_eq!(laid.len(), 3);
        let n = laid[0].points.len();
        assert!(laid.iter().all(|s| s.points.len() == n), "every chain is given as many vertices");
        let corner_at = |s: &Resampled| -> Vec<usize> { (1..n - 1).filter(|j| s.corners[*j] && s.points[*j].y.abs() < 1e-9 && s.points[*j].x > 1.0 && (s.points[*j + 1].y - s.points[*j].y).abs() > 1e-9).collect() };
        let (first, third) = (corner_at(&laid[0]), corner_at(&laid[2]));
        assert_eq!(first.len(), 1, "the first chain's knee is kept: {:?}", laid[0].points);
        assert_eq!(first, third, "and lies on the same vertex as the third's");
        assert!((laid[0].points[first[0]] - Point2::new(10.0, 0.0)).norm() < 1e-9);
        assert!((laid[2].points[third[0]] - Point2::new(30.0, 0.0)).norm() < 1e-9);
    }

    /// **An open sheet is a distance where it is not folded**, and claims no room it lacks.
    #[test]
    fn a_thin_loft_along_open_curves_reads_a_distance() {
        let bent = |at: f64, lift: f64| -> Vec<Point3<f64>> {
            (0..=24)
                .map(|i| {
                    let a = std::f64::consts::PI * i as f64 / 24.0;
                    Point3::new(15.0 * a.cos(), 15.0 * a.sin() * lift - 5.0, at)
                })
                .collect()
        };
        let lofted = Lofted::walled(
            &[bent(0.0, 1.0), bent(40.0, 0.6)],
            straight(40.0),
            Vector3::x(),
            Smooth::Hermite,
            Some((&[(-1.5, 1.5), (-1.5, 1.5)], LoftWallKind::Open { round: true })),
        )
        .expect("two arcs loft thin");
        let points: Vec<Point3<f64>> = (0..80)
            .map(|i| Point3::new(-25.0 + (i % 11) as f64 * 5.0, -20.0 + (i % 7) as f64 * 6.0, -5.0 + (i % 13) as f64 * 4.0))
            .collect();
        let over = crate::overstatement(&lofted, &points, &crate::probe_directions(), 0.02, 1.5);
        assert!(over < 1e-6, "an open thin loft never claims room it lacks: {over}");
    }

    /// The field's gradient at `p`, by central differences a ten-thousandth of a millimetre apart.
    fn facing(field: &Lofted, p: Point3<f64>) -> Vector3<f64> {
        let h = 1e-4;
        let d = |v: Vector3<f64>| field.distance(p + v) - field.distance(p - v);
        Vector3::new(d(Vector3::x() * h), d(Vector3::y() * h), d(Vector3::z() * h)).normalize()
    }

    /// **A loft between round sections is one curved wall, not a strip a vertex.** Round a
    /// circle of 40 lofted to one of 20, on rays a tenth of a degree apart at three heights: the
    /// wall stands on the cone, faces as the cone does, and its facing turns between two
    /// neighbouring rays by what a round wall turns and no more. Read as the polygon of its
    /// sixty-four vertices it stood 0.047 mm inside the cone, faced 2.7 degrees off it, and
    /// turned five and a half degrees at every vertex -- which fails all three.
    #[test]
    fn a_round_lofts_wall_is_one_curved_surface_and_not_a_strip_a_vertex() {
        let lofted = Lofted::new(
            &[circle(40.0, 0.0, 720), circle(20.0, 100.0, 720)],
            straight(100.0),
            Vector3::x(),
            Smooth::Linear,
        )
        .expect("two circles loft");
        assert!(lofted.curve_reach() > 0.03, "a round section's curve stands off its polygon: {}", lofted.curve_reach());
        let rays = 3600;
        let (mut off, mut turned, mut step) = (0.0f64, 0.0f64, 0.0f64);
        for z in [12.0, 50.0, 88.0] {
            let mut before: Option<Vector3<f64>> = None;
            for k in 0..=rays {
                let a = TAU * k as f64 / rays as f64;
                let dir = Vector3::new(a.cos(), a.sin(), 0.0);
                let (mut inside, mut outside) = (0.0, 80.0);
                for _ in 0..60 {
                    let mid = 0.5 * (inside + outside);
                    if lofted.distance(Point3::new(0.0, 0.0, z) + dir * mid) > 0.0 {
                        outside = mid;
                    } else {
                        inside = mid;
                    }
                }
                let r = 0.5 * (inside + outside);
                off = off.max((r - (40.0 - 0.2 * z)).abs());
                let n = facing(&lofted, Point3::new(0.0, 0.0, z) + dir * r);
                let exact = Vector3::new(a.cos(), a.sin(), 0.2).normalize();
                turned = turned.max(n.dot(&exact).clamp(-1.0, 1.0).acos().to_degrees());
                if let Some(b) = before {
                    step = step.max(n.dot(&b).clamp(-1.0, 1.0).acos().to_degrees());
                }
                before = Some(n);
            }
        }
        assert!(off < 0.002, "the wall stands {off} mm off the cone");
        assert!(turned < 0.05, "the wall faces {turned} degrees off the cone's");
        assert!(step < 0.3, "between two rays a tenth of a degree apart the wall's facing turns {step} degrees");
    }

    /// A stadium in the plane `z = at`: two straight sides `2 * half` long, `2 * r` apart, closed
    /// by two half circles.
    fn stadium(half: f64, r: f64, at: f64) -> Vec<Point3<f64>> {
        let mut out = Vec::new();
        for (side, (cx, turn)) in [(half, -90.0), (-half, 90.0)].into_iter().enumerate() {
            let _ = side;
            for step in 0..=180 {
                let a = (turn + step as f64).to_radians();
                out.push(Point3::new(cx + r * a.cos(), r * a.sin(), at));
            }
        }
        out
    }

    /// **A straight side stays straight, an arc is read as an arc, and no reading is over.** A
    /// stadium lofted to itself is the solid a capsule of the plane makes along the path, whose
    /// distance is known in closed form: the distance to its middle line less its radius. Over a
    /// grid of points near and far, inside and out, clear of the two caps: the loft reads the
    /// same side of the surface, never more than the capsule does, and within a few millimetres
    /// of the surface the same distance to a thousandth. Far from it the reading may be short by
    /// twice what a curve stands off its polygon, which is the bound it takes for the parts of
    /// the section it did not read as curves.
    #[test]
    fn a_stadium_lofted_to_itself_reads_its_capsule_and_never_over() {
        let (half, r) = (30.0, 20.0);
        let lofted = Lofted::new(
            &[stadium(half, r, 0.0), stadium(half, r, 200.0)],
            straight(200.0),
            Vector3::x(),
            Smooth::Linear,
        )
        .expect("two stadiums loft");
        assert!((lofted.stretch() - 1.0).abs() < 1e-12, "nothing changes along the path: {}", lofted.stretch());
        let reach = lofted.curve_reach();
        assert!(reach > 0.0 && reach < 0.1, "the half circles' curves stand a little off their chords: {reach}");
        let capsule = |x: f64, y: f64| {
            let along = x.clamp(-half, half);
            ((x - along).powi(2) + y * y).sqrt() - r
        };
        let (mut over, mut short, mut near) = (0.0f64, 0.0f64, 0.0f64);
        for i in 0..161 {
            for j in 0..121 {
                // Off every line of symmetry, so no point is exactly as near two parts as one.
                let (x, y) = (-80.317 + i as f64 * 1.0037, -60.211 + j as f64 * 1.0041);
                let want = capsule(x, y);
                let got = lofted.distance(Point3::new(x, y, 100.0));
                if want.abs() > 1e-3 {
                    assert_eq!(got < 0.0, want < 0.0, "at ({x}, {y}) the loft reads {got} and the capsule {want}");
                }
                over = over.max(got.abs() - want.abs());
                short = short.max(want.abs() - got.abs());
                if want.abs() < 5.0 {
                    near = near.max((got - want).abs());
                }
            }
        }
        assert!(over < 1e-3, "the loft reads {over} mm more than there is");
        assert!(short < 2.0 * reach + 1e-3, "and {short} mm less at most, against twice the reach {reach}");
        assert!(near < 1e-3, "within five millimetres of the surface it is {near} mm off the capsule");
        // The straight sides, exactly: a point beside one reads its distance to the line.
        for x in [-25.0, -3.3, 14.2, 29.0] {
            let got = lofted.distance(Point3::new(x, r + 1.25, 100.0));
            assert!((got - 1.25).abs() < 1e-9, "beside the straight side at {x} the loft reads {got}");
        }
    }

    /// **What the shader is handed is the vertices and their corners, one packing.** A square's
    /// four vertices are all corners; a circle's are none; and a stadium's are the four where a
    /// straight side meets a half circle.
    #[test]
    fn a_section_is_packed_with_the_corners_its_curve_turns() {
        let marks = |sections: &[Vec<Point3<f64>>]| -> Vec<usize> {
            let lofted = Lofted::new(sections, straight(100.0), Vector3::x(), Smooth::Linear).expect("lofts");
            (0..2)
                .map(|k| {
                    let packed = lofted.section_packed(k);
                    assert_eq!(packed.len(), lofted.section_points(k).len());
                    assert!(packed.iter().all(|p| p.z == 0.0 || p.z == 1.0), "a mark is one or nought");
                    packed.iter().filter(|p| p.z == 1.0).count()
                })
                .collect()
        };
        assert_eq!(marks(&[square(20.0, 0.0), square(10.0, 100.0)]), [4, 4]);
        assert_eq!(marks(&[circle(20.0, 0.0, 720), circle(10.0, 100.0, 720)]), [0, 0]);
        assert_eq!(marks(&[stadium(30.0, 20.0, 0.0), stadium(15.0, 10.0, 100.0)]), [4, 4]);
    }
    /// **Along a bend a loft is read from the cubic through its centerline's walk, not from the
    /// walk's legs.** A ring of 10 lofted to itself round a quarter turn of 40 is a quarter of a
    /// torus, whose outer wall in the bend's own plane stands 50 from the bend's centre. On a
    /// walk of nine legs, ten degrees a joint: read from the cubic the wall is there to half a
    /// thousandth of a millimetre all the way round; read from the legs, which is what a
    /// centerline whose every joint is a corner gives, it dips 0.15 mm at the middle of each
    /// leg -- a band across the loft a joint.
    #[test]
    fn round_a_bend_a_loft_is_read_from_its_centerlines_cubic_and_not_its_legs() {
        let walk: Vec<Point3<f64>> =
            (0..=9).map(|k| (f64::from(k) * 10.0).to_radians()).map(|a| Point3::new(40.0 * a.cos(), 40.0 * a.sin(), 0.0)).collect();
        let ring = |centre: Point3<f64>, out: Vector3<f64>| -> Vec<Point3<f64>> {
            (0..720)
                .map(|i| TAU * i as f64 / 720.0)
                .map(|a| centre + out * (10.0 * a.cos()) + Vector3::z() * (10.0 * a.sin()))
                .collect()
        };
        // Each ring drawn square to the walk's own first and last leg, so that neither is read
        // as its projection: the walk leaves along a leg, five degrees off the bend it was cut from.
        let across = |from: Point3<f64>, to: Point3<f64>| {
            let along = (to - from).normalize();
            Vector3::new(along.y, -along.x, 0.0)
        };
        let sections = [ring(walk[0], across(walk[0], walk[1])), ring(walk[9], across(walk[8], walk[9]))];
        let furthest_off = |spine: Spine| -> f64 {
            let lofted = Lofted::new(&sections, spine, Vector3::z(), Smooth::Linear).expect("a ring lofts to itself round a bend");
            let mut off = 0.0f64;
            for step in 0..=100 {
                let a = (10.0 + 0.7 * f64::from(step)).to_radians();
                let dir = Vector3::new(a.cos(), a.sin(), 0.0);
                let (mut inside, mut outside) = (45.0, 55.0);
                for _ in 0..50 {
                    let mid = 0.5 * (inside + outside);
                    if lofted.distance(Point3::origin() + dir * mid) > 0.0 {
                        outside = mid;
                    } else {
                        inside = mid;
                    }
                }
                off = off.max((0.5 * (inside + outside) - 50.0).abs());
            }
            off
        };
        let from_the_cubic = furthest_off(Spine::with_corners(walk.clone(), vec![false; walk.len()]));
        let from_the_legs = furthest_off(Spine::new(walk));
        assert!(from_the_cubic < 0.005, "read from the cubic the wall stands {from_the_cubic} mm off the torus");
        assert!(from_the_legs > 0.1, "and from the legs {from_the_legs} mm, which is what this holds the cubic against");
    }
    /// A rectangle of half-sides `hx` and `hy` in the plane `z = at`, as its four corners.
    fn rectangle(hx: f64, hy: f64, at: f64) -> Vec<Point3<f64>> {
        vec![Point3::new(-hx, -hy, at), Point3::new(hx, -hy, at), Point3::new(hx, hy, at), Point3::new(-hx, hy, at)]
    }

    /// **Sections that have as many corners as each other are matched corner to corner,
    /// whatever the rest have.** A long rectangle, a square and a circle: the first two have
    /// four corners each and the third none, so not every section has as many, and all three
    /// used to be matched by arc -- which put the rectangle's corners where its perimeter is cut
    /// three eighths and a half of the way round and the square's where its own is cut a quarter
    /// and a half, on different vertices. Now the rectangle's and the square's corners are the
    /// same four vertices, and the circle has as many vertices as they and no corner.
    #[test]
    fn corners_run_to_corners_between_the_sections_that_have_as_many() {
        let flat = |points: Vec<Point3<f64>>| -> Vec<Point2<f64>> { points.iter().map(|p| Point2::new(p.x, p.y)).collect() };
        let (long, square, round) = (flat(rectangle(30.0, 10.0, 0.0)), flat(rectangle(20.0, 20.0, 0.0)), flat(circle(15.0, 0.0, 720)));
        let out = correspond(&[long.clone(), square.clone(), round]);
        assert!(out.iter().all(|s| s.points.len() == LOFT_SAMPLES), "every section has as many vertices");
        let marked = |k: usize| -> Vec<usize> { (0..out[k].corners.len()).filter(|j| out[k].corners[*j]).collect() };
        assert_eq!(marked(0).len(), 4, "the rectangle keeps its four corners");
        assert_eq!(marked(0), marked(1), "and the square's are the same four vertices");
        assert!(marked(2).is_empty(), "the circle has none");
        // Each marked vertex is a drawn corner of its own section, and corner runs to the corner
        // on its own side: the same signs in both.
        for j in marked(0) {
            let (a, b) = (out[0].points[j], out[1].points[j]);
            assert!(long.iter().any(|c| (c - a).norm() < 1e-9), "vertex {j} of the rectangle is {a:?}");
            assert!(square.iter().any(|c| (c - b).norm() < 1e-9), "vertex {j} of the square is {b:?}");
            assert!(a.x * b.x > 0.0 && a.y * b.y > 0.0, "and they are the corners on one side: {a:?} and {b:?}");
        }
    }

    /// **An edge runs from a corner to the corner it was drawn to meet, past a round section
    /// further along.** The same three sections lofted straight: half way from the rectangle to
    /// the square, the middle of the line joining a corner of one to the corner of the other on
    /// its side is on the solid's edge. Matched by arc it was not -- the rectangle's corner ran to
    /// a place part way along the square's side, and the square's own corner came from part way
    /// along the rectangle's.
    #[test]
    fn an_edge_runs_from_a_corner_to_the_corner_it_was_drawn_to_meet() {
        let lofted = Lofted::new(
            &[rectangle(30.0, 10.0, 0.0), rectangle(20.0, 20.0, 100.0), circle(15.0, 200.0, 720)],
            straight(200.0),
            Vector3::x(),
            Smooth::Linear,
        )
        .expect("a rectangle, a square and a circle loft");
        for (sx, sy) in [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)] {
            let edge = Point3::new(sx * 25.0, sy * 15.0, 50.0);
            assert!(lofted.distance(edge).abs() < 1e-6, "the edge's middle reads {}", lofted.distance(edge));
            let out = Vector3::new(sx, sy, 0.0).normalize();
            assert!(lofted.distance(edge + out * 0.5) > 0.0, "and just outside it is outside");
            assert!(lofted.distance(edge - out * 0.5) < 0.0, "and just inside it is inside");
        }
    }
}

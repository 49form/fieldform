// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! A profile carried along a curve — the general case of a pipe.
//!
//! `Node::Pipe` sweeps a circle and never has to ask which way is up, because a circle is the
//! same whichever way it is held. Any other profile has to be *oriented* at every point of the
//! spine, continuously, and that orientation is the whole of what this module adds to the two
//! things it composes: a [`Profile`], which already answers a 2D signed distance, and a
//! [`Spine`], which already answers the nearest point and how far along it is.
//! the sweep-spec design note carries the decisions.
//!
//! # The frame is rotation-minimising, and the alternatives were rejected by name
//!
//! Frenet's normal flips at every inflection. A fixed up-vector spins the section through a full
//! turn wherever the spine's tangent passes through it — plausible geometry, wrong shape, nothing
//! reporting it, which is the failure D8 exists to name. A rotation-minimising frame is carried
//! along the curve by parallel transport, so the section turns only as much as the curve forces
//! it to: what a hand holding a profile does. Computed once per spine sample by double reflection
//! (Wang, Jüttler, Zheng and Bosch, 2008), which is exact for a polyline.
//!
//! # The bound
//!
//! Section planes are parallel on a straight run and converge on the inside of a bend, so the map
//! from a point to how far along the path it is stretches by up to `1 / (1 − κ·r)` — tube
//! coordinates' own Jacobian. Past `κ·r = 1` the section is wider than the bend and the sweep
//! folds through itself; that is refused rather than bounded.
//!
//! **The stretch is the arc's alone.** In a rotation-minimising frame the section's own two
//! coordinates change at exactly the rate a point moves, however the path bends, so a reading
//! taken in the section is a true distance and only what reads the arc -- the caps, and a law
//! that changes the section along the way -- is stretched. A section held square under the plain
//! law is therefore read as it is, with the caps divided where they are read from inside, in the
//! tube about the spine where every point has one nearest place ([`tube_radius`]); beyond the
//! tube it reads no more than the tube allows. A polyline's frame leans off its segments toward
//! the joints and, off a plane, twists about them, and the reading gives up what those can
//! account for ([`frame_tilt`]). Everything else divides its whole value by the stretch, as a
//! twist and an attractor divide by theirs. Both report [`Normalization::LowerBound`].
//! The sweep spec §4 carries the argument.

use crate::{Normalization, ScalarField, Spine};
use nalgebra::{Matrix3, Point2, Point3, Vector3};

/// How the section is held as it travels — the kernel's side of `fieldform_scene::Section`.
///
/// **Two shapes of answer, not three.** Square is the original: the section is perpendicular to
/// the path everywhere and the evaluation can find it from the *nearest point* on the spine,
/// which is one profile reading per sample. The other two hold the section at some angle to the
/// path, and then the nearest point is no longer the section a point belongs to — what is, is
/// the section plane that *contains* it, which has to be solved for segment by segment. So they
/// share one evaluation and Square keeps its own.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Held {
    /// Perpendicular to the path, turning with it.
    Square,
    /// Flush with the profile's own plane at the start, carrying that tilt relative to the path
    /// the whole way. Given as the profile's basis; the tilt itself is worked out once, against
    /// the frame's first sample, and carried by the frame from there.
    Flush {
        /// The profile plane's unit normal, in world space.
        normal: Vector3<f64>,
        /// The profile's own `+u` axis, a unit vector in its plane, in world space.
        u: Vector3<f64>,
        /// The profile's own `+v` axis, completing the basis with `u` and `normal`.
        v: Vector3<f64>,
    },
    /// Never turns. One section basis for the whole path: the profile's own.
    Parallel {
        /// The profile plane's unit normal, in world space.
        normal: Vector3<f64>,
        /// The profile's own `+u` axis, a unit vector in its plane, in world space.
        u: Vector3<f64>,
        /// The profile's own `+v` axis, completing the basis with `u` and `normal`.
        v: Vector3<f64>,
    },
}

/// How a section changes size along the path -- the sweep v2 spec §2.
///
/// **Two, because they answer different questions and each is one line in the leaf.** Scale
/// keeps the section's shape and is what a guide rail will drive; a draft leans every wall at
/// one angle, which is what a moulded part wants and what the extrude's draft already is --
/// the two are **one construction**, so a drafted sweep along a straight path is the drafted
/// extrude of the same section.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Taper {
    /// The section keeps its drawn size the whole way.
    None,
    /// The section is `end` times its drawn size where the path ends, following the law.
    Scale {
        /// The scale at the window's end, as a factor of the drawn size; 1 is no change.
        end: f64,
    },
    /// Every wall leans out by this angle's tangent per millimetre of path. A constant angle
    /// by definition, so it does not follow the law.
    Draft {
        /// The tangent of the draft angle: millimetres outward per millimetre of path, negative
        /// for a draft inward.
        tangent: f64,
    },
}

/// How a section changes as it travels: its taper, its turn about the path, the law that
/// distributes both, and the stretch of path the solid occupies.
///
/// The one mechanism of the sweep v2 spec §2: with `f` the fraction of the way along the
/// window, the section at `f` is the outline scaled by `s(f) = 1 + (end − 1)·shape(f)` about
/// the point the path carries it by, then turned by `θ(f) = twist·shape(f)`. Built as a
/// function of arc fraction and not baked into the field, so a guide rail (V2) can drive the
/// same two numbers from a curve instead.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SectionLaw {
    /// How the section changes size along the window.
    pub taper: Taper,
    /// Whether a draft rounds the section's corners or mitres them -- the same choice an
    /// extrude carries, because a drafted sweep along a straight path *is* the drafted
    /// extrude. Nothing for a scale, which moves no wall along its own normal.
    pub corners: fieldform_scene::Corners,
    /// How far the section turns about the path over the window, in radians, positive from
    /// the section's `+u` toward its `+v`.
    pub twist: f64,
    /// How the scale and the turn are distributed along the window.
    pub shape: fieldform_scene::RampShape,
    /// Where along the spine the solid runs, as fractions of its length: `(0, 1)` is all of it.
    pub window: (f64, f64),
    /// How fast the section's mitred corners move per millimetre its walls do: the longest
    /// mitre vector (`Footprint::mitre_rate`), read only by a draft that mitres. One otherwise,
    /// and a property of the section rather than of the law, so it is set by whoever holds both
    /// ([`SectionLaw::with_mitre`]) and ignored by [`SectionLaw::is_plain`].
    pub mitre: f64,
}

impl Default for SectionLaw {
    fn default() -> Self {
        Self {
            taper: Taper::None,
            corners: fieldform_scene::Corners::default(),
            twist: 0.0,
            shape: fieldform_scene::RampShape::Linear,
            window: (0.0, 1.0),
            mitre: 1.0,
        }
    }
}

impl SectionLaw {
    /// Whether this is the law every sweep had before there was one: no taper, no turn, the
    /// whole path. A sweep under it is the sweep it always was, byte for byte in the shader.
    pub(crate) fn is_plain(&self) -> bool {
        Self { mitre: 1.0, ..*self } == Self::default()
    }

    /// The same law for a section whose longest mitre vector is `mitre`.
    pub(crate) fn with_mitre(self, mitre: f64) -> Self {
        Self { mitre: mitre.max(1.0), ..self }
    }

    /// The same window, said as fractions of a path `this` long where it was meant of one
    /// `measured` long.
    ///
    /// **One window at every tolerance.** A compile flattens the path at its own tolerance, and a
    /// coarser flattening is a shorter path, so the same fractions put the window's ends a few
    /// hundredths of a millimetre apart from one compile to the next -- 0.055 mm at the end of the
    /// display check's turned sweep, between a picture and a measurement of it. Measured on the
    /// path flattened at the default tolerance, as the shader measures it, the window is the same
    /// millimetres whatever this compile's tolerance. Held to the path, so a window to its end
    /// still runs to this path's end.
    pub(crate) fn measured_on(self, measured: f64, this: f64) -> Self {
        if !(measured > 0.0 && this > 0.0) || self.window == (0.0, 1.0) {
            return self;
        }
        let k = measured / this;
        let (p0, p1) = self.window;
        let end = if p1 >= 1.0 { 1.0 } else { (p1 * k).min(1.0) };
        Self { window: ((p0 * k).min(1.0), end), ..self }
    }

    /// How far the boundary moves per millimetre of path under a draft: the draft's tangent,
    /// times the longest mitre where the corners are mitred -- a wall moves out at `tan α` and a
    /// mitred corner along its mitre, `|m|` times as far. Nought without a draft.
    fn draft_rate(&self) -> f64 {
        match self.taper {
            Taper::Draft { tangent } if !self.corners.is_default() => tangent * self.mitre,
            Taper::Draft { tangent } => tangent,
            _ => 0.0,
        }
    }

    /// The scale at a fraction `f` of the way along the window.
    pub(crate) fn scale_at(&self, f: f64) -> f64 {
        match self.taper {
            Taper::Scale { end } => 1.0 + (end - 1.0) * self.shape.apply(f),
            _ => 1.0,
        }
    }

    /// The turn at a fraction `f` of the way along the window, in radians.
    pub(crate) fn turn_at(&self, f: f64) -> f64 {
        self.twist * self.shape.apply(f)
    }

    /// The scale at the two ends of the window, least first: the scale is monotone in the
    /// law, so these are its extremes.
    fn scale_range(&self) -> (f64, f64) {
        match self.taper {
            Taper::Scale { end } => (end.min(1.0), end.max(1.0)),
            _ => (1.0, 1.0),
        }
    }

    /// How far a section that reaches `reach` from the point carrying it can get from that
    /// point under this law, over a window `run` long: the furthest the scale takes it, plus
    /// the whole of a draft's offset outward. **What the fold refusal, the bound and the
    /// extent all measure by**, which is why it is one function.
    pub(crate) fn reach_under(&self, reach: f64, run: f64) -> f64 {
        let grown = (run * self.draft_rate()).max(0.0);
        self.scale_range().1 * reach + grown
    }

    /// What the law adds to the bend's stretch: `√(1 + K²)`, with `K` how fast the reading can
    /// change along the path -- the sweep v2 spec §3: `|s′|·r + |θ′|ρ + |tan α|`, the law's
    /// slopes bounded by its shape's steepest over the window's length. One under the plain law.
    ///
    /// **The scale's term is the reach, proved 2026-10-16, and was `2ρ/s_min + r` before.** A
    /// scaled section reads `g = s·D(q/s)`, so `∂g/∂s = D(x) − x·∇D(x)` at `x = q/s`; with `c` the
    /// nearest point of the outline to `x` and `n` the unit vector from it, `D = ±|x − c|` and
    /// `∇D = ±n`, so `D − x·∇D = ∓n·c`, whose size is at most `|c|`, the outline's reach. That
    /// holds wherever `∇D` exists, outside and in, far from the section and at it, for a closed
    /// outline and for a wall (whose band moves the same way and whose reach counts its
    /// thickness). The old term bounded `D(x)` and `x·∇D` each by `|x| + r` and took `|x|` up to
    /// the solid's reach over its least scale -- two places that never coincide -- and on the
    /// owner's wing, narrowing to a hundredth, divided the reading by 82.9 where this divides by
    /// 1.05 (backlog item 114): the body was drawn 82 thresholds proud of itself, the seam with
    /// its neighbour stepped, and every sharp edge wore a tube of false hits. The twist's term
    /// still takes `ρ` to the solid's reach, which is the one place a local bound (backlog item 50)
    /// is still owed here.
    pub(crate) fn stretch_along(&self, reach: f64, run: f64) -> f64 {
        let along = self.rate_along(reach, run);
        (1.0 + along * along).sqrt()
    }

    /// How fast the law turns the section about its own middle, in radians per millimetre of
    /// path at the steepest of its shape: the part of [`Self::rate_along`] that grows with how
    /// far from the path a point is. Nought without a twist.
    pub(crate) fn turn_rate(&self, run: f64) -> f64 {
        if run.is_nan() || run <= 0.0 {
            return 0.0;
        }
        self.shape.slope_factor() * self.twist.abs() / run
    }

    /// `K` itself: how fast the section's reading can change per millimetre of path under this
    /// law. Apart from [`Self::stretch_along`] because a landing on the section that contains
    /// the point adds the frame's own lean to it before the square root is taken
    /// ([`LandingBend::stretch`]).
    pub(crate) fn rate_along(&self, reach: f64, run: f64) -> f64 {
        if !(run > 0.0) {
            return 0.0;
        }
        let k = self.shape.slope_factor();
        let rho_max = self.reach_under(reach, run);
        let scale_rate = match self.taper {
            Taper::Scale { end } => k * (end - 1.0).abs() / run,
            _ => 0.0,
        };
        let turn_rate = k * self.twist.abs() / run;
        // The draft's term is how fast the boundary moves, which for a mitred section is its
        // corners' rate (`draft_rate`): divided by the walls' alone, a square drafted 25° and
        // mitred claimed 0.495 mm more room than there was outside a corner.
        let lean = self.draft_rate().abs();
        scale_rate * reach + turn_rate * rho_max + lean
    }
}

/// Why a sweep could not be built.
#[derive(Clone, Debug, PartialEq)]
pub enum SweepError {
    /// A taper that makes the section nothing before the path ends: a scale at or below nought,
    /// or a draft inward by more than the section is deep.
    TaperClosesTheSection {
        /// What was asked for, as the panel shows it.
        asked: String,
    },
    /// A section held parallel never turns, so it has no axis to twist about.
    TwistOnAParallelSection,
    /// A path that closes on itself has no start for a law to run from and no end for it to
    /// reach, so its section cannot taper, turn or be cut short.
    LawOnAClosedPath,
    /// A window that starts where it ends, runs backwards, or lies off the path.
    EmptyWindow {
        /// Where the window starts, in per cent of the path's length.
        start: f64,
        /// Where it ends, in per cent of the path's length.
        end: f64,
    },
    /// A draft pushes a section's boundary out from its inside, and an open wall has none.
    DraftOnAnOpenWall,
    /// A draft that mitres the section's corners and moves its walls past where the mitred
    /// outline first crosses itself, before the end of the path -- which the walk would read as
    /// a different solid with no message. The extrude's `DraftCrossesTheSection`, worded alike.
    DraftCrossesTheSection {
        /// The draft asked for, in degrees, and which way it leans the walls.
        degrees: f64,
        /// "inward" or "outward".
        way: &'static str,
        /// How far the walls may move before the outline crosses itself, in millimetres.
        room: f64,
        /// How far along the path that is reached.
        along: f64,
        /// The run of path the draft is applied over.
        length: f64,
        /// The steepest draft that keeps the outline whole over that run, in degrees.
        fits: f64,
    },
    /// A draft asked to mitre the corners of a **wall**, which V1 does not do.
    ///
    /// A band has two faces, and a draft moves both outward along their own normals. Mitring
    /// means mitring both, which is two displaced walks per query on each side and wants its
    /// own spec. The version that shipped briefly mitred the loop and folded an unchanged band
    /// about it, which slid the band instead of growing it — so a wall drafted the same amount
    /// was a different thickness depending on a corner toggle. Refused rather than rounded
    /// quietly, because a block that says Sharp and draws Round is the kind of wrong nothing
    /// reports.
    SharpCornersOnAWall,
    /// A spine with fewer than two distinct points has no direction to carry anything along.
    SpineHasNoLength,
    /// The profile reaches further from the spine than the spine's tightest bend is wide.
    ///
    /// Past this the sweep folds through itself and the nearest spine point stops being unique,
    /// so there is no field to state a bound for. Both numbers are reported because either one
    /// is the fix: shrink the profile, or ease the bend.
    FoldsThroughItself {
        /// The tightest curvature on the spine, per millimetre.
        curvature: f64,
        /// How far the profile reaches from its origin, in millimetres.
        reach: f64,
    },
    /// The path runs too nearly *along* the section rather than through it.
    ///
    /// A section held at an angle to the path is swept by sliding it along the path, so the path
    /// has to cross it: as the angle approaches a right angle the same profile smears out
    /// without bound and the sweep has no thickness to speak of. Refused rather than bounded,
    /// the way a fold is.
    SectionAlmostAlongThePath {
        /// The worst angle anywhere on the path, in degrees from square to the section.
        degrees: f64,
    },
    /// A section started flush reaches further from the path than its own planes stay apart.
    ///
    /// A tilted section's planes cross one another nearer the path than a square one's do: at
    /// the cosine of the tilt over how fast the path turns them, measured in the section's
    /// plane. Past there the sweep folds through itself, as a square section's does past the
    /// middle of its bend, and no divisor bounds a reading. Both numbers are reported because
    /// either one is the fix.
    ///
    /// **Refused for now, the owner's ruling of 2026-11-23**, while what such sweeps are drawn
    /// for is looked at. Until then it was built, and divided by the number it always had.
    /// The planes' turn is read within each leg of the path as it is flattened, so a corner
    /// with a short leg beside it closes them in a few millimetres out, and a flush section
    /// carried round such a corner is refused where a square one is not.
    FlushSectionFoldsThroughItself {
        /// How far the section reaches from the path, in millimetres.
        reach: f64,
        /// How far from the path, in the section's plane, its planes first cross one another.
        closes: f64,
    },
}

impl std::fmt::Display for SweepError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SweepError::SpineHasNoLength => {
                write!(f, "the spine has no length, so there is nothing to sweep along")
            }
            SweepError::TaperClosesTheSection { asked } => write!(
                f,
                "the taper ({asked}) closes the section to nothing before the end of the path \
                 \u{2014} shorten the path or ease the taper"
            ),
            SweepError::TwistOnAParallelSection => write!(
                f,
                "a section held parallel never turns, so it has no axis to twist about \u{2014} \
                 hold it square to the path, or flush with its start"
            ),
            SweepError::LawOnAClosedPath => write!(
                f,
                "a path that closes on itself has no start for a taper, a twist or an extent \
                 to run from"
            ),
            SweepError::EmptyWindow { start, end } => write!(
                f,
                "the extent runs from {start:.0}% to {end:.0}% of the path, which is nothing of \
                 it \u{2014} the start must come before the end, both between 0 and 100"
            ),
            SweepError::SharpCornersOnAWall => write!(
                f,
                "a draft can only mitre the corners of a closed profile, not of a wall \u{2014} \
                 a band has two faces and mitring both is not built yet; round its corners, or \
                 draft the profile the wall runs along instead"
            ),
            SweepError::DraftCrossesTheSection { degrees, way, room, along, length, fits } => write!(
                f,
                "the draft ({degrees:.1}\u{b0} {way}) makes the mitred outline cross itself \
                 before the end of the solid \u{2014} the walls have moved {room:.2} mm by \
                 {along:.2} mm along a path of {length:.2} mm; ease the draft under \
                 {fits:.1}\u{b0}, shorten the path, or round the corners"
            ),
            SweepError::DraftOnAnOpenWall => write!(
                f,
                "a draft pushes a section's walls out from its inside, and an open wall has \
                 none \u{2014} scale it instead, or close the chain"
            ),
            SweepError::SectionAlmostAlongThePath { degrees } => write!(
                f,
                "the path runs {degrees:.0}\u{00b0} off square to the section it carries, which \
                 is so nearly along it that the sweep has no thickness \u{2014} turn the profile \
                 toward the path, or hold the section square to it"
            ),
            SweepError::FlushSectionFoldsThroughItself { reach, closes } => write!(
                f,
                "the section reaches {reach:.2} mm from the path and, started flush as it is, \
                 its planes cross one another {closes:.2} mm from the path, so the sweep would \
                 fold through itself \u{2014} shrink the profile, ease the bend, or hold the \
                 section square to the path"
            ),
            SweepError::FoldsThroughItself { curvature, reach } => write!(
                f,
                "the profile reaches {reach:.2} mm from the spine and the spine's tightest bend \
                 has a radius of {:.2} mm, so the sweep would fold through itself — shrink the \
                 profile or ease the bend",
                1.0 / curvature
            ),
        }
    }
}

impl std::error::Error for SweepError {}

/// A rotation-minimising frame along a spine: one tangent and one normal per sample.
///
/// Built once, beside the spine, and read by segment. The binormal is not stored because it is
/// `T × N` and storing it would be a third number that could disagree with the other two.
#[derive(Clone, Debug)]
pub struct SpineFrame {
    tangents: Vec<Vector3<f64>>,
    normals: Vec<Vector3<f64>>,
}

impl SpineFrame {
    /// The frame along `spine`, seeded so the normal at the start is as close to `seed` as the
    /// tangent allows.
    ///
    /// `None` for a spine with no direction. The seed is what lets a profile start as it was
    /// drawn: its own first in-plane axis, projected out of the start tangent.
    pub(crate) fn along(spine: &Spine, seed: Vector3<f64>) -> Option<Self> {
        let points = spine.points();
        if points.len() < 2 {
            return None;
        }
        let tangents = sample_tangents(points)?;

        // The seed, made perpendicular to the first tangent. If it lay along the tangent there
        // is no preferred direction and any perpendicular will do — the frame is then carried
        // from an arbitrary but *continuous* start, which is the property that matters.
        let t0 = tangents[0];
        let mut n0 = seed - t0 * seed.dot(&t0);
        if n0.norm_squared() < 1e-12 {
            n0 = any_perpendicular(t0);
        }
        let mut normals = Vec::with_capacity(points.len());
        normals.push(n0.normalize());

        // Double reflection. Each step reflects the previous normal across the plane bisecting
        // the chord, then across the plane bisecting the tangents' difference — two reflections
        // make a rotation, and this one is the rotation that carries `t_i` to `t_{i+1}` with no
        // component about the tangent, which is what "minimising" means. Exact on a polyline.
        for i in 0..points.len() - 1 {
            let v1 = points[i + 1] - points[i];
            let c1 = v1.norm_squared();
            let r = normals[i];
            if c1 < 1e-18 {
                normals.push(r);
                continue;
            }
            let r_l = r - v1 * (2.0 / c1 * v1.dot(&r));
            let t_l = tangents[i] - v1 * (2.0 / c1 * v1.dot(&tangents[i]));
            let v2 = tangents[i + 1] - t_l;
            let c2 = v2.norm_squared();
            let next = if c2 < 1e-18 { r_l } else { r_l - v2 * (2.0 / c2 * v2.dot(&r_l)) };
            // Re-squared against the tangent it belongs with: the arithmetic above is exact in
            // exact arithmetic, and a thousand samples of rounding are not.
            let t = tangents[i + 1];
            let next = next - t * next.dot(&t);
            normals.push(next.try_normalize(1e-12).unwrap_or(r));
        }
        Some(Self { tangents, normals })
    }

    /// The tangent and normal at an arc length, interpolated within the segment it falls in.
    ///
    /// Read by the same segment `Spine::nearest` reported its arc length from, so the frame and
    /// the nearest point cannot disagree about which piece of the curve they are on.
    pub(crate) fn at(&self, spine: &Spine, arc: f64) -> (Vector3<f64>, Vector3<f64>) {
        let (i, f) = spine.segment_at(arc);
        self.within(i, f)
    }

    /// The tangent and normal a fraction `f` of the way along segment `i`: what [`Self::at`]
    /// reads, and what [`frame_tilt`] samples.
    fn within(&self, i: usize, f: f64) -> (Vector3<f64>, Vector3<f64>) {
        let j = (i + 1).min(self.tangents.len() - 1);
        let t = (self.tangents[i] * (1.0 - f) + self.tangents[j] * f)
            .try_normalize(1e-12)
            .unwrap_or(self.tangents[i]);
        let n = self.normals[i] * (1.0 - f) + self.normals[j] * f;
        let n = n - t * n.dot(&t);
        let n = n.try_normalize(1e-12).unwrap_or(self.normals[i]);
        (t, n)
    }

    /// The normal at each sample, in order — what the shader is handed.
    pub(crate) fn normals(&self) -> &[Vector3<f64>] {
        &self.normals
    }

    /// The tangent at each sample: the frame's own, which the cubic a section is read from
    /// leaves and arrives along ([`leg_bulge`]).
    pub(crate) fn tangents(&self) -> &[Vector3<f64>] {
        &self.tangents
    }
}

/// A unit tangent at each sample: the segment's direction at the ends, and the mean of the two
/// adjacent segments' directions in between, so the frame turns smoothly through a joint rather
/// than jumping at it.
///
/// **A closed spine has no ends**, so its first and last samples, which are the same point, are
/// the joint between its last segment and its first like any other. Read as an open path's ends
/// they were not: the frame left along the first leg and arrived along the last, turning the
/// whole corner at once where the path closes, and a 60 mm square round a hexagon claimed 13 mm
/// more room than there was there. The shader's `sweep_tangent` wraps the same way.
fn sample_tangents(points: &[Point3<f64>]) -> Option<Vec<Vector3<f64>>> {
    let n = points.len();
    let seg = |i: usize| (points[i + 1] - points[i]).try_normalize(1e-12);
    let closed = closes(points);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let before = if i > 0 { seg(i - 1) } else if closed { seg(n - 2) } else { None };
        let after = if i + 1 < n { seg(i) } else if closed { seg(0) } else { None };
        let t = match (before, after) {
            (Some(a), Some(b)) => (a + b).try_normalize(1e-12).or(Some(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => out.last().copied(),
        };
        out.push(t?);
    }
    Some(out)
}

/// How far the curve a spine was walked from stands off leg `i` a fraction `f` along it, as a
/// cubic through the leg's two joints has it: the joint's own tangent at each end where the walk
/// made the joint, and the leg's own direction where the curve has a corner there
/// ([`Spine::is_corner`]). Nought at both joints. The shader's `spine_bulge`, to the line.
///
/// **A section read from the leg alone is faceted.** Its walls are flat along every leg and turn
/// a corner at every joint, as a tube round a polyline does, and the corner is the walk's angle.
/// The viewport's walk is not always as fine as its rung asks -- a floor on the walk's tolerance
/// stops it first on a tight bend, at a degree and a half on the owner's bend at every rung --
/// and on a mirror finish that reads as a stripe at every joint, the reflection turning twice
/// as far. Lowering the floor took the stripes out and cost an Enchilada still of a pipe nearly
/// four times as long (2.2 s to 8.2 s) and its drafts twice; read from the cubic, the walls turn
/// smoothly through every joint on the same points, and the largest step down the owner's
/// curved wall fell from nine levels to two.
pub(crate) fn leg_bulge(spine: &Spine, tangents: &[Vector3<f64>], i: usize, f: f64) -> Vector3<f64> {
    let (e, len, ta, tb) = leg_ends(spine, tangents, i);
    cubic_off_the_leg(e, len, ta, tb, f)
}

/// The most the walk's cubic stands off any of its legs: `4/27` of a leg's length times how far
/// each end's tangent turns off the leg, which is what `h10` and `h11` reach at their largest.
///
/// **What every bound by the distance from the legs owes the cubic.** Nothing of the solid is
/// further from the path than the section's reach -- from the path the cubic draws, which is up
/// to this far from the legs the distance is measured to. So wherever a reading is held to that
/// distance less the reach, or a tube is judged wider than the solid, the reach is lengthened by
/// this. A degree and a half of joint on a 20 mm bend is two thousandths of a millimetre; the
/// parity gate's quarter-millimetre walks reach a third of one, and held to the bare reach there
/// a flush section's draft stood 0.088 mm off the kernel's surface, past its bake's margin.
pub(crate) fn walk_bulge(spine: &Spine, tangents: &[Vector3<f64>]) -> f64 {
    (0..spine.points().len().saturating_sub(1))
        .map(|i| {
            let (e, len, ta, tb) = leg_ends(spine, tangents, i);
            let along = if len > 1e-300 { e / len } else { ta };
            4.0 / 27.0 * len * ((ta - along).norm() + (tb - along).norm())
        })
        .fold(0.0, f64::max)
}

/// The cubic's own direction there, unnormalised: what moves along it as `f` does.
fn leg_heading(spine: &Spine, tangents: &[Vector3<f64>], i: usize, f: f64) -> Vector3<f64> {
    let (e, len, ta, tb) = leg_ends(spine, tangents, i);
    let f2 = f * f;
    (ta * (3.0 * f2 - 4.0 * f + 1.0) + tb * (3.0 * f2 - 2.0 * f)) * len + e * (6.0 * f - 6.0 * f2)
}

/// Leg `i`, its length, and the tangent the cubic leaves and arrives along.
fn leg_ends(spine: &Spine, tangents: &[Vector3<f64>], i: usize) -> (Vector3<f64>, f64, Vector3<f64>, Vector3<f64>) {
    let pts = spine.points();
    let e = pts[i + 1] - pts[i];
    let len = e.norm();
    let along = if len > 1e-300 { e / len } else { tangents[i] };
    let j = (i + 1).min(tangents.len() - 1);
    let ta = if spine.is_corner(i) { along } else { tangents[i] };
    let tb = if spine.is_corner(j) { along } else { tangents[j] };
    (e, len, ta, tb)
}

/// The Hermite cubic from the leg's start to its end with tangents `ta` and `tb` scaled by its
/// length, less the leg: `h10 T_a L + h11 T_b L + (h01 - f) E`.
fn cubic_off_the_leg(e: Vector3<f64>, len: f64, ta: Vector3<f64>, tb: Vector3<f64>, f: f64) -> Vector3<f64> {
    let f2 = f * f;
    let f3 = f2 * f;
    (ta * (f3 - 2.0 * f2 + f) + tb * (f3 - f2)) * len + e * (3.0 * f2 - 2.0 * f3 - f)
}

/// Whether a polyline closes on itself: three points or more, the last on the first -- the rule
/// the sweep reads a closed path by.
fn closes(points: &[Point3<f64>]) -> bool {
    let n = points.len();
    n > 2 && (points[0] - points[n - 1]).norm_squared() < 1e-18
}

fn any_perpendicular(t: Vector3<f64>) -> Vector3<f64> {
    let axis = if t.x.abs() < 0.9 { Vector3::x() } else { Vector3::y() };
    t.cross(&axis)
}

/// What a landing on the section that contains the point owes the polyline it is made on.
///
/// A point is landed where the plane of a section passes through it, and between two joints
/// those planes are the mix of the two joints' own. Three things about that mix bound how fast
/// a reading taken there can rise, and all three belong to the polyline and its frame rather
/// than to the curve the polyline stands for:
///
/// - **how fast the planes turn within a leg**, which is what stretches the arc. Read between
///   the two joints of one leg, not at a joint over the mean of its two legs as
///   [`max_curvature`] reads it: on an even cut the two agree, and on an uneven one the planes
///   of a short leg between two long ones turn several times faster than its joints suggest.
///   Measured: just inside a cap on a path with every third point taken out, the reading rose
///   2.78 where the bend read at the joints allowed 1.85;
/// - **how far the frame leans off a leg**, because a leg runs across its sections' planes at
///   that lean, so the section's two coordinates slide as a point moves along the path;
/// - **how fast the frame turns about its own tangent**, which turns a point in its section as
///   it moves along. Nought for a frame carried exactly; what interpolating the normal between
///   two joints leaves, sampled as [`frame_tilt`] samples the twist's range.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LandingBend {
    /// The least cosine between a leg and the frame's tangent anywhere along it.
    pub cos: f64,
    /// How fast the section planes turn within a leg, at most: radians a millimetre.
    pub within: f64,
    /// How fast the frame turns about its own tangent, at most: radians a millimetre. For a
    /// section started flush, how fast its two axes turn in its own plane.
    pub twist: f64,
    /// The most squarely the path crosses the section anywhere: one for a section held square,
    /// the cosine of its tilt for one started flush.
    pub lean: f64,
}

/// The planes of a section started flush, one at each point of the path, facing along it: the
/// section's plane normal as the frame carries it there. `ua` and `vb` are the section's two
/// axes written in the frame ([`flush_in_the_frame`]).
///
/// **Between two joints the plane's normal is the mix of the two joints' own**, as the frame's
/// tangent is, so that the plane through a point is a root of a quadratic on each leg and the
/// two sides of a joint read one plane. That differs from the frame carried exactly by the
/// square of a leg's turn, which is inside what flattening the path already costs.
pub(crate) fn flush_planes(frame: &SpineFrame, ua: Vector3<f64>, vb: Vector3<f64>) -> Vec<Vector3<f64>> {
    let across = ua.cross(&vb);
    // Facing along the path, so that a point is behind a plane it has passed.
    let along = if across.x < 0.0 { -1.0 } else { 1.0 };
    frame
        .tangents
        .iter()
        .zip(&frame.normals)
        .map(|(t, n)| Matrix3::from_columns(&[*t, *n, t.cross(n)]) * across * along)
        .collect()
}

/// A section's two axes, given in the world, written in the frame where the path starts: what
/// the frame then carries, so the section keeps the tilt it was drawn at.
pub(crate) fn flush_in_the_frame(
    frame: &SpineFrame,
    u: Vector3<f64>,
    v: Vector3<f64>,
) -> (Vector3<f64>, Vector3<f64>) {
    let (t0, n0) = (frame.tangents[0], frame.normals[0]);
    let into = Matrix3::from_columns(&[t0, n0, t0.cross(&n0)]).transpose();
    (into * u, into * v)
}

/// A flush section a fraction `f` along leg `i`: its plane's normal, its two axes in that
/// plane, and the frame's tangent there.
///
/// The axes are the ones the frame carries, squared up against the mixed plane: at a joint
/// they are the frame's own to the last place, and between two joints they are in the plane
/// the point was landed on, so its two coordinates are distances in that plane.
fn flush_axes(
    frame: &SpineFrame,
    planes: &[Vector3<f64>],
    ua: Vector3<f64>,
    vb: Vector3<f64>,
    i: usize,
    f: f64,
) -> (Vector3<f64>, Vector3<f64>, Vector3<f64>, Vector3<f64>) {
    let j = (i + 1).min(planes.len() - 1);
    let m = (planes[i] * (1.0 - f) + planes[j] * f).try_normalize(1e-12).unwrap_or(planes[i]);
    let (t, n) = frame.within(i, f);
    let carried = Matrix3::from_columns(&[t, n, t.cross(&n)]);
    let u = carried * ua;
    let u = (u - m * u.dot(&m)).try_normalize(1e-12).unwrap_or(u);
    let v = carried * vb;
    let v = v - m * v.dot(&m);
    let v = (v - u * v.dot(&u)).try_normalize(1e-12).unwrap_or(v);
    (m, u, v, t)
}

impl LandingBend {
    pub(crate) fn of(points: &[Point3<f64>], frame: &SpineFrame) -> Self {
        let tangents = &frame.tangents;
        let (mut cos, mut within, mut twist) = (1.0f64, 0.0f64, 0.0f64);
        for i in 0..points.len().saturating_sub(1) {
            let leg = points[i + 1] - points[i];
            let length = leg.norm();
            if length < 1e-12 {
                continue;
            }
            let e = leg / length;
            let (t0, t1) = (tangents[i], tangents[i + 1]);
            cos = cos.min(e.dot(&t0)).min(e.dot(&t1));
            // The mix of the two tangents is shortest half way, where it is their mean, and
            // the plane's normal is that mix made unit: it turns fastest there.
            let least = ((t0 + t1) * 0.5).norm();
            within = within.max(if least > 1e-12 { (t1 - t0).norm() / (length * least) } else { f64::INFINITY });
            let mut before = frame.within(i, 0.0);
            for k in 1..=TWIST_SAMPLES {
                let after = frame.within(i, k as f64 / TWIST_SAMPLES as f64);
                let binormal = before.0.cross(&before.1);
                twist = twist.max((after.1 - before.1).dot(&binormal).abs() * TWIST_SAMPLES as f64 / length);
                before = after;
            }
        }
        Self { cos, within, twist, lean: 1.0 }
    }

    /// The same, for a section started flush, whose planes are `planes`
    /// ([`flush_planes`]) and whose axes in the frame are `ua` and `vb`.
    ///
    /// Three things differ from a section held square. A leg crosses these planes at the
    /// section's tilt, so `cos` is far from one and is the leg's direction against the plane's
    /// normal. The planes turn as fast as the frame does, whatever the tilt. And **the section
    /// turns in its own plane as the path bends**, at the bend's rate times how far the plane's
    /// normal leans toward the bend's axis: a tilted frame carried round a corner spins about
    /// its own normal. That is not an artefact of the polyline; it is read here, sampled, as
    /// the twist.
    pub(crate) fn of_flush(
        points: &[Point3<f64>],
        frame: &SpineFrame,
        planes: &[Vector3<f64>],
        ua: Vector3<f64>,
        vb: Vector3<f64>,
    ) -> Self {
        let (mut cos, mut within, mut twist, mut lean) = (1.0f64, 0.0f64, 0.0f64, 0.0f64);
        for i in 0..points.len().saturating_sub(1) {
            let leg = points[i + 1] - points[i];
            let length = leg.norm();
            if length < 1e-12 {
                continue;
            }
            let e = leg / length;
            let (m0, m1) = (planes[i], planes[i + 1]);
            cos = cos.min(e.dot(&m0)).min(e.dot(&m1));
            let least = ((m0 + m1) * 0.5).norm();
            within = within.max(if least > 1e-12 { (m1 - m0).norm() / (length * least) } else { f64::INFINITY });
            let mut before = flush_axes(frame, planes, ua, vb, i, 0.0);
            lean = lean.max(before.3.dot(&before.0).abs());
            for k in 1..=TWIST_SAMPLES {
                let after = flush_axes(frame, planes, ua, vb, i, k as f64 / TWIST_SAMPLES as f64);
                twist = twist.max((after.1 - before.1).dot(&before.2).abs() * TWIST_SAMPLES as f64 / length);
                lean = lean.max(after.3.dot(&after.0).abs());
                before = after;
            }
        }
        Self { cos, within, twist, lean }
    }

    /// What a reading that rises at most one a millimetre in its section and `along` per
    /// millimetre of path is divided by, for a section reaching `reach` from the path:
    /// `√(1 + (along + s)²) / (cos − within·reach)`, with `s` the lean's sine and the twist
    /// taken to the reach.
    ///
    /// The arc is stretched by one over that denominator, as it is round a smooth bend; the
    /// section's coordinates slide along the path by `s` over it; and what the law reads of the
    /// arc is `along` over it. `None` where the denominator is not positive: the section is
    /// wider than a leg's own bend, two of that leg's planes cross inside it, and no number
    /// bounds a reading there.
    pub(crate) fn stretch(&self, along: f64, reach: f64) -> Option<f64> {
        let room = self.cos - self.within * reach;
        (room > 0.0).then(|| {
            let slide = (1.0 - self.cos * self.cos).max(0.0).sqrt() + reach * self.twist;
            (1.0 + (along + slide).powi(2)).sqrt() / room
        })
    }

    /// The divisor for a section started flush, whose reading is already shortened by its lean.
    ///
    /// With `D` the denominator above and `x` everything that moves the section's coordinates
    /// as a point moves along the path -- the leg's slide across the plane, which for a tilted
    /// section is the sine of its tilt and is most of it; the section's turn in its own plane,
    /// taken to the reach; and what the law reads of the arc -- the section's reading rises at
    /// most `√(1 + (x/D)²)` and the cap's `1/D`, both then shortened by the lean. So
    /// `lean · max(1, √(D² + x²)) / D`.
    ///
    /// **Exactly one along a straight path**, where `D` is the lean's cosine and `x` its sine:
    /// a tilted section along a straight line is the leaning extrude, which is exact, and the
    /// looser form a square section takes would read it short by up to a third.
    pub(crate) fn stretch_leaning(&self, along: f64, reach: f64) -> Option<f64> {
        let room = self.cos - self.within * reach;
        (room > 0.0).then(|| {
            let slide = (1.0 - self.cos * self.cos).max(0.0).sqrt() + reach * self.twist + along;
            (self.lean * room.hypot(slide).max(1.0) / room).max(1.0)
        })
    }
}

/// The tightest curvature along a polyline: the turning angle at each interior sample over the
/// mean length of the two segments meeting there -- and, round a closed spine, at the corner
/// where it closes, which is a joint like every other. Left out, a closed path whose sharpest
/// corner was its start was built with a section wider than that corner, folded through itself,
/// and divided by a stretch that never saw it.
///
/// A polyline concentrates its curvature at its joints, which makes this an overestimate for a
/// coarse tessellation and an honest figure for a fine one — and the spine is tessellated to the
/// compile's own tolerance, which is fine. Over rather than under, which is the safe direction
/// for a number the bound divides by.
pub(crate) fn max_curvature(points: &[Point3<f64>]) -> f64 {
    let n = points.len();
    let mut worst: f64 = 0.0;
    for i in 1..n.saturating_sub(1) {
        worst = worst.max(joint_curvature(points[i - 1], points[i], points[i + 1]));
    }
    if closes(points) {
        // The legs either side of the start, past any point repeated there.
        let before = points[..n - 1].iter().rev().find(|p| (*p - points[0]).norm_squared() > 1e-18);
        let after = points[1..].iter().find(|p| (*p - points[0]).norm_squared() > 1e-18);
        if let (Some(&before), Some(&after)) = (before, after) {
            worst = worst.max(joint_curvature(before, points[0], after));
        }
    }
    worst
}

/// The curvature a polyline concentrates at `at`, between the leg from `before` and the leg to
/// `after`: the angle it turns over the mean of the two lengths. Nought where a leg has none.
fn joint_curvature(before: Point3<f64>, at: Point3<f64>, after: Point3<f64>) -> f64 {
    let (a, b) = (at - before, after - at);
    let (la, lb) = (a.norm(), b.norm());
    if la < 1e-12 || lb < 1e-12 {
        return 0.0;
    }
    let cos = (a.dot(&b) / (la * lb)).clamp(-1.0, 1.0);
    cos.acos() / (0.5 * (la + lb))
}

/// How far the frame's tangent leans off the segments it is read on, at most, how far the frame
/// twists about them, and where the first segment's own region closes -- what the reading in
/// the tube has to know about the polyline itself rather than the curve it stands for
/// (the sweep spec §4.1).
///
/// All are measured against **the frame a rigid segment would carry**: the frame pulled back
/// onto the segment's own normal plane by the least rotation that takes its tangent to the
/// segment's direction. Carried from segment to segment by the least rotation between their
/// directions, that frame meets itself across every joint's inner bisector, so the section read
/// in it is continuous where the nearest place is unique and moves from a segment to its
/// neighbour, and true.
///
/// **The lean is half the turn at a joint**, because the frame takes the bisector there, so a
/// section read across the frame's plane is shortened by up to its cosine: the solid reaches
/// `reach / cos` from the spine, and every reading in the section is off the rigid one by up to
/// `1 − cos` of the distance from the spine. Read off the frame's own tangents rather than the
/// turns, so the lean is whatever the frame actually does -- round a closed spine, which the
/// frame now wraps, half the corner where it closes as at every other joint; before it wrapped,
/// the whole of that corner.
///
/// **The twist is the frame's turn about a segment against the rigid one.** In a plane it is
/// only what interpolating the normal leaves: none with the normal in the plane or square to
/// it, 0.00001 radians round a ring with it held at a slant. Off a plane the frame's tangent
/// swings across the segment out of the plane of the lean, and the pulled-back frame turns with
/// it -- 0.00014 radians over the whole of the glyph's tight path walked at two degrees, 0.017
/// over a coil cut five to one. It is continuous through every joint, so what a reading can be
/// off by is how far it ranges over the spine, times the distance from the spine of the point
/// it is turned at. Sampled at sixteen places a segment, which reads that coil's range
/// within 0.06 % of a hundred and twenty-eight; the ends alone read it 7 % short. `None` where a
/// closed spine's frame does not meet itself where it closes -- carried round a loop out of a
/// plane, it comes back turned, and the section steps there -- which leaves only the divided
/// reading.
///
/// Read off `frame`, which must be the frame along `points` the reading uses: the twist is a
/// property of how the frame is interpolated as well as of the polyline. `None` for a spine
/// with no direction.
pub(crate) fn frame_tilt(points: &[Point3<f64>], frame: &SpineFrame) -> Option<FrameTilt> {
    let n = points.len();
    let directions: Vec<Option<Vector3<f64>>> = (0..n.saturating_sub(1))
        .map(|k| (points[k + 1] - points[k]).try_normalize(1e-12))
        .collect();
    let first = directions.iter().flatten().next().copied()?;
    let last = directions.iter().rev().flatten().next().copied()?;
    let tangents = &frame.tangents;
    let mut lean: f64 = 0.0;
    for (k, direction) in directions.iter().enumerate() {
        if let Some(e) = direction {
            lean = lean.max(tangents[k].angle(e)).max(tangents[k + 1].angle(e));
        }
    }
    let closed = n > 2 && (points[0] - points[n - 1]).norm_squared() < 1e-18;
    if closed {
        lean = lean.max(tangents[0].angle(&last)).max(tangents[n - 1].angle(&first));
    }
    let cos = lean.cos();
    // A lean of a right angle or more has no tube, and the least rotation is not defined past
    // a half turn.
    if !(cos > 0.0) {
        return Some(FrameTilt { cos, twist: None, closes: 0.0 });
    }
    // The rigid frame's `u`, carried along, and the range of the real frame's turn against it.
    let mut rigid: Option<(Vector3<f64>, Vector3<f64>)> = None;
    let (mut low, mut high) = (0.0f64, 0.0f64);
    for (i, direction) in directions.iter().enumerate() {
        let Some(e) = *direction else { continue };
        let u = match rigid {
            Some((before, u)) => least_turn(before, e, u),
            None => least_turn(tangents[i], e, frame.normals[i]),
        };
        let u = (u - e * u.dot(&e)).normalize();
        for k in 0..=TWIST_SAMPLES {
            let (t, normal) = frame.within(i, k as f64 / TWIST_SAMPLES as f64);
            let back = least_turn(t, e, normal);
            let turned = u.cross(&back).dot(&e).atan2(u.dot(&back));
            low = low.min(turned);
            high = high.max(turned);
        }
        rigid = Some((e, u));
    }
    let meets = |(before, u): (Vector3<f64>, Vector3<f64>)| {
        // Carried round the corner where the spine closes, against where the frame starts.
        let carried = least_turn(before, first, u);
        let start = least_turn(tangents[0], first, frame.normals[0]);
        carried.cross(&start).dot(&first).atan2(carried.dot(&start)).abs() < 1e-9
    };
    let twist = match (closed, rigid) {
        (false, _) => Some(high - low),
        (true, Some(end)) if meets(end) => Some(high - low),
        (true, _) => None,
    };
    // **Where a segment's own region closes over it.** The inner bisectors at a segment's two
    // ends meet `L / (tan(φ₁/2) + tan(φ₂/2))` out from it, and past that a point's nearest
    // place jumps across it, from the segment before to the one after. In a plane those two
    // rigid frames meet there as neighbours' do. Off a plane they do not -- carried round the
    // joints between, the rigid frame comes back turned -- and past an open end the reading is
    // the cap's, which never meets the next segment's: an end segment's region closes
    // `L / tan(φ/2)` out, its outer end square to it. So the tube stops at the first of these.
    let legs: Vec<(Vector3<f64>, f64)> = (0..n - 1)
        .filter_map(|k| {
            let leg = points[k + 1] - points[k];
            let length = leg.norm();
            (length > 1e-12).then(|| (leg / length, length))
        })
        .collect();
    let in_a_plane = lies_in_a_plane(points);
    let m = legs.len();
    let mut closes = f64::INFINITY;
    for k in 0..m {
        let before = if k > 0 { Some(k - 1) } else { closed.then_some(m - 1) };
        let after = if k + 1 < m { Some(k + 1) } else { closed.then_some(0) };
        if in_a_plane && before.is_some() && after.is_some() {
            continue;
        }
        let half_turn =
            |j: Option<usize>| j.map_or(0.0, |j| (0.5 * legs[j].0.angle(&legs[k].0)).tan());
        let closing = half_turn(before) + half_turn(after);
        if closing > 0.0 {
            closes = closes.min(legs[k].1 / closing);
        }
    }
    Some(FrameTilt { cos, twist, closes })
}

/// Whether every point of a polyline lies in the plane its most turning joint names, to a
/// billionth of its size.
fn lies_in_a_plane(points: &[Point3<f64>]) -> bool {
    let mut normal = Vector3::zeros();
    for w in points.windows(3) {
        let across = (w[1] - w[0]).cross(&(w[2] - w[1]));
        if across.norm_squared() > normal.norm_squared() {
            normal = across;
        }
    }
    let size = points.iter().fold(0.0f64, |m, p| m.max((p - points[0]).norm()));
    match normal.try_normalize(1e-12) {
        None => true,
        Some(normal) => {
            points.iter().all(|p| (p - points[0]).dot(&normal).abs() <= 1e-9 * (1.0 + size))
        }
    }
}

/// Where along a segment [`frame_tilt`] reads the frame's twist. See there.
const TWIST_SAMPLES: usize = 16;

/// `v` turned by the least rotation that takes the unit vector `from` to the unit vector `to`
/// -- about their common normal, by the angle between them. Not defined for opposite vectors,
/// which no caller here passes.
fn least_turn(from: Vector3<f64>, to: Vector3<f64>, v: Vector3<f64>) -> Vector3<f64> {
    let k = from.cross(&to);
    v + k.cross(&v) + k.cross(&k.cross(&v)) / (1.0 + from.dot(&to))
}

/// What [`frame_tilt`] finds: the cosine of the frame's greatest lean off a segment, the range
/// of its twist about them in radians (`None` where only the divided reading holds), and how
/// far out the first segment's own region closes over it, which the tube may not pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct FrameTilt {
    pub cos: f64,
    pub twist: Option<f64>,
    pub closes: f64,
}

/// Where a square section's own reading is trusted: the tube about the spine, the reach of the
/// solid inside it, and how much of a reading the frame's lean and twist can account for there
/// (the sweep spec §4.1).
#[derive(Clone, Copy, Debug, PartialEq)]
struct InTube {
    /// The furthest any of the solid is from the spine: the section's reach over the cosine of
    /// the frame's lean.
    reach: f64,
    /// [`tube_radius`], or less where a segment's own region closes first ([`frame_tilt`]).
    radius: f64,
    /// `1 − cos` of the frame's lean.
    tilt: f64,
    /// The range of the frame's twist ([`frame_tilt`]), or `None` where the section may not be
    /// read as it is at all: then only the tube's own bound applies, to the divided reading.
    twist: Option<f64>,
}

impl InTube {
    /// The tube for a section reaching `reach` round the polyline `points` with `frame` along
    /// it, or `None` where the tube is no wider than the solid reaches -- which a lean of a
    /// right angle or more always is.
    fn of(points: &[Point3<f64>], frame: &SpineFrame, reach: f64) -> Option<Self> {
        let tilt = frame_tilt(points, frame)?;
        let radius = tube_radius(points).min(tilt.closes);
        (radius * tilt.cos > reach).then(|| Self {
            reach: reach / tilt.cos,
            radius,
            tilt: 1.0 - tilt.cos,
            twist: tilt.twist,
        })
    }

    /// What the frame's lean and twist can take off a reading `rho` from the spine: the lean's
    /// share of the distance here and at the surface, no further than the reach, and the twist
    /// turning a point at the surface. `None` where the section is not read as it is.
    fn allowance(&self, rho: f64) -> Option<f64> {
        self.twist.map(|twist| self.tilt * (rho + self.reach) + self.reach * twist)
    }
}

/// How far from a spine a point can be and still read the section at its own nearest place
/// truthfully: the radius of the tube a square section's reading is trusted in, and infinite
/// for a straight spine (the sweep spec §4).
///
/// Two things close the tube, and it is the nearer of them.
///
/// **The bend.** Past `1/κ` on the inside of a bend neighbouring section planes cross, with `κ`
/// read at the joints as the stretch reads it -- the corner where a closed spine meets its own
/// start among them. A polyline also turns its frame *within* a segment, faster than `κ` where a
/// short segment sits between long ones, and leans the frame off the segment as it goes. That
/// is not read here: the reading allows for the lean itself, against the reading a rigid
/// segment's frame would give, which a turn within a segment does not disturb ([`frame_tilt`],
/// the sweep spec §4.1). Read here instead, it shrank the glyph's tube from 481 to 386, inside
/// the 447 its section reaches, which would have kept the whole stretch on the scene this was
/// built for.
///
/// **A far part of the spine coming back.** Two places can only both be nearest to a point across
/// a gap that leaves the spine square at both ends, and the gap is the integral of the spine's
/// direction between them: its component along the direction at one end can only vanish if the
/// direction somewhere between points against it. So a gap can be square to the spine at both of
/// its ends only between segments whose directions turn a right angle from each end on the way
/// across -- along both ways round a closed spine -- and the tube is at most half the nearest such
/// gap. The rule admits pairs that hold no such gap (a quarter of a circle qualifies, which keeps
/// a ring's tube to 0.71 of its radius) and excludes none that do, which is the direction a
/// bound has to err in.
pub(crate) fn tube_radius(points: &[Point3<f64>]) -> f64 {
    // A repeated point has no direction, and the gaps are measured between segments that do.
    let mut pts: Vec<Point3<f64>> = Vec::with_capacity(points.len());
    for &p in points {
        if pts.last().is_none_or(|q: &Point3<f64>| (p - q).norm_squared() > 1e-18) {
            pts.push(p);
        }
    }
    let n = pts.len();
    if n < 2 {
        return 0.0;
    }
    let closed = n > 3 && (pts[0] - pts[n - 1]).norm_squared() < 1e-18;
    // The corner where a closed spine meets its own start is a joint like every other, which
    // `max_curvature` reads.
    let curvature = max_curvature(&pts);
    let bend = if curvature > 0.0 { 1.0 / curvature } else { f64::INFINITY };
    bend.min(0.5 * nearest_return(&pts, closed, 2.0 * bend))
}

/// The shortest gap between two segments of a spine that could be square to it at both ends,
/// looked for only below `within`; infinite when there is none. See [`tube_radius`].
fn nearest_return(points: &[Point3<f64>], closed: bool, within: f64) -> f64 {
    let segments = points.len() - 1;
    let dir: Vec<Vector3<f64>> =
        (0..segments).map(|k| (points[k + 1] - points[k]).normalize()).collect();
    // A path whose directions all lie within 45 degrees of their mean never turns a right angle
    // anywhere, so no pair qualifies -- which is every gentle path, answered without a search.
    let mean = (0..segments)
        .fold(Vector3::zeros(), |m, k| m + (points[k + 1] - points[k]))
        .try_normalize(1e-12);
    if let Some(mean) = mean
        && dir.iter().all(|d| d.dot(&mean) > std::f64::consts::FRAC_1_SQRT_2)
    {
        return f64::INFINITY;
    }
    // How many segments on, and how many back, the direction first turns a right angle from a
    // segment's own -- within one lap of a closed spine, and to the end of an open one.
    const NEVER: i64 = i64::MAX / 4;
    let n = segments as i64;
    let at = |k: i64| k.rem_euclid(n) as usize;
    // The angle between two directions is at most the turning between them, so the search for
    // a right angle may start where the turning first reaches one -- which on a planar bend is
    // where it ends, and spared a ring of two thousand segments a scan of half of them each.
    // Turning summed over three laps, so a closed spine can be read from any segment both ways.
    let laps = if closed { 3 } else { 1 };
    let mut turned = vec![0.0f64; laps * segments];
    for k in 1..laps * segments {
        let (prev, here) = (at(k as i64 - 1), at(k as i64));
        turned[k] = turned[k - 1] + dir[prev].angle(&dir[here]);
    }
    let offset = if closed { n } else { 0 };
    let turning = |from: i64, to: i64| turned[(to + offset) as usize] - turned[(from + offset) as usize];
    let first_turn = |a: usize, step: i64| -> i64 {
        let a = a as i64;
        let reach = |d: i64| if step > 0 { turning(a, a + d) } else { turning(a - d, a) };
        let (mut lo, mut hi) = (1, n - 1);
        if !closed {
            hi = if step > 0 { n - 1 - a } else { a };
        }
        if hi < 1 || reach(hi) < std::f64::consts::FRAC_PI_2 - 1e-9 {
            return NEVER;
        }
        // The first `d` the turning reaches a right angle by.
        while lo < hi {
            let mid = (lo + hi) / 2;
            if reach(mid) >= std::f64::consts::FRAC_PI_2 - 1e-9 { hi = mid } else { lo = mid + 1 }
        }
        let last = if closed { n - 1 } else if step > 0 { n - 1 - a } else { a };
        for d in lo..=last {
            if dir[at(a + step * d)].dot(&dir[a as usize]) <= 0.0 {
                return d;
            }
        }
        NEVER
    };
    let ahead: Vec<i64> = (0..segments).map(|a| first_turn(a, 1)).collect();
    let behind: Vec<i64> = (0..segments).map(|a| first_turn(a, -1)).collect();
    // **Which pairs could hold such a gap, as a range of how far apart they are.** A pair is
    // `i < j`, `d = j − i` segments on, with the foot on `i` covering its start and the foot on
    // `j` its end, so every joint is the start of one segment or the end of another. The way
    // across must turn a right angle from `i`'s direction and from `j`'s: `d` at least
    // `ahead[i]` and `behind[j]`. Round a closed spine the way back must too, `n − d` at least
    // what each needs looking the other way, and the way that arrives at a joint from behind
    // reads the direction it arrives along -- so either of the two directions at that joint is
    // let count, the generous side. So each segment admits a range of `d` as the near end of a
    // pair and another as the far end, and a pair qualifies where the two ranges meet.
    let back = |a: i64| if closed { n - a } else { NEVER };
    let near_from: Vec<i64> = ahead.clone();
    let near_to: Vec<i64> =
        (0..segments).map(|i| back(behind[i].min(behind[at(i as i64 - 1)]))).collect();
    let far_from: Vec<i64> = behind.clone();
    let far_to: Vec<i64> =
        (0..segments).map(|j| back(ahead[j].min(ahead[at(j as i64 + 1)]))).collect();
    let qualifies = |i: usize, j: usize| -> bool {
        let d = (j - i) as i64;
        d >= near_from[i].max(far_from[j]) && d <= near_to[i].min(far_to[j])
    };
    // **Runs of segments first, nearest first.** Every pair is a quadratic search, and a ring of
    // two thousand segments took 35 ms that way, asked every frame the block is shown. So the
    // segments are taken in runs, a run's box bounds every gap from it below, and a run's pair
    // is ruled out at once where no `d` between them can meet both ranges at their widest. What
    // is left is visited by its boxes' distance, nearest first, and the visit stops at the first
    // pair of runs no nearer than the nearest gap found.
    let run = segments.div_ceil(256).max(8);
    let runs = segments.div_ceil(run);
    let span = |r: usize| (r * run, ((r + 1) * run).min(segments) - 1);
    let boxes: Vec<(Point3<f64>, Point3<f64>)> = (0..runs)
        .map(|r| {
            let (first, last) = span(r);
            points[first..=last + 1].iter().fold(
                (points[first], points[first]),
                |(lo, hi), p| (lo.inf(p), hi.sup(p)),
            )
        })
        .collect();
    // Each run's ranges at their widest: the least any of its segments needs, and the most any
    // of them allows.
    let widest = |of: &[i64], low: bool| -> Vec<i64> {
        (0..runs)
            .map(|r| {
                let (first, last) = span(r);
                let values = of[first..=last].iter().copied();
                if low { values.min().unwrap_or(NEVER) } else { values.max().unwrap_or(-NEVER) }
            })
            .collect()
    };
    let (near_least, near_most) = (widest(&near_from, true), widest(&near_to, false));
    let (far_least, far_most) = (widest(&far_from, true), widest(&far_to, false));
    let mut candidates: Vec<(f64, usize, usize)> = Vec::new();
    for a in 0..runs {
        let (a0, a1) = span(a);
        for b in a..runs {
            let (b0, b1) = span(b);
            let nearest_d = (b0 as i64 - a1 as i64).max(1);
            let furthest_d = b1 as i64 - a0 as i64;
            let from = near_least[a].max(far_least[b]).max(nearest_d);
            let to = near_most[a].min(far_most[b]).min(furthest_d);
            if from > to {
                continue;
            }
            let ((alo, ahi), (blo, bhi)) = (boxes[a], boxes[b]);
            let apart = (alo - bhi).sup(&(blo - ahi)).sup(&Vector3::zeros()).norm();
            if apart < within {
                candidates.push((apart, a, b));
            }
        }
    }
    candidates.sort_by(|x, y| x.0.total_cmp(&y.0));
    let middles: Vec<Point3<f64>> =
        (0..segments).map(|k| nalgebra::center(&points[k], &points[k + 1])).collect();
    let halves: Vec<f64> = (0..segments).map(|k| 0.5 * (points[k + 1] - points[k]).norm()).collect();
    let mut nearest = within;
    for (apart, a, b) in candidates {
        if apart >= nearest {
            break;
        }
        let ((a0, a1), (b0, b1)) = (span(a), span(b));
        for i in a0..=a1 {
            for j in b0.max(i + 1)..=b1 {
                // Two segments are no nearer than their middles less their half lengths, which
                // rules out most of a run's pairs before the exact gap is asked for.
                if (middles[i] - middles[j]).norm() - halves[i] - halves[j] >= nearest {
                    continue;
                }
                if qualifies(i, j) {
                    let gap = segment_gap(points[i], points[i + 1], points[j], points[j + 1]);
                    nearest = nearest.min(gap);
                }
            }
        }
    }
    if nearest < within { nearest } else { f64::INFINITY }
}

/// The shortest distance between two segments: the closest pair of points, one on each, by the
/// standard clamped solution of the two-parameter least squares.
fn segment_gap(p1: Point3<f64>, q1: Point3<f64>, p2: Point3<f64>, q2: Point3<f64>) -> f64 {
    let (d1, d2, r) = (q1 - p1, q2 - p2, p1 - p2);
    let (a, e, f) = (d1.dot(&d1), d2.dot(&d2), d2.dot(&r));
    let (s, t) = if a <= 1e-18 && e <= 1e-18 {
        (0.0, 0.0)
    } else if a <= 1e-18 {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = d1.dot(&r);
        if e <= 1e-18 {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = d1.dot(&d2);
            let denom = a * e - b * b;
            let s = if denom > 1e-18 { ((b * f - c * e) / denom).clamp(0.0, 1.0) } else { 0.0 };
            let t = (b * s + f) / e;
            if t < 0.0 {
                ((-c / a).clamp(0.0, 1.0), 0.0)
            } else if t > 1.0 {
                (((b - c) / a).clamp(0.0, 1.0), 1.0)
            } else {
                (s, t)
            }
        }
    };
    ((p1 + d1 * s) - (p2 + d2 * t)).norm()
}

/// A section carried along a spine, held square to it: a profile, or a wall.
#[derive(Clone, Debug)]
pub struct Swept {
    /// The section carried, laid flat in its own `u`/`v` coordinates: a closed profile or a wall.
    pub footprint: crate::Footprint,
    /// The path the section is carried along, as a polyline in millimetres in the field's own
    /// space (a compile may place the whole sweep where its profile starts).
    pub spine: Spine,
    /// The rotation-minimising frame along the spine, one tangent and normal per sample.
    pub frame: SpineFrame,
    /// Whether the spine closes on itself, in which case there are no end caps.
    closed: bool,
    /// `1 / (1 − κ_max · r_max)`: what the reading is divided by to stay a lower bound -- all of
    /// it, or only the caps read from inside where `tube` says the section reads truly.
    stretch: f64,
    /// The tube about the spine, where it is wider than the solid reaches: every point within
    /// it has one nearest place, so no reading in it may claim more than the tube allows
    /// (the bound made local, in the sweep's design notes). `None` where the tube is no wider
    /// than the solid, which divides the whole reading as every sweep did before.
    tube: Option<InTube>,
    /// Whether the section is read as it is inside the tube: held square under the plain law,
    /// less what the frame's lean and twist can account for, with the stretch dividing only the
    /// caps. Otherwise the reading is divided whole and only held to the tube.
    reads_as_is: bool,
    /// The section's `u` axis: in the frame's basis for a section the frame carries, and in
    /// the world for one held parallel.
    ua: Vector3<f64>,
    /// The same for `v`.
    vb: Vector3<f64>,
    /// How the section changes along the path. Plain for every sweep that has not asked.
    law: SectionLaw,
    /// The stretch of path the solid occupies, in millimetres of arc: the window applied to
    /// the spine's length.
    window: (f64, f64),
    /// How the rims are cut where the side meets each end of an open path. Hard unless
    /// [`Swept::with_rims`] says otherwise.
    rims: crate::graph_field::Rim,
    /// How a point finds the section it is read in.
    landing: Landing,
    /// For a section held parallel: how high each point of the path stands along the
    /// section's normal, rising all the way. Empty otherwise.
    heights: Vec<f64>,
    /// For a section started flush: its plane at each point of the path ([`flush_planes`]).
    /// Empty otherwise.
    planes: Vec<Vector3<f64>>,
    /// For a section started flush whose divisor has room: what that divisor is made of, so it
    /// can be worked out where a point is.
    leaning: Option<Leaning>,
    /// The most the path the section is read from stands off the spine's legs ([`walk_bulge`]):
    /// what every bound by the distance from the legs adds to the reach.
    bulge: f64,
}

/// What a flush section's divisor is made of.
///
/// **A tilted section's reading is divided where the point is, not once for the whole solid.**
/// The divisor grows with how far a point stands from the place it landed, measured in the
/// section's plane, since that is what the planes' turning is multiplied by -- and a plane
/// tilted sixty degrees reaches a point 33 mm from the path at 66 mm in its own plane. Worked
/// out once, for the section's reach, the reading rose 1.8 a millimetre 30 mm outside a lens
/// started flush and scaled on the way, and claimed 0.19 mm more room than there was.
///
/// So the reach it is worked out for is the section's own, or how far the point stands from
/// where it landed plus how far its reading says the section is from there, whichever is more:
/// the sections that could be nearest lie within that reading of the point's own, along the
/// path. The same for a cap, by how far along the path it is. Argued to first order and held by
/// the march in `a_held_or_moving_sections_caps_never_claim_more_room_round_a_bend`; not proved.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Leaning {
    pub(crate) bend: LandingBend,
    /// How fast the law moves the section along the path, at the section's reach.
    pub(crate) rate: f64,
    /// How fast the law turns the section, radians a millimetre: its rate grows with the reach.
    pub(crate) turn_rate: f64,
    /// The section's reach under the law.
    pub(crate) reach: f64,
}

impl Leaning {
    /// What a reading is divided by at a point `from` its landing in the section's plane, whose
    /// section reads `section` there and whose cap is `past` millimetres of path away.
    ///
    /// **Held where the planes would cross within that**, at a quarter of what a straight path
    /// leaves, or at what the section's own reach leaves if that is less. Past there nothing is
    /// known of the reading's rate, and the tube's bound is what answers, as it does for every
    /// sweep; an endless divisor would read nought, and nought is a surface: an arm round a
    /// coil was hit 2.75 mm short of itself, 22 mm from its path, where this was not held.
    pub(crate) fn divisor(&self, from: f64, section: f64, past: f64) -> f64 {
        // **Worked out for how far the point can reach, not for the section's corner.** The
        // planes' turning is multiplied by how far from the path, in the section's plane, the
        // reading is taken; what is nearest a point lies within its section's reading of it, so
        // no point the reading answers for stands further out than `from` and that reading
        // together -- inside the section as outside it, where the nearest boundary is that far
        // away. Held to the section's reach as a floor, a point beside a face was divided as
        // if it stood at the corner, which on a section near folding is several times more, and
        // was most of what a flush sweep's draft cost. The law's own rates stay worked out at the
        // reach, which is never less than they are.
        let far = from + section.abs() + past.max(0.0);
        let at_the_reach = self.bend.cos - self.bend.within * self.reach;
        let room = (self.bend.cos - self.bend.within * far).max(at_the_reach.min(0.25 * self.bend.cos));
        let slide = (1.0 - self.bend.cos * self.bend.cos).max(0.0).sqrt()
            + far * self.bend.twist
            + self.rate
            + self.turn_rate * (far - self.reach).max(0.0);
        (self.bend.lean * room.hypot(slide).max(1.0) / room).max(1.0)
    }

    /// How much of a section's reading is kept, for a point `from` its landing in the
    /// section's plane: all of it out to half way between the section's reach and where the
    /// planes close in, and from there less and less, to none where they do.
    pub(crate) fn kept(&self, from: f64) -> f64 {
        let at_the_reach = self.bend.cos - self.bend.within * self.reach;
        ((self.bend.cos - self.bend.within * from) / (0.5 * at_the_reach)).clamp(0.0, 1.0)
    }
}

/// How a point finds the section it is read in.
///
/// **A point belongs to the section whose plane passes through it.** The first landing did not
/// look for that plane: it took the frame at the nearest place on the path and slid the point
/// straight along that frame's tangent, which is the right section only if the path runs
/// straight from there to where the slide ends. On a bend it is a section the point is not in,
/// read at an arc the point is not at. Measured on a 200 mm square round a bend of 185 mm: a
/// section turning a right angle on the way stepped by up to 2.1 mm at the joints of its path,
/// where the nearest place changes hands and the two sides slid from two feet; and a section
/// held parallel, whose slide is tens of millimetres long, stood a mean 2.7 mm and up to 14 mm
/// from the profile carried along the path, everywhere and at any flattening.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Landing {
    /// The first landing, kept for a section held square under the plain law, which slides
    /// almost nowhere and whose reading in the tube was argued for this landing.
    ///
    /// **Kept at the owner's ruling, 2026-11-25, and not settled for good.** Its step at a joint
    /// is about 0.002 mm, and the square landing would cost every plain sweep -- the commonest
    /// kind -- a fifth to a quarter more to compile; so the loft, which stepped a hundred times as
    /// far, was ruled to take the landing and has ([`land_square_on`]), and this has not. The
    /// owner expects that plain sweeps, and what reads its section the way an extrude does, may
    /// need it eventually: a joint step that grows with the section's reach, or a measurement
    /// that cannot live with 0.002 mm, is the sign.
    Slid,
    /// A section held square that a law moves or a window cuts: the plane through the point,
    /// found in closed form on the leg the nearest place is on or the one beside it.
    Square,
    /// A section held parallel: the plane at the point's own height along the section's normal.
    Parallel,
    /// A section started flush: the plane through the point among the tilted planes the frame
    /// carries, found by a search along the path from the nearest place and then in closed form.
    Flush,
}

/// Where a point landed: its section, and the point in it.
pub(crate) struct Landed {
    /// How far along the path, in millimetres of arc, unclamped past either end.
    pub(crate) w: f64,
    /// The point, from the place on the path it landed at.
    pub(crate) from: Vector3<f64>,
    /// The section's two axes there.
    pub(crate) u: Vector3<f64>,
    pub(crate) v: Vector3<f64>,
    /// How squarely the path crosses the section there: the frame's tangent against the
    /// section's plane normal.
    square: f64,
    /// Whether the point landed past one of the path's own ends, where the frame is held along
    /// the last leg and a cap is square to its walls.
    pub(crate) past_an_end: bool,
    /// For a section started flush, how far the point surely is from every section along the
    /// stretch of path its landing walked ([`Clear`]). No bound at all for any other landing.
    clear: f64,
}

/// How far a point surely is from every section along a stretch of a flush section's path.
///
/// A section lies in its plane, within its reach of its place on the path. So a point is at
/// least its height over that plane from the section, and at least its distance from that
/// place less the reach, and the least over the stretch of the greater of the two is a
/// distance within which none of those sections lies. No section is read for it, and no
/// landing: it is the one thing known about a point past where the planes close in, where the
/// plane a point is read in is not the plane its nearest section is in.
///
/// **Found where the two cross.** Along the stretch a landing walks, the height falls toward
/// the plane sought, which is what the walk follows, and the distance from the path rises from
/// the nearest place. Before they cross the height is the greater and is least where the
/// stretch ends; after, the distance is. So the bound is the height where they cross, found by
/// halving on the leg they cross on, and no more than the distance less the reach anywhere
/// after -- taken over each leg whole, so nothing is assumed of how the distance runs.
#[derive(Clone, Copy, Debug)]
struct Clear {
    least: f64,
    crossed: bool,
}

impl Clear {
    fn new() -> Self {
        Self { least: f64::INFINITY, crossed: false }
    }

    /// Takes in the stretch from `from` to `to` of one leg, as fractions of it in the way it
    /// is walked. `d` is the point from the leg's first end and `e` the leg; `height` is the
    /// point's height along it as the walk has it, positive and falling.
    #[allow(clippy::too_many_arguments)]
    fn along(
        &mut self,
        d: Vector3<f64>,
        e: Vector3<f64>,
        forward: bool,
        height: (f64, f64, f64),
        from: f64,
        to: f64,
        reach: f64,
    ) {
        let (a, b, c) = height;
        let high = |s: f64| ((a * s + b) * s + c).max(0.0);
        let away = |s: f64| (d - e * if forward { s } else { 1.0 - s }).norm() - reach;
        // The least distance to the leg between two of its fractions, less the reach.
        let nearest = |lo: f64, hi: f64| {
            let (fa, fb) = if forward { (lo, hi) } else { (1.0 - hi, 1.0 - lo) };
            let length = e.norm_squared();
            let f = if length > 1e-24 { (d.dot(&e) / length).clamp(fa, fb) } else { fa };
            (d - e * f).norm() - reach
        };
        let bound = if self.crossed {
            nearest(from, to)
        } else if away(to) < high(to) {
            high(to)
        } else {
            self.crossed = true;
            if away(from) >= high(from) {
                nearest(from, to)
            } else {
                let (mut lo, mut hi) = (from, to);
                for _ in 0..8 {
                    let mid = 0.5 * (lo + hi);
                    if away(mid) < high(mid) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                high(hi).min(nearest(hi, to))
            }
        };
        self.least = self.least.min(bound);
    }

    /// Takes in the rest of a leg from `to`, where the search stopped short of a plane and is
    /// going on: the height rises from there, so only the distance can bring the bound down.
    fn rest_of(&mut self, d: Vector3<f64>, e: Vector3<f64>, forward: bool, to: f64, reach: f64) {
        if self.crossed {
            let (fa, fb) = if forward { (to, 1.0) } else { (0.0, 1.0 - to) };
            let length = e.norm_squared();
            let f = if length > 1e-24 { (d.dot(&e) / length).clamp(fa, fb) } else { fa };
            self.least = self.least.min((d - e * f).norm() - reach);
        }
    }
}

impl Swept {
    /// The same sweep with its rims cut as told -- each end of an open path, where the section
    /// meets its cap. A closed path has no ends, and the compile refuses a rim on one by name.
    pub fn with_rims(mut self, rims: crate::graph_field::Rim) -> Self {
        self.rims = rims;
        self
    }

    /// How long the run of path the solid occupies is, in millimetres of arc: what half of is
    /// the most a rim may take from each end.
    pub fn run(&self) -> f64 {
        self.window.1 - self.window.0
    }

    /// A sweep holding its section square, or the reason there cannot be one.
    ///
    /// The graph builds every sweep through `under_law`, with the hold and the law its block
    /// says, so only the tests here build one square by default, and only the tests compile
    /// this (decision 1.4).
    #[cfg(test)]
    fn new(
        footprint: impl Into<crate::Footprint>,
        spine: Spine,
        seed: Vector3<f64>,
    ) -> Result<Self, SweepError> {
        Self::held(footprint, spine, seed, Held::Square)
    }

    /// A sweep holding the section as `held` says, or the reason there cannot be one. See
    /// [`Held`].
    ///
    /// `seed` is the direction the profile's own `+u` axis should point at the start of the
    /// spine, as near as the start tangent allows.
    pub fn held(
        footprint: impl Into<crate::Footprint>,
        spine: Spine,
        seed: Vector3<f64>,
        held: Held,
    ) -> Result<Self, SweepError> {
        Self::under_law(footprint, spine, seed, held, SectionLaw::default())
    }

    /// The same, with the section changing along the path as `law` says. See [`SectionLaw`].
    pub(crate) fn under_law(
        footprint: impl Into<crate::Footprint>,
        spine: Spine,
        seed: Vector3<f64>,
        held: Held,
        law: SectionLaw,
    ) -> Result<Self, SweepError> {
        let footprint = footprint.into();
        let law = law.with_mitre(footprint.mitre_rate(law.corners));
        let frame = SpineFrame::along(&spine, seed).ok_or(SweepError::SpineHasNoLength)?;
        if spine.length() <= 0.0 {
            return Err(SweepError::SpineHasNoLength);
        }
        let points = spine.points();
        let closed = points.len() > 2
            && (points[0] - points[points.len() - 1]).norm_squared() < 1e-18;
        if closed && !law.is_plain() {
            return Err(SweepError::LawOnAClosedPath);
        }
        // **The law's refusals, by name, before any number is derived from it.**
        let (p0, p1) = law.window;
        if !(p0.is_finite() && p1.is_finite()) || p0 < 0.0 || p1 > 1.0 || p0 >= p1 {
            return Err(SweepError::EmptyWindow { start: p0 * 100.0, end: p1 * 100.0 });
        }
        let length = spine.length();
        let window = (p0 * length, p1 * length);
        let run = window.1 - window.0;
        if law.twist != 0.0 && matches!(held, Held::Parallel { .. }) {
            return Err(SweepError::TwistOnAParallelSection);
        }
        // The taper's own refusals, before any number is derived from it.
        match law.taper {
            Taper::None => {}
            Taper::Scale { end } => {
                if !(end > 0.0) || !end.is_finite() {
                    return Err(SweepError::TaperClosesTheSection {
                        asked: format!("scale {end}"),
                    });
                }
            }
            Taper::Draft { tangent } => {
                if !tangent.is_finite() {
                    return Err(SweepError::TaperClosesTheSection {
                        asked: format!("draft {tangent}"),
                    });
                }
                if footprint.is_open_wall() && tangent != 0.0 {
                    return Err(SweepError::DraftOnAnOpenWall);
                }
                // And a wall of any kind cannot be mitred yet; see the variant.
                if footprint.is_wall()
                    && tangent != 0.0
                    && !law.corners.is_default()
                {
                    return Err(SweepError::SharpCornersOnAWall);
                }
                // **A mitred outline that crosses itself is a different solid**, read by the
                // walk with no message: held to the first offset at which it stops being simple,
                // as the extrude is (`draft_crossing::mitre_crossing`), which never comes after
                // the depth.
                if let crate::Footprint::Closed(profile) = &footprint
                    && tangent != 0.0
                    && !law.corners.is_default()
                {
                    let moved = run * tangent;
                    if let Some(room) = crate::draft_crossing::mitre_crossing(
                        profile.points(),
                        profile.miters(),
                        moved.signum(),
                        moved.abs(),
                    ) {
                        return Err(SweepError::DraftCrossesTheSection {
                            degrees: tangent.atan().to_degrees().abs(),
                            way: if moved < 0.0 { "inward" } else { "outward" },
                            room,
                            along: room / tangent.abs(),
                            length: run,
                            fits: (room / run).atan().to_degrees(),
                        });
                    }
                }
                // Inward by more than the section is deep is a section that has closed.
                if tangent < 0.0 && run * -tangent >= footprint.depth() {
                    return Err(SweepError::TaperClosesTheSection {
                        asked: format!("draft {:.1}\u{00b0} inward", tangent.abs().atan().to_degrees()),
                    });
                }
            }
        }
        // How far the section reaches from the point that carries it, at its largest under
        // the law, which is what the bend is measured against.
        let reach = footprint.reach_from_origin();
        let rho_max = law.reach_under(reach, run);
        let curvature = max_curvature(points);
        let product = curvature * rho_max;
        if product >= 1.0 {
            return Err(SweepError::FoldsThroughItself { curvature, reach: rho_max });
        }
        // **The section's axes, worked out once.** A square section is the frame's own normal
        // and binormal; a flush one is the profile's own pair written in the frame *at the
        // start*, which the frame then carries so the tilt stays the same relative to the path;
        // a parallel one is the profile's own pair in the world, which never turns.
        let (follow, ua, vb) = match held {
            Held::Square => (true, Vector3::y(), Vector3::z()),
            Held::Flush { u, v, .. } => {
                let (ua, vb) = flush_in_the_frame(&frame, u, v);
                (true, ua, vb)
            }
            Held::Parallel { u, v, .. } => (false, u, v),
        };
        // A held section is swept by sliding it along the path, so the path has to cross it.
        // Checked here rather than at every sample, because it is a property of the two shapes.
        if let Some(worst) = worst_obliquity(follow, ua, vb, &frame, points)
            && worst < COS_FLOOR
        {
            return Err(SweepError::SectionAlmostAlongThePath {
                degrees: worst.clamp(-1.0, 1.0).acos().to_degrees(),
            });
        }
        // **Where the section's own reading can be trusted.** Only a square section under the
        // plain law reads nothing of the arc in its section; a held one is slid along the path
        // and a law moves the section with the arc. And only where the tube is wider than the
        // solid reaches, since the argument needs every point of the solid inside it.
        // `sweep_tube` in `graph_field` asks the same of the graph for the shader.
        //
        // **The tube itself holds every sweep, though**, since what it bounds is a property of
        // the spine and of how far the solid reaches, not of how the section is read: held at an
        // angle or moved by a law, the section reaches no further than `rho_max` over the
        // frame's lean, and the divided reading rises no faster than one a millimetre wherever
        // the nearest place is unique, which is what the cap needs.
        // `sweep_cap_tube` asks the same of the graph for the shader.
        // The cubic the section is read from stands off the legs by up to `bulge`, and the
        // solid with it ([`walk_bulge`]).
        let bulge = walk_bulge(&spine, &frame.tangents);
        let tube = InTube::of(points, &frame, rho_max + bulge);
        let reads_as_is = matches!(held, Held::Square) && law.is_plain();
        let landing = match held {
            Held::Parallel { .. } => Landing::Parallel,
            Held::Flush { .. } => Landing::Flush,
            Held::Square if !law.is_plain() => Landing::Square,
            Held::Square => Landing::Slid,
        };
        let planes = if landing == Landing::Flush { flush_planes(&frame, ua, vb) } else { Vec::new() };
        // **A parallel section's path must climb through its plane on every leg.** Its landing
        // is by height along the section's normal, which names one place on the path only if
        // the path never runs back down. The joints' tangents, which is what the check above
        // reads, let through a short leg running back between two joints that do not.
        let heights = if landing == Landing::Parallel {
            let m = ua.cross(&vb);
            let climb = (points[points.len() - 1] - points[0]).dot(&m).signum();
            for w in points.windows(2) {
                let leg = w[1] - w[0];
                let length = leg.norm();
                if length < 1e-12 {
                    continue;
                }
                let cos = leg.dot(&m) * climb / length;
                if cos < COS_FLOOR {
                    return Err(SweepError::SectionAlmostAlongThePath {
                        degrees: cos.clamp(-1.0, 1.0).acos().to_degrees(),
                    });
                }
            }
            points.iter().map(|p| p.coords.dot(&m) * climb).collect()
        } else {
            Vec::new()
        };
        // **And a section landed on its own plane is divided by what that landing owes the
        // polyline** ([`LandingBend`]): the bend read within each leg, the frame's lean off it,
        // and the frame's twist.
        //
        // **Where a leg's own bend is tighter than the section reaches, the divisor it always
        // had stands, and the sweep is not refused.** That is a corner with a short leg beside
        // it -- a kink where a line meets a flattened arc is one -- and inside such a corner
        // the planes of the short leg cross within the section, so no divisor bounds a reading
        // there, this landing's or the first one's, whose step at a corner was recorded as not
        // protected from the start. Refusing it was considered and would have refused every
        // sweep under a law along a path with a corner in it, which builds today.
        let along_the_bend = law.stretch_along(reach, run) / (1.0 - product);
        // A section started flush has its own, since a leg crosses its planes at the section's
        // tilt and the section turns in its own plane as the path bends
        // ([`LandingBend::of_flush`]) -- and worked out again where each point is ([`Leaning`]).
        //
        // **And refused where its planes close in inside its own reach**
        // ([`SweepError::FlushSectionFoldsThroughItself`]): there is no divisor there to work
        // out, at the reach or anywhere past it.
        let leaning = if landing == Landing::Flush {
            let bend = LandingBend::of_flush(points, &frame, &planes, ua, vb);
            let rate = law.rate_along(reach, run);
            if bend.stretch_leaning(rate, rho_max).is_none() {
                let closes = if bend.within > 0.0 { (bend.cos / bend.within).max(0.0) } else { 0.0 };
                return Err(SweepError::FlushSectionFoldsThroughItself { reach: rho_max, closes });
            }
            Some(Leaning { bend, rate, turn_rate: law.turn_rate(run), reach: rho_max })
        } else {
            None
        };
        let stretch = match landing {
            Landing::Square => LandingBend::of(points, &frame)
                .stretch(law.rate_along(reach, run), rho_max)
                .unwrap_or(along_the_bend),
            Landing::Flush => leaning.map_or(along_the_bend, |leaning| leaning.divisor(0.0, 0.0, 0.0)),
            Landing::Slid | Landing::Parallel => along_the_bend,
        };
        Ok(Self {
            footprint,
            spine,
            frame,
            closed,
            // `√(1 + K²) / (1 − κ·ρ)`: the bend's own stretch, as v1 had it, times what the
            // law adds along the path. Exactly v1's number under the plain law, which a test
            // asserts. `sweep_stretch` in `graph_field.rs` computes the same from the graph.
            stretch,
            tube,
            reads_as_is,
            ua,
            vb,
            law,
            window,
            rims: crate::graph_field::Rim::default(),
            landing,
            heights,
            planes,
            leaning,
            bulge,
        })
    }

    /// What the reading is divided by.
    ///
    /// The shader is handed the same number by `sweep_stretch`, which asks the graph rather than
    /// a built sweep, so only the tests here read it off one, and only the tests compile this
    /// (decision 1.4).
    #[cfg(test)]
    fn stretch(&self) -> f64 {
        self.stretch
    }

    /// How the section changes along the path. Test-only for the same reason as `stretch`: the
    /// shader's law comes from `sweep_law`.
    #[cfg(test)]
    fn law(&self) -> &SectionLaw {
        &self.law
    }

    /// Whether the path closes on itself. Only a test asks a built sweep, so only the tests
    /// compile this (decision 1.4).
    #[cfg(test)]
    fn is_closed(&self) -> bool {
        self.closed
    }

    /// The section's reading at `q`, at arc `w` along the path: the outline scaled and turned
    /// as the law says it is there -- the sweep v2 spec §2's one mechanism.
    ///
    /// `q = R(−θ)·x / s` and `d₂ = s·outline(q)`: scaling a distance's argument and its value
    /// by the same number is the exact distance to the scaled outline, and the rotation is an
    /// isometry, so in its own plane the section is still exactly what it was. A draft is the
    /// outline's contour `(w − a₀)·tan α` out, which is the extrude's own draft and so the same
    /// solid along a straight path. Past either end of the window the law holds its end value,
    /// so each cap is a flat section of the state the law reached there.
    ///
    /// Returned with whether the walls stand square to the caps, which decides how the reading
    /// is combined with the slab: Pythagoras is exact between two perpendicular measurements
    /// and overstates between a leaning wall and its cap, so a drafted section takes the larger
    /// of the two, **exactly as the extrude does** -- and a drafted sweep along a straight path
    /// is then the drafted extrude pointwise, which is what "one construction" has to mean. A
    /// draft's offset is therefore also left unclamped past the ends, as the extrude's is: the
    /// contour keeps growing and the slab cuts it. A scaled or turned section holds its end
    /// state past the caps instead, so the cap is a flat section of what the law reached, and
    /// the corner to its rim is the exact distance.
    fn section_at(&self, x: Point2<f64>, w: f64) -> (f64, bool) {
        if self.law.is_plain() {
            return (self.footprint.distance(x), true);
        }
        let (a0, a1) = self.window;
        let f = if a1 > a0 { ((w - a0) / (a1 - a0)).clamp(0.0, 1.0) } else { 0.0 };
        let theta = self.law.turn_at(f);
        let turned = if theta != 0.0 {
            let (sin, cos) = (-theta).sin_cos();
            Point2::new(cos * x.x - sin * x.y, sin * x.x + cos * x.y)
        } else {
            x
        };
        match self.law.taper {
            Taper::None => (self.footprint.distance_tapered(turned, 1.0, 0.0), true),
            Taper::Scale { .. } => {
                (self.footprint.distance_tapered(turned, self.law.scale_at(f), 0.0), true)
            }
            Taper::Draft { tangent } => (
                // Through the section's own offset, so the corners are cut the way the block
                // says -- the extrude's arithmetic, which is what makes the two one
                // construction.
                self.footprint.offset_by(turned, (w - a0) * tangent, self.law.corners),
                tangent == 0.0,
            ),
        }
    }

    /// The two axes of a section the frame carries, at an arc length, in the world.
    ///
    /// **A square section and one started flush differ only in what these two vectors are.** A
    /// square section's are the frame's own normal and binormal; a flush one's are the same two
    /// turned by the tilt the profile had at the start, which the frame then carries. Both are
    /// written as coefficients in the frame, so one evaluation serves both. A section held
    /// parallel is not read here: its axes are the profile's own, the same everywhere, and its
    /// landing is its own ([`Swept::land_parallel`]).
    fn axes(&self, arc: f64) -> (Vector3<f64>, Vector3<f64>, Vector3<f64>) {
        let (t, n) = self.frame.at(&self.spine, arc);
        let b = t.cross(&n);
        let f = Matrix3::from_columns(&[t, n, b]);
        (t, f * self.ua, f * self.vb)
    }
}

impl Swept {
    /// The first landing: the frame at the nearest place, and the point slid along that
    /// frame's tangent onto the section's plane through it. `None` for a path running along its
    /// own section there, which is refused at construction.
    fn land_slid(&self, p: Point3<f64>, near: &crate::Nearest) -> Option<Landed> {
        let (tangent, u, v) = self.axes(near.arc);
        // The section's own plane normal. For a square section this is the tangent and every
        // line below reduces to what this function was before held sections existed.
        let m = u.cross(&v);
        // From the walked path's cubic rather than its leg ([`leg_bulge`]).
        let (i, f) = self.spine.segment_at(near.arc);
        let d = p - near.point - leg_bulge(&self.spine, &self.frame.tangents, i, f);
        // **Slid onto the section, not projected across it** — the leaning extrude's
        // arithmetic (`SkewExtrusion`), with the spine's frame in place of the plane's.
        // Projecting instead would measure a point against a section it is not in, which is
        // what re-centres a tilted sweep.
        let square = tangent.dot(&m);
        if square.abs() <= 1e-9 {
            return None;
        }
        let slide = d.dot(&m) / square;
        Some(Landed {
            w: near.arc + slide,
            from: d - tangent * slide,
            u,
            v,
            square,
            // Every cap this landing reads took the corner, and still does.
            past_an_end: true,
            clear: f64::NEG_INFINITY,
        })
    }

    /// A section held square, landed on the plane that contains the point.
    ///
    /// Between two joints the frame's tangent is the mix of the two joints' own, and the zero
    /// of the mix is the zero of the tangent, so with `E` the leg, `d` the point from its
    /// start and `ΔT` the difference of the two tangents, the plane through the point is a root
    /// of `(d − E·f)·(T + ΔT·f) = 0`. Its leading coefficient is second order in the turn and
    /// vanishes on an even cut, so the root is written in the form that does not divide by it.
    ///
    /// **A joint's tangent is the normal of its own bisector plane**, so a point on that plane
    /// lands at the joint from the leg before and from the leg after alike, in the joint's own
    /// frame: the two sides of a bisector read one section, which is the whole repair, and
    /// which side wins a tie between two nearest places no longer matters.
    ///
    /// The leg is the one the nearest place is on, or the one beside it: a foot inside a leg is
    /// already between that leg's two bisector planes, and a foot on a joint belongs to one of
    /// the two legs meeting there. Past either end of the path the frame is held along the last
    /// leg, as it always was.
    fn land_square(&self, p: Point3<f64>, near: &crate::Nearest) -> Landed {
        land_square_on(&self.spine, &self.frame, p, near)
    }

    /// A section held parallel, landed on the plane at the point's own height.
    ///
    /// Its planes never turn, so every one of them is a height along the section's normal, and
    /// a path that climbs through them all the way crosses each once: the landing is a search
    /// of the path's points by height and not a search for the nearest place. Exact, and one
    /// place everywhere rather than only inside a tube. Left unclamped on the first and last
    /// legs, which is the frame held past the path's own ends.
    fn land_parallel(&self, p: Point3<f64>) -> Landed {
        let pts = self.spine.points();
        let m = self.ua.cross(&self.vb);
        // Rising, so the sign that made them so is the sign of the last against the first.
        let climb = (pts[pts.len() - 1] - pts[0]).dot(&m).signum();
        let height = p.coords.dot(&m) * climb;
        let i = self.heights.partition_point(|h| *h <= height).clamp(1, pts.len() - 1) - 1;
        let e = pts[i + 1] - pts[i];
        let mut f = (height - self.heights[i]) / (self.heights[i + 1] - self.heights[i]);
        // **On the walked path's cubic, at the point's own height** ([`leg_bulge`]): a Newton
        // step from the leg's place. Read from the leg's place instead, the place moves with the
        // height at a rate that steps at every joint, which is a corner in every wall.
        let tangents = &self.frame.tangents;
        if f > 0.0 && f < 1.0 {
            let over = leg_bulge(&self.spine, tangents, i, f).dot(&m) * climb;
            let rate = leg_heading(&self.spine, tangents, i, f).dot(&m) * climb;
            if rate > 1e-12 {
                f = (f - over / rate).clamp(0.0, 1.0);
            }
        }
        let fc = f.clamp(0.0, 1.0);
        let (t, _) = self.frame.within(i, fc);
        Landed {
            w: self.spine.arc_of(i) + e.norm() * f,
            from: p - pts[i] - e * f - leg_bulge(&self.spine, tangents, i, fc),
            u: self.ua,
            v: self.vb,
            square: t.dot(&m),
            past_an_end: !(0.0..=1.0).contains(&f),
            clear: f64::NEG_INFINITY,
        }
    }
}

/// The square landing of [`Swept`]'s `land_square`, on any path and frame: what a loft lands by
/// too, since its sections are held square to its path in the same planes.
pub(crate) fn land_square_on(spine: &Spine, frame: &SpineFrame, p: Point3<f64>, near: &crate::Nearest) -> Landed {
    let pts = spine.points();
    let n = pts.len();
    let tangents = &frame.tangents;
    let (mut i, _) = spine.segment_at(near.arc);
    let (mut ta, mut tb) = (tangents[i], tangents[i + 1]);
    let (mut g0, mut g1) = ((p - pts[i]).dot(&ta), (p - pts[i + 1]).dot(&tb));
    let held = |i: usize, f: f64, w: f64, from: Vector3<f64>| {
        let (t, normal) = frame.within(i, f);
        Landed { w, from, u: normal, v: t.cross(&normal), square: 1.0, past_an_end: true, clear: f64::NEG_INFINITY }
    };
    if g0 < 0.0 {
        if i == 0 {
            let e = (pts[1] - pts[0]).normalize();
            let slide = g0 / e.dot(&ta);
            return held(0, 0.0, slide, p - pts[0] - e * slide);
        }
        i -= 1;
        tb = ta;
        ta = tangents[i];
        g0 = (p - pts[i]).dot(&ta);
    } else if g1 > 0.0 {
        if i + 2 >= n {
            let e = (pts[n - 1] - pts[n - 2]).normalize();
            let slide = g1 / e.dot(&tb);
            return held(n - 2, 1.0, spine.arc_of(n - 1) + slide, p - pts[n - 1] - e * slide);
        }
        i += 1;
        ta = tb;
        g0 = g1;
        tb = tangents[i + 1];
        g1 = (p - pts[i + 1]).dot(&tb);
    }
    let _ = g1;
    let (d, e, turn) = (p - pts[i], pts[i + 1] - pts[i], tb - ta);
    let (a, b) = (-e.dot(&turn), d.dot(&turn) - e.dot(&ta));
    let root = (b * b - 4.0 * a * g0).max(0.0).sqrt();
    let below = if b >= 0.0 { b + root } else { b - root };
    // Outside the two planes after one move is outside the tube, where the tube's own
    // bound is what answers; the nearer end of the leg is read there.
    let f = if below.abs() > 1e-300 { (-2.0 * g0 / below).clamp(0.0, 1.0) } else { 0.0 };
    let (t, normal) = frame.within(i, f);
    Landed {
        w: spine.arc_of(i) + e.norm() * f,
        // From the walked path's cubic rather than its leg ([`leg_bulge`]); a loft's spine is
        // built from points, so every joint of it is taken for a corner and this is nought.
        from: d - e * f - leg_bulge(spine, tangents, i, f),
        u: normal,
        v: t.cross(&normal),
        square: 1.0,
        past_an_end: false,
        clear: f64::NEG_INFINITY,
    }
}

/// Where a search along one leg stops, going up the leg from `from`: the first place a height
/// `a·f² + b·f + c`, not negative at `from`, is nought, or the place it stops falling if that
/// comes first -- and which of the two it was, true for nought. `None` where it falls the whole
/// leg and the search goes on to the next.
///
/// Nought is a plane through the point. Stopping short of it is a point past where the planes
/// close in, at the place it comes nearest one: the two meet where the quadratic's two roots
/// do, so a point crossing from one to the other lands in one place either side.
fn first_stop(a: f64, b: f64, c: f64, from: f64) -> Option<(f64, bool)> {
    if 2.0 * a * from + b >= 0.0 {
        return Some((from, (a * from + b) * from + c <= 0.0));
    }
    let disc = b * b - 4.0 * a * c;
    if disc >= 0.0 {
        // Both roots without the cancellation, and the first of them at or after `from`.
        let root = disc.sqrt();
        let below = if b >= 0.0 { b + root } else { b - root };
        let reached = |r: f64| if r >= from - 1e-9 { r } else { f64::INFINITY };
        let one = if below.abs() > 1e-300 { reached(-2.0 * c / below) } else { f64::INFINITY };
        let other = if a.abs() > 1e-300 { reached(-below / (2.0 * a)) } else { f64::INFINITY };
        let first = one.min(other);
        (first <= 1.0).then(|| (first.max(from), true))
    } else {
        // Falling at `from` and never nought, so it opens upward: where it is least.
        let least = -b / (2.0 * a);
        (a > 0.0 && least < 1.0).then(|| (least.max(from), false))
    }
}

/// Where a flush section's search for the plane through a point came to rest.
#[derive(Clone, Copy, Debug)]
struct FlushStop {
    /// The leg, and how far along it.
    i: usize,
    f: f64,
    /// Whether it ran off the path, and if so whether off its end rather than its start.
    ran_off: Option<bool>,
    /// How far the point surely is from every section it passed ([`Clear`]).
    clear: f64,
}

impl Swept {
    /// A section started flush, landed on the plane that contains the point.
    ///
    /// Its planes lean across the path at the section's tilt, so the plane through a point
    /// crosses the path where the tilt puts it, which can be many legs from the point's nearest
    /// place: the slide the first landing made is a section's reach times the tangent of its
    /// tilt long. So the plane is walked to, from the nearest place, one leg at a time
    /// ([`Self::flush_search`]): along a leg the point's height over the leg's planes is the
    /// quadratic a square section's is, with the planes' normals in place of the tangents, and
    /// the plane through the point is where that is nought ([`first_stop`]).
    ///
    /// **Walked, and to the first such place.** Out near where a bend's planes close in, a
    /// point stands on more than one plane, and the section it belongs to is the first from
    /// its nearest place. A search by doubling steps was tried and stepped over that one onto
    /// the next: a 200 mm square round a bend of 185 read 5.8 mm a millimetre outside its own
    /// far corner, and a ray went 0.4 mm into it.
    ///
    /// **And past where they close in, to where the point comes nearest a plane.** Two planes
    /// through a point meet and are gone as it crosses there, and the walk went on to the next
    /// plane that did pass through it, eight legs further along: the same square read 5.8 mm
    /// with 4 mm of room, 4 mm outside its corner, having read 1.3 a tenth of a millimetre
    /// before. Where the height stops falling before it reaches nought is where those two
    /// planes met, so the search rests there. The section is not what is read out there
    /// ([`Leaning::kept`], [`Clear`]).
    ///
    /// **Every point is walked to.** Starting the search where the first landing's slide puts
    /// a point, and taking a plane found there within the section's reach, lands most points
    /// without the walk and lands them where the walk does. It was built and taken out again:
    /// a shader carrying both searches took a fifth as long again to compile, and drew no
    /// faster on any of the three sweeps it was timed on. **Nor does it pay on the processor**,
    /// where there is no compile, measured 2026-11-25 with the walk taken only past the reach:
    /// the reads of `sweep_landing_read_cost`'s three flush sweeps were within 2 % of the walk's,
    /// and a square round a bend cut every quarter degree read 6 % quicker tipped 45 degrees and
    /// 2.5 % slower tipped 70.
    ///
    /// The first landing slid straight along the nearest place's tangent instead, which on a
    /// bend ends beside the path: a 200 mm square started flush round a bend of 185 stood a mean
    /// 1.4 mm and up to 18 mm from where its path carries it, and stepped 1.2 mm at the joints
    /// under a twist.
    fn land_flush(&self, p: Point3<f64>, near: &crate::Nearest) -> Landed {
        let pts = self.spine.points();
        let last = pts.len() - 1;
        let reach = self.leaning.as_ref().map(|leaning| leaning.reach + self.bulge);
        let start = self.spine.segment_at(near.arc);
        let stop = self.flush_search(p, start, reach);
        if let Some(off_the_end) = stop.ran_off {
            // Past an end of the path the frame is held, and the point is slid along the last
            // leg onto the end's own plane, as it always was. It is past every plane by at
            // least its height over that one.
            let (i, f, at, base) =
                if off_the_end { (last - 1, 1.0, last, self.spine.arc_of(last)) } else { (0, 0.0, 0, 0.0) };
            let e = (pts[i + 1] - pts[i]).normalize();
            let over = (p - pts[at]).dot(&self.planes[at]);
            let slide = over / e.dot(&self.planes[at]);
            let (m, u, v, t) = flush_axes(&self.frame, &self.planes, self.ua, self.vb, i, f);
            return Landed {
                w: base + slide,
                from: p - pts[at] - e * slide,
                u,
                v,
                square: t.dot(&m),
                past_an_end: true,
                clear: stop.clear.min(over.abs()),
            };
        }
        let (i, mut f) = (stop.i, stop.f);
        let (d, e) = (p - pts[i], pts[i + 1] - pts[i]);
        // **Onto the plane through the cubic, a Newton step from the leg's** ([`leg_bulge`]). The
        // search finds the plane through the leg's place; the cubic stands off that place across
        // the path, and a tilted plane turns that into a slide of the section within it, which
        // grows with the tilt's tangent -- small at twenty degrees and most of the bulge at sixty.
        let tangents = &self.frame.tangents;
        let j = (i + 1).min(last);
        let bulge = leg_bulge(&self.spine, tangents, i, f);
        let normal = self.planes[i] * (1.0 - f) + self.planes[j] * f;
        let over = (d - e * f - bulge).dot(&normal);
        let rate = (d - e * f - bulge).dot(&(self.planes[j] - self.planes[i]))
            - leg_heading(&self.spine, tangents, i, f).dot(&normal);
        if rate.abs() > 1e-12 {
            f = (f - over / rate).clamp(0.0, 1.0);
        }
        let (m, u, v, t) = flush_axes(&self.frame, &self.planes, self.ua, self.vb, i, f);
        Landed {
            w: self.spine.arc_of(i) + e.norm() * f,
            // From the walked path's cubic rather than its leg ([`leg_bulge`]).
            from: d - e * f - leg_bulge(&self.spine, &self.frame.tangents, i, f),
            u,
            v,
            square: t.dot(&m),
            past_an_end: false,
            clear: stop.clear,
        }
    }

    /// The search for the plane through a point, from a fraction `start.1` along leg `start.0`,
    /// keeping how far the point surely is from every section it passes if it is given the
    /// section's `reach`.
    fn flush_search(&self, p: Point3<f64>, start: (usize, f64), reach: Option<f64>) -> FlushStop {
        let pts = self.spine.points();
        let last = pts.len() - 1;
        // The point's height over the plane a fraction `f` along leg `i`, as the three
        // coefficients of a quadratic in `f`: positive where the point has passed the plane.
        let height = |i: usize| {
            let (d, e, turn) = (p - pts[i], pts[i + 1] - pts[i], self.planes[i + 1] - self.planes[i]);
            (-e.dot(&turn), d.dot(&turn) - e.dot(&self.planes[i]), d.dot(&self.planes[i]))
        };
        let (mut i, at) = start;
        let (a, b, c) = height(i);
        // Passed the plane where it starts, and the search goes forward to the first plane the
        // point has not; or not reached it, and back to the first it has.
        let forward = (a * at + b) * at + c >= 0.0;
        // Either way a leg is walked from `s = 0` to `s = 1`, its heights turned over going
        // back, so that they are positive and falling toward the plane sought.
        let mut s = if forward { at } else { 1.0 - at };
        let mut clear = Clear::new();
        // A leg a turn, and each is walked once.
        for _ in 0..=pts.len() {
            if s >= 1.0 {
                if forward {
                    i += 1;
                } else if i == 0 {
                    return FlushStop { i: 0, f: 0.0, ran_off: Some(false), clear: clear.least };
                } else {
                    i -= 1;
                }
                s = 0.0;
            }
            if forward && i == last {
                return FlushStop { i: last - 1, f: 1.0, ran_off: Some(true), clear: clear.least };
            }
            let (a, b, c) = height(i);
            let walked = if forward { (a, b, c) } else { (-a, 2.0 * a + b, -(a + b + c)) };
            let stop = first_stop(walked.0, walked.1, walked.2, s);
            let to = stop.map_or(1.0, |(to, _)| to);
            let (d, e) = (p - pts[i], pts[i + 1] - pts[i]);
            if let Some(reach) = reach {
                clear.along(d, e, forward, walked, s, to, reach);
            }
            s = to;
            if let Some((_, found)) = stop {
                // **Stopped short of a plane, the search goes on if the next leg sets off
                // falling again.** The planes turn at one rate along a leg and another along
                // the next, so the height has a corner at every joint, and out where it runs
                // almost level a corner is a dip of its own: the first dip is not the lowest,
                // and which is first changes as a point moves. Stopped at the first, a reading
                // 18 mm past a diamond's tip stepped 0.2 mm. Past the path's own end there is
                // no leg to go on to.
                let next = if forward { (i + 1 < last).then_some(i + 1) } else { i.checked_sub(1) };
                let falls = |j: usize| {
                    let (a, b, _) = height(j);
                    (if forward { b } else { 2.0 * a + b }) < 0.0
                };
                if found || !next.is_some_and(falls) {
                    return FlushStop { i, f: if forward { to } else { 1.0 - to }, ran_off: None, clear: clear.least };
                }
                if let Some(reach) = reach {
                    clear.rest_of(d, e, forward, to, reach);
                }
                s = 1.0;
            }
        }
        // Not reached: every turn above either comes to rest or goes on to the next leg.
        let s = s.min(1.0);
        FlushStop { i, f: if forward { s } else { 1.0 - s }, ran_off: None, clear: clear.least }
    }
}

impl ScalarField for Swept {
    fn distance(&self, p: Point3<f64>) -> f64 {
        // Refused at construction for an empty spine, so this cannot fail here.
        let Some(near) = self.spine.nearest(p) else {
            return f64::INFINITY;
        };
        let landed = match self.landing {
            Landing::Slid => match self.land_slid(p, &near) {
                Some(landed) => landed,
                // Refused at construction, so this is the belt to those braces: a path running
                // along its own section has no sweep to measure.
                None => return f64::INFINITY,
            },
            Landing::Square => self.land_square(p, &near),
            Landing::Parallel => self.land_parallel(p),
            Landing::Flush => self.land_flush(p, &near),
        };
        let Landed { w, square, past_an_end, .. } = landed;
        let q = Point2::new(landed.from.dot(&landed.u), landed.from.dot(&landed.v));
        let (section, upright) = self.section_at(q, w);
        // **And the reading is shortened by how far the section leans.** A wall `w` from the
        // middle of a leaning prism is `w·cos θ` away square to its face, so a reading taken in
        // the section overstates by `1/cos θ` — and overstating is the one thing the contract
        // forbids. `square` is that cosine, and it is 1 for a section held square to the path.
        let lean = square.abs();
        // The slab is the window: where the solid runs along the path, which is all of it
        // unless an extent says otherwise. A closed path has no ends to cap.
        //
        // **Shortened by the lean too, because `w` is millimetres of arc and a cap is a plane.**
        // A held section's cap is its own plane at the end of the window, and the slide that
        // puts a point in its section is taken *along the path*, so the slab reads how far the
        // point is from the cap along a line that crosses it at the lean: `1 / cos` of the way
        // across. On a straight path the sections are parallel planes `cos` apart for every
        // millimetre of arc, so the slab times the cosine is the signed distance to the cap's
        // plane, exactly, before the cap and past it. Read unshortened, the owner's wing -- a
        // lens held flush at sixty degrees -- read a quarter of a millimetre past its cap as half
        // of one. One for a section held square, where this is the slab it always was.
        let slab = (!self.closed).then(|| {
            let (a0, a1) = self.window;
            ((w - (a0 + a1) * 0.5).abs() - (a1 - a0) * 0.5) * lean
        });
        // The corner is Pythagoras between two *perpendicular* measurements. A leaning section
        // and its own end cap are not perpendicular to each other, and taking the corner anyway
        // overstated a 45-degree lean by 8 mm where `SkewExtrusion` first met it — so it is
        // taken only where the two are square, exactly as `extrude_distance` guards it, and
        // not for a drafted section's walls either, as the extrude does not (`section_at`).
        //
        // **And only past the path's own ends, for a point landed on its own section.** A cap
        // part way along a leg is not square to the leg's walls: the frame leans off the leg by
        // up to half a joint's turn, so the section's coordinates slide as a point moves along
        // the path and the two readings are not square to each other. Taken anyway, a 10 mm
        // square along 100 mm legs turning five degrees read 1.025 times what its divisor of
        // 1.006 allowed, past a cap just after a joint. Past the path's own end the frame is
        // held along the last leg and the corner is exact.
        let hard = |slab: Option<f64>| match slab {
            None => section * lean,
            Some(slab)
                if section > 0.0 && slab > 0.0 && lean >= 1.0 - 1e-9 && upright && past_an_end =>
            {
                section.hypot(slab)
            }
            Some(slab) => (section * lean).max(slab),
        };
        // **A rim is the blend's bound across the two**, which holds at any angle a lean or a
        // taper puts between them, so it takes the divisor the sweep already does and no other
        // (`Rim::join`).
        // Which end is nearer is how far past the window's middle the point landed.
        // Shortened as the slab is, since a rim reads the length off the two together.
        let toward = (w - (self.window.0 + self.window.1) * 0.5) * lean;
        // A section started flush is divided where the point is ([`Leaning`]); every other, by
        // the one number.
        let stretch = match &self.leaning {
            Some(leaning) => leaning.divisor(q.coords.norm(), section, slab.map_or(0.0, |slab| slab / lean)),
            None => self.stretch,
        };
        let divided = match slab {
            Some(slab) if !self.rims.is_hard() => self.rims.join_ends(section * lean, slab, toward),
            _ => hard(slab),
        } / stretch;
        // **And no less than the path allows.** Nothing of the solid is further from the path
        // than its reach, so a point is at least its own distance from the path less that from
        // the solid, and at least as far from every section its landing walked past as
        // [`Clear`] says.
        //
        // **Out toward where the planes close in the section's reading is let go, and those
        // are what is read.** The plane through a point there is one of two about to meet, and
        // past where they do there is none: what the section reads in it says less and less of
        // where the solid is, and whichever plane the landing settles on changes from leg to
        // leg. Read as it came, a diamond 15 mm short of there stepped 0.2 mm where the landing
        // changed legs, and before the landing stopped there at all a square read 5.8 mm with
        // 4 mm of room.
        let divided = match &self.leaning {
            Some(leaning) if divided > 0.0 => {
                (divided * leaning.kept(q.coords.norm()))
                    .max(landed.clear)
                    .max(near.distance - leaning.reach - self.bulge)
            }
            _ => divided,
        };
        let Some(tube) = self.tube else {
            return divided;
        };
        // **And no more than the tube allows** -- below, where it is argued.
        let rho = near.distance;
        let held_to_tube = (rho - tube.reach).max(tube.radius - rho);
        if !self.reads_as_is {
            // A held section or a moving law reads its whole value divided, which rises no faster
            // than one a millimetre wherever the nearest place is unique, so the tube's bound
            // holds it exactly as it holds the reading below. Without it the arm round a coil read
            // 7.0 mm past its surface held flush, 5.2 scaled and 5.8 turned.
            return divided.min(held_to_tube);
        }
        // **The section read as it is, and the caps divided where they are read from
        // inside** (the sweep spec §4). The frame turns about no axis of its own, so the
        // section's coordinates change at the rate the point moves. Only the arc is stretched,
        // and only the slab reads it: past an end the nearest place is the end itself and the
        // map is rigid, so a positive slab is exact too, and a negative one is read inside the
        // section, within the reach, where the stretch bounds it.
        //
        // **And it is the hard corner's even when the rims are rounded.** Dividing only the
        // negative slab leaves a corner's zero set where it was, since a `max` reads only which
        // side is larger, but it moves a rim's: the arc lies where both readings are negative,
        // so this one would put the rim a stretch further along the path than the divided
        // reading does, and the `max` below would draw two surfaces at once -- 0.4 mm off the
        // shader on the bent sweep. A rim only takes material away, so the rounded solid lies
        // inside the hard one, and outside it the hard reading less its allowance is still no
        // more than there is. Inside, the hard solid's depth says nothing of the rounded one's,
        // so a rimmed sweep reads the divided reading there.
        let own = hard(slab.map(|slab| if slab > 0.0 { slab } else { slab / self.stretch }));
        // **Less what the frame's lean and twist can account for** (the sweep spec §4.1). A
        // polyline's frame leans off each segment toward the bisectors at its ends, so the
        // section is read across a plane tilted by up to half a joint's turn, which shortens a
        // reading `ρ` from the spine by up to `(1 − cos)·ρ` against the one a rigid segment's
        // frame would give ([`frame_tilt`]). That one is continuous and true where the nearest
        // place is unique; this one bulges at every joint and steps across a joint's inner
        // bisector wherever the legs either side turn their frames at different rates -- 2.3 mm
        // past the surface beside a 2 mm leg between 44° joints, read as it was. The two differ
        // by that much here, by as much again at the surface, no further than the reach from
        // the spine, and by the frame's twist turning a point there, so the reading less all
        // three claims no more than there is, outside or in. Where that leaves less than
        // dividing does -- within about that much of the surface -- the divided reading stands,
        // and where the frame does not meet itself round a closed spine it stands throughout.
        let reading = match (tube.allowance(rho), own > 0.0) {
            (None, _) => divided,
            (Some(allowance), true) => divided.max(own - allowance),
            (Some(_), false) if !self.rims.is_hard() => divided,
            (Some(allowance), false) => divided.min(own + allowance),
        };
        // **And no more than the tube allows.** Within it every point has one nearest place, so
        // a reading that stays inside it on the way to the surface is held as above; one whose
        // way would leave it is answered by what is known without it: the surface is at least
        // `tube − ρ` away, or the reading would have been held, and at least `ρ − reach`, since
        // nothing of the solid is further than its reach from the spine. A coil read 8.4 mm long
        // between its turns before this.
        reading.min(held_to_tube)
    }

    fn normalization(&self) -> Normalization {
        // Always: a straight spine would be exact, and a straight spine is what an extrude is
        // for. Saying `LowerBound` here is what marks a blend against a sweep approximate.
        Normalization::LowerBound
    }

    fn lipschitz(&self) -> f64 {
        1.0
    }
}

/// How square the path stays to the section it carries: the smallest `|tangent · m|` anywhere,
/// where `m` is the section's own plane normal.
///
/// `None` for a section that is square by construction. Below [`COS_FLOOR`] the sweep is refused
/// — see [`SweepError::SectionAlmostAlongThePath`].
fn worst_obliquity(
    follow: bool,
    ua: Vector3<f64>,
    vb: Vector3<f64>,
    frame: &SpineFrame,
    points: &[Point3<f64>],
) -> Option<f64> {
    // A section written in the frame is square to the path wherever its `u` and `v` are the
    // frame's own two, which is the one case with nothing to check.
    if follow && (ua - Vector3::y()).norm() < 1e-12 && (vb - Vector3::z()).norm() < 1e-12 {
        return None;
    }
    let mut worst = f64::INFINITY;
    for i in 0..points.len() {
        let t = frame.tangents[i];
        let n = frame.normals[i];
        let (u, v) = if follow {
            let f = Matrix3::from_columns(&[t, n, t.cross(&n)]);
            (f * ua, f * vb)
        } else {
            (ua, vb)
        };
        worst = worst.min(t.dot(&u.cross(&v)).abs());
    }
    worst.is_finite().then_some(worst)
}

/// How square the path must stay to a held section: a tenth, which is about 84 degrees off.
///
/// Past this the same profile is smeared over ten times its own width and the sweep is thinner
/// than it reads anywhere, which is a shape nobody asked for rather than a shape to bound.
const COS_FLOOR: f64 = 0.1;

#[cfg(test)]
mod held_tests {
    use super::*;
    use crate::Profile;

    /// A 20 mm square in the XY plane about the origin, as a profile.
    fn square() -> Profile {
        Profile::new(vec![
            Point2::new(-10.0, -10.0),
            Point2::new(10.0, -10.0),
            Point2::new(10.0, 10.0),
            Point2::new(-10.0, 10.0),
        ])
        .expect("a closed square")
    }

    /// The profile's own basis: the XY plane, so its normal is +Z.
    fn flat() -> (Vector3<f64>, Vector3<f64>, Vector3<f64>) {
        (Vector3::z(), Vector3::x(), Vector3::y())
    }

    /// **A parallel sweep keeps the section in the profile's own plane the whole way.** Swept
    /// along a path that leans, the solid leans with it — but every cut across it parallel to
    /// the profile is the profile, which a square section cannot say: that one turns to stay
    /// perpendicular to the path, so its cuts are ellipses to the profile's plane.
    #[test]
    fn a_parallel_section_stays_parallel_and_a_square_one_turns() {
        let (normal, u, v) = flat();
        // A path leaning 45 degrees in XZ, 50 mm of rise.
        let spine = Spine::new(vec![Point3::origin(), Point3::new(50.0, 0.0, 50.0)]);
        let parallel = Swept::held(square(), spine.clone(), u, Held::Parallel { normal, u, v })
            .expect("a leaning path still crosses the profile's plane");

        // Half way along, the section is the profile itself, centred on the path.
        let middle = Point3::new(25.0, 0.0, 25.0);
        assert!(parallel.distance(middle) < 0.0, "the middle of the sweep is solid");
        // Nine millimetres across the section, in the profile's own plane: still inside.
        assert!(
            parallel.distance(middle + Vector3::new(9.0, 0.0, 0.0)) < 0.0,
            "a parallel section is the profile in its own plane"
        );
        // And eleven is outside it, so the section really is 20 mm across in that plane.
        assert!(
            parallel.distance(middle + Vector3::new(11.0, 0.0, 0.0)) > 0.0,
            "and no wider than the profile"
        );

        // The square section turns with the path: it is perpendicular to a 45-degree path, so
        // the same in-plane offset of 9 mm along X is only 6.4 mm across the section and still
        // inside, while 20 mm along X leaves it.
        let held_square = Swept::new(square(), spine, u).expect("a straight path sweeps");
        assert!(held_square.distance(middle) < 0.0);
        assert!(
            held_square.distance(middle + Vector3::new(20.0, 0.0, 0.0)) > 0.0,
            "a square section is 20 mm across square to the path, which is less along X"
        );
    }

    /// **A flush section starts in the profile's plane and keeps that tilt.** With a path that
    /// meets the profile at 45 degrees, the start face lies flat in the profile's plane — so a
    /// point just inside the profile and a hair above its plane is solid, where a square section
    /// would have cut that corner off.
    #[test]
    fn a_flush_section_starts_in_the_profiles_plane() {
        let (normal, u, v) = flat();
        let spine = Spine::new(vec![Point3::origin(), Point3::new(50.0, 0.0, 50.0)]);
        let flush = Swept::held(square(), spine.clone(), u, Held::Flush { normal, u, v })
            .expect("a leaning path still crosses the profile's plane");

        // Just inside the profile's near edge, a hair above its plane. A flush start keeps it:
        // the start face IS the profile's plane, so anything above that plane and inside the
        // section is solid. A square start cuts it away, because its own start face is square
        // to the path and this corner lies behind it.
        let corner = Point3::new(-9.0, 0.0, 0.5);
        assert!(
            flush.distance(corner) < 0.0,
            "the start face is the profile's own plane, so this corner is solid: {}",
            flush.distance(corner)
        );
        // The square section cuts that same corner away, because its start face is square to
        // the path and this point is behind it.
        let square_held = Swept::new(square(), spine, u).expect("sweeps");
        assert!(
            square_held.distance(corner) > 0.0,
            "a square start cuts the corner the flush one keeps: {}",
            square_held.distance(corner)
        );
    }

    /// **A path that runs nearly along its own section is refused, not bounded.** The same
    /// profile is then smeared over many times its own width, and no divisor makes that the
    /// shape anybody asked for.
    #[test]
    fn a_path_that_runs_along_its_section_is_refused() {
        let (normal, u, v) = flat();
        // Almost entirely in the profile's own plane: 3 degrees out of it.
        let spine = Spine::new(vec![
            Point3::origin(),
            Point3::new(100.0, 0.0, 100.0 * (3.0f64).to_radians().tan()),
        ]);
        let made = Swept::held(square(), spine, u, Held::Parallel { normal, u, v });
        assert!(
            matches!(made, Err(SweepError::SectionAlmostAlongThePath { .. })),
            "3 degrees off the profile's own plane should be refused"
        );
    }

    /// And every reading stays a lower bound: never further from nought than the truth. Checked
    /// against the shape a parallel sweep along a straight path actually is — a sheared box,
    /// whose exact distance is known outside it.
    #[test]
    fn a_held_section_never_reads_further_than_the_truth() {
        let (normal, u, v) = flat();
        let spine = Spine::new(vec![Point3::origin(), Point3::new(0.0, 0.0, 60.0)]);
        // Straight up: parallel and square agree here, and both are exact against a box.
        let parallel = Swept::held(square(), spine, u, Held::Parallel { normal, u, v })
            .expect("a vertical path is square to the profile");
        for p in [
            Point3::new(0.0, 0.0, 30.0),
            Point3::new(15.0, 0.0, 30.0),
            Point3::new(0.0, 0.0, 80.0),
            Point3::new(30.0, 40.0, 30.0),
        ] {
            let read = parallel.distance(p);
            // The true distance to a 20x20x60 box standing on the origin.
            let q = Vector3::new(p.x.abs() - 10.0, p.y.abs() - 10.0, (p.z - 30.0).abs() - 30.0);
            let truth = q.map(|c| c.max(0.0)).norm() + q.max().min(0.0);
            assert!(
                read.abs() <= truth.abs() + 1e-9,
                "at {p:?} the sweep read {read} against a true {truth}"
            );
            assert_eq!(
                read > 0.0,
                truth > 0.0,
                "at {p:?} the sweep and the box disagree about inside"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Profile;
    use crate::Extrusion;
    use std::f64::consts::{PI, TAU};

    fn square(half: f64) -> Profile {
        Profile::new(vec![
            Point2::new(-half, -half),
            Point2::new(half, -half),
            Point2::new(half, half),
            Point2::new(-half, half),
        ])
        .unwrap()
    }

    fn circle(r: f64, n: usize) -> Profile {
        Profile::new(
            (0..n)
                .map(|i| {
                    let a = TAU * i as f64 / n as f64;
                    Point2::new(r * a.cos(), r * a.sin())
                })
                .collect(),
        )
        .unwrap()
    }

    /// A planar S: a quarter turn up through vertical, then the mirror of it — the tangent
    /// passes through `+Z` at the first arc's middle and the curve inflects between the two.
    pub(super) fn s_bend(radius: f64, samples: usize) -> Vec<Point3<f64>> {
        let mut out = Vec::new();
        for i in 0..=samples {
            let phi = -PI / 2.0 + PI * i as f64 / samples as f64;
            out.push(Point3::new(radius * phi.cos(), 0.0, radius + radius * phi.sin()));
        }
        for i in 1..=samples {
            let phi = PI / 2.0 - PI * i as f64 / samples as f64;
            out.push(Point3::new(-2.0 * radius + radius * -phi.cos(), 0.0, 3.0 * radius + radius * phi.sin()));
        }
        out
    }

    /// A straight spine adds nothing: the sweep is the extrude of the same profile.
    ///
    /// The frame contributes nothing on a straight line and the stretch is one, so this
    /// isolates the placement — `(u, v, w)` against `(x, y, z)` — and the caps.
    #[test]
    fn a_straight_spine_reproduces_an_extrude() {
        let profile = square(6.0);
        let spine = Spine::new(vec![Point3::origin(), Point3::new(0.0, 0.0, 50.0)]);
        let swept = Swept::new(profile.clone(), spine, Vector3::x()).unwrap();
        let extrude = Extrusion { rims: Default::default(), footprint: profile.into(), start: 0.0, height: 50.0, depth: crate::Depth::One, draft_tangent: 0.0, corners: Default::default() };
        assert_eq!(swept.stretch(), 1.0);
        for x in -3..=3 {
            for y in -3..=3 {
                for z in -2..=12 {
                    let p = Point3::new(x as f64 * 4.0, y as f64 * 4.0, z as f64 * 5.0);
                    let (a, b) = (swept.distance(p), extrude.distance(p));
                    assert!((a - b).abs() < 1e-9, "at {p:?}: sweep {a}, extrude {b}");
                }
            }
        }
    }

    /// A circle carried round a ring is a torus, and a torus is analytic.
    ///
    /// **The one test that checks the frame, the mapping and the bound against something that
    /// is not this code.** Every section of a torus is congruent and lies in the half-plane
    /// through the axis, which is exactly the section plane the nearest ring point gives — so
    /// the sweep's reading should be the torus's own distance, *undivided*: the bend stretches
    /// only the arc, and a closed ring has no caps to read it (the sweep spec §4). The stretch
    /// `1 / (1 − r/R)` is still the leaf's number, for what reads the arc. The polygonal
    /// approximations to both circles are what the tolerance is for.
    #[test]
    fn a_circle_along_a_ring_is_a_torus() {
        let (big, small) = (30.0, 5.0);
        let ring: Vec<Point3<f64>> = (0..=360)
            .map(|i| {
                let a = TAU * (i % 360) as f64 / 360.0;
                Point3::new(big * a.cos(), big * a.sin(), 0.0)
            })
            .collect();
        let swept = Swept::new(circle(small, 96), Spine::new(ring), Vector3::x()).unwrap();
        assert!(swept.is_closed());
        let expected_stretch = 1.0 / (1.0 - small / big);
        assert!(
            (swept.stretch() - expected_stretch).abs() < 0.02,
            "stretch {} for r/R = {}",
            swept.stretch(),
            small / big
        );
        let torus = crate::Torus { centre: Point3::origin(), major_radius: big, minor_radius: small };
        let mut worst = 0.0f64;
        for x in -8..=8 {
            for y in -8..=8 {
                for z in -3..=3 {
                    let p = Point3::new(x as f64 * 5.0, y as f64 * 5.0, z as f64 * 3.0);
                    let got = swept.distance(p);
                    let want = torus.distance(p);
                    worst = worst.max((got - want).abs());
                    // Never overstated in *magnitude*: a lower bound reads no further from the
                    // surface than the truth on either side of it. The first draft of this
                    // line asserted `sweep <= torus`, which is the right direction outside and
                    // the wrong one inside, and it failed on an interior point reading -0.297
                    // against -0.359 -- which was the stretch the reading was divided by then.
                    assert!(got.abs() <= want.abs() + 0.05, "at {p:?}: {got} overstates {want}");
                    if want.abs() > 0.1 {
                        assert!(got.signum() == want.signum(), "at {p:?}: {got} vs {want} disagree on side");
                    }
                }
            }
        }
        assert!(worst < 0.05, "the sweep and the torus disagree by {worst} mm somewhere");
    }

    /// The frame is continuous through vertical and through an inflection.
    ///
    /// A fixed up-vector frame fails the first — the section spins a full turn where the tangent
    /// passes through `+Z` — and Frenet fails the second. The rotation-minimising frame does
    /// neither, and this is the property the design was chosen for.
    #[test]
    fn the_frame_does_not_flip_through_vertical_or_an_inflection() {
        let spine = Spine::new(s_bend(20.0, 60));
        let frame = SpineFrame::along(&spine, Vector3::y()).unwrap();
        let normals = frame.normals();
        for w in normals.windows(2) {
            assert!(
                w[0].dot(&w[1]) > 0.98,
                "the normal turned {:.1}° between two samples",
                w[0].dot(&w[1]).clamp(-1.0, 1.0).acos().to_degrees()
            );
        }
        // And it stayed perpendicular to the tangent all the way along.
        for (i, n) in normals.iter().enumerate() {
            let (t, _) = frame.at(&spine, spine.points()[i].coords.norm() * 0.0 + {
                let pts = spine.points();
                let mut arc = 0.0;
                for k in 1..=i {
                    arc += (pts[k] - pts[k - 1]).norm();
                }
                arc
            });
            assert!(n.dot(&t).abs() < 1e-6, "sample {i}: normal is {:.3} off square", n.dot(&t));
        }
    }

    /// The field never claims more room than there is, along a spine that bends both ways.
    #[test]
    fn a_sweep_never_overstates_the_room_before_its_surface() {
        let swept = Swept::new(square(4.0), Spine::new(s_bend(20.0, 40)), Vector3::y()).unwrap();
        let dirs = [Vector3::x(), Vector3::y(), Vector3::z(), -Vector3::x(), -Vector3::z()];
        for x in -6..=6 {
            for y in -3..=3 {
                for z in -2..=14 {
                    let from = Point3::new(x as f64 * 8.0, y as f64 * 4.0, z as f64 * 6.0);
                    let claimed = swept.distance(from);
                    if claimed <= 0.0 {
                        continue;
                    }
                    for d in dirs {
                        for step in 1..=16 {
                            let at = from + d * (claimed * step as f64 / 16.0);
                            assert!(
                                swept.distance(at) > -1e-9,
                                "from {from:?} along {d:?}: crossed the surface inside a claimed {claimed}",
                            );
                        }
                    }
                }
            }
        }
    }

    /// **Beside its walls a square sweep reads a true distance.** The bend stretches only the
    /// arc: a rotation-minimising frame turns about no axis of its own, so the section's two
    /// coordinates change at exactly the rate a point moves, and only the caps read the arc
    /// (the sweep spec §4). So beside the walls the reading has the unit gradient every exact
    /// source is held to, where dividing everything by the stretch made it 0.72 here.
    #[test]
    fn beside_its_walls_a_square_sweep_reads_a_true_distance() {
        // A quarter turn of radius 40 carrying a 16 mm square: a stretch of 1/(1 − 8√2/40).
        let arc: Vec<Point3<f64>> = (0..=90)
            .map(|i| {
                let a = 0.5 * PI * i as f64 / 90.0;
                Point3::new(40.0 * a.cos(), 40.0 * a.sin(), 0.0)
            })
            .collect();
        let swept = Swept::new(square(8.0), Spine::new(arc), Vector3::z()).unwrap();
        // Out from the middle of the turn along the section's two axes, both ways, inside the
        // walls and out past them -- the inside of the bend included, which is where the
        // section planes converge.
        let mid = PI / 4.0;
        let centre = Point3::new(40.0 * mid.cos(), 40.0 * mid.sin(), 0.0);
        let radial = Vector3::new(mid.cos(), mid.sin(), 0.0);
        let mut points = Vec::new();
        for d in [-6.0, -3.0, -1.0, 1.0, 3.0, 6.0, 12.0] {
            for axis in [radial, -radial, Vector3::z(), -Vector3::z()] {
                points.push(centre + axis * (8.0 + d));
            }
        }
        let deviation = crate::gradient_deviation(&swept, &points, 1e-3);
        assert!(deviation < 1e-3, "the reading's gradient is {deviation} off a unit one");
    }

    /// **Between the turns of a coil the field claims no more room than there is.** A point
    /// midway between two turns is as near the one's spine as the other's, and the section at
    /// its own nearest place can be out on an arm turned away from it while the other turn's
    /// is turned toward it. Dividing by the bend's stretch did not cover that: a 16 mm square
    /// on a 20 mm arm round a coil of radius 60 read past its surface by 8.4 mm. What stops it
    /// is the tube the section's own reading is trusted in (the sweep spec §4).
    #[test]
    fn a_sweep_never_overstates_the_room_between_the_turns_of_a_coil() {
        let coil: Vec<Point3<f64>> = (0..=120)
            .map(|i| {
                let a = 2.0 * TAU * i as f64 / 120.0;
                Point3::new(60.0 * a.cos(), 60.0 * a.sin(), 15.0 * a)
            })
            .collect();
        let on_an_arm = Profile::new(vec![
            Point2::new(12.0, -8.0),
            Point2::new(28.0, -8.0),
            Point2::new(28.0, 8.0),
            Point2::new(12.0, 8.0),
        ])
        .unwrap();
        let swept = Swept::new(on_an_arm, Spine::new(coil), Vector3::x()).unwrap();
        // Round the outside of the coil, from beside it to well clear, over the height of the
        // middle turn.
        let mut points = Vec::new();
        for k in 0..36 {
            let a = TAU * k as f64 / 36.0;
            for r in [65.0, 75.0, 85.0, 100.0] {
                for z in 0..14 {
                    points.push(Point3::new(r * a.cos(), r * a.sin(), 50.0 + 7.0 * z as f64));
                }
            }
        }
        let over = crate::overstatement(&swept, &points, &crate::probe_directions(), 0.25, 1.2);
        assert!(over < 1e-9, "claimed {over} mm more room than there was");
    }

    /// **And between the turns of a coil, a section held at an angle or moved by a law claims no
    /// more room either.** The same arm round the same coil, held flush with a plane tipped off
    /// the path's start, held parallel to the plane the coil climbs through, and held square
    /// under a scale, a twist and a draft. None of these reads its section as it is, so all of
    /// them divide the whole reading -- and the divisor says nothing about the cut locus between
    /// the turns, where the nearest place jumps and a point is read against a section facing
    /// away from the turn beside it.
    #[test]
    fn a_held_or_moving_section_never_overstates_the_room_between_the_turns_of_a_coil() {
        let coil: Vec<Point3<f64>> = (0..=120)
            .map(|i| {
                let a = 2.0 * TAU * i as f64 / 120.0;
                Point3::new(60.0 * a.cos(), 60.0 * a.sin(), 15.0 * a)
            })
            .collect();
        let on_an_arm = || {
            Profile::new(vec![
                Point2::new(12.0, -8.0),
                Point2::new(28.0, -8.0),
                Point2::new(28.0, 8.0),
                Point2::new(12.0, 8.0),
            ])
            .unwrap()
        };
        // A plane through the coil's start, its normal tipped twenty degrees off the start
        // tangent toward the coil's centre.
        let start = (coil[1] - coil[0]).normalize();
        let inward = -Vector3::x();
        let tip = 20f64.to_radians();
        let normal = start * tip.cos() + inward * tip.sin();
        let u = (Vector3::x() - normal * normal.x).normalize();
        let flush = Held::Flush { normal, u, v: normal.cross(&u) };
        let parallel = Held::Parallel { normal: Vector3::z(), u: Vector3::x(), v: Vector3::y() };
        let law = |taper: Taper, twist: f64| SectionLaw { taper, twist, ..SectionLaw::default() };
        let cases: Vec<(&str, Held, SectionLaw)> = vec![
            ("held flush", flush, SectionLaw::default()),
            ("held parallel", parallel, SectionLaw::default()),
            ("scaled to 0.7", Held::Square, law(Taper::Scale { end: 0.7 }, 0.0)),
            ("turned a quarter", Held::Square, law(Taper::None, PI / 2.0)),
            ("drafted out a degree", Held::Square, law(Taper::Draft { tangent: 1f64.to_radians().tan() }, 0.0)),
            ("held flush and scaled", flush, law(Taper::Scale { end: 0.8 }, 0.0)),
        ];
        let mut points = Vec::new();
        for k in 0..36 {
            let a = TAU * k as f64 / 36.0;
            for r in [65.0, 75.0, 85.0, 100.0] {
                for z in 0..14 {
                    points.push(Point3::new(r * a.cos(), r * a.sin(), 50.0 + 7.0 * z as f64));
                }
            }
        }
        for (what, held, law) in cases {
            let swept = Swept::under_law(on_an_arm(), Spine::new(coil.clone()), Vector3::x(), held, law)
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            let over = crate::overstatement(&swept, &points, &crate::probe_directions(), 0.25, 1.2);
            assert!(over < 1e-9, "{what}: claimed {over} mm more room than there was");
        }
    }

    /// **Where nothing comes back, the tube is the tightest bend's**: a sixty degree arc of
    /// radius 50 has a tube of 50, and a straight spine has no edge to its tube at all.
    #[test]
    fn a_spine_that_never_turns_a_right_angle_has_the_tube_of_its_tightest_bend() {
        let arc: Vec<Point3<f64>> = (0..=120)
            .map(|i| {
                let a = PI / 3.0 * i as f64 / 120.0;
                Point3::new(50.0 * a.cos(), 50.0 * a.sin(), 0.0)
            })
            .collect();
        let tube = tube_radius(&arc);
        assert!((tube - 50.0).abs() < 0.01, "a 60 degree arc of radius 50 has a tube of {tube}");
        let straight = [Point3::origin(), Point3::new(0.0, 0.0, 100.0)];
        assert!(tube_radius(&straight).is_infinite());
    }

    /// **Cut unevenly, a bend still claims no more room than there is.** The frame turns within
    /// a segment at the rate its two end tangents differ, so a short segment between long ones
    /// turns it three times faster than the bend here, and leans it off the segment on the way;
    /// the section then steps across each joint's inner bisector, which the reading allows for
    /// ([`frame_tilt`]) -- read without that allowance, 0.0096 mm past the surface at 20 from the
    /// spine. Three quarters of a turn of radius 60, cut alternately into segments of 0.15 and
    /// 0.03 radians, carrying a 30 mm square that reaches 21 of the tube's 40: probed from beside
    /// the walls to well inside the bend at a tenth of a millimetre, and across the joints'
    /// bisectors at four thousandths, which is fine enough to see the step.
    #[test]
    fn an_unevenly_cut_bend_never_overstates_the_room_before_its_surface() {
        let mut arc = Vec::new();
        let (mut a, mut long) = (0.0f64, true);
        while a < 1.5 * PI {
            arc.push(Point3::new(60.0 * a.cos(), 60.0 * a.sin(), 0.0));
            a += if long { 0.15 } else { 0.03 };
            long = !long;
        }
        let swept = Swept::new(square(15.0), Spine::new(arc.clone()), Vector3::z()).unwrap();
        assert!(swept.tube.is_some(), "the section reads in its tube here, or this tests nothing");
        let mut points = Vec::new();
        for k in 0..48 {
            let a = 1.5 * PI * (k as f64 + 0.5) / 48.0;
            for r in [20.0, 30.0, 38.0, 44.0, 78.0, 85.0, 95.0] {
                for z in [-24.0, -16.0, -8.0, 0.0, 8.0, 16.0, 24.0] {
                    points.push(Point3::new(r * a.cos(), r * a.sin(), z));
                }
            }
        }
        let over = crate::overstatement(&swept, &points, &crate::probe_directions(), 0.1, 1.2);
        assert!(over < 1e-9, "claimed {over} mm more room than there was");
        // Across the bisectors of joints of both kinds, short leg first and long leg first.
        let mut across = Vec::new();
        for i in (1..arc.len() - 1).step_by(9) {
            let (e0, e1) = ((arc[i] - arc[i - 1]).normalize(), (arc[i + 1] - arc[i]).normalize());
            let (along, inward) = ((e0 + e1).normalize(), (e1 - e0).normalize());
            for depth in [16.0, 18.0, 20.0, 22.0] {
                for side in [inward, -inward] {
                    for off in [-0.05, 0.0, 0.05] {
                        across.push(arc[i] + side * depth + along * off);
                    }
                }
            }
        }
        let in_plane: Vec<Vector3<f64>> = (0..48)
            .map(|k| {
                let a = TAU * k as f64 / 48.0;
                Vector3::new(a.cos(), a.sin(), 0.0)
            })
            .collect();
        let over = crate::overstatement(&swept, &across, &in_plane, 0.004, 1.2);
        assert!(over < 1e-9, "across the joints, claimed {over} mm more room than there was");
    }

    /// **A spine that comes back closes its tube at half the gap.** Between the turns of a coil
    /// of pitch 94 the tube is no wider than 47, whatever the bend allows (64 here); across a U
    /// whose legs are 80 apart, no wider than 40; and a ring's is kept to 0.71 of its radius,
    /// the price of a rule that admits a quarter of a circle -- conservative, never generous.
    #[test]
    fn a_spine_that_comes_back_has_a_tube_no_wider_than_half_the_gap() {
        let coil: Vec<Point3<f64>> = (0..=240)
            .map(|i| {
                let a = 2.0 * TAU * i as f64 / 240.0;
                Point3::new(60.0 * a.cos(), 60.0 * a.sin(), 15.0 * a)
            })
            .collect();
        let tube = tube_radius(&coil);
        assert!(tube > 30.0 && tube <= 15.0 * PI, "a coil of pitch {} has a tube of {tube}", 30.0 * PI);
        let mut u: Vec<Point3<f64>> =
            (0..20).map(|i| Point3::new(-40.0, 0.0, 100.0 - 5.0 * i as f64)).collect();
        u.extend((0..=90).map(|i| {
            let a = PI + PI * i as f64 / 90.0;
            Point3::new(40.0 * a.cos(), 0.0, 40.0 * a.sin())
        }));
        u.extend((1..=20).map(|i| Point3::new(40.0, 0.0, 5.0 * i as f64)));
        let tube = tube_radius(&u);
        assert!(tube > 25.0 && tube <= 40.0, "a U 80 wide has a tube of {tube}");
        let ring: Vec<Point3<f64>> = (0..=180)
            .map(|i| {
                let a = TAU * (i % 180) as f64 / 180.0;
                Point3::new(50.0 * a.cos(), 50.0 * a.sin(), 0.0)
            })
            .collect();
        let tube = tube_radius(&ring);
        assert!(tube > 34.0 && tube <= 50.0 * std::f64::consts::FRAC_1_SQRT_2 + 0.1, "a ring of 50 has a tube of {tube}");
    }

    /// **A corner that turns a right angle or more has no tube at all**, however long its legs:
    /// the two legs meet at a gap of nothing that is square to both, and a section there has no
    /// one nearest place to be read from. Its bend alone would have allowed a hundred.
    #[test]
    fn a_corner_past_a_right_angle_has_no_tube() {
        let turn = 100f64.to_radians();
        let corner = [
            Point3::new(-100.0, 0.0, 0.0),
            Point3::origin(),
            Point3::new(100.0 * turn.cos(), 100.0 * turn.sin(), 0.0),
        ];
        assert_eq!(tube_radius(&corner), 0.0);
        // And a sweep along it falls back to dividing everything, rather than reading a section
        // it has no tube for.
        let swept = Swept::new(square(4.0), Spine::new(corner.to_vec()), Vector3::z()).unwrap();
        assert!(swept.tube.is_none());
    }

    /// A polyline in the XY plane that runs `start` along +X to the origin and then turns left
    /// by each `(degrees, length)` in turn.
    fn legs(start: f64, turns: &[(f64, f64)]) -> Vec<Point3<f64>> {
        let mut points = vec![Point3::new(-start, 0.0, 0.0), Point3::origin()];
        let mut heading = 0.0f64;
        for &(degrees, length) in turns {
            heading += degrees.to_radians();
            let last = *points.last().unwrap();
            points.push(last + Vector3::new(heading.cos(), heading.sin(), 0.0) * length);
        }
        points
    }

    /// How far a march from `from` along `dir` goes past the surface inside the room `field`
    /// claims there: nought where the claim held. `crate::overstatement`'s march kept to one
    /// direction, so that two readings of one solid can be set against each other at the same
    /// point over the same samples -- they share a zero set, so they meet the surface at the
    /// same sample, and only what they claimed can differ.
    fn claim_past(field: &Swept, from: Point3<f64>, dir: Vector3<f64>, step: f64) -> f64 {
        let claimed = field.distance(from);
        if !(claimed > 0.0) {
            return 0.0;
        }
        let mut t = 0.0;
        while t < claimed * 1.2 {
            if field.distance(from + dir * t) <= 0.0 {
                return (claimed - t).max(0.0);
            }
            t += step;
        }
        0.0
    }

    /// **Cut coarsely, in its tube a sweep claims no more room than dividing claimed.** A
    /// polyline's frame takes the bisector for its tangent at a joint and leans off each
    /// segment toward it, so the section is read across a plane tilted up to half the joint's
    /// turn: the solid bulges toward `reach / cos` there, and where a short leg turns its frame
    /// faster than a long one the section steps across the joint's inner bisector. Neither is
    /// second order in a coarse cut, and the reading in the tube has to allow for both
    /// (the sweep spec §4.1): reading the section as it was, 20 mm squares round 10 and 20 mm
    /// legs between 40° joints claimed up to 0.14 and 0.32 mm more than dividing did, and a
    /// closed hexagon, whose frame turns its whole closing corner at once, 10.8 more. Probed
    /// round every joint, both sides and out of the plane, at the same samples for both
    /// readings, so the comparison is exact rather than a tolerance.
    #[test]
    fn in_its_tube_a_coarsely_cut_polyline_claims_no_more_room_than_dividing_did() {
        let hexagon: Vec<Point3<f64>> = (0..=6)
            .map(|i| {
                let a = TAU * (i % 6) as f64 / 6.0;
                Point3::new(100.0 * a.cos(), 100.0 * a.sin(), 0.0)
            })
            .collect();
        // A coil cut into alternately long and short pieces, for a spine that leaves its plane.
        let mut coil = Vec::new();
        let (mut a, mut long) = (0.0f64, true);
        while a < 1.5 * TAU {
            coil.push(Point3::new(60.0 * a.cos(), 60.0 * a.sin(), 25.0 * a));
            a += if long { 0.35 } else { 0.07 };
            long = !long;
        }
        let cases = [
            ("a 2 mm leg between 44° joints", legs(100.0, &[(44.0, 2.0), (44.0, 100.0)]), 30.0),
            ("the same carrying a 20 mm square", legs(100.0, &[(44.0, 2.0), (44.0, 100.0)]), 10.0),
            ("a 10 mm leg between 40° joints", legs(100.0, &[(40.0, 10.0), (40.0, 100.0)]), 10.0),
            ("a 20 mm leg between 40° joints", legs(100.0, &[(40.0, 20.0), (40.0, 100.0)]), 10.0),
            ("a 10 mm leg between 30° joints", legs(100.0, &[(30.0, 10.0), (30.0, 100.0)]), 10.0),
            ("a 4 mm leg between 10° joints", legs(100.0, &[(10.0, 4.0), (10.0, 100.0)]), 10.0),
            ("a 5 mm leg from the start to a 30° joint", legs(5.0, &[(30.0, 100.0)]), 10.0),
            ("a hexagon closing where it starts", hexagon, 30.0),
            ("a coil cut unevenly", coil, 8.0),
        ];
        let mut directions: Vec<Vector3<f64>> = (0..48)
            .map(|k| {
                let a = TAU * k as f64 / 48.0;
                Vector3::new(a.cos(), a.sin(), 0.0)
            })
            .collect();
        directions.extend(crate::probe_directions().iter().map(|d| d.normalize()));
        let mut worst = Vec::new();
        for (what, points, half) in cases {
            let swept = Swept::new(square(half), Spine::new(points.clone()), Vector3::z()).unwrap();
            let mut divided = swept.clone();
            divided.tube = None;
            let closed = (points[0] - points[points.len() - 1]).norm() < 1e-9;
            let n = points.len();
            let joints: Vec<usize> = if closed { (0..n - 1).collect() } else { (1..n - 1).collect() };
            let step = half / 500.0;
            let mut excess = 0.0f64;
            for &i in joints.iter().take(8) {
                let before = if i == 0 { points[n - 2] } else { points[i - 1] };
                let (e0, e1) = ((points[i] - before).normalize(), (points[i + 1] - points[i]).normalize());
                let along = (e0 + e1).normalize();
                let inward = (e1 - e0).try_normalize(1e-12).unwrap_or_else(|| any_perpendicular(along).normalize());
                let across = along.cross(&inward);
                let leg = (points[i] - before).norm().min((points[i + 1] - points[i]).norm());
                for k in -2..=2 {
                    for depth in [0.8, 1.0, 1.15, 1.3, 1.5, 1.8, 2.2] {
                        for side in [inward, -inward, across] {
                            let from = points[i] + along * (k as f64 * leg / 4.0) + side * (depth * half);
                            for &dir in &directions {
                                let more = claim_past(&swept, from, dir, step)
                                    - claim_past(&divided, from, dir, step);
                                excess = excess.max(more);
                            }
                        }
                    }
                }
            }
            worst.push((what, excess));
        }
        assert!(
            worst.iter().all(|(_, excess)| *excess < 1e-9),
            "claimed more past the surface than dividing did: {worst:?}"
        );
    }

    /// **Beside a short leg between two sharp joints, the field claims no room the bulge at the
    /// leg's end takes.** The frame leans 22° off the leg at each end of it, so a 60 mm square
    /// is read 30 / cos 22° = 32.4 mm deep there and 30 at the middle. A point 45 mm out from the
    /// middle read 15, undivided, where a solid point 1 mm along at 32.3 deep is 12.7 away.
    #[test]
    fn beside_a_short_leg_the_field_claims_no_room_the_bulge_at_its_end_takes() {
        let points = legs(100.0, &[(44.0, 2.0), (44.0, 100.0)]);
        let swept = Swept::new(square(30.0), Spine::new(points.clone()), Vector3::z()).unwrap();
        let leg = (points[2] - points[1]).normalize();
        let outward = Vector3::new(leg.y, -leg.x, 0.0);
        let middle = nalgebra::center(&points[1], &points[2]);
        let mut worst = (0.0f64, 0.0, 0.0);
        for end in [points[1], points[2]] {
            for k in 0..=24 {
                let solid = end + outward * (30.0 + 0.1 * k as f64);
                if swept.distance(solid) > 0.0 {
                    continue;
                }
                for depth in [35.0, 40.0, 45.0, 50.0, 60.0] {
                    let from = middle + outward * depth;
                    let (claimed, room) = (swept.distance(from), (solid - from).norm());
                    if claimed - room > worst.0 {
                        worst = (claimed - room, claimed, depth);
                    }
                }
            }
        }
        let (over, claimed, depth) = worst;
        assert!(over <= 0.0, "{depth} mm out from the leg claimed {claimed}, {over} past solid");
    }

    /// **A closed spine's tube is closed by the corner where it starts, too.** That corner is a
    /// joint like every other, and here it is the tightest: a path that runs straight out of its
    /// start, round 330° of an arc of radius 100 and straight back in, meeting itself at 30°
    /// between two 5 mm legs -- a bend of radius 9.5, where the arc allows 100 and the far side
    /// about 70. Reading only the joints between the first point and the last left it out.
    #[test]
    fn a_closed_paths_tube_is_closed_by_the_corner_where_it_starts() {
        // Out along +X, then round an arc centred 100 above, ending on the line that comes back
        // into the start heading 330°: that puts the arc's start 2 − √3 of its radius along.
        let along = 100.0 * (2.0 - 3f64.sqrt());
        let centre = Point3::new(along, 100.0, 0.0);
        let mut path = vec![Point3::origin(), Point3::new(5.0, 0.0, 0.0)];
        for k in 0..=22 {
            let a = (-90.0 + 15.0 * k as f64).to_radians();
            path.push(centre + Vector3::new(a.cos(), a.sin(), 0.0) * 100.0);
        }
        let back = Vector3::new(30f64.to_radians().cos(), -(30f64.to_radians().sin()), 0.0);
        let end = *path.last().unwrap();
        assert!(end.coords.cross(&back).norm() < 1e-9, "the arc ends on the way back in: {end:?}");
        path.push(Point3::origin() - back * 5.0);
        path.push(Point3::origin());
        let corner = 30f64.to_radians() / 5.0;
        let tube = tube_radius(&path);
        assert!(
            tube <= 1.0 / corner + 1e-9,
            "a closing corner of radius {:.2} gave a tube of {tube:.2}",
            1.0 / corner
        );
    }

    /// A profile wider than the bend is refused by name, and one just narrower is not.
    #[test]
    fn a_profile_wider_than_the_bend_is_refused() {
        // A quarter circle of radius 10: curvature 0.1 per mm.
        let arc: Vec<Point3<f64>> = (0..=30)
            .map(|i| {
                let a = 0.5 * PI * i as f64 / 30.0;
                Point3::new(10.0 * a.cos(), 10.0 * a.sin(), 0.0)
            })
            .collect();
        let wide = Swept::new(square(11.0), Spine::new(arc.clone()), Vector3::z());
        let err = wide.expect_err("a square reaching further than the bend's radius");
        assert!(
            matches!(err, SweepError::FoldsThroughItself { .. }),
            "refused as {err:?} rather than for folding"
        );
        assert!(err.to_string().contains("fold"), "{err}");
        // Reach is the corner, `11·√2`, so this one fails too; half-width 6 reaches 8.5 and fits.
        Swept::new(square(6.0), Spine::new(arc), Vector3::z()).expect("fits inside the bend");
    }

    /// A hexagon of circumradius 150 about the Z axis, closed: it starts and ends at its corner
    /// on +X, which is where the frame has to wrap.
    fn hexagon() -> Vec<Point3<f64>> {
        (0..=6)
            .map(|k| {
                let a = TAU * (k % 6) as f64 / 6.0;
                Point3::new(150.0 * a.cos(), 150.0 * a.sin(), 0.0)
            })
            .collect()
    }

    /// **A closed polyline's frame turns through the corner where it closes as through every
    /// other.** The tangent at a sample is the mean of its two segments', and at the first and
    /// last samples of a closed spine those are the last segment and the first: read as an open
    /// path's ends instead, the frame left along the first leg and arrived along the last, so the
    /// whole corner was turned at once where the path closes and the section was read across a
    /// plane leaning the whole sixty degrees off the leg beside it. A 60 mm square round the
    /// hexagon claimed 13 mm more room than there was about that corner.
    #[test]
    fn a_closed_polylines_frame_turns_through_the_corner_where_it_closes() {
        let ring = hexagon();
        let frame = SpineFrame::along(&Spine::new(ring.clone()), Vector3::z()).expect("a frame");
        let first = (ring[1] - ring[0]).normalize();
        let last = (ring[6] - ring[5]).normalize();
        let bisector = (first + last).normalize();
        for t in [frame.tangents[0], frame.tangents[6]] {
            assert!((t - bisector).norm() < 1e-12, "the closing corner's tangent is {t:?}, not {bisector:?}");
        }
        let swept = Swept::new(square(30.0), Spine::new(ring.clone()), Vector3::z()).expect("sweeps");
        let mut probes = Vec::new();
        for corner in [ring[0], ring[2]] {
            for i in 0..9 {
                for j in 0..9 {
                    for k in 0..5 {
                        let o = Vector3::new(
                            -60.0 + 15.0 * i as f64 + 0.37,
                            -60.0 + 15.0 * j as f64 - 0.21,
                            -50.0 + 25.0 * k as f64 + 0.13,
                        );
                        probes.push(corner + o);
                    }
                }
            }
        }
        let over = crate::overstatement(&swept, &probes, &crate::probe_directions(), 0.25, 1.2);
        assert!(over < 0.25, "claimed {over} mm more room than there was");
    }

    /// **And the corner where a closed spine closes is a joint for the stretch and the fold
    /// refusal too.** The closed path whose tube the closing corner narrows: out 5 mm along +X,
    /// round an arc of radius 100, and back in along the last 5 mm at 30 degrees to the first leg.
    /// Every other joint turns 15 degrees over 26 mm or less, a radius of 100; the corner where it
    /// closes turns 30 over 5, a radius of 9.5. A 16 mm square reaches 11.3, so it fits every
    /// other corner and folds at that one -- refused by name now, where it used to be built.
    #[test]
    fn the_corner_where_a_closed_spine_closes_is_read_for_its_curvature() {
        let along = 100.0 * (2.0 - 3f64.sqrt());
        let centre = Point3::new(along, 100.0, 0.0);
        let mut path = vec![Point3::origin(), Point3::new(5.0, 0.0, 0.0)];
        for k in 0..=22 {
            let a = (-90.0 + 15.0 * k as f64).to_radians();
            path.push(centre + Vector3::new(a.cos(), a.sin(), 0.0) * 100.0);
        }
        let back = Vector3::new(30f64.to_radians().cos(), -(30f64.to_radians().sin()), 0.0);
        path.push(Point3::origin() - back * 5.0);
        path.push(Point3::origin());
        let corner = joint_curvature(path[path.len() - 2], path[0], path[1]);
        assert!((corner - 30f64.to_radians() / 5.0).abs() < 1e-9, "{corner}");
        assert!((max_curvature(&path) - corner).abs() < 1e-12, "max_curvature read {}", max_curvature(&path));
        let made = Swept::new(square(8.0), Spine::new(path.clone()), Vector3::z());
        assert!(
            matches!(made, Err(SweepError::FoldsThroughItself { .. })),
            "a 16 mm square round a corner of radius {:.1} should be refused, got {:?}",
            1.0 / corner,
            made.map(|_| ())
        );
        Swept::new(square(5.0), Spine::new(path), Vector3::z()).expect("a 10 mm square fits it");
    }
}

/// What a draft does to the section's corners -- the owner's ruling of 2026-10-03, that both
/// are right answers and the block says which.
#[cfg(test)]
mod corner_tests {
    use super::*;
    use crate::{Extrusion, Profile};
    use fieldform_scene::Corners;

    /// A 20 mm square, whose four right angles are the corners in question.
    fn square(half: f64) -> Profile {
        Profile::new(vec![
            Point2::new(-half, -half),
            Point2::new(half, -half),
            Point2::new(half, half),
            Point2::new(-half, half),
        ])
        .unwrap()
    }

    fn extrude(corners: Corners, draft: f64) -> Extrusion {
        Extrusion { rims: Default::default(),
            footprint: square(10.0).into(),
            start: 0.0,
            height: 100.0,
            depth: crate::Depth::One,
            draft_tangent: draft.to_radians().tan(),
            corners,
        }
    }

    /// **The corner is where each answer says it is, and the faces are in the same place.**
    /// Half way up a 100 mm extrude drafted 10°, the wall has moved 8.82 mm: the round corner
    /// stands that far from the drawn vertex along its bisector and the sharp one stands
    /// `8.82·√2` -- while off the middle of a face the two measure the same face, because a
    /// face does not care how the corners are cut, each over its own divisor.
    #[test]
    fn a_sharp_corner_stands_where_the_two_walls_meet_and_a_round_one_on_the_arc() {
        let (round, sharp) = (extrude(Corners::Round, 10.0), extrude(Corners::Sharp, 10.0));
        let z = 50.0;
        let moved = z * 10f64.to_radians().tan();
        let vertex = Point3::new(10.0, 10.0, z);
        let bisector = Vector3::new(1.0, 1.0, 0.0).normalize();
        // Each reads nought on its own contour, to the correction the draft's lean costs.
        let on_round = round.distance(vertex + bisector * moved);
        let on_sharp = sharp.distance(vertex + bisector * moved * std::f64::consts::SQRT_2);
        assert!(on_round.abs() < 1e-9, "the round corner is an arc of the offset: {on_round}");
        assert!(on_sharp.abs() < 1e-9, "the sharp corner is the mitre: {on_sharp}");
        // And the sharp solid holds what the round one does not: the mitre's own apex.
        let apex = vertex + bisector * (moved * std::f64::consts::SQRT_2 - 0.1);
        assert!(sharp.distance(apex) < 0.0 && round.distance(apex) > 0.0, "the mitre is material");
        // Off the middle of a face, the two measure the same face, and differ only by the
        // divisor: a mitred corner moves √2 times as fast as a wall, so the sharp draft's
        // reading is divided by that rate's slope (`a_sharp_draft_is_divided_by_how_fast_its_
        // corners_move`), and the round one's by the walls'.
        let slope = |rate: f64| (1.0 + (10f64.to_radians().tan() * rate).powi(2)).sqrt();
        for at in [Point3::new(0.0, 20.0, z), Point3::new(0.0, -20.0, z), Point3::new(25.0, 0.0, z)] {
            let (a, b) = (round.distance(at) * slope(1.0), sharp.distance(at) * slope(std::f64::consts::SQRT_2));
            assert!((a - b).abs() < 1e-9, "a face is a face either way, at {at:?}: {a} vs {b}");
        }
    }

    /// **The walls still lean at the draft angle**, which is what makes it a draft. Measured
    /// off the middle of a face, where both answers agree, and along the mitre, where the
    /// edge is steeper in plan and the faces either side of it are not.
    #[test]
    fn mitred_corners_do_not_change_what_the_draft_angle_means() {
        for degrees in [3.0f64, 10.0, 25.0] {
            let solid = extrude(Corners::Sharp, degrees);
            let edge_at = |z: f64, dir: Vector3<f64>| {
                let (mut a, mut b) = (0.0, 80.0);
                for _ in 0..80 {
                    let mid = 0.5 * (a + b);
                    if solid.distance(Point3::new(0.0, 0.0, z) + dir * mid) < 0.0 {
                        a = mid;
                    } else {
                        b = mid;
                    }
                }
                0.5 * (a + b)
            };
            // **Between two heights inside the solid, not from its own start cap.** At the
            // plane the slab reads nought and the solid is never negative there, so a
            // bisection started at z = 0 finds the cap rather than the wall -- which read a
            // 3 degree draft as 10.
            let face = Vector3::x();
            let lean = ((edge_at(90.0, face) - edge_at(10.0, face)) / 80.0).atan().to_degrees();
            assert!(
                (lean - degrees).abs() < 1e-6,
                "a sharp draft of {degrees} leans its face {lean}"
            );
            // The mitre edge itself rises further out per millimetre, by its own √2.
            let bisector = Vector3::new(1.0, 1.0, 0.0).normalize();
            let along = (edge_at(90.0, bisector) - edge_at(10.0, bisector)) / 80.0;
            let want = degrees.to_radians().tan() * std::f64::consts::SQRT_2;
            assert!(
                (along - want).abs() < 1e-6,
                "the mitre of a {degrees}\u{b0} draft runs out at {along}, not {want}"
            );
        }
    }

    /// **Nothing to pay without a draft.** With upright walls there is no offset, so the two
    /// are the same solid everywhere -- and a document that never asks keeps the field it had.
    #[test]
    fn with_no_draft_the_two_are_one_solid() {
        let (round, sharp) = (extrude(Corners::Round, 0.0), extrude(Corners::Sharp, 0.0));
        for i in 0..400 {
            let p = Point3::new(
                -30.0 + (i % 13) as f64 * 5.0,
                -30.0 + (i % 17) as f64 * 3.9,
                -10.0 + (i % 23) as f64 * 5.3,
            );
            assert_eq!(round.distance(p), sharp.distance(p), "at {p:?}");
        }
    }

    /// **A draft grows a band; it does not slide it.** A draft offsets the *solid*, so both
    /// faces of a wall move outward along their own normals and the band gets thicker by the
    /// offset on each side, staying centred on its curve. Moving the band's middle instead
    /// would slide a drafted tube's whole wall outward keeping its thickness — which is what
    /// the shader did, agreeing on the outer face (so every outside view looked right) and
    /// differing by twice the offset down the bore.
    ///
    /// Asserted on the kernel in both the extrude and the sweep, because the two are one
    /// construction and the shader mirrors whichever they say.
    #[test]
    fn a_draft_grows_a_wall_band_rather_than_sliding_it() {
        use fieldform_scene::{Corners, WallEnds, WallSide};
        // A 40 mm square loop given a 4 mm wall about its curve, drafted 10 degrees over
        // 100 mm: at the far end the offset is 17.63 mm, so the band should run from
        // 2 + 17.63 inside the curve to the same outside -- 39.3 mm thick, still centred.
        let loop_points = vec![
            Point2::new(-20.0, -20.0),
            Point2::new(20.0, -20.0),
            Point2::new(20.0, 20.0),
            Point2::new(-20.0, 20.0),
        ];
        let wall = crate::Wall::closed(
            Profile::new(loop_points).expect("a square"),
            4.0,
            WallSide::Centre,
        )
        .expect("a wall round a loop");
        let _ = WallEnds::Square;
        let footprint: crate::Footprint = wall.into();
        let t = 100.0 * 10f64.to_radians().tan();
        // On the curve itself the band is deepest: half the thickness plus the offset.
        let on_the_curve = footprint.offset_by(Point2::new(20.0, 0.0), t, Corners::Round);
        assert!(
            (on_the_curve + (2.0 + t)).abs() < 1e-9,
            "on the curve a drafted band is {} deep, not {}",
            -on_the_curve,
            2.0 + t
        );
        // And its two faces are that far either side of the curve, which is what "grows" means.
        for (at, what) in [(20.0 - (2.0 + t), "the inner face"), (20.0 + 2.0 + t, "the outer")] {
            let read = footprint.offset_by(Point2::new(at, 0.0), t, Corners::Round);
            assert!(read.abs() < 1e-9, "{what} should be at {at}, where the band reads {read}");
        }
        // Sliding would have put both faces 17.63 mm further out and left the band 4 mm thick,
        // so the inner face would read solid here rather than nought.
        let slid = footprint.offset_by(Point2::new(20.0 + t - 2.0, 0.0), t, Corners::Round);
        assert!(
            slid < -1e-6,
            "a slid band would have its inner face here; a grown one is solid, read {slid}"
        );
    }

    /// **A wall's corners cannot be mitred, and the block is told so rather than quietly
    /// rounded.** A band has two faces and mitring both is not built; a solid that said Sharp
    /// and drew Round is the kind of wrong nothing reports.
    #[test]
    fn a_wall_refuses_to_have_its_corners_mitred() {
        use fieldform_scene::{Corners, WallSide};
        let wall = crate::Wall::closed(
            Profile::new(vec![
                Point2::new(-10.0, -10.0),
                Point2::new(10.0, -10.0),
                Point2::new(10.0, 10.0),
                Point2::new(-10.0, 10.0),
            ])
            .expect("a square"),
            3.0,
            WallSide::Centre,
        )
        .expect("a wall");
        let law = |corners| SectionLaw {
            taper: Taper::Draft { tangent: 6f64.to_radians().tan() },
            corners,
            ..SectionLaw::default()
        };
        let built = |corners| {
            Swept::under_law(
                wall.clone(),
                Spine::new(vec![Point3::origin(), Point3::new(0.0, 0.0, 60.0)]),
                Vector3::x(),
                Held::Square,
                law(corners),
            )
        };
        assert_eq!(
            built(Corners::Sharp).expect_err("a wall cannot be mitred"),
            SweepError::SharpCornersOnAWall
        );
        built(Corners::Round).expect("and rounding one is ordinary");
    }

    /// **A drafted sweep along a straight path is the drafted extrude, corners and all.** The
    /// two were one construction before there was a choice here (the sweep v2 spec §8) and
    /// this is what keeps them one now that there is.
    #[test]
    fn a_sharp_drafted_sweep_along_a_straight_path_is_the_sharp_drafted_extrude() {
        for corners in Corners::ALL {
            let law = SectionLaw {
                taper: Taper::Draft { tangent: 7f64.to_radians().tan() },
                corners,
                ..SectionLaw::default()
            };
            let swept = Swept::under_law(
                square(10.0),
                Spine::new(vec![Point3::origin(), Point3::new(0.0, 0.0, 100.0)]),
                Vector3::x(),
                Held::Square,
                law,
            )
            .expect("a straight path");
            let solid = extrude(corners, 7.0);
            for x in -4..=4 {
                for y in -4..=4 {
                    for z in -2..=22 {
                        let p = Point3::new(x as f64 * 6.0, y as f64 * 6.0, z as f64 * 5.0);
                        let (a, b) = (swept.distance(p), solid.distance(p));
                        assert!(
                            (a - b).abs() < 1e-9,
                            "{corners:?} at {p:?}: sweep {a}, extrude {b}"
                        );
                    }
                }
            }
        }
    }

    /// **The mitre is held, so a needle cannot throw a spike across the part.** A corner of
    /// five degrees would reach 22.9 times the offset; held to four, the solid stays inside a
    /// box the extent can state.
    #[test]
    fn a_needle_sharp_corner_keeps_a_finite_mitre() {
        // A sliver: two long edges meeting at about five degrees.
        let needle = Profile::new(vec![
            Point2::new(0.0, 0.0),
            Point2::new(100.0, -4.4),
            Point2::new(100.0, 4.4),
        ])
        .expect("a triangle");
        let reach = needle
            .miters()
            .iter()
            .map(|m| m.norm())
            .fold(0.0f64, f64::max);
        assert!(
            reach <= fieldform_scene::MITRE_LIMIT + 1e-9,
            "the mitre reaches {reach} times the offset, past the limit"
        );
        // And the tip is still material after an offset, rather than a spike or a gap.
        let t = 2.0;
        let tip = Point2::new(-t * 1.5, 0.0);
        assert!(
            needle.offset_by(tip, t, Corners::Sharp) < 0.0,
            "the held mitre still covers the tip"
        );
    }

    /// Probes outside the corner at `(10, 10)` of the drafted square, from a fifth of the way up
    /// to near the top, fanned about the corner's bisector.
    fn about_the_corner(draft_degrees: f64) -> Vec<Point3<f64>> {
        let mut out = Vec::new();
        for z in [20.0, 50.0, 80.0] {
            let moved = z * draft_degrees.to_radians().tan();
            let apex = Point3::new(10.0, 10.0, z) + Vector3::new(1.0, 1.0, 0.0) * moved;
            for k in 0..9 {
                let a = (45.0 + 15.0 * (k as f64 - 4.0)).to_radians();
                for r in [0.3, 1.0, 2.5, 5.0] {
                    for dz in [-3.0, 0.0, 3.0] {
                        out.push(apex + Vector3::new(a.cos(), a.sin(), 0.0) * r + Vector3::z() * dz);
                    }
                }
            }
        }
        out
    }

    /// Every direction a probe could find the corner by: the usual ten, and the corner's own.
    fn toward_the_corner() -> Vec<Vector3<f64>> {
        let mut out = crate::probe_directions();
        out.extend([
            Vector3::new(-1.0, -1.0, 0.0),
            Vector3::new(-1.0, -1.0, -0.5),
            Vector3::new(-1.0, -1.0, 0.5),
            Vector3::new(-1.0, -0.3, 0.0),
            Vector3::new(-0.3, -1.0, 0.0),
        ]);
        out
    }

    /// **A sharp draft is divided by how fast its corners move, not its walls.** The draft's
    /// share of the divisor is the rate the section's reading changes along the extrusion, and
    /// a wall moves out at `tan α` while a mitred corner moves at `|m|·tan α`, `m` its mitre
    /// vector -- √2 for a square's right angle. Divided by the walls' rate alone, a 20 mm
    /// square drafted outward over 100 mm claimed more room than there was outside its corners,
    /// extruded and swept alike: 0.057 mm at 10°, 0.495 at 25°, 0.855 at 40°, marched at two
    /// microns. A round draft's corner is an arc moving at the walls' rate, and never did.
    #[test]
    fn a_sharp_draft_is_divided_by_how_fast_its_corners_move() {
        for degrees in [10.0, 25.0, 40.0] {
            let probes = about_the_corner(degrees);
            for corners in [Corners::Sharp, Corners::Round] {
                let solid = extrude(corners, degrees);
                let over = crate::overstatement(&solid, &probes, &toward_the_corner(), 0.002, 1.3);
                assert!(over < 0.002, "{corners:?} at {degrees}°: claimed {over} mm more room than there was");
                // The sweep along a straight path is the same solid, and divides the same way.
                let swept = Swept::under_law(
                    square(10.0),
                    Spine::new(vec![Point3::origin(), Point3::new(0.0, 0.0, 100.0)]),
                    Vector3::x(),
                    Held::Square,
                    SectionLaw {
                        taper: Taper::Draft { tangent: degrees.to_radians().tan() },
                        corners,
                        ..SectionLaw::default()
                    },
                )
                .expect("a straight drafted sweep");
                let over = crate::overstatement(&swept, &probes, &toward_the_corner(), 0.002, 1.3);
                assert!(over < 0.002, "swept, {corners:?} at {degrees}°: claimed {over} mm more room than there was");
            }
        }
    }
    /// **A sharp draft is held to where its mitred outline first crosses itself, as the
    /// extrude's is.** A U whose notch is 4 mm wide closes the notch when its walls have moved
    /// 2 mm out, and past that a mitred outline folds over itself there, which the walk reads as
    /// a different solid and says nothing: drafted 2.5 mm out over a 20 mm path it is refused by
    /// name, with the room it had; 1.5 mm out fits, and a round draft only unions the prongs.
    /// It used to be checked against the section's depth alone, which an outward draft never
    /// reaches.
    #[test]
    fn a_sharp_drafts_mitred_outline_may_not_cross_itself() {
        let u = || {
            Profile::new(vec![
                Point2::new(0.0, 0.0),
                Point2::new(24.0, 0.0),
                Point2::new(24.0, 30.0),
                Point2::new(14.0, 30.0),
                Point2::new(14.0, 10.0),
                Point2::new(10.0, 10.0),
                Point2::new(10.0, 30.0),
                Point2::new(0.0, 30.0),
            ])
            .unwrap()
        };
        let swept = |moved: f64, corners: Corners| {
            Swept::under_law(
                u(),
                Spine::new(vec![Point3::origin(), Point3::new(0.0, 0.0, 20.0)]),
                Vector3::x(),
                Held::Square,
                SectionLaw {
                    taper: Taper::Draft { tangent: moved / 20.0 },
                    corners,
                    ..SectionLaw::default()
                },
            )
        };
        match swept(2.5, Corners::Sharp) {
            Err(err @ SweepError::DraftCrossesTheSection { room, .. }) => {
                assert!((room - 2.0).abs() < 1e-9, "the notch closes at 2 mm, read {room}");
                let said = err.to_string();
                assert!(said.contains("cross itself") && said.contains("round the corners"), "{said}");
            }
            other => panic!("a sharp draft past its crossing was {:?}", other.map(|_| ())),
        }
        swept(1.5, Corners::Sharp).expect("short of the crossing");
        swept(2.5, Corners::Round).expect("a round draft only unions the prongs");
    }
}

/// The section law -- the sweep v2 spec §8's acceptance, for the leaf.
#[cfg(test)]
mod law_tests {
    use super::*;
    use crate::{Cone, Extrusion, Profile, Torus};
    use fieldform_scene::RampShape;
    use std::f64::consts::{PI, TAU};

    fn square(half: f64) -> Profile {
        Profile::new(vec![
            Point2::new(-half, -half),
            Point2::new(half, -half),
            Point2::new(half, half),
            Point2::new(-half, half),
        ])
        .unwrap()
    }

    fn circle(r: f64, n: usize) -> Profile {
        Profile::new(
            (0..n)
                .map(|i| {
                    let a = TAU * i as f64 / n as f64;
                    Point2::new(r * a.cos(), r * a.sin())
                })
                .collect(),
        )
        .unwrap()
    }

    /// Straight up for `length` millimetres.
    fn up(length: f64) -> Spine {
        Spine::new(vec![Point3::origin(), Point3::new(0.0, 0.0, length)])
    }

    fn plain() -> SectionLaw {
        SectionLaw::default()
    }

    fn scaled(end: f64) -> SectionLaw {
        SectionLaw { taper: Taper::Scale { end }, ..plain() }
    }

    fn drafted(degrees: f64) -> SectionLaw {
        SectionLaw { taper: Taper::Draft { tangent: degrees.to_radians().tan() }, ..plain() }
    }

    fn twisted(degrees: f64) -> SectionLaw {
        SectionLaw { twist: degrees.to_radians(), ..plain() }
    }

    /// **v1 unchanged.** Under the plain law the stretch is exactly the number it was,
    /// `1 / (1 − κ·r)`, and every reading is the reading it was.
    #[test]
    fn the_plain_law_is_the_sweep_it_always_was() {
        let bend: Vec<Point3<f64>> = (0..=40)
            .map(|i| {
                let a = 0.5 * PI * i as f64 / 40.0;
                Point3::new(30.0 * a.sin(), 0.0, 30.0 * (1.0 - a.cos()))
            })
            .collect();
        let before = Swept::new(square(5.0), Spine::new(bend.clone()), Vector3::y()).unwrap();
        let under = Swept::under_law(square(5.0), Spine::new(bend), Vector3::y(), Held::Square, plain())
            .unwrap();
        assert_eq!(before.stretch(), under.stretch(), "the plain law must cost nothing");
        assert!(under.law().is_plain());
        for p in [Point3::new(10.0, 2.0, 3.0), Point3::new(30.0, -4.0, 20.0), Point3::new(0.0, 0.0, 60.0)] {
            assert_eq!(before.distance(p), under.distance(p), "at {p:?}");
        }
    }

    /// **Taper against an analytic cone.** A circle of radius 20 along a straight 100 mm spine
    /// with end scale 0.5 is the frustum of radii 20 and 10. Its surface is the cone's, and its
    /// undivided reading overstates the cone's by at most `1 / cos` of the cone's half-angle --
    /// the reading is taken square to the path and the wall leans -- which is what the
    /// stretch `√(1 + K²)` is there to cover: divided, it never overstates.
    #[test]
    fn a_scaled_circle_along_a_straight_spine_is_a_cone() {
        let swept =
            Swept::under_law(circle(20.0, 720), up(100.0), Vector3::x(), Held::Square, scaled(0.5))
                .unwrap();
        let cone = Cone {
            base: Point3::origin(),
            top: Point3::new(0.0, 0.0, 100.0),
            base_radius: 20.0,
            top_radius: 10.0,
        };
        let lean = 1.0 / (10.0f64 / 100.0).atan().cos();
        for i in 0..400 {
            let p = Point3::new(
                -30.0 + (i % 17) as f64 * 3.7,
                -30.0 + (i % 23) as f64 * 2.6,
                -10.0 + (i % 29) as f64 * 4.3,
            );
            let want = cone.distance(p);
            let raw = swept.distance(p) * swept.stretch();
            let divided = swept.distance(p);
            // Agree about inside, clear of the surface and of the polygonal circle's error.
            if want.abs() > 0.2 {
                assert_eq!(raw < 0.0, want < 0.0, "at {p:?}: sweep {raw} against cone {want}");
            }
            // The sectionwise reading is within the lean of the cone's, and the divided one
            // never reads further from the surface than the cone does.
            assert!(
                raw.abs() <= want.abs() * lean + 0.2,
                "at {p:?}: {raw} is more than the lean over {want}"
            );
            assert!(divided.abs() <= want.abs() + 0.2, "at {p:?}: {divided} overstates {want}");
        }
        // And the surface is where the cone's is: along a radial at each height.
        for z in [10.0, 50.0, 90.0] {
            let r = 20.0 - 10.0 * z / 100.0;
            assert!(swept.distance(Point3::new(r - 0.1, 0.0, z)) < 0.0, "inside at z = {z}");
            assert!(swept.distance(Point3::new(r + 0.1, 0.0, z)) > 0.0, "outside at z = {z}");
        }
    }

    /// **Draft against the extrude.** A square along a straight 100 mm spine with a 5° draft
    /// is the extrude of the same square with a 5° draft, pointwise, divisor and all: the two
    /// drafts are one construction.
    #[test]
    fn a_drafted_sweep_along_a_straight_spine_is_the_drafted_extrude() {
        let swept =
            Swept::under_law(square(10.0), up(100.0), Vector3::x(), Held::Square, drafted(5.0))
                .unwrap();
        let extrude = Extrusion { rims: Default::default(),
            footprint: square(10.0).into(),
            start: 0.0,
            height: 100.0,
            depth: crate::Depth::One,
            draft_tangent: 5f64.to_radians().tan(),
            corners: Default::default(),
        };
        for x in -4..=4 {
            for y in -4..=4 {
                for z in -2..=22 {
                    let p = Point3::new(x as f64 * 5.0, y as f64 * 5.0, z as f64 * 5.0);
                    let (a, b) = (swept.distance(p), extrude.distance(p));
                    assert!((a - b).abs() < 1e-9, "at {p:?}: sweep {a}, extrude {b}");
                }
            }
        }
    }

    /// **A scaled wall keeps its thickness.** A centre wall of 2 mm on a circle of radius 20,
    /// scaled to 0.5 along a straight path: the band is 2 mm wide at the start and 2 mm wide
    /// at the end, about circles of radius 20 and 10.
    #[test]
    fn a_scaled_wall_on_a_loop_keeps_its_thickness() {
        let wall = crate::Wall::closed(circle(20.0, 720), 2.0, fieldform_scene::WallSide::Centre)
            .expect("a wall round a circle");
        let swept = Swept::under_law(wall, up(100.0), Vector3::x(), Held::Square, scaled(0.5))
            .unwrap();
        // The band's edges along a radial, found where the reading crosses nought.
        let edges = |z: f64| {
            let mut found = Vec::new();
            let mut last = swept.distance(Point3::new(0.0, 0.0, z));
            for i in 1..=3000 {
                let r = i as f64 * 0.01;
                let d = swept.distance(Point3::new(r, 0.0, z));
                if (d < 0.0) != (last < 0.0) {
                    found.push(r);
                }
                last = d;
            }
            found
        };
        for (z, radius) in [(1.0, 19.9), (50.0, 15.0), (99.0, 10.1)] {
            let found = edges(z);
            assert_eq!(found.len(), 2, "two edges at z = {z}: {found:?}");
            let thickness = found[1] - found[0];
            assert!(
                (thickness - 2.0).abs() < 0.03,
                "at z = {z} the wall is {thickness:.3} mm thick: {found:?}"
            );
            let middle = 0.5 * (found[0] + found[1]);
            assert!((middle - radius).abs() < 0.03, "at z = {z} the wall is about {middle:.2}, not {radius}");
        }
    }

    /// **Twist, in the sense `Op::Twist` has.** A square along a straight spine twisted 60°
    /// over 100 mm: half way up the section has turned 30°, so the corner drawn at 45° stands
    /// at 75° -- a point there 13.9 mm out is inside, and one at 15° is past the middle of a
    /// side. (At 45° of turn a square's corners land on the axes whichever way it turned, which
    /// is how the first draft of this test checked nothing.) The warp op reads a body at the
    /// point turned by `−rate·z`, so the body appears turned counter-clockwise about its axis,
    /// and so does this.
    #[test]
    fn a_twisted_square_turns_the_way_the_warp_does() {
        let swept = Swept::under_law(square(10.0), up(100.0), Vector3::x(), Held::Square, twisted(60.0))
            .unwrap();
        let corner = 10.0 * std::f64::consts::SQRT_2 - 0.25;
        let at = |degrees: f64| {
            let a = degrees.to_radians();
            Point3::new(corner * a.cos(), corner * a.sin(), 50.0)
        };
        assert!(swept.distance(at(75.0)) < 0.0, "the corner has turned on to 75 degrees");
        assert!(swept.distance(at(15.0)) > 0.0, "and not to 15");
        // At the start next to nothing has turned, and at the end it has turned 60 degrees:
        // the corner drawn at 45 stands at 105.
        assert!(swept.distance(Point3::new(9.7, 9.7, 0.5)) < 0.0);
        let end = 105f64.to_radians();
        assert!(swept.distance(Point3::new(corner * end.cos(), corner * end.sin(), 99.0)) < 0.0);
        // Against the warp's own arithmetic, undivided: the section read at the point turned
        // back by the law's angle.
        let plain = Swept::new(square(10.0), up(100.0), Vector3::x()).unwrap();
        for p in [Point3::new(6.0, 11.0, 30.0), Point3::new(-12.0, 3.0, 70.0), Point3::new(9.0, -9.0, 50.0)] {
            let angle = -(PI / 3.0) * p.z / 100.0;
            let (s, c) = angle.sin_cos();
            let back = Point3::new(p.x * c - p.y * s, p.x * s + p.y * c, p.z);
            let (got, want) = (swept.distance(p) * swept.stretch(), plain.distance(back));
            assert!((got - want).abs() < 1e-9, "at {p:?}: {got} against the warp's {want}");
        }
    }

    /// **Twist is invisible on a circle.** A circle carried round three quarters of a ring,
    /// twisted two full turns on the way, is still the torus -- which catches a turn applied
    /// to the wrong coordinates, since a circle about its own centre is the one section a turn
    /// cannot move.
    #[test]
    fn a_twisted_circle_round_an_arc_is_still_the_torus() {
        let (big, small) = (30.0, 5.0);
        let arc: Vec<Point3<f64>> = (0..=270)
            .map(|i| {
                let a = TAU * i as f64 / 360.0;
                Point3::new(big * a.cos(), big * a.sin(), 0.0)
            })
            .collect();
        let swept = Swept::under_law(circle(small, 96), Spine::new(arc), Vector3::x(), Held::Square, twisted(720.0))
            .unwrap();
        let torus = Torus { centre: Point3::origin(), major_radius: big, minor_radius: small };
        // Inside the swept three quarters, clear of the caps by more than the tube's radius,
        // since within it the cap is the nearer face and the torus has none.
        for i in 0..300 {
            let a = 0.3 + (1.5 * PI - 0.6) * (i % 37) as f64 / 37.0;
            let r = big - 8.0 + 16.0 * (i % 11) as f64 / 11.0;
            let z = -7.0 + 14.0 * (i % 13) as f64 / 13.0;
            let p = Point3::new(r * a.cos(), r * a.sin(), z);
            let (got, want) = (swept.distance(p) * swept.stretch(), torus.distance(p));
            assert!((got - want).abs() < 0.06, "at {p:?}: twisted sweep {got}, torus {want}");
        }
    }

    /// **The law's shape.** A G1 or G2 law reaches both ends with no slope, so the scale a
    /// hair in from either end is the end's own; a G0 law is already moving.
    #[test]
    fn a_smooth_law_leaves_both_ends_flat() {
        for (shape, flat) in [(RampShape::Linear, false), (RampShape::Smooth, true), (RampShape::Smoother, true)] {
            let law = SectionLaw { shape, ..scaled(0.5) };
            let near_start = (law.scale_at(0.01) - law.scale_at(0.0)) / 0.01;
            let near_end = (law.scale_at(1.0) - law.scale_at(0.99)) / 0.01;
            let plain_slope = -0.5;
            if flat {
                assert!(near_start.abs() < 0.03 && near_end.abs() < 0.03, "{shape:?}: {near_start}, {near_end}");
            } else {
                assert!((near_start - plain_slope).abs() < 1e-9 && (near_end - plain_slope).abs() < 1e-9);
            }
            // And in the field: the section's half-width a millimetre in from the end.
            let swept = Swept::under_law(square(10.0), up(100.0), Vector3::x(), Held::Square, law).unwrap();
            let half_width = |z: f64| {
                (0..2000)
                    .map(|i| i as f64 * 0.01)
                    .find(|x| swept.distance(Point3::new(*x, 0.0, z)) > 0.0)
                    .expect("an edge")
            };
            let at_end = half_width(99.0);
            if flat {
                assert!((at_end - 5.0).abs() < 0.02, "{shape:?}: {at_end} a millimetre from the end");
            } else {
                assert!((at_end - 5.05).abs() < 0.02, "{shape:?}: {at_end} a millimetre from the end");
            }
        }
    }

    /// **The scale's bound is the reach, and the field holds it** (the sweep v2 spec §3, backlog
    /// item 114). The owner's wing: a lens 40 mm across with three sharp corners, narrowed to a
    /// hundredth over 90 mm under a G2 law. The bound it was divided by took the solid's reach
    /// over its least scale and came to 82.9; the proved one is `|s′|·r` and comes to 1.08. The
    /// field divided by it has no gradient over one anywhere sampled -- outside and in, beside
    /// the wide end, the narrow end and the caps -- and a claimed distance is never crossed
    /// before it is used up, which is the contract itself.
    #[test]
    fn a_tapered_lens_reads_a_unit_gradient_under_the_new_bound() {
        let lens = Profile::new(vec![
            Point2::new(-20.0, 0.0),
            Point2::new(0.0, -4.35),
            Point2::new(20.0, 0.0),
            Point2::new(10.0, 5.0),
            Point2::new(0.0, 12.3),
            Point2::new(-10.0, 5.0),
        ])
        .unwrap();
        let law = SectionLaw { shape: RampShape::Smoother, ..scaled(0.01) };
        let swept = Swept::under_law(lens, up(90.0), Vector3::x(), Held::Square, law).unwrap();
        let stretch = swept.stretch();
        assert!((stretch - 1.082).abs() < 0.01, "divided by {stretch}, where the old bound was 82.9");
        let mut points = Vec::new();
        for x in -12..=12 {
            for y in -6..=8 {
                for z in -3..=33 {
                    points.push(Point3::new(x as f64 * 2.1, y as f64 * 2.3 + 0.37, z as f64 * 3.0 - 2.0));
                }
            }
        }
        // Each axis quotient of a 1-Lipschitz reading is at most one; the norm of the three may
        // pass it only at a crease, by the quotient's own width, and 2 % is that at h = 1e-3.
        let h = 1e-3;
        for p in &points {
            let d = |o: Vector3<f64>| swept.distance(p + o);
            let grad = Vector3::new(
                d(Vector3::new(h, 0.0, 0.0)) - d(Vector3::new(-h, 0.0, 0.0)),
                d(Vector3::new(0.0, h, 0.0)) - d(Vector3::new(0.0, -h, 0.0)),
                d(Vector3::new(0.0, 0.0, h)) - d(Vector3::new(0.0, 0.0, -h)),
            ) / (2.0 * h);
            assert!(grad.norm() <= 1.02, "at {p:?} the divided reading changes at {} per mm", grad.norm());
        }
        let dirs = [Vector3::x(), Vector3::y(), Vector3::z(), -Vector3::x(), -Vector3::y(), -Vector3::z()];
        for from in points.iter().step_by(3) {
            let claimed = swept.distance(*from);
            if claimed <= 0.0 {
                continue;
            }
            for d in dirs {
                for step in 1..=16 {
                    let at = from + d * (claimed * step as f64 / 16.0);
                    assert!(
                        swept.distance(at) > -1e-9,
                        "from {from:?} along {d:?}: crossed the surface inside a claimed {claimed}",
                    );
                }
            }
        }
    }

    /// **The extent.** A window of 25% to 75% on a straight 100 mm spine is the prism between
    /// 25 and 75 mm up, and the section at the window's start is the profile carried there.
    #[test]
    fn a_window_cuts_the_solid_to_a_stretch_of_the_path() {
        let law = SectionLaw { window: (0.25, 0.75), ..plain() };
        let swept = Swept::under_law(square(10.0), up(100.0), Vector3::x(), Held::Square, law).unwrap();
        assert!(swept.distance(Point3::new(0.0, 0.0, 10.0)) > 0.0, "before the window");
        assert!(swept.distance(Point3::new(0.0, 0.0, 26.0)) < 0.0, "just inside its start");
        assert!(swept.distance(Point3::new(0.0, 0.0, 74.0)) < 0.0, "just inside its end");
        assert!(swept.distance(Point3::new(0.0, 0.0, 90.0)) > 0.0, "after the window");
        // The caps are where the window says, exactly.
        assert!((swept.distance(Point3::new(0.0, 0.0, 20.0)) - 5.0).abs() < 1e-9);
        assert!((swept.distance(Point3::new(0.0, 0.0, 80.0)) - 5.0).abs() < 1e-9);
        // And the scale runs over the window, not the whole path: scaled to 0.5, the section is
        // whole at 25 mm and half at 75.
        let law = SectionLaw { window: (0.25, 0.75), ..scaled(0.5) };
        let swept = Swept::under_law(square(10.0), up(100.0), Vector3::x(), Held::Square, law).unwrap();
        assert!(swept.distance(Point3::new(9.9, 0.0, 25.5)) < 0.0, "whole at the window's start");
        assert!(swept.distance(Point3::new(5.1, 0.0, 74.5)) > 0.0, "half at its end");
        assert!(swept.distance(Point3::new(4.9, 0.0, 74.5)) < 0.0);
    }

    /// **Never overstates**, over a bent spine with the section doubled and turned half a
    /// turn on the way: the field never claims more room than there is, in six directions.
    #[test]
    fn a_tapered_twisted_sweep_never_overstates_the_room_before_its_surface() {
        let law = SectionLaw { taper: Taper::Scale { end: 2.0 }, twist: PI, ..plain() };
        let swept = Swept::under_law(square(3.0), Spine::new(super::tests::s_bend(20.0, 40)), Vector3::y(), Held::Square, law)
            .unwrap();
        let dirs = [Vector3::x(), Vector3::y(), Vector3::z(), -Vector3::x(), -Vector3::y(), -Vector3::z()];
        for x in -6..=6 {
            for y in -3..=3 {
                for z in -2..=14 {
                    let from = Point3::new(x as f64 * 8.0, y as f64 * 4.0, z as f64 * 6.0);
                    let claimed = swept.distance(from);
                    if claimed <= 0.0 {
                        continue;
                    }
                    for d in dirs {
                        for step in 1..=16 {
                            let at = from + d * (claimed * step as f64 / 16.0);
                            assert!(
                                swept.distance(at) > -1e-9,
                                "from {from:?} along {d:?}: crossed the surface inside a claimed {claimed}",
                            );
                        }
                    }
                }
            }
        }
    }

    /// **Refusals, by name.**
    #[test]
    fn the_laws_refusals_are_by_name() {
        let build = |law: SectionLaw, held: Held| {
            Swept::under_law(square(10.0), up(100.0), Vector3::x(), held, law)
        };
        let flat = Held::Parallel { normal: Vector3::z(), u: Vector3::x(), v: Vector3::y() };
        // A scale of nought or less closes the section.
        for end in [0.0, -1.0] {
            let err = build(scaled(end), Held::Square).expect_err("closes");
            assert!(matches!(err, SweepError::TaperClosesTheSection { .. }), "{err:?}");
            assert!(err.to_string().contains("closes the section"), "{err}");
        }
        // A draft inward by more than the section is deep: a 10 mm half-width over 100 mm is
        // 5.7 degrees, so 6 closes it and 5 does not.
        let err = build(drafted(-6.0), Held::Square).expect_err("closes");
        assert!(matches!(err, SweepError::TaperClosesTheSection { .. }), "{err:?}");
        build(drafted(-5.0), Held::Square).expect("still open at the far end");
        // A twist on a section that never turns.
        let err = build(twisted(30.0), flat).expect_err("no axis");
        assert_eq!(err, SweepError::TwistOnAParallelSection);
        build(scaled(0.5), flat).expect("a parallel section can still taper");
        // A window that is nothing.
        for window in [(0.5, 0.5), (0.7, 0.3), (-0.1, 0.5), (0.0, 1.2)] {
            let err = build(SectionLaw { window, ..plain() }, Held::Square).expect_err("empty");
            assert!(matches!(err, SweepError::EmptyWindow { .. }), "{window:?}: {err:?}");
        }
        // A draft on an open wall.
        let open = crate::Wall::open(
            vec![Point2::new(-10.0, 0.0), Point2::new(10.0, 0.0)],
            2.0,
            fieldform_scene::WallSide::Centre,
            fieldform_scene::WallEnds::Square,
        )
        .unwrap();
        let err = Swept::under_law(open.clone(), up(100.0), Vector3::x(), Held::Square, drafted(5.0))
            .expect_err("no inside");
        assert_eq!(err, SweepError::DraftOnAnOpenWall);
        Swept::under_law(open, up(100.0), Vector3::x(), Held::Square, scaled(0.5))
            .expect("an open wall scales whole");
        // A law on a closed path.
        let ring: Vec<Point3<f64>> = (0..=90)
            .map(|i| {
                let a = TAU * (i % 90) as f64 / 90.0;
                Point3::new(50.0 * a.cos(), 50.0 * a.sin(), 0.0)
            })
            .collect();
        let err = Swept::under_law(square(5.0), Spine::new(ring.clone()), Vector3::x(), Held::Square, twisted(90.0))
            .expect_err("no start");
        assert_eq!(err, SweepError::LawOnAClosedPath);
        Swept::under_law(square(5.0), Spine::new(ring), Vector3::x(), Held::Square, plain())
            .expect("the plain law is fine on a ring");
        // And the fold, after tapering up: a 6 mm square fits a bend of radius 10 and its
        // double does not.
        let arc: Vec<Point3<f64>> = (0..=30)
            .map(|i| {
                let a = 0.5 * PI * i as f64 / 30.0;
                Point3::new(10.0 * a.cos(), 10.0 * a.sin(), 0.0)
            })
            .collect();
        Swept::under_law(square(6.0), Spine::new(arc.clone()), Vector3::z(), Held::Square, plain())
            .expect("fits");
        let err = Swept::under_law(square(6.0), Spine::new(arc), Vector3::z(), Held::Square, scaled(2.0))
            .expect_err("doubled, it folds");
        assert!(matches!(err, SweepError::FoldsThroughItself { .. }), "{err:?}");
    }
}

#[cfg(test)]
mod landing_tests {
    use super::*;
    use crate::Profile;

    fn square(half: f64) -> Profile {
        Profile::new(vec![
            Point2::new(-half, -half),
            Point2::new(half, -half),
            Point2::new(half, half),
            Point2::new(-half, half),
        ])
        .unwrap()
    }

    /// A bend of `radius` in the plane of x and z, setting off upward from the origin and
    /// curling toward -x, cut into legs that turn by `degrees` each in turn.
    fn bend(radius: f64, degrees: &[f64]) -> Vec<Point3<f64>> {
        let mut turned = 0.0f64;
        let mut out = vec![Point3::origin()];
        for step in degrees {
            turned += step.to_radians();
            out.push(Point3::new(radius * turned.cos() - radius, 0.0, radius * turned.sin()));
        }
        out
    }

    fn twisted(degrees: f64) -> SectionLaw {
        SectionLaw { twist: degrees.to_radians(), ..SectionLaw::default() }
    }

    fn scaled(end: f64) -> SectionLaw {
        SectionLaw { taper: Taper::Scale { end }, ..SectionLaw::default() }
    }

    fn over(window: (f64, f64)) -> SectionLaw {
        SectionLaw { window, ..SectionLaw::default() }
    }

    /// **A law's window is the same millimetres at every tolerance a compile flattens at.** Said
    /// of a path 916.960 mm long when it was meant of one 917.033 mm long -- the display check's
    /// cubic at 0.25 mm and at the default -- the fractions land where the longer path's did; a
    /// window to the end still runs to the end, and a law over the whole path is left alone.
    #[test]
    fn a_laws_window_is_the_same_millimetres_on_any_flattening_of_its_path() {
        let (measured, this) = (917.033, 916.960);
        let moved = over((0.2, 0.75)).measured_on(measured, this);
        assert!((moved.window.0 * this - 0.2 * measured).abs() < 1e-9, "{:?}", moved.window);
        assert!((moved.window.1 * this - 0.75 * measured).abs() < 1e-9, "{:?}", moved.window);
        assert_eq!(over((0.2, 1.0)).measured_on(measured, this).window.1, 1.0, "to the end is to this end");
        assert_eq!(SectionLaw::default().measured_on(measured, this), SectionLaw::default());
        assert_eq!(over((0.2, 0.75)).measured_on(measured, 0.0).window, (0.2, 0.75), "no path, no change");
    }

    fn gradient(field: &dyn ScalarField, p: Point3<f64>, h: f64) -> Vector3<f64> {
        let d = |v: Vector3<f64>| field.distance(p + v * h) - field.distance(p - v * h);
        Vector3::new(d(Vector3::x()), d(Vector3::y()), d(Vector3::z())) / (2.0 * h)
    }

    /// **The whole repair.** A point on a joint's bisector plane, on the inside of the bend
    /// where the nearest place changes hands, lands on the joint itself whichever side of the
    /// plane it is a hair off. The first landing put the two sides 7.65 mm of path apart on the
    /// scene that found this, which is 1.4 degrees of a twist and a 2 mm step.
    #[test]
    fn a_point_on_a_joints_bisector_lands_on_the_joint_from_either_side() {
        let points = bend(60.0, &[8.0; 12]);
        let centre = Point3::new(-60.0, 0.0, 0.0);
        let swept = Swept::under_law(square(10.0), Spine::new(points.clone()), Vector3::y(), Held::Square, twisted(40.0))
            .unwrap();
        for (j, &joint) in points.iter().enumerate().take(points.len() - 2).skip(2) {
            let across = swept.frame.tangents[j];
            let inward = (centre - joint).normalize();
            for rho in [4.0, 9.0, 13.0] {
                let p = joint + inward * rho + Vector3::y() * 3.0;
                let (front, back) = (p + across * 1e-7, p - across * 1e-7);
                let (near_front, near_back) = (swept.spine.nearest(front).unwrap(), swept.spine.nearest(back).unwrap());
                assert!(
                    (near_front.arc - near_back.arc).abs() > 0.5,
                    "the probe is where the nearest place changes hands, or it proves nothing"
                );
                for (side, near) in [(front, near_front), (back, near_back)] {
                    let landed = swept.land_square(side, &near);
                    assert!(
                        (landed.w - swept.spine.arc_of(j)).abs() < 1e-5,
                        "joint {j}, {rho} mm in: landed at {} where the joint is at {}",
                        landed.w,
                        swept.spine.arc_of(j)
                    );
                }
            }
        }
    }

    /// **So the solid is one surface across every joint**, turned or scaled on the way: a hair
    /// either side of a bisector the field reads one value. It read up to half a millimetre
    /// apart, in two places.
    #[test]
    fn a_swept_section_is_one_surface_across_every_joint_of_its_path() {
        let points = bend(60.0, &[8.0; 12]);
        let centre = Point3::new(-60.0, 0.0, 0.0);
        for (what, law) in [("turned", twisted(40.0)), ("scaled", scaled(0.5)), ("over a window", over((0.2, 0.8)))] {
            let swept = Swept::under_law(square(10.0), Spine::new(points.clone()), Vector3::y(), Held::Square, law)
                .unwrap();
            for (j, &joint) in points.iter().enumerate().take(points.len() - 1).skip(1) {
                let across = swept.frame.tangents[j];
                let inward = (centre - joint).normalize();
                for k in 1..=56 {
                    for lift in [-9.0, -4.0, 0.0, 5.0, 9.5] {
                        let p = joint + inward * (0.25 * k as f64) + Vector3::y() * lift;
                        let jump = swept.distance(p + across * 1e-7) - swept.distance(p - across * 1e-7);
                        assert!(
                            jump.abs() < 1e-5,
                            "{what}: across joint {j}, {} mm in, the field steps by {jump}",
                            0.25 * k as f64
                        );
                    }
                }
            }
        }
    }

    /// **A point is read in the plane that contains it**: where it landed, the path's tangent
    /// is square to the line from the path to the point, and that line starts on the path.
    /// Neither holds for a landing that was clamped to an end of its leg, so this also says the
    /// leg the nearest place is on, or the one beside it, is the right leg everywhere inside the
    /// tube.
    #[test]
    fn a_point_lands_in_the_plane_of_the_section_it_is_read_in() {
        let points = bend(60.0, &[3.0, 9.0, 5.0, 11.0, 4.0, 8.0, 6.0, 10.0, 7.0, 9.0]);
        let swept = Swept::under_law(square(10.0), Spine::new(points.clone()), Vector3::y(), Held::Square, twisted(30.0))
            .unwrap();
        let length = swept.spine.length();
        let mut read = 0;
        for i in 0..40 {
            for j in 0..9 {
                for k in 0..5 {
                    let turned = (72.0f64 * i as f64 / 39.0).to_radians();
                    let radius = 60.0 + (j as f64 - 4.0) * 3.4;
                    let p = Point3::new(radius * turned.cos() - 60.0, (k as f64 - 2.0) * 6.0, radius * turned.sin());
                    let landed = swept.land_square(p, &swept.spine.nearest(p).unwrap());
                    if landed.w <= 0.0 || landed.w >= length {
                        continue;
                    }
                    let (leg, along) = swept.spine.segment_at(landed.w);
                    let on_the_path = points[leg] + (points[leg + 1] - points[leg]) * along;
                    let (tangent, _) = swept.frame.at(&swept.spine, landed.w);
                    assert!((p - landed.from - on_the_path).norm() < 1e-9, "the point is read from a place off the path");
                    assert!(landed.from.dot(&tangent).abs() < 1e-9, "{p:?} is {} out of its section's plane", landed.from.dot(&tangent));
                    read += 1;
                }
            }
        }
        assert!(read > 1000, "{read} points landed along the path");
    }

    /// **The divisor reads the bend within each leg**, and has to: just inside a cap the
    /// reading is the slab, the slab reads the arc, and the arc is stretched by how fast the
    /// section planes turn *within the leg the cap is on*. On an uneven cut that is faster than
    /// the turn at a joint over the mean of its two legs, which is what the bend was read by:
    /// with every third point out of a finely cut bend the cap rose 2.78 where that allowed
    /// 1.85. The window's start is walked along the path so the cap meets one leg after another.
    #[test]
    fn on_an_unevenly_cut_bend_a_caps_reading_rises_no_faster_than_one() {
        let turns: Vec<f64> = (0..24).map(|i| if i % 2 == 0 { 2.0 } else { 6.0 }).collect();
        let points = bend(80.0, &turns);
        let centre = Point3::new(-80.0, 0.0, 0.0);
        let (mut steepest, mut divided_by) = (0.0f64, 0.0f64);
        for start in 0..=20 {
            let window = (0.25 + 0.01 * start as f64, 0.9);
            let swept = Swept::under_law(square(20.0), Spine::new(points.clone()), Vector3::y(), Held::Square, over(window))
                .unwrap();
            divided_by = swept.stretch();
            let at = window.0 * swept.spine.length() + 0.08;
            let (leg, along) = swept.spine.segment_at(at);
            let e = (points[leg + 1] - points[leg]).normalize();
            let origin = points[leg] + (points[leg + 1] - points[leg]) * along;
            let inward = (centre - origin).normalize();
            for k in 1..=27 {
                for lift in [-15.0, 0.0, 15.0] {
                    let p = origin + inward * k as f64 + Vector3::y() * lift;
                    if swept.distance(p) >= 0.0 {
                        continue;
                    }
                    let g = gradient(&swept, p, 1e-5);
                    // Only where the reading is the cap's own: its gradient runs along the path.
                    if g.norm() > 1e-9 && g.normalize().dot(&e).abs() > 0.95 {
                        steepest = steepest.max(g.norm());
                    }
                }
            }
        }
        assert!(steepest <= 1.0 + 1e-6, "just inside a cap the reading rises {steepest} a millimetre");
        // And the bend read at the joints would not have held it, or this proves nothing.
        let at_the_joints = 1.0 / (1.0 - max_curvature(&points) * 20.0 * 2f64.sqrt());
        assert!(
            steepest * divided_by > at_the_joints,
            "before dividing the cap rises {}, which the joints' own {at_the_joints} would have held",
            steepest * divided_by
        );
    }

    /// **A corner with a short leg beside it is not refused**, and is divided by what it always
    /// was. The planes of the short leg cross inside the section there, so the landing's own
    /// divisor has no room; refusing would refuse every sweep under a law along a path with a
    /// kink in it.
    #[test]
    fn where_a_legs_own_bend_is_tighter_than_the_section_reaches_the_sweep_still_builds() {
        let points = super::tests::s_bend(20.0, 40);
        let law = SectionLaw { taper: Taper::Scale { end: 2.0 }, twist: std::f64::consts::PI, ..SectionLaw::default() };
        let swept = Swept::under_law(square(3.0), Spine::new(points.clone()), Vector3::y(), Held::Square, law)
            .expect("a kinked path builds");
        let reach = law.reach_under(3.0 * 2f64.sqrt(), swept.spine.length());
        let frame = SpineFrame::along(&swept.spine, Vector3::y()).unwrap();
        assert!(
            LandingBend::of(&points, &frame).stretch(0.0, reach).is_none(),
            "the path has a leg whose own bend is tighter than the section reaches, or this tests nothing"
        );
        let as_it_was = law.stretch_along(3.0 * 2f64.sqrt(), swept.spine.length()) / (1.0 - max_curvature(&points) * reach);
        assert!((swept.stretch() - as_it_was).abs() < 1e-12, "{} against {as_it_was}", swept.stretch());
    }

    /// **A section held parallel is the profile carried along its path**, which can be written
    /// down with no reference to the field: on each leg, the profile slid along that leg; a
    /// point belongs to the leg whose ends stand either side of its own height, and is inside
    /// if it is inside the profile about the place on that leg at the same height. The first
    /// landing slid the point along the nearest place's tangent instead and stood a mean 2.7 mm,
    /// at most 14 mm, from this on a 200 mm square round a bend of 185.
    #[test]
    fn a_parallel_section_is_the_profile_carried_along_its_path() {
        let points = bend(60.0, &[5.0; 10]);
        let flat = Held::Parallel { normal: Vector3::z(), u: Vector3::x(), v: Vector3::y() };
        for (what, law, ends_at) in [("as drawn", SectionLaw::default(), 1.0), ("scaled", scaled(0.5), 0.5)] {
            let swept = Swept::under_law(square(10.0), Spine::new(points.clone()), Vector3::y(), flat, law).unwrap();
            let length = swept.spine.length();
            let carried = |p: Point3<f64>| {
                points.windows(2).enumerate().any(|(i, w)| {
                    let e = w[1] - w[0];
                    let f = (p.z - w[0].z) / e.z;
                    let scale = 1.0 + (ends_at - 1.0) * ((swept.spine.arc_of(i) + e.norm() * f) / length).clamp(0.0, 1.0);
                    let r = p - (w[0] + e * f);
                    (0.0..=1.0).contains(&f) && r.x.abs() <= 10.0 * scale && r.y.abs() <= 10.0 * scale
                })
            };
            let (mut inside, mut outside) = (0, 0);
            for i in 0..56 {
                for j in 0..15 {
                    for k in 0..60 {
                        let p = Point3::new(-41.3 + i as f64, -14.1 + 2.0 * j as f64, -4.7 + k as f64);
                        let read = swept.distance(p);
                        if read < -1e-6 {
                            assert!(carried(p), "{what}: {p:?} reads {read}, inside, and the carried profile does not hold it");
                            inside += 1;
                        } else if read > 1e-6 {
                            assert!(!carried(p), "{what}: {p:?} reads {read}, outside, and the carried profile holds it");
                            outside += 1;
                        }
                    }
                }
            }
            assert!(inside > 500 && outside > 500, "{what}: {inside} points inside and {outside} out");
        }
    }

    /// **A parallel section's path must climb through its plane on every leg.** The landing is
    /// by height, which names one place on the path only if the path never runs back down. A
    /// short leg running back between two joints whose own tangents still climb passed the check
    /// on the joints, and is refused by the name that check has.
    #[test]
    fn a_path_that_runs_back_through_a_parallel_sections_plane_is_refused_by_name() {
        let flat = Held::Parallel { normal: Vector3::z(), u: Vector3::x(), v: Vector3::y() };
        let back = vec![
            Point3::origin(),
            Point3::new(0.0, 0.0, 10.0),
            Point3::new(3.0, 0.0, 9.7),
            Point3::new(3.0, 0.0, 20.0),
        ];
        let err = Swept::under_law(square(1.0), Spine::new(back), Vector3::y(), flat, SectionLaw::default())
            .expect_err("a leg runs back down");
        assert!(matches!(err, SweepError::SectionAlmostAlongThePath { .. }), "{err:?}");
        // And the same path with that leg climbing is built.
        let up = vec![
            Point3::origin(),
            Point3::new(0.0, 0.0, 10.0),
            Point3::new(3.0, 0.0, 12.0),
            Point3::new(3.0, 0.0, 20.0),
        ];
        Swept::under_law(square(1.0), Spine::new(up), Vector3::y(), flat, SectionLaw::default())
            .expect("every leg climbs");
    }

    /// **Past a window's cap the reading claims no more room than there is.** The corner
    /// between a cap and a wall is the hypotenuse of the two readings only where they are
    /// square to each other, and part way along a leg they are not: the frame leans off the leg,
    /// so the section's coordinates slide as a point moves along the path. Long legs carrying a
    /// small section are where that shows, since the lean is large and the bend's stretch is
    /// small: this one rose 1.025 where it was divided by 1.006.
    #[test]
    fn past_a_windows_cap_the_reading_claims_no_more_room_than_there_is() {
        let mut points = vec![Point3::origin()];
        for k in 0..5 {
            let turn = (5.0 * k as f64).to_radians();
            let last = *points.last().unwrap();
            points.push(last + Vector3::new(turn.sin(), 0.0, turn.cos()) * 100.0);
        }
        let swept = Swept::under_law(square(5.0), Spine::new(points.clone()), Vector3::y(), Held::Square, over((0.202, 0.8)))
            .unwrap();
        let cap = 0.202 * swept.spine.length();
        let (mut steepest, mut read) = (0.0f64, 0);
        for back in 1..=8 {
            let (leg, along) = swept.spine.segment_at(cap - 0.25 * back as f64);
            let e = (points[leg + 1] - points[leg]).normalize();
            let origin = points[leg] + (points[leg + 1] - points[leg]) * along;
            let side = e.cross(&Vector3::y());
            for degrees in (0..360).step_by(15) {
                let phi = (degrees as f64).to_radians();
                let dir = side * phi.cos() + Vector3::y() * phi.sin();
                for k in 0..20 {
                    let p = origin + dir * (5.0 + 0.1 * k as f64);
                    if swept.distance(p) <= 0.0 {
                        continue;
                    }
                    steepest = steepest.max(gradient(&swept, p, 1e-5).norm());
                    read += 1;
                }
            }
        }
        assert!(read > 1000, "{read} readings past the cap");
        assert!(steepest <= 1.0 + 1e-6, "past a window's cap the reading rises {steepest} a millimetre");
    }
    /// A section started flush with a plane tipped `degrees` off the way the path sets off:
    /// toward the bend's own plane, or out of it.
    fn tipped(degrees: f64, out_of_the_bend: bool) -> Held {
        let (sin, cos) = degrees.to_radians().sin_cos();
        if out_of_the_bend {
            let normal = Vector3::new(0.0, sin, cos);
            Held::Flush { normal, u: Vector3::x(), v: Vector3::new(0.0, cos, -sin) }
        } else {
            let normal = Vector3::new(sin, 0.0, cos);
            Held::Flush { normal, u: Vector3::new(cos, 0.0, -sin), v: Vector3::y() }
        }
    }

    /// **At every joint a flush section is the profile, in the plane the frame carries there.**
    /// That is the solid, said without the landing: the profile's two axes written in the frame
    /// where the path sets off, and carried by the frame to each joint. A point of the outline
    /// placed so reads nought, one inside reads inside and one outside reads outside, however
    /// far along the path from its nearest place the tilt puts it. The first landing slid the
    /// point along its nearest place's tangent and stood a mean 1.4 mm, at most 18 mm, from
    /// this on a 200 mm square round a bend of 185.
    #[test]
    fn at_every_joint_a_flush_section_is_the_profile_in_the_plane_the_frame_carries() {
        let points = bend(60.0, &[3.0; 30]);
        for out_of_the_bend in [false, true] {
            for (what, law) in [("as drawn", SectionLaw::default()), ("turned", twisted(30.0))] {
                let held = tipped(50.0, out_of_the_bend);
                let swept = Swept::under_law(square(10.0), Spine::new(points.clone()), Vector3::y(), held, law).unwrap();
                let length = swept.spine.length();
                for j in 0..points.len() {
                    let (t, n) = (swept.frame.tangents[j], swept.frame.normals[j]);
                    let carried = Matrix3::from_columns(&[t, n, t.cross(&n)]);
                    let (u, v) = (carried * swept.ua, carried * swept.vb);
                    // The law turns the section in its own plane by where along the path it is.
                    let turn = law.turn_at(swept.spine.arc_of(j) / length);
                    let (sin, cos) = turn.sin_cos();
                    let (u, v) = (u * cos + v * sin, v * cos - u * sin);
                    let on = |a: f64, b: f64| points[j] + u * a + v * b;
                    for (a, b) in [(10.0, 3.0), (-10.0, -7.0), (4.0, 10.0), (-2.0, -10.0)] {
                        let read = swept.distance(on(a, b));
                        assert!(read.abs() < 1e-7, "{what}, joint {j}: the outline at ({a}, {b}) reads {read}");
                    }
                    // Clear of the caps, which the first and last joints stand on.
                    if j > 0 && j + 1 < points.len() {
                        assert!(swept.distance(on(0.0, 0.0)) < -1.0, "{what}, joint {j}: the middle is inside");
                        assert!(swept.distance(on(13.0, 0.0)) > 0.5, "{what}, joint {j}: 3 mm out is outside");
                    }
                }
            }
        }
    }

    /// **And it is one surface across every joint**, as drawn, turned or scaled: a hair either
    /// side of a joint's own tilted plane the field reads one value. Under a twist it stepped
    /// 1.2 mm there.
    #[test]
    fn a_flush_section_is_one_surface_across_every_joint_of_its_path() {
        let points = bend(60.0, &[6.0; 14]);
        for out_of_the_bend in [false, true] {
            for (what, law) in [("as drawn", SectionLaw::default()), ("turned", twisted(40.0)), ("scaled", scaled(0.5))] {
                let held = tipped(40.0, out_of_the_bend);
                let swept = Swept::under_law(square(10.0), Spine::new(points.clone()), Vector3::y(), held, law).unwrap();
                for (j, &joint) in points.iter().enumerate().skip(1).take(points.len() - 2) {
                    let (across, u, v, _) =
                        flush_axes(&swept.frame, &swept.planes, swept.ua, swept.vb, j, 0.0);
                    for a in -6..=6 {
                        for b in -6..=6 {
                            let p = joint + u * (2.2 * a as f64) + v * (2.2 * b as f64);
                            let jump = swept.distance(p + across * 1e-7) - swept.distance(p - across * 1e-7);
                            assert!(jump.abs() < 1e-5, "{what}: across joint {j} at ({a}, {b}) the field steps by {jump}");
                        }
                    }
                }
            }
        }
    }

    /// **A flush section's point lands in the plane it is read in, however many legs away.** A
    /// tilted plane through a point crosses the path a reach times the tangent of the tilt from
    /// the point's nearest place, which on a fine cut is many legs: the leg is searched for,
    /// and on it the point is in the plane and the line from the path to it starts on the path.
    #[test]
    fn a_flush_sections_point_lands_in_its_plane_many_legs_from_its_nearest_place() {
        let points = bend(80.0, &[1.0; 80]);
        let swept = Swept::under_law(square(14.0), Spine::new(points.clone()), Vector3::y(), tipped(60.0, false), SectionLaw::default())
            .unwrap();
        let length = swept.spine.length();
        let (mut read, mut furthest) = (0, 0usize);
        for i in 0..30 {
            for j in 0..9 {
                for k in 0..5 {
                    let turned = (15.0f64 + 50.0 * i as f64 / 29.0).to_radians();
                    // No nearer the bend's axis than the planes reach: they all touch a
                    // cylinder of 69.3 mm about it, and inside that none passes through a point.
                    let radius = 80.0 + (j as f64 - 3.0) * 3.0;
                    let p = Point3::new(radius * turned.cos() - 80.0, (k as f64 - 2.0) * 6.0, radius * turned.sin());
                    let near = swept.spine.nearest(p).unwrap();
                    let landed = swept.land_flush(p, &near);
                    if landed.w <= 0.0 || landed.w >= length {
                        continue;
                    }
                    let (leg, along) = swept.spine.segment_at(landed.w);
                    let (plane, ..) = flush_axes(&swept.frame, &swept.planes, swept.ua, swept.vb, leg, along);
                    let on_the_path = points[leg] + (points[leg + 1] - points[leg]) * along;
                    assert!((p - landed.from - on_the_path).norm() < 1e-9, "the point is read from a place off the path");
                    assert!(landed.from.dot(&plane).abs() < 1e-9, "{p:?} is {} out of its section's plane", landed.from.dot(&plane));
                    furthest = furthest.max(leg.abs_diff(swept.spine.segment_at(near.arc).0));
                    read += 1;
                }
            }
        }
        assert!(read > 800, "{read} points landed along the path");
        assert!(furthest > 8, "and some of them many legs from their nearest place, or the search was not asked: {furthest}");
    }

    /// **Along a straight path a flush section is divided by one**: it is the leaning extrude,
    /// which is exact, and its divisor is its lean over its lean.
    #[test]
    fn along_a_straight_path_a_flush_section_is_divided_by_one() {
        let up = vec![Point3::origin(), Point3::new(0.0, 0.0, 40.0), Point3::new(0.0, 0.0, 100.0)];
        for degrees in [10.0, 45.0, 70.0] {
            let swept = Swept::under_law(square(10.0), Spine::new(up.clone()), Vector3::y(), tipped(degrees, false), SectionLaw::default())
                .unwrap();
            assert!((swept.stretch() - 1.0).abs() < 1e-12, "tipped {degrees} degrees: divided by {}", swept.stretch());
        }
    }

    /// **Far from a flush section its reading still claims no more room than there is.** A
    /// tilted plane reaches a point 33 mm from the path at 66 mm in its own plane, and the
    /// planes' turning is multiplied by that: divided once, for the section's own reach, a lens
    /// started flush and scaled on the way rose 1.8 a millimetre 30 mm outside itself and
    /// claimed 0.19 mm too much. Divided where the point is, it does not.
    #[test]
    fn far_from_a_flush_section_its_reading_claims_no_more_room_than_there_is() {
        let points: Vec<Point3<f64>> = (0..=48)
            .map(|i| {
                let turned = (30.0f64 * i as f64 / 48.0).to_radians();
                Point3::new(300.0 * turned.cos() - 300.0, 0.0, 300.0 * turned.sin())
            })
            .collect();
        let lens = Profile::new(vec![
            Point2::new(-20.0, 0.0),
            Point2::new(-10.0, -3.0),
            Point2::new(0.0, -4.0),
            Point2::new(10.0, -3.0),
            Point2::new(20.0, 0.0),
            Point2::new(10.0, 3.0),
            Point2::new(0.0, 4.0),
            Point2::new(-10.0, 3.0),
        ])
        .unwrap();
        for (what, law) in [("as drawn", SectionLaw::default()), ("scaled", scaled(0.6)), ("turned", twisted(40.0))] {
            let swept = Swept::under_law(lens.clone(), Spine::new(points.clone()), Vector3::y(), tipped(60.0, false), law)
                .unwrap();
            let mut probes = Vec::new();
            for &at in &[points[4], points[24], points[44]] {
                for i in 0..5 {
                    for j in 0..5 {
                        for k in 0..5 {
                            let f = |n: i32| (n as f64 / 4.0 * 2.0 - 1.0) * 34.0;
                            probes.push(at + Vector3::new(f(i) + 0.37, f(j) - 0.21, f(k) + 0.13));
                        }
                    }
                }
            }
            let over = crate::overstatement(&swept, &probes, &crate::probe_directions(), 0.02, 1.3);
            assert!(over < 0.021, "{what}: claimed {over} mm more room than there was");
        }
    }

    /// **Beside a flush section's faces its reading is never more than the distance to its
    /// surface**, where the divisor is worked out for how far the point can reach rather than for
    /// the section's corner. The surface is sampled apart from the landing: a station every
    /// twentieth of a leg, the outline placed in the plane `flush_axes` gives there and turned and
    /// scaled as the law says, every half millimetre. Points stand off the outline along its own
    /// normal, 12 mm out to 5 mm in, and none may read more than its distance to the nearest
    /// sample, which is never less than its distance to the surface. The diamond round a bend of
    /// 133, tipped thirty degrees, has its tip 15 mm short of where its planes close in, so the
    /// corner's divisor is several times a face's. A divisor of the lean alone reads 0.38 mm more
    /// than the distance here, which is the arm this test was checked against.
    #[test]
    fn beside_a_flush_sections_faces_it_reads_no_more_than_its_distance_to_the_surface() {
        let points = bend(133.0, &[5.0; 18]);
        // The diamond's outline every half millimetre, with its outward normal.
        let corners = [Point2::new(-100.0, 0.0), Point2::new(0.0, -20.0), Point2::new(100.0, 0.0), Point2::new(0.0, 20.0)];
        let mut outline: Vec<(Point2<f64>, nalgebra::Vector2<f64>)> = Vec::new();
        for k in 0..4 {
            let (a, b) = (corners[k], corners[(k + 1) % 4]);
            let edge: nalgebra::Vector2<f64> = b - a;
            let out = nalgebra::Vector2::new(edge.y, -edge.x).normalize();
            let n = (edge.norm() / 0.5_f64).ceil() as usize;
            outline.extend((0..n).map(|s| (a + edge * (s as f64 / n as f64), out)));
        }
        for (what, law) in [("as drawn", SectionLaw::default()), ("scaled", scaled(0.6)), ("turned", twisted(40.0))] {
            let swept =
                Swept::under_law(diamond(), Spine::new(points.clone()), Vector3::y(), tipped(30.0, false), law).unwrap();
            let length = swept.spine.length();
            // A station: where on the path, and the section's two axes there, turned as the law says.
            let station = |i: usize, f: f64| {
                let (_, u, v, _) = flush_axes(&swept.frame, &swept.planes, swept.ua, swept.vb, i, f);
                let leg = points[i + 1] - points[i];
                let k = (swept.spine.arc_of(i) + leg.norm() * f) / length;
                let (sin, cos) = law.turn_at(k).sin_cos();
                (points[i] + leg * f, u * cos + v * sin, v * cos - u * sin, law.scale_at(k))
            };
            let legs = points.len() - 1;
            let mut surface: Vec<Vec<Point3<f64>>> = Vec::new();
            for i in 0..legs {
                let mut on_leg = Vec::new();
                for s in 0..=20 {
                    let (at, u, v, scale) = station(i, s as f64 / 20.0);
                    on_leg.extend(outline.iter().map(|(q, _)| at + u * (q.x * scale) + v * (q.y * scale)));
                }
                surface.push(on_leg);
            }
            let mut worst = f64::NEG_INFINITY;
            // Clear of the caps, which are another surface.
            for i in 2..legs - 2 {
                let (at, u, v, scale) = station(i, 0.5);
                for (q, out) in outline.iter().step_by(17) {
                    for off in [-5.0, -2.0, -0.5, 0.5, 2.0, 5.0, 12.0] {
                        let p = at + u * (q.x * scale + out.x * off) + v * (q.y * scale + out.y * off);
                        let near = surface[i - 2..=i + 2].iter().flatten().map(|s| (p - s).norm()).fold(f64::INFINITY, f64::min);
                        worst = worst.max(swept.distance(p).abs() - near);
                    }
                }
            }
            assert!(worst <= 1e-6, "{what}: a point reads {worst} mm more than its distance to the surface");
        }
    }

    /// A diamond reaching 100 mm to either side and 20 up and down.
    fn diamond() -> Profile {
        Profile::new(vec![
            Point2::new(-100.0, 0.0),
            Point2::new(0.0, -20.0),
            Point2::new(100.0, 0.0),
            Point2::new(0.0, 20.0),
        ])
        .unwrap()
    }

    /// Where a line sets off from, and which way.
    type Line = (Point3<f64>, Vector3<f64>);

    /// A flush section whose tip stands 15 mm, in its own plane, short of where its planes
    /// close in, and lines setting off from just outside that tip and running out across
    /// there. Round a bend of 133 a section tipped thirty degrees in the bend's plane has
    /// planes that all touch one cylinder about the bend's axis, and neighbours cross each
    /// other 115 mm from the path.
    fn across_where_the_planes_close_in() -> (Swept, Vec<Line>) {
        let points = bend(133.0, &[5.0; 18]);
        let swept =
            Swept::under_law(diamond(), Spine::new(points.clone()), Vector3::y(), tipped(30.0, false), SectionLaw::default())
                .unwrap();
        assert!(swept.leaning.is_some(), "the section has room, so it is divided as a flush section is");
        let axis = Point3::new(-133.0, 0.0, 0.0);
        let mut lines = Vec::new();
        for j in [5, 8, 9, 12] {
            let (m, u, v, _) = flush_axes(&swept.frame, &swept.planes, swept.ua, swept.vb, j, 0.0);
            let out = if (axis - points[j]).dot(&u) > 0.0 { u } else { -u };
            for along in [-1.0, -0.4, 0.0, 0.4, 1.0] {
                for up in [0.0, 0.3] {
                    lines.push((points[j] + out * 100.5, (out + m * along + v * up).normalize()));
                }
            }
        }
        (swept, lines)
    }

    /// **Past where a flush section's planes close in, its reading does not jump.** Out there
    /// no plane of the section passes through a point from nearby along the path, and the
    /// landing went on to the next plane that did, eight legs further: a 200 mm square round a
    /// bend read 5.8 mm with 4 mm of room, 4 mm outside its own corner, and stepped from 1.3 to
    /// 5.8 in a tenth of a millimetre. A point there lands where it comes nearest a plane,
    /// which is where the two planes through it met as it left.
    #[test]
    fn past_where_a_flush_sections_planes_close_in_its_reading_does_not_jump() {
        let (swept, lines) = across_where_the_planes_close_in();
        let step = 0.02;
        let mut left_its_planes = 0;
        for (from, dir) in lines {
            let mut before = swept.distance(from);
            assert!(before > 0.0, "the line sets off outside the solid, reading {before}");
            for k in 1..=1000 {
                let out = step * k as f64;
                let read = swept.distance(from + dir * out);
                assert!(
                    (read - before).abs() < 2.5 * step,
                    "{out} mm out along {dir:?} the reading steps from {before} to {read}"
                );
                before = read;
            }
            // And the line did leave them: at its far end the point is off the plane it is
            // read in, or the test asked nothing.
            let end = from + dir * (step * 1000.0);
            let landed = swept.land_flush(end, &swept.spine.nearest(end).unwrap());
            let (leg, along) = swept.spine.segment_at(landed.w);
            let (plane, ..) = flush_axes(&swept.frame, &swept.planes, swept.ua, swept.vb, leg, along);
            if landed.from.dot(&plane).abs() > 1e-6 {
                left_its_planes += 1;
            }
        }
        assert!(left_its_planes >= 10, "{left_its_planes} lines ran out past the planes");
    }

    /// **And out there it still claims no more room than there is**, marched from every
    /// millimetre of those lines toward the solid and across it.
    #[test]
    fn near_where_a_flush_sections_planes_close_in_it_claims_no_more_room_than_there_is() {
        let (swept, lines) = across_where_the_planes_close_in();
        let mut worst = 0.0f64;
        for (from, dir) in lines {
            let probes: Vec<Point3<f64>> = (0..=20).map(|k| from + dir * k as f64).collect();
            let mut directions = crate::probe_directions();
            let (plane, u, ..) = flush_axes(&swept.frame, &swept.planes, swept.ua, swept.vb, 9, 0.0);
            directions.extend([-dir, plane, -plane, u, -u, -dir + plane * 0.5, -dir - plane * 0.5]);
            worst = worst.max(crate::overstatement(&swept, &probes, &directions, 0.02, 1.3));
        }
        assert!(worst < 0.021, "claimed {worst} mm more room than there was");
    }

    /// **A flush section wider than where its planes close in is refused by name, and one that
    /// fits is not.** Round a bend of 133 a section tipped thirty degrees in the bend's plane
    /// has planes that cross one another some 112 mm from the path as it is cut here. A diamond
    /// reaching 100 goes round; one reaching 125 is refused, with both numbers in what is said,
    /// and held square to the path the same diamond goes round, since the bend is wider than it.
    #[test]
    fn a_flush_section_wider_than_where_its_planes_close_in_is_refused_by_name() {
        let points = bend(133.0, &[5.0; 18]);
        let made = |section: Profile, held: Held| {
            Swept::under_law(section, Spine::new(points.clone()), Vector3::y(), held, SectionLaw::default())
        };
        let wider = || {
            Profile::new(vec![
                Point2::new(-125.0, 0.0),
                Point2::new(0.0, -20.0),
                Point2::new(125.0, 0.0),
                Point2::new(0.0, 20.0),
            ])
            .unwrap()
        };
        assert!(made(diamond(), tipped(30.0, false)).is_ok(), "a diamond reaching 100 mm fits");
        match made(wider(), tipped(30.0, false)) {
            Err(SweepError::FlushSectionFoldsThroughItself { reach, closes }) => {
                assert!((reach - 125.0).abs() < 1e-9, "its tip reaches {reach}");
                assert!((105.0..120.0).contains(&closes), "its planes close in {closes} mm out");
                let said = SweepError::FlushSectionFoldsThroughItself { reach, closes }.to_string();
                assert!(said.contains("125.00") && said.contains(&format!("{closes:.2}")), "{said}");
            }
            other => panic!("expected the fold to be refused by name, got {:?}", other.map(|_| ())),
        }
        assert!(made(wider(), Held::Square).is_ok(), "held square, the same diamond goes round");
    }

    /// **And so is one carried round a corner with a short leg beside it**, which is what the
    /// refusal costs: the planes' turn is read within each leg, a corner turns them half its
    /// angle over the leg beside it, and where that leg is a millimetre long they cross a few
    /// millimetres out. Held square, the same section along the same path is built.
    #[test]
    fn a_flush_section_round_a_corner_beside_a_short_leg_is_refused_and_a_square_one_is_not() {
        let mut points = vec![Point3::origin(), Point3::new(0.0, 0.0, 40.0)];
        let mut heading = 30.0f64;
        for _ in 0..20 {
            let (sin, cos) = heading.to_radians().sin_cos();
            let last = *points.last().unwrap();
            points.push(last + Vector3::new(-sin, 0.0, cos));
            heading += 3.0;
        }
        let made = |held: Held| {
            Swept::under_law(square(10.0), Spine::new(points.clone()), Vector3::y(), held, SectionLaw::default())
        };
        match made(tipped(30.0, true)) {
            Err(SweepError::FlushSectionFoldsThroughItself { reach, closes }) => {
                assert!(closes < reach && closes < 5.0, "its planes close in {closes} mm out, inside {reach}");
            }
            other => panic!("expected the fold to be refused by name, got {:?}", other.map(|_| ())),
        }
        assert!(made(Held::Square).is_ok(), "held square it is built");
    }
}
/// The section read from a cubic through the walk's joints rather than from its legs
/// ([`leg_bulge`]): where the walk's corners go, what stays a corner, and what the bounds owe it.
#[cfg(test)]
mod cubic_tests {
    use super::*;
    use crate::Profile;
    use fieldform_scene::{Curve, CurveId};
    use nalgebra::Point2;

    fn square(half: f64) -> Profile {
        Profile::new(vec![
            Point2::new(-half, -half),
            Point2::new(half, -half),
            Point2::new(half, half),
            Point2::new(-half, half),
        ])
        .unwrap()
    }

    /// A quarter circle of radius 40 in the XY plane, exact: a rational quadratic.
    fn quarter_arc() -> Curve {
        Curve::new(
            CurveId::new(),
            "quarter arc",
            2,
            vec![Point3::new(40.0, 0.0, 0.0), Point3::new(40.0, 40.0, 0.0), Point3::new(0.0, 40.0, 0.0)],
            vec![1.0, std::f64::consts::FRAC_1_SQRT_2, 1.0],
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            false,
        )
        .unwrap()
    }

    /// The four ways a section is held, along the quarter arc, whose start tangent is `+y`.
    fn holds() -> Vec<(&'static str, Held, SectionLaw)> {
        let tip = 20f64.to_radians();
        let normal = Vector3::y() * tip.cos() - Vector3::x() * tip.sin();
        let u = Vector3::z();
        let across = (Vector3::y() - Vector3::x()).normalize();
        vec![
            ("held square", Held::Square, SectionLaw::default()),
            ("held square in a window", Held::Square, SectionLaw { window: (0.05, 0.95), ..SectionLaw::default() }),
            ("started flush, tipped", Held::Flush { normal, u, v: normal.cross(&u) }, SectionLaw::default()),
            // Tipped half way between the two ends' tangents, which the path then crosses at
            // forty-five degrees at either end.
            (
                "held parallel",
                Held::Parallel { normal: across, u, v: across.cross(&u) },
                SectionLaw::default(),
            ),
        ]
    }

    /// Where along `from + t dir`, `t` in `[lo, hi]`, the field crosses nought: halved to a
    /// hundred-thousandth of a millimetre.
    fn crossing(field: &Swept, from: Point3<f64>, dir: Vector3<f64>, lo: f64, hi: f64) -> f64 {
        let (mut lo, mut hi) = (lo, hi);
        let inside = field.distance(from + dir * lo) < 0.0;
        assert!(inside != (field.distance(from + dir * hi) < 0.0), "no crossing from {from:?} along {dir:?}");
        while hi - lo > 1e-5 {
            let mid = 0.5 * (lo + hi);
            if (field.distance(from + dir * mid) < 0.0) == inside {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    }

    /// **Read from a coarse walk's cubic, a sweep stands where a fine walk puts it.** The quarter
    /// arc walked to half a millimetre is cut into legs eleven degrees apart, and a section read
    /// from the legs stands up to a third of a millimetre off where a walk ten thousand times
    /// finer puts it; read from the cubic through the joints, within a hundredth -- for every
    /// way a section is held, on its outer wall, its inner and its face across the arc's plane.
    #[test]
    fn read_from_a_coarse_walks_cubic_a_sweep_stands_where_a_fine_walk_puts_it() {
        let arc = quarter_arc();
        let coarse = Spine::of_curve(&arc, 0.5);
        assert!(coarse.points().len() < 10, "a coarse walk: {} points", coarse.points().len());
        let legs = Spine::new(coarse.points().to_vec());
        let fine = Spine::of_curve(&arc, 5e-5);
        // Between the second joint and the last but one: the first and last legs take their
        // direction from the leg and not from the curve, read from the legs or the cubic alike.
        let joints: Vec<f64> = coarse.points().iter().map(|p| p.y.atan2(p.x)).collect();
        let (from, to) = (joints[2], joints[joints.len() - 3]);
        for (what, held, law) in holds() {
            let build = |spine: &Spine| {
                Swept::under_law(square(4.0), spine.clone(), Vector3::z(), held, law)
                    .unwrap_or_else(|e| panic!("{what}: {e}"))
            };
            let (cubic, chord, truth) = (build(&coarse), build(&legs), build(&fine));
            let (mut off_cubic, mut off_chord) = (0.0f64, 0.0f64);
            for k in 0..=90 {
                let a = from + (to - from) * k as f64 / 90.0;
                let out = Vector3::new(a.cos(), a.sin(), 0.0);
                let on_arc = Point3::from(out * 40.0);
                // Out through each wall across the arc, and up through the face over it.
                for (from, dir, lo, hi) in [
                    (on_arc, out, 1.0, 9.0),
                    (on_arc, -out, 1.0, 9.0),
                    (on_arc, Vector3::z(), 1.0, 9.0),
                ] {
                    let at = crossing(&truth, from, dir, lo, hi);
                    off_cubic = off_cubic.max((crossing(&cubic, from, dir, lo, hi) - at).abs());
                    off_chord = off_chord.max((crossing(&chord, from, dir, lo, hi) - at).abs());
                }
            }
            assert!(off_chord > 0.1, "{what}: the legs alone stand {off_chord} off, which is the walk's to show");
            // A section started flush takes its tilt against the walk's first leg, which on a
            // walk this coarse leans five degrees off the curve's own start and moves its walls
            // a tenth of a millimetre all the way along: the walk's, not the cubic's, and the
            // same read from the legs.
            let allowed = if matches!(held, Held::Flush { .. }) { 0.5 * off_chord } else { 0.01 };
            assert!(off_cubic < allowed, "{what}: read from the cubic it stands {off_cubic} off (the legs {off_chord})");
        }
    }

    /// **Its walls face the way the curve's would, through the walk's joints as along its legs.**
    /// Read from the legs, a wall is flat along each and turns a joint's eleven degrees round
    /// it, so it faces up to six degrees away from where a fine walk's faces, which on a mirror
    /// finish is a stripe a leg. Read from the cubic, a section landed on the plane through the
    /// point faces within a fifth of a degree of it. Two strays remain and are each a sixth of
    /// the legs' or less, here where the joints are eleven degrees: the first landing slides a
    /// point from a joint along the joint's tangent, so a plain sweep's wall is flat across the
    /// joint's own wedge; and a flush section carries the tilt it met at the walk's first leg.
    /// Away from the first and last legs, which take their direction from the leg and not from
    /// the curve.
    #[test]
    fn a_sweeps_walls_face_the_way_the_curves_would_through_the_joints_of_its_walk() {
        let arc = quarter_arc();
        let coarse = Spine::of_curve(&arc, 0.5);
        let fine = Spine::of_curve(&arc, 5e-5);
        let inner: Vec<f64> = coarse.points().iter().map(|p| p.y.atan2(p.x)).collect();
        let (from, to) = (inner[2], inner[inner.len() - 3]);
        let normal = |field: &Swept, a: f64| {
            let out = Vector3::new(a.cos(), a.sin(), 0.0);
            let p = Point3::from(out * crossing(field, Point3::origin(), out, 41.0, 48.0));
            let h = 1e-4;
            let g = |d: Vector3<f64>| field.distance(p + d * h) - field.distance(p - d * h);
            Vector3::new(g(Vector3::x()), g(Vector3::y()), g(Vector3::z()))
        };
        for (what, held, law) in holds() {
            let build = |spine: &Spine| Swept::under_law(square(4.0), spine.clone(), Vector3::z(), held, law).unwrap();
            let (cubic, legs, truth) = (build(&coarse), build(&Spine::new(coarse.points().to_vec())), build(&fine));
            let (mut off_cubic, mut off_legs) = (0.0f64, 0.0f64);
            for k in 0..=200 {
                let a = from + (to - from) * k as f64 / 200.0;
                let t = normal(&truth, a);
                off_cubic = off_cubic.max(normal(&cubic, a).angle(&t).to_degrees());
                off_legs = off_legs.max(normal(&legs, a).angle(&t).to_degrees());
            }
            assert!(off_legs > 3.0, "{what}: read from the legs the wall strays {off_legs} degrees");
            let allowed = match (held, law.is_plain()) {
                (Held::Square, true) | (Held::Flush { .. }, _) => off_legs / 6.0,
                _ => 0.2,
            };
            assert!(off_cubic < allowed, "{what}: read from the cubic the wall strays {off_cubic} degrees (the legs {off_legs})");
        }
    }

    /// **A curve's own corners stay corners.** Along a polyline every joint is one, so the cubic
    /// is the legs themselves and the sweep is the one it was, to the last bit -- a cubic through
    /// a hexagon's corners stood 38 mm off them.
    #[test]
    fn along_a_polyline_a_sweep_is_read_from_its_legs_exactly() {
        let path = Curve::polyline(
            CurveId::new(),
            "bent",
            // Starting along +y as the arc does, and turning toward -x, so the same holds apply.
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 40.0, 0.0), Point3::new(-20.0, 70.0, 0.0), Point3::new(-20.0, 100.0, 10.0)],
            false,
        )
        .unwrap();
        let walked = Spine::of_curve(&path, 0.1);
        let legs = Spine::new(walked.points().to_vec());
        for (what, held, law) in holds() {
            let a = Swept::under_law(square(3.0), walked.clone(), Vector3::z(), held, law).unwrap();
            let b = Swept::under_law(square(3.0), legs.clone(), Vector3::z(), held, law).unwrap();
            for x in -8..=2 {
                for y in -2..=20 {
                    for z in -2..=4 {
                        let p = Point3::new(x as f64 * 5.0, y as f64 * 5.0, z as f64 * 3.0);
                        assert_eq!(a.distance(p).to_bits(), b.distance(p).to_bits(), "{what} at {p:?}");
                    }
                }
            }
        }
    }

    /// **On a coarse walk of a curve a sweep still never claims more room than there is.** The
    /// cubic stands off the legs by up to a third of a millimetre here, and every bound by the
    /// distance from the legs -- the tube, a flush section's search and its hold on the path --
    /// lengthens the reach by that much ([`walk_bulge`]); held to the bare reach they would
    /// claim the cubic's bulge as room.
    #[test]
    fn on_a_coarse_walk_of_a_curve_a_sweep_never_overstates_the_room_before_its_surface() {
        let arc = quarter_arc();
        let coarse = Spine::of_curve(&arc, 0.5);
        let mut points = Vec::new();
        for k in 0..=24 {
            let a = (-10.0 + 110.0 * k as f64 / 24.0).to_radians();
            for r in [34.0, 35.5, 44.5, 46.0, 50.0] {
                for z in [-5.0, -2.0, 0.0, 2.0, 5.0] {
                    points.push(Point3::new(r * a.cos(), r * a.sin(), z));
                }
            }
        }
        for (what, held, law) in holds() {
            let swept = Swept::under_law(square(4.0), coarse.clone(), Vector3::z(), held, law)
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            assert!(swept.bulge > 0.1, "{what}: a walk this coarse bulges, {}", swept.bulge);
            let over = crate::overstatement(&swept, &points, &crate::probe_directions(), 0.05, 1.2);
            assert!(over < 1e-9, "{what}: claimed {over} mm more room than there was");
            // And just outside the section's corners on the outside of the bend, walking back
            // toward them: the corners are where the cubic carries the solid furthest from the
            // legs, so they are where a bound by that distance less the bare reach would claim
            // the bulge as room.
            let mut worst = 0.0f64;
            for k in 0..=400 {
                let a = (5.0 + 80.0 * k as f64 / 400.0).to_radians();
                let out = Vector3::new(a.cos(), a.sin(), 0.0);
                for up in [-1.0, 1.0] {
                    for past in [0.05, 0.2, 0.5] {
                        let p = Point3::from(out * (44.0 + past) + Vector3::z() * up * (4.0 + past));
                        let back = -(out + Vector3::z() * up).normalize();
                        let claimed = swept.distance(p);
                        let mut t = 0.0;
                        while t < claimed * 1.2 {
                            if swept.distance(p + back * t) <= 0.0 {
                                worst = worst.max(claimed - t);
                                break;
                            }
                            t += 0.002;
                        }
                    }
                }
            }
            assert!(worst < 1e-9, "{what}: beside a corner it claimed {worst} mm more room than there was");
        }
    }
}

// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! An airfoil: a wing profile from a few numbers.
//!
//! **It makes a profile, not a solid.** An airfoil is two curves from nose to tail, an upper and a
//! lower, and a straight line across the tail while the tail is open. They are ordinary curves in
//! the document that close an ordinary loop, so an extrude, a loft, a sweep, a wall and a
//! curvature comb read them as they read any profile and none of them knows what drew it.
//!
//! **A side record and not a field on the curves**, for the reason a sketch is one
//! ([`crate::Sketch`]): the curves store their points as any curve does, so a build that has never
//! heard of this record opens the file and draws the same shape. What the record adds is that the
//! shape stays live: change the chord or the pitch and the curves are worked out again, and what
//! is built on them follows.
//!
//! **The curves are derived, and this module says how.** [`Airfoil::values`] reads the numbers,
//! [`AirfoilValues::section`] works the section out in fractions of its chord,
//! [`AirfoilValues::drawn`] lays it on a frame, and [`write`] puts the result into the document's
//! curves. Nothing else may write those curves while the record stands.

mod naca;
mod points;
mod spline;

pub use naca::{Naca4, SPANS};
pub use points::{read_coordinates, Coordinates, Fitted, FEWEST_POINTS, WIDEST_TAIL};
pub use spline::Spline;

use crate::id::{CurveId, NodeId, ParamId};
use crate::{Curve, Document, Frame, Laid, ParamRef, JOINED_MM};
use nalgebra::Point3;
use serde::{Deserialize, Serialize};

/// A wing profile kept live: the numbers it is drawn from, and the curves it draws.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Airfoil {
    /// What gives the shape: a formula's numbers, or coordinates.
    pub shape: AirfoilShape,
    /// The chord, nose to tail, in millimetres.
    pub chord: ParamRef,
    /// The gap at the tail, in millimetres, measured square to the camber line. `None` is the
    /// section as published, or as its file has it; nought is sharp.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trailing: Option<ParamRef>,
    /// The point along the chord that sits on the frame and that the pitch turns about, in per
    /// cent of the chord from the nose.
    pub origin: ParamRef,
    /// The pitch, in degrees. Positive lifts the nose, reversed or not.
    pub pitch: ParamRef,
    /// Mirrored, so the nose points the other way along the frame's X.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub reverse: bool,
    /// Where it lies: the chord along the frame's X, up along its Y, the span along its Z.
    #[serde(default, skip_serializing_if = "Frame::is_default")]
    pub frame: Frame,
    /// The upper curve, nose to tail.
    pub upper: CurveId,
    /// The lower curve, nose to tail.
    pub lower: CurveId,
    /// The line across the tail. Its id is kept here always and the curve is in the document only
    /// while the gap is open, so closing the tail and opening it again brings back the same curve
    /// and not a new one.
    pub tail: CurveId,
    /// Set when the curves were found not to be the ones these numbers draw, which is what an
    /// edit made in a build that does not know this record leaves. While it is set the curves are
    /// left exactly as found.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub broken: Option<String>,
}

/// What gives an airfoil its shape.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AirfoilShape {
    /// A NACA four-digit section, from its formula.
    ///
    /// **Only the three numbers are stored, never the four digits**, so the code and the numbers
    /// cannot disagree: `2412` is a way of typing camber 2, camber at 40 and thickness 12.
    Naca4 {
        /// How far the middle line bends, in per cent of the chord. Nought is symmetric.
        camber: ParamRef,
        /// Where the bend is greatest, in per cent of the chord from the nose. Not read while the
        /// camber is nought.
        camber_at: ParamRef,
        /// The greatest thickness, in per cent of the chord.
        thickness: ParamRef,
    },
    /// A section from coordinates: a library section or a file.
    ///
    /// **The points are held here, and no path or link to where they came from**, so a document
    /// never changes because a library or a file did.
    Points {
        /// What the section is called: its file's title.
        name: String,
        /// The report a library section was taken from. `None` for a file of the person's own.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        source: Option<String>,
        /// The points as read, before any curve is fitted: one loop, from the tail over the top,
        /// round the nose and back along the bottom to the tail.
        points: Vec<[f64; 2]>,
        /// Half of the last digit the file printed its heights to: how far any one of them may be
        /// from where its author had it.
        half_digit: f64,
        /// The thickness, in per cent of the section as drawn: 100 leaves it alone.
        thickness: ParamRef,
    },
}

/// Why an airfoil's curves could not be worked out. Each reads as the line its row shows.
#[derive(thiserror::Error, Debug, Clone, PartialEq)]
pub enum AirfoilError {
    /// A number that has no value: a variable that did not work out, or one that varies through
    /// space, which a profile cannot follow.
    #[error("{0} has no value")]
    NoValue(&'static str),
    /// A number outside the range its field allows.
    #[error("{what} is {got}; it must be {range}")]
    OutOfRange {
        /// Which number, as its field is labelled.
        what: &'static str,
        /// What it reads.
        got: f64,
        /// The range it may have, in words.
        range: String,
    },
    /// The lower side turns through itself (the airfoil block spec §4.4).
    #[error(
        "This section folds through itself near the nose. Reduce the camber or thickness, or move \
         the camber back."
    )]
    Folds,
    /// A section from coordinates that no curve can be fitted to, and why.
    #[error("These coordinates draw no section: {0}")]
    Points(String),
}

/// An airfoil's numbers as they currently read, variables followed.
#[derive(Debug, Clone, PartialEq)]
pub struct AirfoilValues {
    /// The shape's own numbers.
    pub shape: ShapeValues,
    /// The chord, in millimetres.
    pub chord: f64,
    /// The gap at the tail in millimetres, or `None` for the section's own.
    pub trailing: Option<f64>,
    /// The origin, in per cent of the chord from the nose.
    pub origin: f64,
    /// The pitch, in degrees.
    pub pitch: f64,
    /// Whether it is mirrored.
    pub reverse: bool,
}

/// A shape's numbers as they currently read.
#[derive(Debug, Clone, PartialEq)]
pub enum ShapeValues {
    /// A four-digit section's three numbers, each in per cent of the chord.
    Naca4 {
        /// The camber.
        camber: f64,
        /// Where the camber is greatest.
        camber_at: f64,
        /// The thickness.
        thickness: f64,
    },
    /// A section from coordinates.
    Points {
        /// The points as read.
        points: Vec<[f64; 2]>,
        /// Half of the last digit their heights were printed to.
        half_digit: f64,
        /// The thickness, in per cent of the section as drawn.
        thickness: f64,
    },
}

/// The greatest camber a four-digit section may have, in per cent of the chord.
pub const CAMBER_MAX: f64 = 9.5;
/// The nearest the greatest camber may sit to the nose or the tail, in per cent of the chord.
pub const CAMBER_AT_MIN: f64 = 10.0;
/// The furthest back the greatest camber may sit, in per cent of the chord.
pub const CAMBER_AT_MAX: f64 = 90.0;
/// The greatest thickness a four-digit section may have, in per cent of the chord.
pub const THICKNESS_MAX: f64 = 40.0;

/// A section in fractions of its chord: nose at `x = 0`, tail at `x = 1`, up along `y`.
#[derive(Debug, Clone, PartialEq)]
pub struct AirfoilSection {
    /// The upper side, from nose to tail.
    pub upper: Spline,
    /// The lower side, from nose to tail.
    pub lower: Spline,
    /// The greatest thickness, as a fraction of the chord.
    pub thickness: f64,
}

impl AirfoilSection {
    /// The section's outline as points, `a_side` of them along each side: from the tail over the
    /// top, round the nose and back along the bottom. For a small drawing of it, which is all
    /// this is fine enough for.
    pub fn outline(&self, a_side: usize) -> Vec<[f64; 2]> {
        let along = |side: &Spline, back: bool| -> Vec<[f64; 2]> {
            let (start, end) = side.domain();
            (0..a_side)
                .map(|i| {
                    // Closer together toward the nose, where the outline turns.
                    let share = i as f64 / (a_side.max(2) - 1) as f64;
                    let share = if back { 1.0 - share } else { share };
                    side.point(start + (end - start) * share * share)
                })
                .collect()
        };
        let mut points = along(&self.upper, true);
        points.extend(along(&self.lower, false).into_iter().skip(1));
        points
    }

    /// The whole gap at the tail, as a fraction of the chord: how far apart the two sides end.
    pub fn tail_gap(&self) -> f64 {
        let (u, l) = (self.upper.points[self.upper.points.len() - 1], self.lower.points[self.lower.points.len() - 1]);
        (u[0] - l[0]).hypot(u[1] - l[1])
    }
}

/// An airfoil's curves as they should stand in the document: laid on its frame, in millimetres.
#[derive(Debug, Clone, PartialEq)]
pub struct Drawn {
    /// The upper curve's control points, nose to tail.
    pub upper: Vec<Point3<f64>>,
    /// The upper curve's knots.
    pub upper_knots: Vec<f64>,
    /// The lower curve's control points, nose to tail.
    pub lower: Vec<Point3<f64>>,
    /// The lower curve's knots.
    pub lower_knots: Vec<f64>,
    /// The line across the tail, from the upper curve's end to the lower's; `None` when the two
    /// ends meet, which leaves nothing to draw.
    pub tail: Option<[Point3<f64>; 2]>,
    /// The greatest thickness, in millimetres.
    pub thickness_mm: f64,
    /// The gap at the tail, in millimetres.
    pub gap_mm: f64,
}

impl AirfoilShape {
    /// A four-digit section from literal numbers.
    pub fn naca4(camber: f64, camber_at: f64, thickness: f64) -> Self {
        AirfoilShape::Naca4 {
            camber: ParamRef::Literal(camber),
            camber_at: ParamRef::Literal(camber_at),
            thickness: ParamRef::Literal(thickness),
        }
    }

    /// A section from a coordinate file as read ([`read_coordinates`]), drawn as it was given:
    /// thickness 100. It is called by the file's title, or `otherwise` where the file has none,
    /// which is the file's own name. `source` is the report a library section was taken from.
    pub fn from_coordinates(read: Coordinates, otherwise: &str, source: Option<String>) -> Self {
        AirfoilShape::Points {
            name: read.title.unwrap_or_else(|| otherwise.to_string()),
            source,
            points: read.points,
            half_digit: read.half_digit,
            thickness: ParamRef::Literal(100.0),
        }
    }

    /// Whether this is the same section as `other`, however thick either is drawn: the same
    /// coordinates under the same name, or the same three numbers. The thickness of a section
    /// from coordinates is a scale laid over it and not part of which section it is.
    pub fn same_section(&self, other: &Self) -> bool {
        match (self, other) {
            (
                AirfoilShape::Points { name, points, half_digit, source, .. },
                AirfoilShape::Points { name: n, points: p, half_digit: h, source: s, .. },
            ) => name == n && points == p && half_digit == h && source == s,
            (a @ AirfoilShape::Naca4 { .. }, b @ AirfoilShape::Naca4 { .. }) => a == b,
            _ => false,
        }
    }

    /// The three numbers four digits stand for: `2412` is camber 2, camber at 40 and thickness
    /// 12. Any digits will do, and fewer than four are read as if led by noughts, since a console
    /// reads `0012` as the number twelve. `None` for anything that is not one to four digits.
    pub fn from_digits(digits: &str) -> Option<Self> {
        let digits = digits.trim();
        if digits.is_empty() || digits.len() > 4 || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let code: u32 = digits.parse().ok()?;
        Some(Self::naca4((code / 1000) as f64, ((code / 100) % 10) as f64 * 10.0, (code % 100) as f64))
    }

    /// What the shape is called: `NACA 2412` while its three numbers are whole digits,
    /// `NACA-type 2.5 / 40 / 12` when they are not, and a section from coordinates by its own
    /// name. `resolve` reads a number a variable drives; one with no value is written `?`.
    pub fn name(&self, resolve: &dyn Fn(&ParamRef) -> Option<f64>) -> String {
        match self {
            AirfoilShape::Naca4 { camber, camber_at, thickness } => {
                let read = [resolve(camber), resolve(camber_at), resolve(thickness)];
                if let [Some(m), Some(p), Some(t)] = read {
                    let whole = |v: f64, most: f64| v >= 0.0 && v <= most && (v - v.round()).abs() < 1e-9;
                    // A symmetric section is written 00 whatever its second number holds, since
                    // nothing reads that number while there is no camber.
                    let tenth = if m == 0.0 { 0.0 } else { p / 10.0 };
                    if whole(m, 9.0) && whole(tenth, 9.0) && whole(t, 99.0) {
                        return format!("NACA {}{}{:02}", m.round() as u32, tenth.round() as u32, t.round() as u32);
                    }
                }
                let show = |v: Option<f64>| v.map_or_else(|| "?".to_string(), trimmed);
                format!("NACA-type {} / {} / {}", show(read[0]), show(read[1]), show(read[2]))
            }
            AirfoilShape::Points { name, .. } => name.clone(),
        }
    }

    /// The numbers this shape holds, so a variable that drives one is known to be read.
    fn params(&self) -> Vec<&ParamRef> {
        match self {
            AirfoilShape::Naca4 { camber, camber_at, thickness } => vec![camber, camber_at, thickness],
            AirfoilShape::Points { thickness, .. } => vec![thickness],
        }
    }

    /// The same, to be redirected.
    fn params_mut(&mut self) -> Vec<&mut ParamRef> {
        match self {
            AirfoilShape::Naca4 { camber, camber_at, thickness } => vec![camber, camber_at, thickness],
            AirfoilShape::Points { thickness, .. } => vec![thickness],
        }
    }
}

/// A number written without the noughts it does not need: `2.5`, `40`, `12`.
fn trimmed(value: f64) -> String {
    let text = format!("{value:.4}");
    text.trim_end_matches('0').trim_end_matches('.').to_string()
}

impl Airfoil {
    /// Every number the airfoil holds, its frame's included, so a variable that drives one is
    /// known to be read.
    pub fn params(&self) -> Vec<&ParamRef> {
        let mut all = self.shape.params();
        all.push(&self.chord);
        all.extend(self.trailing.as_ref());
        all.push(&self.origin);
        all.push(&self.pitch);
        all.extend(self.frame.params());
        all
    }

    /// The three curves it draws: upper, lower and the tail's line, in that order.
    pub fn curves(&self) -> [CurveId; 3] {
        [self.upper, self.lower, self.tail]
    }

    /// Whether `curve` is one of the three it draws.
    pub fn owns(&self, curve: CurveId) -> bool {
        self.curves().contains(&curve)
    }

    /// Whether the airfoil stands in `doc`: both of its sides are among the curves. One whose
    /// sides have gone is a record waiting for an undo to bring them back, and draws nothing.
    pub fn stands_in(&self, doc: &Document) -> bool {
        doc.curves.contains_key(&self.upper) && doc.curves.contains_key(&self.lower)
    }

    /// The blocks its frame reads.
    pub fn nodes(&self) -> impl Iterator<Item = NodeId> {
        self.frame.nodes()
    }

    /// The curve its frame is taken from, if it is taken from one.
    pub fn frame_curve(&self) -> Option<CurveId> {
        self.frame.curve_source()
    }

    /// The same airfoil for a copy of its curves: every id it names redirected, as a paste, a
    /// duplicate and an extension insert each need. A redirect answers `None` for an id it has no
    /// copy of, and so does this, since a copy that still named the original would move it.
    ///
    /// `curve` redirects the three curves it draws and the one its frame may read; `node` the
    /// blocks its frame reads; `param` the variables that drive its numbers.
    pub fn redirected(
        &self,
        curve: &dyn Fn(CurveId) -> Option<CurveId>,
        node: &dyn Fn(NodeId) -> Option<NodeId>,
        param: &dyn Fn(ParamId) -> Option<ParamId>,
    ) -> Option<Airfoil> {
        let mut copy = self.clone();
        copy.upper = curve(self.upper)?;
        copy.lower = curve(self.lower)?;
        copy.tail = curve(self.tail)?;
        if let Some(read) = copy.frame.curve_source_mut() {
            *read = curve(*read)?;
        }
        for read in copy.frame.nodes_mut() {
            *read = node(*read)?;
        }
        let mut numbers = copy.shape.params_mut();
        numbers.push(&mut copy.chord);
        numbers.extend(copy.trailing.as_mut());
        numbers.push(&mut copy.origin);
        numbers.push(&mut copy.pitch);
        numbers.extend(copy.frame.params_mut());
        for number in numbers {
            match number {
                ParamRef::Named(id) => *id = param(*id)?,
                ParamRef::Field(id) => *id = node(*id)?,
                ParamRef::Literal(_) => {}
            }
        }
        Some(copy)
    }

    /// The numbers as they currently read. `resolve` follows a variable; a number it cannot read
    /// is the error, named as its field is labelled.
    pub fn values(&self, resolve: &dyn Fn(&ParamRef) -> Option<f64>) -> Result<AirfoilValues, AirfoilError> {
        let read = |number: &ParamRef, what: &'static str| {
            resolve(number).filter(|v| v.is_finite()).ok_or(AirfoilError::NoValue(what))
        };
        let shape = match &self.shape {
            AirfoilShape::Naca4 { camber, camber_at, thickness } => ShapeValues::Naca4 {
                camber: read(camber, "Camber")?,
                camber_at: read(camber_at, "Camber at")?,
                thickness: read(thickness, "Thickness")?,
            },
            AirfoilShape::Points { points, half_digit, thickness, .. } => ShapeValues::Points {
                points: points.clone(),
                half_digit: *half_digit,
                thickness: read(thickness, "Thickness")?,
            },
        };
        Ok(AirfoilValues {
            shape,
            chord: read(&self.chord, "Chord")?,
            trailing: self.trailing.as_ref().map(|t| read(t, "Trailing edge")).transpose()?,
            origin: read(&self.origin, "Origin")?,
            pitch: read(&self.pitch, "Pitch")?,
            reverse: self.reverse,
        })
    }
}

/// A number held to its range, or the error that names the range.
fn within(what: &'static str, got: f64, ok: bool, range: impl Into<String>) -> Result<(), AirfoilError> {
    if ok { Ok(()) } else { Err(AirfoilError::OutOfRange { what, got, range: range.into() }) }
}

impl AirfoilValues {
    /// The section these numbers draw, in fractions of the chord, or why they draw none.
    ///
    /// **Refused before any curve is made**: a number outside its range, and a section that folds
    /// through itself. A refusal leaves whatever curves the document has where they are.
    pub fn section(&self) -> Result<AirfoilSection, AirfoilError> {
        within("Chord", self.chord, self.chord > 0.0, "above 0 mm")?;
        if let Some(trailing) = self.trailing {
            within("Trailing edge", trailing, trailing >= 0.0, "0 mm or more")?;
        }
        match &self.shape {
            ShapeValues::Naca4 { camber, camber_at, thickness } => {
                within("Thickness", *thickness, *thickness > 0.0 && *thickness <= THICKNESS_MAX, format!("above 0 and at most {THICKNESS_MAX} %"))?;
                within("Camber", *camber, (0.0..=CAMBER_MAX).contains(camber), format!("0 to {CAMBER_MAX} %"))?;
                if *camber > 0.0 {
                    within(
                        "Camber at",
                        *camber_at,
                        (CAMBER_AT_MIN..=CAMBER_AT_MAX).contains(camber_at),
                        format!("{CAMBER_AT_MIN} to {CAMBER_AT_MAX} %"),
                    )?;
                }
                let published = Naca4 { m: camber / 100.0, p: camber_at / 100.0, t: thickness / 100.0, gap: None };
                // The tail may open as far as the section is thick and no further: past that it
                // is no longer a tail but the thickest place.
                let thickest = published.greatest_thickness();
                if let Some(trailing) = self.trailing {
                    let most = thickest * self.chord;
                    within("Trailing edge", trailing, trailing <= most, format!("0 to {} mm, the section's greatest thickness", trimmed(most)))?;
                }
                let naca = Naca4 { gap: self.trailing.map(|mm| mm / self.chord), ..published };
                if naca.fold() >= 1.0 {
                    return Err(AirfoilError::Folds);
                }
                let thickness = if self.trailing.is_some() { naca.greatest_thickness() } else { thickest };
                Ok(AirfoilSection { upper: naca.side(true), lower: naca.side(false), thickness })
            }
            ShapeValues::Points { points, half_digit, thickness } => {
                // A scale and not a share of the chord, so it has no greatest value: 100 is the
                // section as it was drawn.
                within("Thickness", *thickness, *thickness > 0.0, "above 0 %")?;
                let fitted = Fitted::of(points, *half_digit).map_err(AirfoilError::Points)?;
                let scale = thickness / 100.0;
                if let Some(trailing) = self.trailing {
                    let most = fitted.thickest() * scale * self.chord;
                    within("Trailing edge", trailing, trailing <= most, format!("0 to {} mm, the section's greatest thickness", trimmed(most)))?;
                }
                let gap = self.trailing.map(|mm| mm / self.chord);
                let (upper, lower, thickness) = fitted.sides(scale, gap).map_err(AirfoilError::Points)?;
                Ok(AirfoilSection { upper, lower, thickness })
            }
        }
    }

    /// Where a point of the section lies across the frame, in millimetres.
    ///
    /// **The order is the specification's**: scaled by the chord, reversed, turned by the pitch
    /// about the origin point, then laid in the frame. The pitch comes after the reverse so that
    /// positive lifts the nose either way: unreversed the nose is toward the frame's −X and
    /// lifting it is a turn clockwise, reversed it is toward +X and the same lift is a turn the
    /// other way.
    fn across(&self, point: [f64; 2]) -> [f64; 2] {
        let mut x = (point[0] - self.origin / 100.0) * self.chord;
        let y = point[1] * self.chord;
        if self.reverse {
            x = -x;
        }
        let turn = if self.reverse { self.pitch } else { -self.pitch }.to_radians();
        let (sin, cos) = turn.sin_cos();
        [x * cos - y * sin, x * sin + y * cos]
    }

    /// The curves these numbers draw on `frame`, or why they draw none.
    ///
    /// The frame's X carries the chord, its Y is up, and its Z, their cross, is the span.
    pub fn drawn(&self, frame: &Laid) -> Result<Drawn, AirfoilError> {
        let section = self.section()?;
        let lay = |side: &Spline| side.points.iter().map(|p| frame.lay(self.across(*p))).collect::<Vec<_>>();
        let (upper, lower) = (lay(&section.upper), lay(&section.lower));
        let gap_mm = section.tail_gap() * self.chord;
        let tail = (gap_mm > JOINED_MM).then(|| [upper[upper.len() - 1], lower[lower.len() - 1]]);
        Ok(Drawn {
            upper,
            upper_knots: section.upper.knots,
            lower,
            lower_knots: section.lower.knots,
            tail,
            thickness_mm: section.thickness * self.chord,
            gap_mm,
        })
    }
}

/// A side's curve under `id` and `name`: a cubic with every weight 1.
fn side_curve(id: CurveId, name: &str, points: &[Point3<f64>], knots: &[f64]) -> Curve {
    Curve::new(id, name, spline::DEGREE, points.to_vec(), vec![1.0; points.len()], knots.to_vec(), false)
        .expect("a side has two more control points than sites and four more knots than control points")
}

/// Whether two curves are the same curve to the arithmetic: the same structure, and every control
/// point within a billionth of a millimetre.
///
/// **Not bit for bit, because a file does not keep the last bit.** A number read back from a
/// saved document can differ from the one written in its last place, so a curve worked out again
/// after an open is never exactly the one stored. Writing it anyway would change every airfoil of
/// every document on every open, and say that something had moved when nothing had.
fn same_curve(a: &Curve, b: &Curve) -> bool {
    a.degree() == b.degree()
        && a.name == b.name
        && a.is_closed() == b.is_closed()
        && a.control_points().len() == b.control_points().len()
        && a.control_points().iter().zip(b.control_points()).all(|(p, q)| (p - q).norm() <= 1e-9)
        && a.weights() == b.weights()
        && a.knots().len() == b.knots().len()
        && a.knots().iter().zip(b.knots()).all(|(k, l)| (k - l).abs() <= 1e-12)
}

/// The tail's line under `id` and `name`.
fn tail_curve(id: CurveId, name: &str, ends: [Point3<f64>; 2]) -> Curve {
    Curve::polyline(id, name, ends.to_vec(), false).expect("two points make a line")
}

/// The three curves of a new airfoil, to be put into a document beside its record: the upper, the
/// lower, and the tail's line when the tail is open. Named `name` with ` upper`, ` lower` and
/// ` tail` after it.
pub fn curves_of(airfoil: &Airfoil, drawn: &Drawn, names: [&str; 3]) -> Vec<Curve> {
    let mut curves = vec![
        side_curve(airfoil.upper, names[0], &drawn.upper, &drawn.upper_knots),
        side_curve(airfoil.lower, names[1], &drawn.lower, &drawn.lower_knots),
    ];
    curves.extend(drawn.tail.map(|ends| tail_curve(airfoil.tail, names[2], ends)));
    curves
}

/// Writes an airfoil's curves into the document as `drawn` has them, and answers whether anything
/// changed.
///
/// **The one place the curves of a standing airfoil are written.** A side is replaced whole, under
/// its own id and name, since its knots move with where the camber is greatest; its number of
/// control points never changes, so nothing that reads it sees a different structure. The tail's
/// line is put in when the gap opens and taken out when it closes, under the id the record keeps
/// for it. `tail_name` is asked for a name only when the line has to be made.
///
/// Nothing is written for an airfoil that does not stand in the document or that is marked
/// broken: the first has no curves to write and the second's are someone's edit.
pub fn write(doc: &mut Document, airfoil: &Airfoil, drawn: &Drawn, tail_name: &dyn Fn(&Document) -> String) -> bool {
    if !airfoil.stands_in(doc) || airfoil.broken.is_some() {
        return false;
    }
    let mut changed = false;
    for (id, points, knots) in
        [(airfoil.upper, &drawn.upper, &drawn.upper_knots), (airfoil.lower, &drawn.lower, &drawn.lower_knots)]
    {
        let was = &doc.curves[&id];
        let now = side_curve(id, &was.name, points, knots);
        if !same_curve(was, &now) {
            doc.curves.insert(id, now);
            changed = true;
        }
    }
    match (drawn.tail, doc.curves.get(&airfoil.tail).map(|c| c.name.clone())) {
        (Some(ends), Some(name)) => {
            let now = tail_curve(airfoil.tail, &name, ends);
            if !same_curve(&doc.curves[&airfoil.tail], &now) {
                doc.curves.insert(airfoil.tail, now);
                changed = true;
            }
        }
        (Some(ends), None) => {
            let name = tail_name(doc);
            doc.curves.insert(airfoil.tail, tail_curve(airfoil.tail, &name, ends));
            changed = true;
        }
        (None, Some(_)) => {
            doc.curves.remove(&airfoil.tail);
            changed = true;
        }
        (None, None) => {}
    }
    changed
}

/// What is wrong with an airfoil's curves as the document holds them, against `drawn`: `None` when
/// they are the curves its numbers draw, to within [`JOINED_MM`].
///
/// **Checked on open, and never mended there.** A build that does not know this record lets its
/// curves be edited like any others, so a file that has been through one may hold curves the
/// numbers no longer draw. Writing them again would silently undo that edit; saying so and
/// offering to rebuild leaves the choice with the person.
pub fn check(doc: &Document, airfoil: &Airfoil, drawn: &Drawn) -> Option<String> {
    for (id, points, knots) in
        [(airfoil.upper, &drawn.upper, &drawn.upper_knots), (airfoil.lower, &drawn.lower, &drawn.lower_knots)]
    {
        let curve = doc.curves.get(&id)?;
        if curve.degree() != spline::DEGREE || curve.control_points().len() != points.len() || curve.is_rational() {
            return Some(format!("{} is no longer the curve the airfoil draws", curve.name));
        }
        if curve.knots().iter().zip(knots).any(|(a, b)| (a - b).abs() > 1e-9) {
            return Some(format!("{} is no longer the curve the airfoil draws", curve.name));
        }
        for (index, (stored, wanted)) in curve.control_points().iter().zip(points).enumerate() {
            let off = (stored - wanted).norm();
            if off > JOINED_MM {
                return Some(format!("point {index} of {} is {off:.3} mm from where the airfoil draws it", curve.name));
            }
        }
    }
    match (drawn.tail, doc.curves.get(&airfoil.tail)) {
        (Some(ends), Some(curve)) => {
            let stored = curve.control_points();
            if stored.len() != 2 || (stored[0] - ends[0]).norm() > JOINED_MM || (stored[1] - ends[1]).norm() > JOINED_MM {
                return Some(format!("{} is not the line across the tail", curve.name));
            }
        }
        (Some(_), None) => return Some("the line across the tail is missing".to_string()),
        (None, Some(curve)) => return Some(format!("{} crosses a tail that is closed", curve.name)),
        (None, None) => {}
    }
    None
}

impl Document {
    /// The airfoil that draws `curve`, if one that stands in the document does.
    pub fn airfoil_of(&self, curve: CurveId) -> Option<(crate::id::AirfoilId, &Airfoil)> {
        self.airfoils.iter().find(|(_, a)| a.owns(curve) && a.stands_in(self)).map(|(id, a)| (*id, a))
    }

    /// The name a person gave an airfoil's row, kept under whichever of its curves keys the row.
    pub fn airfoil_given_name(&self, airfoil: &Airfoil) -> Option<&str> {
        airfoil.curves().iter().find_map(|curve| self.profile_names.get(curve).map(String::as_str))
    }

    /// When an airfoil was made, as the list orders rows: by its upper curve's stamp, then its id.
    fn airfoil_made(&self, airfoil: &Airfoil) -> (u64, u64) {
        (self.curves_created.get(&airfoil.upper).copied().unwrap_or(0), airfoil.upper.raw())
    }

    /// What an airfoil's row is called: the name given to it, or its shape's.
    ///
    /// **Two of one shape are told apart by a number**, in the order they were made, so a line
    /// that says `block='NACA 2412 2'` names one airfoil. The number is not stored: it is the
    /// place among the unnamed airfoils of that shape, as `Profile N` is a plain loop's place in
    /// the list.
    pub fn airfoil_label(&self, id: crate::id::AirfoilId) -> Option<String> {
        let airfoil = self.airfoils.get(&id)?;
        if let Some(name) = self.airfoil_given_name(airfoil) {
            return Some(name.to_string());
        }
        let shape_of = |a: &Airfoil| a.shape.name(&|r| self.resolve(r));
        let shape = shape_of(airfoil);
        let earlier = self
            .airfoils
            .values()
            .filter(|other| other.stands_in(self) && self.airfoil_given_name(other).is_none())
            .filter(|other| self.airfoil_made(other) < self.airfoil_made(airfoil) && shape_of(other) == shape)
            .count();
        Some(if earlier == 0 { shape } else { format!("{shape} {}", earlier + 1) })
    }

    /// The airfoil whose row is called `name`, case aside. The earliest made wins a tie.
    pub fn airfoil_named(&self, name: &str) -> Option<crate::id::AirfoilId> {
        let wanted = name.trim();
        let mut standing: Vec<(crate::id::AirfoilId, &Airfoil)> =
            self.airfoils.iter().filter(|(_, a)| a.stands_in(self)).map(|(id, a)| (*id, a)).collect();
        standing.sort_by_key(|(_, a)| self.airfoil_made(a));
        standing
            .into_iter()
            .map(|(id, _)| id)
            .find(|id| self.airfoil_label(*id).is_some_and(|label| label.eq_ignore_ascii_case(wanted)))
    }
}

#[cfg(test)]
mod tests;

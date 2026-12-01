// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! What a loft and a sweep are built from, read off the graph: sections, law, frame and stretch.

use super::{CompileError, rotation_from_z, spine_start, sweep_outline_section, wall_in_plane};
use fieldform_scene::Document;
use nalgebra::{Point3, Vector3};

/// Whether a wall carried under `law` may answer from a grid.
///
/// **A grid holds one wall, and a law makes a different one at every station.** A profile's
/// bake survives a law: a scale reads it as `s · d(q/s)` and a draft as a contour of it, which
/// are the same grid asked differently. A wall's does not, because a wall is *not* a function
/// of its curve's distance alone -- an open chain's mitres and end faces are built for one
/// thickness on one curve, and a loop's band is a fold whose middle the draft moves, where a
/// grid of the folded wall has nothing left to fold. So a wall under a law is walked, on both
/// sides: the shader's `wall_sweep_law_on` reads the loop's own distance and folds it itself,
/// and would read a wall's grid as a curve's if one were there.
///
/// One rule, asked by the compile and by `outline_wall_baked`, so the field and the polylines
/// the shader walks cannot disagree about whether there is a grid.
pub fn wall_bakes_under(law: &fieldform_scene::SweepLaw) -> bool {
    law.is_plain()
}

/// The law a sweep's section follows, with its numbers asked of the document: the kernel's
/// [`crate::SectionLaw`] from the block's [`fieldform_scene::SweepLaw`]. Degrees become
/// radians and a draft its tangent here, percentages of the path become fractions, and a
/// number that cannot be resolved is refused as any other is. What the law then refuses -- a
/// scale of nought, a draft that closes the section, a twist on a parallel section, an empty
/// window -- it refuses by name when the leaf is built.
pub fn sweep_law(
    document: &Document,
    law: &fieldform_scene::SweepLaw,
) -> Result<crate::SectionLaw, CompileError> {
    let resolve = |r: &fieldform_scene::ParamRef| {
        document.resolve(r).ok_or(CompileError::UnresolvedRadius)
    };
    let taper = match &law.taper {
        fieldform_scene::Taper::None => crate::Taper::None,
        fieldform_scene::Taper::Scale(v) => crate::Taper::Scale { end: resolve(v)? },
        fieldform_scene::Taper::Draft(v) => {
            crate::Taper::Draft { tangent: resolve(v)?.to_radians().tan() }
        }
    };
    Ok(crate::SectionLaw {
        taper,
        corners: law.corners,
        twist: resolve(&law.twist)?.to_radians(),
        shape: law.shape,
        window: (resolve(&law.extent[0])? / 100.0, resolve(&law.extent[1])? / 100.0),
        // The section's, set by whoever reads the section too (`SweepSection::law`).
        mitre: 1.0,
    })
}

/// What a loft is built from, read once from the graph: each section's world polyline in the
/// order the block lists them, the centerline's polyline — named or derived — and the direction
/// the first section's own `+u` axis points, which seeds the frame as a sweep's profile does.
#[derive(Clone, Debug, PartialEq)]
pub struct LoftParts {
    /// Each section's polyline in world millimetres, in the order the block lists them.
    pub sections: Vec<Vec<Point3<f64>>>,
    /// The centerline's polyline in world millimetres, named or derived.
    pub spine: Vec<Point3<f64>>,
    /// Which of the centerline's points are its curve's own corners, in step with `spine`: the
    /// loft reads its sections from a cubic through the others ([`crate::Spine::is_corner`]). A
    /// derived centerline is a cubic and has none.
    pub spine_corners: Vec<bool>,
    /// The first section's own `+u` axis, a unit vector in world space, which seeds the frame;
    /// `+X` where that section has no plane.
    pub seed: Vector3<f64>,
    /// Whether the centerline was built from the sections rather than named. The panel draws
    /// a derived one dashed and offers to make it a real curve (the loft spec §3).
    pub derived: bool,
    /// For a thin loft, each section's band and what kind of curve they all are; `None` for a
    /// solid loft.
    pub wall: Option<LoftWall>,
    /// How the loft leans, where its sections lie in parallel planes along a straight path that
    /// is not square to them: each is then held in its own plane ([`crate::Lean`]). The sections
    /// and the path above are where they were drawn either way; the build slides them back.
    pub lean: Option<crate::Lean>,
}

/// A thin loft's sections, read: where each one's material lies across its curve, and whether
/// the curves are loops or open chains. See [`crate::LoftWallKind`].
#[derive(Clone, Debug, PartialEq)]
pub struct LoftWall {
    /// Each section's band, in the order the block lists them: the two offsets across its curve,
    /// in millimetres, that its material lies between. Positive is outward from a loop and to
    /// the left of an open chain, whose band is always centred.
    pub bands: Vec<(f64, f64)>,
    /// Whether the sections are closed loops or open chains, and how an open chain is ended.
    pub kind: crate::LoftWallKind,
}

impl LoftWall {
    /// How far past its curve a band puts material at most: outward round a loop, either way
    /// along an open chain. What the extent grows by.
    pub fn outer(&self) -> f64 {
        let open = matches!(self.kind, crate::LoftWallKind::Open { .. });
        self.bands
            .iter()
            .map(|(lo, hi)| if open { lo.abs().max(hi.abs()) } else { hi.max(0.0) })
            .fold(0.0, f64::max)
    }
}

/// Whether the sections of one loft agree on what they are, and the reason by name if not: all
/// closed profiles, or all walls; and walls all round loops or all along open chains, an open
/// chain's centred and ended alike. `closes` says whether section `i`'s chain closes.
fn sections_agree(
    sections: &[fieldform_scene::Outline],
    closes: &dyn Fn(usize) -> bool,
) -> Result<(), CompileError> {
    use fieldform_scene::{Outline, WallSide};
    let Some(first) = sections.first() else { return Ok(()) };
    for (i, section) in sections.iter().enumerate() {
        if section.is_wall() != first.is_wall() {
            return Err(CompileError::MixedLoftSections(i));
        }
        if let Outline::Wall { side, ends, .. } = section {
            if closes(i) != closes(0) {
                return Err(CompileError::MixedLoftChains(i));
            }
            if !closes(i) {
                if *side != WallSide::Centre {
                    return Err(CompileError::OneSidedOpenLoftWall(i));
                }
                if let Outline::Wall { ends: first_ends, .. } = first
                    && first_ends != ends
                {
                    return Err(CompileError::LoftWallEnds(i));
                }
            }
        }
    }
    Ok(())
}

/// **One reading for the compile, the extent, the divisor and the shader**, so the four cannot
/// lay the same loft in different places — the reason `sweep_outline_section` exists for a
/// sweep.
///
/// Each section is walked as a profile is, with the centerline left out of the walk: a path
/// drawn through its sections touches them, and a walk that did not know to skip it would
/// wander off down it. A wall is refused by name, a missing curve by name.
pub fn loft_parts(
    document: &Document,
    sections: &[fieldform_scene::Outline],
    spine: Option<fieldform_scene::CurveId>,
    turn_degrees: f64,
    tolerance_mm: f64,
) -> Result<LoftParts, CompileError> {
    // **Walked once per change, not once per reader.** A rebuild asks for a loft's parts from
    // the step budget, from codegen, from the viewport's supplier, from the extent and from the
    // panel, and the walk -- tessellating each section's curves at a degree of turn and
    // deriving the centerline -- was the whole of the build's cost: 48 ms on the owner's three
    // sections, five times a rebuild, every frame of a drag (`document_cost.rs`). The key is
    // the curves themselves, found by the ends-only walk and compared whole: a curve dragged is
    // a different key, and nothing else about the document reaches the walk.
    static WALKED: std::sync::Mutex<Vec<(LoftWalkKey, LoftParts)>> = std::sync::Mutex::new(Vec::new());
    let mut members: Vec<Vec<fieldform_scene::Curve>> = Vec::with_capacity(sections.len());
    let mut closes: Vec<bool> = Vec::with_capacity(sections.len());
    let mut walls: Vec<Option<(f64, fieldform_scene::WallSide, fieldform_scene::WallEnds)>> =
        Vec::with_capacity(sections.len());
    for section in sections {
        let seed = &section.curve().ok_or(CompileError::EmptySection)?;
        let ids = match section {
            fieldform_scene::Outline::Closed { .. } => {
                closes.push(true);
                walls.push(None);
                crate::loop_from(document, *seed, spine)
                    .map_err(|e| CompileError::BadLoop(*seed, e))?
            }
            fieldform_scene::Outline::Wall { thickness, side, ends, .. } => {
                let chain = crate::profile::chain_from(document, *seed, spine)
                    .map_err(|e| CompileError::BadLoop(*seed, e))?;
                closes.push(chain.closed);
                let thickness = document.resolve(thickness).ok_or(CompileError::UnresolvedRadius)?;
                if !(thickness > 0.0) {
                    return Err(CompileError::BadWall(*seed, crate::WallError::NoThickness(thickness)));
                }
                walls.push(Some((thickness, *side, *ends)));
                chain.curves
            }
        };
        members.push(ids.iter().filter_map(|id| document.curves.get(id).cloned()).collect());
    }
    sections_agree(sections, &|i| closes[i])?;
    let key = LoftWalkKey {
        walls,
        members,
        spine: spine.and_then(|id| document.curves.get(&id).cloned()),
        turn_degrees,
        tolerance_mm,
    };
    if let Ok(kept) = WALKED.lock()
        && let Some((_, parts)) = kept.iter().find(|(k, _)| *k == key)
    {
        return Ok(parts.clone());
    }
    let mut walked = Vec::with_capacity(sections.len());
    let mut bands: Vec<(f64, f64)> = Vec::new();
    for section in sections {
        match section {
            fieldform_scene::Outline::Closed { profile } => {
                let profile = &profile.source().ok_or(CompileError::EmptySection)?;
                let points = crate::profile_loop_turning(document, *profile, turn_degrees, spine)
                    .map_err(|e| CompileError::BadLoop(*profile, e))?
                    .points;
                walked.push(points);
            }
            // **A wall section is laid as a thin extrude lays its own**, in its own plane, and
            // its band asked of the wall built there: which of left and right is a loop's inside
            // is its winding in that plane, and only the wall knows it. An open chain's band is
            // centred, so it is half the thickness either way.
            fieldform_scene::Outline::Wall { curve, thickness, side, ends } => {
                let curve = &curve.source().ok_or(CompileError::EmptySection)?;
                let thickness = document.resolve(thickness).ok_or(CompileError::UnresolvedRadius)?;
                let laid = super::sections::section_in_its_plane(document, section, spine, None, turn_degrees)?;
                bands.push(if laid.closed {
                    wall_in_plane(&laid, *curve, thickness, *side, *ends, f64::INFINITY)?.band()
                } else {
                    (-0.5 * thickness, 0.5 * thickness)
                });
                walked.push(laid.points);
            }
        }
    }
    let wall = match sections.first() {
        Some(fieldform_scene::Outline::Wall { ends, .. }) => Some(LoftWall {
            bands,
            kind: if closes[0] {
                crate::LoftWallKind::Loop
            } else {
                crate::LoftWallKind::Open { round: *ends == fieldform_scene::WallEnds::Round }
            },
        }),
        _ => None,
    };
    let (path, spine_corners, derived) = match spine {
        Some(id) => {
            let curve = document.curves.get(&id).ok_or(CompileError::MissingCurve(id))?;
            let walk = crate::Spine::of_curve(curve, tolerance_mm);
            let corners = (0..walk.points().len()).map(|i| walk.is_corner(i)).collect();
            (walk.points().to_vec(), corners, false)
        }
        // A cubic at 128 segments turns under a degree a joint for any loft a person draws, and
        // the loft reads its sections from the cubic through those joints besides, so its facets
        // are not what the solid shows.
        None => {
            let path = crate::derived_centerline(&walked, 128)
                .ok_or(CompileError::BadLoft(crate::LoftError::SpineHasNoLength))?;
            let corners = vec![false; path.len()];
            (path, corners, true)
        }
    };
    let seed = walked
        .first()
        .and_then(|first| crate::plane_of(first))
        .map(|(_, normal)| rotation_from_z(normal) * Vector3::x())
        .unwrap_or_else(Vector3::x);
    // Held in their own planes along a straight path: parallel sections slid, and two whose
    // planes turn, on the straight path derived for them, turned ([`crate::Lean::turned`]).
    //
    // A thin loft's band puts material past its curves, so a turned lean's region grows by it;
    // if the planes then cross inside it, the sections are read square to the straight path.
    let band = wall.as_ref().map_or(0.0, |wall| wall.outer());
    let lean = crate::Lean::of(&walked, &path)
        .or_else(|| if derived { crate::Lean::turned(&walked).and_then(|turned| turned.grown(band)) } else { None });
    let parts = LoftParts { sections: walked, spine: path, spine_corners, seed, derived, wall, lean };
    if let Ok(mut kept) = WALKED.lock() {
        kept.insert(0, (key, parts.clone()));
        kept.truncate(8);
    }
    Ok(parts)
}

/// Which of left and right is the inside of the loop `curve` closes, read as a loft reads its
/// section -- in its own plane, with the centerline left out of the walk -- or `None` where the
/// curve closes no loop. **Asked of the wall the loft would build**, so the panel's Inside is the
/// side the field puts material on; a probe wall whose numbers do not matter stands in.
pub fn loft_section_inside(
    document: &Document,
    curve: fieldform_scene::CurveId,
    spine: Option<fieldform_scene::CurveId>,
) -> Option<fieldform_scene::WallSide> {
    let probe = fieldform_scene::Outline::Wall {
        curve: curve.into(),
        thickness: fieldform_scene::ParamRef::Literal(1.0),
        side: fieldform_scene::WallSide::Left,
        ends: fieldform_scene::WallEnds::Square,
    };
    let laid = super::sections::section_in_its_plane(
        document,
        &probe,
        spine,
        None,
        crate::profile::PROFILE_TURN_DEGREES,
    )
    .ok()?;
    if !laid.closed {
        return None;
    }
    wall_in_plane(
        &laid,
        curve,
        1.0,
        fieldform_scene::WallSide::Left,
        fieldform_scene::WallEnds::Square,
        f64::INFINITY,
    )
    .ok()?
    .inside()
}

/// What a loft's walk depends on, and nothing else: the curves of each section's loop, the
/// centerline's curve if named, and the two numbers the walk is made at.
#[derive(Clone, Debug, PartialEq)]
struct LoftWalkKey {
    /// Each wall section's thickness, side and ends, which its band is read from.
    walls: Vec<Option<(f64, fieldform_scene::WallSide, fieldform_scene::WallEnds)>>,
    members: Vec<Vec<fieldform_scene::Curve>>,
    spine: Option<fieldform_scene::Curve>,
    turn_degrees: f64,
    tolerance_mm: f64,
}

/// What a loft's value is divided by, asked of the graph: the number the leaf computes for
/// itself, for the step budget and the shader's divisor before anything has compiled -- the
/// arrangement `sweep_stretch` has.
///
/// **At the default tolerance whatever the compile's own is**, for `sweep_stretch`'s reason: the
/// divisor is written by codegen, which has no tolerance to hand, and a bend's curvature does not
/// depend on how finely its legs are flattened to the precision anything here can see. One for a
/// loft that cannot be built, which the compile refuses by name.
pub fn loft_stretch(
    document: &Document,
    sections: &[fieldform_scene::Outline],
    spine: Option<fieldform_scene::CurveId>,
    smooth: fieldform_scene::LoftSmooth,
) -> f64 {
    loft_built(document, sections, spine, smooth).map(|lofted| lofted.stretch()).unwrap_or(1.0)
}

/// Why a loft cannot be built, or `None` for one that can: the compile's own refusal, asked of
/// the graph, for a reader that has only been told there is no loft ([`loft_built`]) and has to
/// say why. The shader generator is one, and what it said instead -- that the loft "cannot be
/// built from its sections and centerline" -- named none of the reasons this does.
pub fn loft_refusal(
    document: &Document,
    sections: &[fieldform_scene::Outline],
    spine: Option<fieldform_scene::CurveId>,
    smooth: fieldform_scene::LoftSmooth,
) -> Option<CompileError> {
    loft_parts(
        document,
        sections,
        spine,
        crate::profile::PROFILE_TURN_DEGREES,
        crate::DEFAULT_TOLERANCE_MM,
    )
    .and_then(|parts| build_loft(&parts, smooth))
    .err()
}

/// A loft built the one way every reader builds it: at the default tolerance, by angle.
///
/// **The single build behind the field, the shader's numbers and the shader's polylines**, so
/// that the three cannot disagree about where a section sits. `None` for a loft that cannot be
/// built, which the compile refuses by name.
pub fn loft_built(
    document: &Document,
    sections: &[fieldform_scene::Outline],
    spine: Option<fieldform_scene::CurveId>,
    smooth: fieldform_scene::LoftSmooth,
) -> Option<std::sync::Arc<crate::Lofted>> {
    loft_parts(
        document,
        sections,
        spine,
        crate::profile::PROFILE_TURN_DEGREES,
        crate::DEFAULT_TOLERANCE_MM,
    )
    .and_then(|parts| build_loft(&parts, smooth))
    .ok()
}

/// The loft itself, built from its parts -- **once, and shared by every reader of the same
/// parts.**
///
/// Building a loft samples every pair of neighbouring sections on a grid for its bound, 17 ms
/// for four sections (`examples/loft_bound_cost.rs`). A rebuild asks for the loft from the
/// step budget (`loft_stretch`), from codegen (its stations and divisor), from the viewport's
/// binding supplier and from the extent, and a section being dragged rebuilds every frame --
/// so without this a drag paid the build three or four times a frame against a draft frame's
/// 12.7 ms, found in review. The sweep's equivalents are plain walks and never needed it.
///
/// A short list rather than a map, compared whole rather than hashed: the parts *are* the
/// key, and comparing a few thousand coordinates is nothing beside the build. The last eight
/// are kept, most recent first, which covers a document's few lofts and the two smoothnesses.
pub(crate) fn build_loft(
    parts: &LoftParts,
    smooth: fieldform_scene::LoftSmooth,
) -> Result<std::sync::Arc<crate::Lofted>, CompileError> {
    static BUILT: std::sync::Mutex<
        Vec<(LoftParts, fieldform_scene::LoftSmooth, std::sync::Arc<crate::Lofted>)>,
    > = std::sync::Mutex::new(Vec::new());
    if let Ok(kept) = BUILT.lock()
        && let Some((_, _, built)) = kept.iter().find(|(p, s, _)| p == parts && *s == smooth)
    {
        return Ok(built.clone());
    }
    // **A leaning loft is built upright**: its sections and its path slid back, each in its
    // own plane, to where the path stands square to them ([`crate::Lean`]), and the loft that
    // makes told to read every point slid back the same way. The seed lies in the sections'
    // plane, which the slide leaves alone.
    //
    // A turned lean's region holds every section and the path, by construction.
    let slid = |points: &Vec<Point3<f64>>| -> Vec<Point3<f64>> {
        match &parts.lean {
            Some(lean) => points.iter().map(|p| lean.upright(*p)).collect(),
            None => points.clone(),
        }
    };
    let sections: Vec<Vec<Point3<f64>>> = parts.sections.iter().map(slid).collect();
    let upright = crate::Lofted::walled(
        &sections,
        crate::Spine::with_corners(slid(&parts.spine), parts.spine_corners.clone()),
        parts.seed,
        match smooth {
            fieldform_scene::LoftSmooth::G0 => crate::Smooth::Linear,
            fieldform_scene::LoftSmooth::G1 => crate::Smooth::Hermite,
        },
        parts.wall.as_ref().map(|w| (w.bands.as_slice(), w.kind)),
    )
    .map_err(CompileError::BadLoft)?;
    let built = std::sync::Arc::new(match parts.lean {
        Some(lean) => upright.leaning(lean),
        None => upright,
    });
    if let Ok(mut kept) = BUILT.lock() {
        kept.insert(0, (parts.clone(), smooth, built.clone()));
        kept.truncate(8);
    }
    Ok(built)
}

/// What a sweep's value is divided by to stay a lower bound: `√(1 + K²) / (1 - k_max * ρ_max)`,
/// the bend's own stretch times what the section law adds along the path.
///
/// The same number [`crate::Swept::under_law`] computes for itself, asked of the graph instead
/// of the compiled leaf, because the tracer buys its steps and the shader writes its divisor
/// before either has compiled anything. `1.0` for a sweep that cannot be built -- a missing
/// curve, an open profile, a fold, a law that closes its section -- since the compile refuses
/// those by name and there is nothing to buy steps for.
///
/// `held` because the number depends on it: a section held square that a law moves is landed on
/// its own plane and divided by what that landing owes the polyline, not by the bend read at
/// the joints ([`sweep_lands_on_its_section`]).
pub fn sweep_stretch(
    document: &Document,
    outline: &fieldform_scene::Outline,
    spine: fieldform_scene::CurveId,
    held: &fieldform_scene::Section,
    law: &fieldform_scene::SweepLaw,
) -> f64 {
    let Some(curve) = document.curves.get(&spine) else { return 1.0 };
    let Some(section) = sweep_section(document, outline, spine) else { return 1.0 };
    let lands = sweep_lands_on_its_section(document, held, law);
    let Ok(law) = sweep_law(document, law).map(|law| section.law(law)) else { return 1.0 };
    // **At the default tolerance whatever the compile's own is**, because the shader's divisor
    // is written by codegen, which has no tolerance to hand. A corner's curvature does not
    // depend on how finely its legs are flattened, and a smooth bend's converges as the square
    // of the chord angle -- at these tolerances the two figures differ in the fifth place,
    // which is below what `gpu_matches_cpu` can see.
    let path = crate::Spine::of_curve(curve, crate::DEFAULT_TOLERANCE_MM);
    let run = path.length() * (law.window.1 - law.window.0);
    let product = crate::max_curvature(path.points()) * law.reach_under(section.reach, run);
    if !(product < 1.0) {
        return 1.0;
    }
    let along_the_bend = law.stretch_along(section.reach, run) / (1.0 - product);
    // **A section landed on its own plane is divided by what that landing owes the polyline**
    // (`LandingBend`), as the leaf divides it: the bend read within each leg, the frame's lean
    // and its twist -- and by the divisor it always had where a leg's own bend is tighter than
    // the section reaches, as the leaf does there.
    if lands {
        let Some(frame) = crate::SpineFrame::along(&path, section.seed) else { return 1.0 };
        return crate::swept::LandingBend::of(path.points(), &frame)
            .stretch(law.rate_along(section.reach, run), law.reach_under(section.reach, run))
            .unwrap_or(along_the_bend);
    }
    // A section started flush, likewise by its own (`LandingBend::of_flush`), at its reach: the
    // leaf divides a point further out by more, and this is what the solid itself is divided by.
    // Where its planes close in inside that reach the compile refuses it by name, as it does a
    // fold, and there is nothing to buy steps for.
    if *held == fieldform_scene::Section::Skewed {
        return flush_bend(document, outline, spine, &path, section.seed)
            .and_then(|bend| bend.stretch_leaning(law.rate_along(section.reach, run), law.reach_under(section.reach, run)))
            .unwrap_or(1.0);
    }
    along_the_bend
}

/// What a flush section's landing owes `path`, the frame along it seeded by `seed`.
fn flush_bend(
    document: &Document,
    outline: &fieldform_scene::Outline,
    spine: fieldform_scene::CurveId,
    path: &crate::Spine,
    seed: Vector3<f64>,
) -> Option<crate::swept::LandingBend> {
    let frame = crate::SpineFrame::along(path, seed)?;
    let (u, v) = sweep_axes(document, outline, spine)?;
    let (ua, vb) = crate::swept::flush_in_the_frame(&frame, u, v);
    let planes = crate::swept::flush_planes(&frame, ua, vb);
    Some(crate::swept::LandingBend::of_flush(path.points(), &frame, &planes, ua, vb))
}

/// How fast the law moves a flush section along its path, where that section is divided where
/// each point is: `Some` for a section started flush whose divisor has room at its reach, on
/// the curve as the leaf flattens it. The shader works the divisor out for itself from this and
/// from its own walk (`sweep_frame`), as the leaf does from its own cut.
pub fn sweep_leaning_rate(
    document: &Document,
    outline: &fieldform_scene::Outline,
    spine: fieldform_scene::CurveId,
    held: &fieldform_scene::Section,
    law: &fieldform_scene::SweepLaw,
) -> Option<f64> {
    if *held != fieldform_scene::Section::Skewed {
        return None;
    }
    let curve = document.curves.get(&spine)?;
    let section = sweep_section(document, outline, spine)?;
    let law = section.law(sweep_law(document, law).ok()?);
    let path = crate::Spine::of_curve(curve, crate::DEFAULT_TOLERANCE_MM);
    let run = path.length() * (law.window.1 - law.window.0);
    let rate = law.rate_along(section.reach, run);
    flush_bend(document, outline, spine, &path, section.seed)?
        .stretch_leaning(rate, law.reach_under(section.reach, run))
        .map(|_| rate)
}

/// How far a swept section reaches from the point that carries it, at its largest under the
/// law: what the leaf measures the bend against. Nought for a sweep that cannot be read.
pub fn sweep_reach(
    document: &Document,
    outline: &fieldform_scene::Outline,
    spine: fieldform_scene::CurveId,
    law: &fieldform_scene::SweepLaw,
) -> f64 {
    let read = || {
        let curve = document.curves.get(&spine)?;
        let section = sweep_section(document, outline, spine)?;
        let law = section.law(sweep_law(document, law).ok()?);
        let run = crate::Spine::of_curve(curve, crate::DEFAULT_TOLERANCE_MM).length() * (law.window.1 - law.window.0);
        Some(law.reach_under(section.reach, run))
    };
    read().unwrap_or(0.0)
}

/// Whether a sweep reads a point in the section whose plane passes through it, in closed form
/// on the path's own legs: a section held square that a law moves or a window cuts. The leaf's
/// own rule, asked of the graph, because the shader has to make the same landing and divide by
/// the same number and learns both from here.
///
/// A section held parallel lands on its own plane too, by its height, and the shader knows
/// that from how the section is held; this is the one landing that depends on the law's
/// numbers, which a drag can bring to rest.
pub fn sweep_lands_on_its_section(
    document: &Document,
    held: &fieldform_scene::Section,
    law: &fieldform_scene::SweepLaw,
) -> bool {
    *held == fieldform_scene::Section::Square && sweep_law(document, law).is_ok_and(|law| !law.is_plain())
}

/// Where a sweep's section reads as it is: the section's reach and the spine's tube, asked of
/// the graph -- what [`crate::Swept`] works out for itself, for the shader's slots before
/// anything has compiled (the sweep spec §4).
///
/// `None` wherever the whole reading is still divided by [`sweep_stretch`]: a section held at
/// an angle, a law that moves the section along the way, a tube no wider than the section
/// reaches, or a sweep that cannot be built. Decided on the law's *numbers*, as the leaf
/// decides it, so a law driven back to rest reads as the plain sweep on both sides; the
/// shader's law path takes the tube for that reason. At the default tolerance whatever the
/// compile's own, for [`sweep_stretch`]'s reason.
///
/// **The reach is the section's own**, not the solid's, and the tube is the curve's. How far
/// the solid reaches past the section is the frame's lean, and where a segment's own region
/// closes narrows the tube, and both belong to the polyline the shader walks rather than to
/// this one -- a draft walks at two degrees a joint, and the lean is half that; the glyph's
/// tight path flattened to 0.01 mm closes a short segment over at 386, and walked at one degree
/// at 482. So the shader is handed both with the frame ([`sweep_frame`]), lengthens the reach
/// and narrows the tube there, and decides the tube again against them.
pub fn sweep_tube(
    document: &Document,
    outline: &fieldform_scene::Outline,
    spine: fieldform_scene::CurveId,
    section: &fieldform_scene::Section,
    law: &fieldform_scene::SweepLaw,
) -> Option<(f64, f64)> {
    in_tube(document, outline, spine, section, law).map(|(reach, tube, _)| (reach, tube))
}

/// The tube a sweep's reading is held to where its section is *not* read as it is -- held at an
/// angle, or moved by a law -- as the solid's reach under the law and the spine's tube, asked of
/// the graph for the shader's slots, which go up with the tube negated so one slot says which
/// reading it holds (`sweep_held_to_tube`). `None` where [`sweep_tube`] answers, where the tube
/// is no wider than the solid reaches, and for a sweep that cannot be built.
///
/// **Why the tube holds a divided reading too**, the argument the sweep's design notes make for
/// the reading in the tube: within it every point has one nearest place, and the divided reading
/// rises no faster than one a millimetre wherever that is so -- the stretch is what makes it --
/// so a reading whose straight way to the surface stays inside is no more than the distance, and
/// one whose way leaves is answered by the tube: the surface is at least `tube − ρ` away, and at
/// least `ρ − reach`. The reach is the solid's: a held section's points are no further from the
/// spine than the section reaches under the law, over the cosine of the frame's lean off the
/// segment the point is nearest, as a square section's are, which the shader applies with the
/// frame. At the default tolerance whatever the compile's own, for [`sweep_stretch`]'s reason.
pub fn sweep_cap_tube(
    document: &Document,
    outline: &fieldform_scene::Outline,
    spine: fieldform_scene::CurveId,
    section: &fieldform_scene::Section,
    law: &fieldform_scene::SweepLaw,
) -> Option<(f64, f64)> {
    if sweep_tube(document, outline, spine, section, law).is_some() {
        return None;
    }
    let curve = document.curves.get(&spine)?;
    let section_read = sweep_section(document, outline, spine)?;
    let law = section_read.law(sweep_law(document, law).ok()?);
    let path = crate::Spine::of_curve(curve, crate::DEFAULT_TOLERANCE_MM);
    let run = path.length() * (law.window.1 - law.window.0);
    let reach = law.reach_under(section_read.reach, run);
    if !(crate::max_curvature(path.points()) * reach < 1.0) {
        return None;
    }
    let tube = crate::swept::tube_radius(path.points());
    (tube > reach).then_some((reach, tube))
}

/// How far a held section leans off square to its path, as the cosine the sweep shortens every
/// reading by (`Swept::distance`'s `lean`): 1 for a section square to the path, and otherwise the
/// least `|t·m|` over the path's tangents `t` against the section's plane normal `m`. A flush
/// section carries its start angle the whole way, so its first tangent says it all; a parallel
/// one meets each tangent as it comes, so its least is the worst along the path.
///
/// **Why the shading wants it** (`value_scale_with`). The shortening is right for the walls that
/// lean and a plain lower bound on the faces that do not: the owner's wing, a lens held flush at
/// sixty degrees to a straight spine, read half the true distance above its top face, and the
/// occlusion took the half for material close by -- black wings, and the flank beside the root
/// in terraces where the union's reading switched body sample by sample. Dividing the shading's
/// scale by this reads the top face true and the leaning walls as more open than they are, the
/// mild side of the trade the scale makes everywhere.
pub fn sweep_lean(
    document: &Document,
    outline: &fieldform_scene::Outline,
    spine: fieldform_scene::CurveId,
    section: &fieldform_scene::Section,
) -> f64 {
    if *section == fieldform_scene::Section::Square {
        return 1.0;
    }
    let Ok(laid) = sweep_outline_section(document, outline, spine, crate::profile::PROFILE_TURN_DEGREES) else {
        return 1.0;
    };
    let Some(curve) = document.curves.get(&spine) else {
        return 1.0;
    };
    let path = curve.tessellate(0.1);
    let mut tangents = path.windows(2).filter_map(|w| (w[1] - w[0]).try_normalize(1e-9));
    let cos = |t: Vector3<f64>| t.dot(&laid.normal).abs();
    let least = match section {
        fieldform_scene::Section::Skewed => tangents.next().map(cos),
        _ => tangents.map(cos).reduce(f64::min),
    };
    least.unwrap_or(1.0).max(1e-3)
}

/// Whether a sweep reads its walls as they are, undivided: a section held square under a plain
/// law, inside [`sweep_tube`]'s tube, round a spine whose frame meets itself. Round a closed
/// spine out of its plane it does not -- carried round the loop the frame comes back turned --
/// and the reading in the tube is the divided one, held to the tube (the sweep spec §4.1), so
/// what is asked of it near the surface is as short as ever. False wherever any of those fails
/// or the sweep cannot be read; the shading then scales its readings instead.
pub fn sweep_reads_true(
    document: &Document,
    outline: &fieldform_scene::Outline,
    spine: fieldform_scene::CurveId,
    section: &fieldform_scene::Section,
    law: &fieldform_scene::SweepLaw,
) -> bool {
    in_tube(document, outline, spine, section, law).is_some_and(|(_, _, meets)| meets)
}

/// [`sweep_tube`]'s pair and whether the frame meets itself, from one flattening.
fn in_tube(
    document: &Document,
    outline: &fieldform_scene::Outline,
    spine: fieldform_scene::CurveId,
    section: &fieldform_scene::Section,
    law: &fieldform_scene::SweepLaw,
) -> Option<(f64, f64, bool)> {
    if *section != fieldform_scene::Section::Square {
        return None;
    }
    let curve = document.curves.get(&spine)?;
    let section_read = sweep_section(document, outline, spine)?;
    let reach = section_read.reach;
    if !sweep_law(document, law).ok()?.is_plain() {
        return None;
    }
    let path = crate::Spine::of_curve(curve, crate::DEFAULT_TOLERANCE_MM);
    // A fold is refused by the compile, and has no tube to speak of.
    if !(crate::max_curvature(path.points()) * reach < 1.0) {
        return None;
    }
    // Whether the frame meets itself is the curve's -- round a closed loop out of its plane the
    // frame comes back turned however the loop is cut -- where the lean and where a segment's
    // region closes are the walk's, and the shader decides those against its own.
    let frame = crate::SpineFrame::along(&path, section_read.seed)?;
    let meets = crate::swept::frame_tilt(path.points(), &frame)?.twist.is_some();
    let tube = crate::swept::tube_radius(path.points());
    (tube > reach).then_some((reach, tube, meets))
}

/// The frame the shader is handed for a sweep: the rotation-minimising normal at each sample
/// of `spine_points`, which must be the very polyline uploaded as the spine, so the two
/// bindings cannot disagree about which sample is which. The arc length is not carried; the
/// shader accumulates it in the walk it already makes.
///
/// **And one entry after the samples: the frame's lean, twist and closing**,
/// `(1 − cos α, twist, closes)`, with `α` the most this polyline's frame leans off a segment it
/// is read on, `twist` the range of its turn about them, or −1 where it does not meet itself
/// round a closed spine, and `closes` how far out the first segment's own region closes over
/// it, 1e30 where none does ([`crate::swept::frame_tilt`]). All three belong to the walk and not
/// to the curve -- the same bend walked at two degrees a joint leans its frame twice as far as
/// at one -- and this is the one place that sees the walk, so the reading in the tube allows for
/// the polyline it is actually marched against (the sweep spec §4.1).
///
/// `None` when the section cannot be read or the spine has no direction -- both refused by the
/// compile with a message, so the caller only has to say that nothing could be supplied.
pub fn sweep_frame(
    document: &Document,
    outline: &fieldform_scene::Outline,
    spine: fieldform_scene::CurveId,
    spine_points: &[Point3<f64>],
) -> Option<Vec<Point3<f64>>> {
    let section = sweep_section(document, outline, spine)?;
    // Which of the walk's points are the curve's own corners, for the cubic the section is read
    // from (`spine_bulge` in the shader, `leg_bulge` here).
    let corners = document
        .curves
        .get(&spine)
        .map_or_else(|| vec![true; spine_points.len()], |curve| crate::spine::corner_marks(curve, spine_points));
    let path = crate::Spine::with_corners(spine_points.to_vec(), corners.clone());
    let frame = crate::SpineFrame::along(&path, section.seed)?;
    let bulge = crate::swept::walk_bulge(&path, frame.tangents());
    let tilt = crate::swept::frame_tilt(spine_points, &frame)?;
    let lean = Point3::new(1.0 - tilt.cos, tilt.twist.unwrap_or(-1.0), tilt.closes.min(1e30));
    // **And how fast this walk's frame turns about its own tangent**, one entry further on: a
    // section landed on its own plane is divided by its frame's lean and twist as well as by
    // the bend (`LandingBend`), and both belong to the polyline the shader is walking, not to
    // the curve the divisor in its slot was worked out on.
    //
    // **And, for a section started flush, its planes along this walk and what its landing owes
    // the walk**: beside the twist the most squarely the path crosses the section, then the
    // three numbers of `LandingBend::of_flush`, then the plane at every point of the walk, facing
    // along it. Sent for every sweep, since this function is not told how the section is held;
    // only a flush section's shader reads them.
    let square = crate::swept::LandingBend::of(spine_points, &frame);
    let flush = sweep_axes(document, outline, spine).map(|(u, v)| {
        let (ua, vb) = crate::swept::flush_in_the_frame(&frame, u, v);
        let planes = crate::swept::flush_planes(&frame, ua, vb);
        (crate::swept::LandingBend::of_flush(spine_points, &frame, &planes, ua, vb), planes)
    });
    let (bend, planes) = flush.unwrap_or((square, Vec::new()));
    // The third is the most the cubic the section is read from stands off a leg (`walk_bulge`),
    // in an entry every landing reads already, so the shader pays no read for it.
    let turn = Point3::new(square.twist.min(1e30), bend.lean, bulge);
    let owed = Point3::new(bend.cos, bend.within.min(1e30), bend.twist.min(1e30));
    // **And which of the walk's points are the curve's own corners**, one entry a leg after the
    // planes: one in `x` where the leg's first joint is one, and in `y` where its second is, so
    // the shader reads a leg's two in one. It reads a section from a cubic through the walk's
    // joints and keeps these as corners (`spine_bulge`), as the kernel's sweep does from its own
    // walk. The planes are padded to one a point so the marks start at the same place for every
    // sweep.
    let mark = |corner: bool| if corner { 1.0 } else { 0.0 };
    let marks: Vec<Point3<f64>> = (0..corners.len())
        .map(|i| Point3::new(mark(corners[i]), mark(corners[(i + 1).min(corners.len() - 1)]), 0.0))
        .collect();
    let padded = spine_points.len().saturating_sub(planes.len());
    Some(
        frame
            .normals()
            .iter()
            .map(|n| Point3::from(*n))
            .chain([lean, turn, owed])
            .chain(planes.into_iter().map(Point3::from))
            .chain(std::iter::repeat_n(Point3::origin(), padded))
            .chain(marks)
            .collect(),
    )
}

/// The profile's own two axes in the world, for a shader that has to hold a section the way the
/// kernel does.
///
/// **What is shipped is the profile, not a frame.** A flush section is the profile's pair
/// *written in the frame where the path starts*, and the two sides do not sample the path
/// identically — the kernel flattens the curve at the compile's tolerance, the shader is handed
/// whatever the viewport tessellated. Resolving the coefficients here and sending them across
/// therefore measures one side's frame against the other's, which put the traced solid 2.1 mm
/// from the meshed one. So each side decomposes for itself against its own frame, and what
/// crosses is the thing they do agree about: the profile's own plane.
pub fn sweep_axes(
    document: &Document,
    outline: &fieldform_scene::Outline,
    spine: fieldform_scene::CurveId,
) -> Option<(Vector3<f64>, Vector3<f64>)> {
    let laid =
        sweep_outline_section(document, outline, spine, crate::profile::PROFILE_TURN_DEGREES)
            .ok()?;
    let rotation = rotation_from_z(laid.normal);
    Some((rotation * Vector3::x(), rotation * Vector3::y()))
}

/// How far a sweep's solid is moved so that it starts at its profile rather than at its spine.
///
/// **A sweep is the profile carried along the path's *shape*, not to the path's place.** The
/// section is flattened about its origin and then ridden along the spine, so without this a
/// path that starts off the section's plane would have the section jump onto the curve — first
/// reported by the owner as *"the profile/sweep geometry seems to jump to the center of the
/// sweeping curve"*, when the origin was the centroid and any path not drawn through it moved
/// the solid.
///
/// The move is the section's origin less the spine's first point. Since 2026-10-02 the origin
/// is the spine's start dropped onto the section's plane (`sweep_outline_section`), so this is
/// **only ever along the plane's normal**: the distance the path starts off the plane, and
/// nothing for a path drawn in it, which is how one is usually drawn.
///
/// One reading, used by the compile, the extent and the shader's own copy, so the three cannot
/// disagree about where the solid is.
pub fn sweep_offset(
    document: &Document,
    outline: &fieldform_scene::Outline,
    spine: fieldform_scene::CurveId,
) -> Option<Vector3<f64>> {
    let laid =
        sweep_outline_section(document, outline, spine, crate::profile::PROFILE_TURN_DEGREES)
            .ok()?;
    Some(laid.origin - spine_start(document, spine)?)
}

/// What a sweep's section is, read from the graph: how far the profile reaches from the origin
/// it rides the spine by, and the world direction of its own `+u` axis, which seeds the frame.
/// One reading, so the extent, the stretch and the shader's frame start from the same numbers
/// the compile does.
pub(crate) struct SweepSection {
    pub(crate) reach: f64,
    seed: Vector3<f64>,
    /// The longest mitre vector of the section, which a draft that mitres moves its corners by
    /// per millimetre its walls move (`Footprint::mitre_rate`); one for a wall, which never
    /// mitres. Handed to the law by [`SweepSection::law`].
    mitre: f64,
}

impl SweepSection {
    /// `law` for this section: the same law, told how fast this section's mitred corners move.
    pub(crate) fn law(&self, law: crate::SectionLaw) -> crate::SectionLaw {
        law.with_mitre(self.mitre)
    }
}

pub(crate) fn sweep_section(
    document: &Document,
    outline: &fieldform_scene::Outline,
    spine: fieldform_scene::CurveId,
) -> Option<SweepSection> {
    let laid =
        sweep_outline_section(document, outline, spine, crate::profile::PROFILE_TURN_DEGREES)
            .ok()?;
    let mut mitre = 1.0f64;
    let reach = match outline {
        fieldform_scene::Outline::Closed { .. } => {
            // Flattened as `outline_miters` flattens it for the shader, so the two agree.
            let rotation = rotation_from_z(laid.normal);
            let origin = laid.origin.coords;
            let into = move |p: Point3<f64>| {
                Point3::from(rotation.inverse_transform_vector(&(p.coords - origin)))
            };
            if let Ok(profile) = crate::Profile::in_plane(&laid.points, into, f64::INFINITY) {
                mitre = profile.miters().iter().map(|m| m.norm()).fold(1.0, f64::max);
            }
            laid.points.iter().map(|p| (p - laid.origin).norm()).fold(0.0f64, f64::max)
        }
        // A wall's curve is not its reach: the band goes a thickness past it. Asked of the
        // wall itself, so the bound is the one `Swept` computes from the footprint it holds.
        fieldform_scene::Outline::Wall { curve, thickness, side, ends } => {
            let curve = &curve.source()?;
            let thickness = document.resolve(thickness)?;
            let wall =
                wall_in_plane(&laid, *curve, thickness, *side, *ends, f64::INFINITY).ok()?;
            crate::Footprint::Wall(wall).reach_from_origin()
        }
    };
    Some(SweepSection { reach, seed: rotation_from_z(laid.normal) * Vector3::x(), mitre })
}

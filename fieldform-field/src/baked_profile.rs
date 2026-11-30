// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! A profile's distance, sampled onto a grid once instead of walked at every query.
//!
//! # Why this exists
//!
//! [`Profile::distance`](crate::Profile::distance) walks every segment of the boundary for every
//! query, and the shader does the same — so the cost of an extrude or a revolve is linear in how
//! finely its profile was sampled. Measured by `fieldform-gpu/examples/traced_cost.rs` at 720 px,
//! a four-point square profile renders in 7.6 ms and a four-hundred-point one in 74.7.
//!
//! That put speed and smoothness on one dial: fewer points is faster and visibly faceted, more
//! points is smooth and slow. A grid takes the dial away. The cost of a lookup does not depend on
//! how many points the boundary has, so **the bake can be made from a far finer polyline than
//! anything could afford to walk** — which is the part worth noticing. The sampling density and
//! the per-pixel cost stop being the same number.
//!
//! It is the rule the project notes already states for cages, one dimension down: *procedural geometry
//! stays procedural; only irreducible leaves get baked*. A hand-drawn outline is as irreducible
//! as a control cage.
//!
//! # Why it is a band and not a square
//!
//! A distance field only has to be *accurate near its surface*. Far away a ray is asking "how big
//! a step is safe", and a rough answer costs it one extra step; near the surface the answer is
//! where the surface *is*. A dense square spends the same precision everywhere, which is most of
//! it spent where nobody looks — and it is what stops a fine bake being affordable at all. On a
//! 100 mm profile, a dense grid fine enough for a **0.05 mm** margin is 18 MB.
//!
//! So there are two levels. A coarse grid over the whole box carries the sign and a safe bound
//! everywhere; fine blocks are stored only where the surface passes. The fine part then follows
//! the boundary rather than filling the box, and a boundary is one dimension smaller than the
//! area it encloses — which is the whole saving. That is the shape of a cage's narrow band, for
//! the same reason.
//!
//! Each fine block carries a one-sample apron, so interpolating inside a block never needs to
//! reach into its neighbour — which is what keeps the lookup a lookup rather than a search for
//! which block to read next.
//!
//! # Why it never overstates
//!
//! Bilinear interpolation of a sampled distance **overestimates across a crease**. A distance
//! field is convex near a corner of the boundary — locally the larger of two planes — and a
//! straight line drawn between two samples of a convex function lies *above* it. Overstating is
//! the one thing a `ScalarField` may never do: a ray would step past the surface it was looking
//! for.
//!
//! So a margin is subtracted. For a function that changes no faster than one millimetre per
//! millimetre — which a distance is, by definition — the worst a bilinear cell can overshoot is
//! half its own diagonal, reached when a crease runs exactly through the middle of the cell. Each
//! level carries its own, since a coarse cell is wider and can overshoot further.
//!
//! # And never from inside either, which it did until 2026-10-02
//!
//! "Subtracted" is the right word only outside the section. Inside, the reading is negative,
//! and a margin subtracted from a negative number makes it *deeper* — so the section claimed
//! more depth than it had, by the coarse level's margin over everything the fine band does not
//! cover. Nothing marches a section from its own inside, so nothing showed it, until the
//! section is **cut out of something**: the slot is then the section's inside, a ray crosses it
//! by the depth it is told, and it was told up to eight fine margins too much.
//! `a_baked_section_cut_out_of_a_block_claims_no_more_room_in_the_slot_than_there_is` measured
//! 3.48 mm of that at a two-millimetre tolerance, on a plain square profile, and
//! `gpu_matches_cpu` drew a slot's sides two millimetres into the block they were cut from.
//!
//! So the coarse level's margin is taken **toward nought**, off whichever sign the reading
//! has: a bound on the distance outside and on the depth inside. A coarse-only block cannot
//! straddle the surface — its corners all sit a block's diagonal clear of the band, on one
//! side — so there is a sign to read and it is the same across the block.
//!
//! **The fine level is left as it was, a margin down on both sides**, and that is deliberate.
//! It is what gives the baked section one surface: the place the reading crosses nought, a
//! margin outside the true boundary all the way round. Taking the fine margin toward nought too
//! would make the reading nought across a band two margins wide, which is a surface with a
//! thickness and a solid that overlaps its own complement. Inside the band the depth is
//! therefore long by up to two fine margins — a quarter of the tolerance — and continuous
//! through nought, so a march converges on the surface instead of stepping over it.

use nalgebra::Point2;
use rayon::prelude::*;

use crate::Profile;

/// Fine cells along the edge of one block.
///
/// The two costs pull opposite ways: the page table is one entry per block, so large blocks make
/// it small, while a block is stored whole wherever the surface touches it, so large blocks waste
/// more. Eight is near the bottom of that curve for the profiles this is used on, and keeps a
/// block's apron cheap at eighty-one samples.
const BLOCK: usize = 8;

/// How far from a fine block, in margins, a segment is listed for the block's exact read, and so
/// how near the outline a point has to be for that read to answer (backlog item 115).
///
/// **Four margins, which is where the exact read is asked.** A ray's finishing reads sit within
/// two margins of the outline -- its candidate is where the baked reading dropped under the
/// threshold, a margin outside the outline at most, and the interpolant is at most a margin off
/// either way -- and its look-ahead and settle stay about as close. Listed to twice that, a block's
/// list answers every one of them exactly: a point whose nearest listed segment is within this of
/// it can have no nearer unlisted one, since everything unlisted is either further than this from
/// the whole block or further from the block than any point of it is from the outline (see
/// `index_segments`). Beyond it the baked reading stands, a bound where nothing is drawn. The shader
/// is handed the reach this makes, per bake, rather than a copy of the number, and `cpu_march`
/// pins the line that reads it.
pub const LIST_REACH: f64 = 4.0;

/// How many segments a list may hold where the outline passes, in the mean, before the lists
/// are laid on a finer grid. Sixteen is a few more than a block of the settled bake lists on a
/// smooth wall, so a settled bake keeps a block to a list and only a coarser one divides.
const LIST_LENGTH: f64 = 16.0;

/// No fine data for this block; read the coarse level instead.
const NO_BLOCK: u32 = u32::MAX;

/// A profile's signed distance on a two-level grid, with margins that keep it a lower bound.
#[derive(Clone, Debug)]
pub struct BakedProfile {
    /// The lower corner of the grid, in the profile's own plane.
    lo: Point2<f64>,
    /// The spacing between fine samples, in millimetres.
    cell: f64,
    /// Fine samples across and up, counting both edges.
    wide: usize,
    high: usize,
    blocks_wide: usize,
    blocks_high: usize,
    /// One sample at every block corner, over the whole box: sign and a safe bound everywhere.
    coarse: Vec<f32>,
    /// Where each block's fine samples start, or [`NO_BLOCK`].
    page: Vec<u32>,
    /// `(BLOCK + 1)²` samples per stored block, packed end to end.
    fine: Vec<f32>,
    margin: f64,
    coarse_margin: f64,
    /// For every list cell, where its segment list starts in `seglist` and how long it is,
    /// interleaved: the outline's segments that can be nearest to a point of the cell, by which
    /// an exact read inside it walks a few segments rather than the whole outline. Empty for a
    /// bake of anything that is not an outline, such as a wall's folded distance.
    segs: Vec<u32>,
    seglist: Vec<u32>,
    /// Fine cells along the edge of one list cell: a block's [`BLOCK`], or a half, a quarter or
    /// an eighth of it where a block is too wide for its lists to be short. See
    /// [`Self::index_segments`].
    list_cells: usize,
    /// How far from its block a segment is listed: [`LIST_REACH`] margins, and as far again as
    /// the bake is read off its outline -- a drafted wall or a fillet asks for contours
    /// millimetres away, and an exact read has to reach them. The shader reads to the same
    /// distance ([`ShaderBake::list_reach`]): it stopped at the four margins alone once, and a
    /// still then drew a drafted wall from the grid, a margin proud of the field read here.
    list_reach: f64,
    /// Whether the outline turns anticlockwise, which is what the exact read's sign is taken from.
    ccw: bool,
    /// Where each block's crease weights start in `crease`, or [`NO_BLOCK`] for a block the
    /// grid can be trusted across. Empty for a bake of anything that is not an outline.
    crease_page: Vec<u32>,
    /// `(BLOCK + 1)²` weights per marked block, laid out as `fine` is: how far the grid is to be
    /// mistrusted at each sample, nought to one. See [`Self::mark_creases`].
    crease: Vec<f32>,
    /// The pairs of walls the section's profile carries, for the shader this is handed to: see
    /// [`ShaderBake::thin`]. Not read on this side, where the profile's own are.
    thin: Option<std::sync::Arc<crate::thin_walls::ThinGrid>>,
}

/// How large a second difference of the samples marks a crease, in cells: a turn of the
/// distance's gradient by about a fifth of a radian within two cells.
///
/// **Above a section's own joints and below anything a picture shows as an edge.** A profile is
/// a polyline, and the distance turns at every joint by the joint's own angle: four degrees at
/// the coarsest rung, 0.07, which must stay smooth -- reading those exactly is what bands a
/// curved wall, a facet a joint. An edge somebody drew, or the ridge between two walls, turns it
/// by a radian or more. A wall curved more tightly than ten cells' radius is marked too, which is
/// right: there the grid is too coarse to carry the curve, and the outline is the better reading.
const CREASE: f64 = 0.1;

/// What can answer from a grid: a profile, and a wall.
///
/// **So that one rule bakes both** — `bake_to_tolerance` in `graph_field.rs` — which is the
/// point of saying what they share. When a section is baked, how finely, and under what key a
/// grid is kept are each decided once; a wall baked by a rule of its own would be a second set
/// of all three for the shader and the harness to match, and D9 is the name for that.
pub(crate) trait Bakes: Sized {
    /// The box the zero set lies in, in the section's own plane.
    fn bounds(&self) -> (Point2<f64>, Point2<f64>);
    /// The identity of its bake: a hash of everything its distance is a function of.
    fn fingerprint(&self) -> u64;
    /// The same thing, answering from a grid it builds.
    fn baked(self, cells: usize, reads: (f64, f64)) -> Self;
    /// The same thing, answering from a grid already built for it.
    fn with_bake(self, bake: BakedProfile) -> Self;
    fn bake(&self) -> Option<&BakedProfile>;
    /// The same, read exactly near its surface where its grid alone would be a bound: for an
    /// output. A profile's bake already finishes on its outline, so for a profile this is itself.
    fn read_exactly(self) -> Self
    where
        Self: Sized,
    {
        self
    }
}

impl Bakes for Profile {
    fn bounds(&self) -> (Point2<f64>, Point2<f64>) {
        Profile::bounds(self)
    }
    fn fingerprint(&self) -> u64 {
        Profile::fingerprint(self)
    }
    fn baked(self, cells: usize, reads: (f64, f64)) -> Self {
        Profile::baked(self, cells, reads)
    }
    fn with_bake(self, bake: BakedProfile) -> Self {
        Profile::with_bake(self, bake)
    }
    fn bake(&self) -> Option<&BakedProfile> {
        Profile::bake(self)
    }
}

impl Bakes for crate::Wall {
    fn bounds(&self) -> (Point2<f64>, Point2<f64>) {
        crate::Wall::bounds(self)
    }
    fn fingerprint(&self) -> u64 {
        crate::Wall::fingerprint(self)
    }
    fn baked(self, cells: usize, reads: (f64, f64)) -> Self {
        crate::Wall::baked(self, cells, reads)
    }
    fn with_bake(self, bake: BakedProfile) -> Self {
        crate::Wall::with_bake(self, bake)
    }
    fn bake(&self) -> Option<&BakedProfile> {
        crate::Wall::bake(self)
    }
    fn read_exactly(self) -> Self {
        crate::Wall::read_exactly(self)
    }
}

/// A baked profile laid out for a shader, which cannot follow a structure of its own.
pub struct ShaderBake<'a> {
    /// The grid's lower corner in the profile's own plane, in millimetres.
    pub lo: Point2<f64>,
    /// The spacing between fine samples, in millimetres; a block is `block` of these across.
    pub cell: f64,
    /// Fine samples across, counting both edges: `blocks_wide · block + 1`.
    pub wide: usize,
    /// Fine samples up, counting both edges: `blocks_high · block + 1`.
    pub high: usize,
    /// Fine cells along the edge of one block.
    pub block: usize,
    /// Blocks across the grid.
    pub blocks_wide: usize,
    /// Blocks up the grid.
    pub blocks_high: usize,
    /// The margin a fine reading is lowered by, in millimetres: the bake's accuracy near the
    /// surface.
    pub margin: f64,
    /// The coarse level's wider margin, in millimetres, taken toward nought off whichever sign
    /// the reading has.
    pub coarse_margin: f64,
    /// One signed sample at every block corner, in millimetres before its margin, row by row:
    /// `(blocks_wide + 1) · (blocks_high + 1)` of them.
    pub coarse: &'a [f32],
    /// One entry per block, row by row: where its samples start in `fine`, or `u32::MAX` for a
    /// block the surface does not pass through, which reads `coarse` instead.
    pub page: &'a [u32],
    /// `(block + 1)²` signed samples per stored block, row by row within it and the blocks end
    /// to end, in millimetres before their margin.
    pub fine: &'a [f32],
    /// The pairs of walls an inward draft closes on, where the section is an extrude's and its
    /// draft moves its walls in: not the bake's own, and carried with it because the bake is
    /// what a shader is handed ([`crate::Profile::thinned`]).
    pub thin: Option<&'a crate::thin_walls::ThinGrid>,
    /// Per list cell, (start, count) into `seglist`, row by row over a grid `list_cells` fine
    /// cells to a side; see `BakedProfile::index_segments`.
    pub segs: &'a [u32],
    /// Fine cells along the edge of one list cell: `block`, or a half, a quarter or an eighth of
    /// it. The grid of lists is `blocks_wide · block / list_cells` across and as many up as the
    /// blocks give.
    pub list_cells: usize,
    /// The segment lists `segs` points into, end to end: each entry is the index `i` of the
    /// outline segment from point `i` to point `i + 1`, wrapping at the end. Empty for a bake
    /// of something that is not an outline.
    pub seglist: &'a [u32],
    /// How far from a block its segments are listed, in millimetres: an exact read answers
    /// within this of the outline and nowhere else. The shader reads the same number, so a
    /// still finishes on a drafted wall's own contour as the field on this side does.
    pub list_reach: f64,
    /// Whether the outline turns anticlockwise, which is what the exact read's sign is taken
    /// from.
    pub ccw: bool,
    /// One entry per block, row by row: where its crease weights start in `crease`, or
    /// `u32::MAX` for a block with none, whose weight is nought throughout. Empty for a bake
    /// with no creases marked.
    pub crease_page: &'a [u32],
    /// `(block + 1)²` weights per marked block, row by row within it and the blocks end to end:
    /// nought where the grid's reading is to be believed, one where the outline's is.
    pub crease: &'a [f32],
}

/// The distance from the segment `a`-`b` to the box `lo`-`hi`: nought where they meet, and
/// otherwise attained at an end of the segment or a corner of the box, both being convex.
pub(crate) fn segment_box_distance(a: Point2<f64>, b: Point2<f64>, lo: Point2<f64>, hi: Point2<f64>) -> f64 {
    let inside = |p: Point2<f64>| p.x >= lo.x && p.x <= hi.x && p.y >= lo.y && p.y <= hi.y;
    if inside(a) || inside(b) {
        return 0.0;
    }
    let corners = [lo, Point2::new(hi.x, lo.y), hi, Point2::new(lo.x, hi.y)];
    // Crossing an edge of the box is meeting it.
    for e in 0..4 {
        let (c, d) = (corners[e], corners[(e + 1) % 4]);
        let cross = |u: nalgebra::Vector2<f64>, v: nalgebra::Vector2<f64>| u.x * v.y - u.y * v.x;
        let (ab, cd) = (b - a, d - c);
        let denom = cross(ab, cd);
        if denom.abs() > 1e-18 {
            let t = cross(c - a, cd) / denom;
            let u = cross(c - a, ab) / denom;
            if (0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&u) {
                return 0.0;
            }
        }
    }
    let to_box = |p: Point2<f64>| {
        let dx = (lo.x - p.x).max(0.0).max(p.x - hi.x);
        let dy = (lo.y - p.y).max(0.0).max(p.y - hi.y);
        (dx * dx + dy * dy).sqrt()
    };
    let to_segment = |p: Point2<f64>| {
        let ab = b - a;
        let t = ((p - a).dot(&ab) / ab.norm_squared()).clamp(0.0, 1.0);
        (p - (a + ab * t)).norm()
    };
    to_box(a).min(to_box(b)).min(corners.iter().map(|c| to_segment(*c)).fold(f64::INFINITY, f64::min))
}

pub(crate) fn bake_padding(span_mm: f64, reads: (f64, f64)) -> f64 {
    // Only outward reading pushes the *box* out; reading inward stays within the profile's own
    // bounds and needs no more room than the quarter already there.
    span_mm * 0.25 + band_range(span_mm, reads).1.max(0.0)
}

/// The contour range the fine band actually covers, rounded outward in steps.
///
/// **Rounded, because everything that feeds it is something a user drags** -- a depth, a draft
/// angle, a fillet radius. An unrounded band would be a different grid on every frame of a
/// drag, and a grid is rebuilt by walking the boundary once per sample, which is the most
/// expensive thing here by an order of magnitude. In sixteenths of the profile's own span, so
/// the steps scale with the part rather than being a millimetre figure that means something
/// different on a watch case and on a wing spar.
///
/// Always rounds *outward*, so the band still covers everything asked for.
pub fn band_range(span_mm: f64, reads: (f64, f64)) -> (f64, f64) {
    let round = |v: f64| {
        if !v.is_finite() || v == 0.0 || !span_mm.is_finite() {
            return 0.0;
        }
        let step = (span_mm.abs() * 0.0625).max(1e-9);
        v.signum() * (v.abs() / step).ceil() * step
    };
    let lo = round(reads.0.min(0.0));
    let hi = round(reads.1.max(0.0));
    (lo, hi)
}

/// How many fine blocks a bake will store before it coarsens its grid instead.
///
/// **A budget rather than a refusal.** A fillet reads its operand out to its own radius, so a
/// 10 mm fillet asks for a 10 mm band, and on a fine tolerance that is most of the box -- tens
/// of megabytes, and seconds of boundary walking, on something a user is dragging. Refusing to
/// bake at all is worse than it sounds: the exact walk is what the bake exists to avoid, at
/// 1628 ms per million queries on a tessellated profile, and it would arrive as the viewport
/// falling over exactly when a part gets interesting.
///
/// So the grid coarsens until the band fits. That keeps the field *smooth everywhere it is
/// read*, which is what a blend needs, and spends the precision it can afford. The alternative
/// -- a fine grid with a band that stops short -- is the failure this whole parameter exists to
/// fix: a step in the operand, which a fillet turns into a terrace.
const MAX_BLOCKS: usize = 32_768;

/// How many cells a bake needs to stay inside a tolerance, or `None` if it cannot.
///
/// **The rule that keeps a bake a display convenience rather than a quiet loss of accuracy.** A
/// grid is short by half a cell's diagonal, so a tolerance fixes the cell size, and the span
/// fixes how many of them.
///
/// A *quarter* of the tolerance, which the band paid for. A dense grid could only afford half —
/// twice as fine is four times the area — so the bake was allowed to eat half the error budget of
/// whatever asked for it. A band is a boundary rather than an area, so twice as fine is a little
/// under twice the memory: measured on a 200 x 140 mm ring by `examples/profile_bake_cost.rs`,
/// **0.37 mm for 181 KB where the dense grid spent 220 KB to manage 0.74 mm**. Better and
/// smaller at once, which is rare enough to be worth the sentence.
///
/// `None` when the answer would need a finer grid than is worth holding — which is what export
/// asks for, and where the exact boundary is the right answer anyway. So "tolerance only ever
/// affects output" keeps meaning what it says: a fine tolerance simply does not bake.
///
/// The ceiling is generous now that the fine level follows the boundary rather than filling the
/// box: what a finer bake costs is a longer band, not a larger area.
pub fn bake_cells(span_mm: f64, tolerance_mm: f64, reads: (f64, f64)) -> Option<usize> {
    if !(span_mm.is_finite() && tolerance_mm.is_finite()) || span_mm <= 0.0 || tolerance_mm <= 0.0 {
        return None;
    }
    if !(reads.0.is_finite() && reads.1.is_finite()) {
        return None;
    }
    // Wide enough for the profile *and* for whatever is read off it, because the two travel
    // together: sizing the grid for one and laying the box out for the other would make the cell
    // coarser than the tolerance asked for, silently.
    let across = span_mm + 2.0 * bake_padding(span_mm, reads);
    // A *quarter*, and measured rather than assumed: halving the precision was tried and made
    // no difference to a frame at all -- 25.5 ms against 24.7 on a patterned revolve, with the
    // control moving as much. What the band costs is the dependent read, one per lookup, not the
    // number of samples behind it. So the finer bake is free and there is nothing to trade.
    let cell = tolerance_mm * 0.25 * std::f64::consts::SQRT_2;
    let cells = (across / cell).ceil();
    if !cells.is_finite() || cells > 8192.0 {
        return None;
    }
    Some((cells as usize).clamp(16, 8192))
}

impl BakedProfile {
    /// Samples `profile` onto a grid of about `cells` along its longer side.
    ///
    /// The grid is padded beyond the profile's own bounds so that the region a solid actually
    /// occupies falls inside it, rather than immediately into the fallback.
    ///
    /// `reads_out_to` is **how far off the profile's own boundary the caller will ask**, in
    /// millimetres, and it is the difference between a band that works and one that quietly
    /// does not. A plain extrude reads the zero set and nothing else, which is what the band is
    /// built around. A *drafted* one does not: at height `z` its wall is the `d = z*tan(draft)`
    /// contour, so it reads out to `depth * tan(draft)` -- 3.2 mm at 12 mm and 15 degrees,
    /// against a band four tolerances wide. Everything past the band is answered by the coarse
    /// level, and the step between the two levels' margins is a *cliff*: measured at 174 mm per
    /// millimetre, where a distance may rise at most one. A ray told it has that much room goes
    /// straight through the surface, which is the speckle the drafted walls showed.
    ///
    /// **Signed**, because a draft reads one side and not both: outward for a positive angle,
    /// inward for a negative one, never the other. Banding both ways would double the block
    /// count to store contours nothing asks for. Zero for anything that only wants the
    /// boundary. `examples/draft_limits.rs` measures the cliff, the cure and what it costs.
    pub fn new(profile: &Profile, cells: usize, reads: (f64, f64)) -> Self {
        Self::landing(profile, cells, reads, reads)
    }

    /// [`Self::new`], for a bake whose band is wider than anything lands in it.
    ///
    /// `reads` is how far off the outline the *grid* is read, and `lands` how far off it a ray
    /// can come to rest: the contours a surface can lie on, which is what the field itself reads
    /// ([`crate::profile_reads_out_to`]). They are one range for the field. A bake made for the
    /// display has a wider band, because the occlusion samples the field out to a radius of its
    /// own along every normal ([`crate::reads_widened`]) -- and no ray lands out there. The exact
    /// read is for where a ray lands, so its lists are made to `lands`: made to `reads`, a
    /// reflected ray crossing the open space about a part walked a list at every step of it, and
    /// a still of a chrome aerofoil took 1.0 s on the card where to `lands` it takes 0.7, the
    /// same picture (`fieldform-gpu/examples/drafted_knife.rs`).
    pub fn landing(profile: &Profile, cells: usize, reads: (f64, f64), lands: (f64, f64)) -> Self {
        let mut baked = Self::of(profile.bounds(), |q| profile.walk(q), cells, reads);
        baked.index_segments(profile.points(), lands);
        baked.mark_creases();
        baked
    }

    /// Marks where the grid cannot be believed about the *direction* of the distance: within a
    /// few samples of a crease in it.
    ///
    /// **A grid of samples holds a value across a crease and not a gradient.** The distance to an
    /// outline turns sharply along the ridges between its walls -- the bisector inside a corner,
    /// the middle of a thin section -- and a cell a ridge passes through is interpolated between
    /// samples from both sides, so its gradient there is a mixture of two walls' and belongs to
    /// neither. A surface's normal is that gradient. So a drafted aerofoil, whose trailing edge
    /// is where its two walls' inner contours meet on such a ridge, was shaded along that edge by
    /// a normal that was no wall's: a dark strip on chrome, two cells of the grid wide and nine
    /// times that along the chord (`fieldform-gpu/examples/drafted_knife.rs`).
    ///
    /// The samples themselves say where: across a crease their second difference is the turn of
    /// the gradient times the cell, where on a smooth stretch it is the curvature times the cell
    /// squared. Every sample whose second difference along a row or a column exceeds [`CREASE`]
    /// cells is a crease's, and the weight is one within a sample of it, a half at two and nought
    /// from three. A reader mixes the outline's own reading in by that weight
    /// ([`Self::crease_weight`]), so the mixture is continuous, and where the weight is changing
    /// the two readings already agree: the grid is only wrong in the cells a crease crosses, and
    /// those are a sample from a marked one.
    ///
    /// Read off the stored samples and nothing else, so it costs the bake no walk: a pass over
    /// the blocks, and a splat a marked sample.
    fn mark_creases(&mut self) {
        if self.segs.is_empty() {
            return;
        }
        let stride = BLOCK + 1;
        let per_block = stride * stride;
        let limit = (CREASE * self.cell) as f32;
        let mut marked: Vec<(usize, usize)> = Vec::new();
        for (k, start) in self.page.iter().enumerate() {
            if *start == NO_BLOCK {
                continue;
            }
            let (bi, bj) = (k % self.blocks_wide, k / self.blocks_wide);
            let at = |i: usize, j: usize| self.fine[*start as usize + j * stride + i];
            for j in 0..=BLOCK {
                for i in 0..=BLOCK {
                    let across = i > 0 && i < BLOCK && (at(i - 1, j) - 2.0 * at(i, j) + at(i + 1, j)).abs() > limit;
                    let up = j > 0 && j < BLOCK && (at(i, j - 1) - 2.0 * at(i, j) + at(i, j + 1)).abs() > limit;
                    if across || up {
                        marked.push((bi * BLOCK + i, bj * BLOCK + j));
                    }
                }
            }
        }
        if marked.is_empty() {
            return;
        }
        let mut page = vec![NO_BLOCK; self.page.len()];
        let mut crease: Vec<f32> = Vec::new();
        let (wide, high) = (self.wide as i64, self.high as i64);
        for (gi, gj) in marked {
            for dj in -2i64..=2 {
                for di in -2i64..=2 {
                    let (i, j) = (gi as i64 + di, gj as i64 + dj);
                    if i < 0 || j < 0 || i >= wide || j >= high {
                        continue;
                    }
                    let weight = if di.abs().max(dj.abs()) <= 1 { 1.0 } else { 0.5 };
                    let (i, j) = (i as usize, j as usize);
                    // A sample on a block's edge is its neighbour's too, and both must say the same.
                    let blocks_i = [Some(i / BLOCK), (i % BLOCK == 0 && i > 0).then(|| i / BLOCK - 1)];
                    let blocks_j = [Some(j / BLOCK), (j % BLOCK == 0 && j > 0).then(|| j / BLOCK - 1)];
                    for bj in blocks_j.into_iter().flatten() {
                        for bi in blocks_i.into_iter().flatten() {
                            if bi >= self.blocks_wide || bj >= self.blocks_high {
                                continue;
                            }
                            let k = bj * self.blocks_wide + bi;
                            if self.page[k] == NO_BLOCK {
                                continue;
                            }
                            if page[k] == NO_BLOCK {
                                page[k] = crease.len() as u32;
                                crease.resize(crease.len() + per_block, 0.0);
                            }
                            let slot = &mut crease[page[k] as usize + (j - bj * BLOCK) * stride + (i - bi * BLOCK)];
                            *slot = slot.max(weight);
                        }
                    }
                }
            }
        }
        self.crease_page = page;
        self.crease = crease;
    }

    /// How far the grid is to be mistrusted about the distance's direction at `q`: nought where
    /// its reading stands, one where the outline's own does, and between them near a crease's
    /// edge. Bilinear over the weights [`Self::mark_creases`] left, as the shader reads them.
    pub fn crease_weight(&self, q: Point2<f64>) -> f64 {
        if self.crease_page.is_empty() {
            return 0.0;
        }
        let x = (q.x - self.lo.x) / self.cell;
        let y = (q.y - self.lo.y) / self.cell;
        if x < 0.0 || y < 0.0 || x >= (self.wide - 1) as f64 || y >= (self.high - 1) as f64 {
            return 0.0;
        }
        let bi = ((x / BLOCK as f64).floor() as usize).min(self.blocks_wide - 1);
        let bj = ((y / BLOCK as f64).floor() as usize).min(self.blocks_high - 1);
        let start = self.crease_page[bj * self.blocks_wide + bi];
        if start == NO_BLOCK {
            return 0.0;
        }
        let (lx, ly) = (x - (bi * BLOCK) as f64, y - (bj * BLOCK) as f64);
        let (i, j) = ((lx.floor() as usize).min(BLOCK - 1), (ly.floor() as usize).min(BLOCK - 1));
        let stride = BLOCK + 1;
        let base = start as usize + j * stride + i;
        let read = |k: usize| f64::from(self.crease[k]);
        let (fx, fy) = (lx - i as f64, ly - j as f64);
        let top = read(base) * (1.0 - fx) + read(base + 1) * fx;
        let bottom = read(base + stride) * (1.0 - fx) + read(base + stride + 1) * fx;
        top * (1.0 - fy) + bottom * fy
    }

    /// How many blocks carry crease weights, against how many are stored.
    pub fn creased_blocks(&self) -> (usize, usize) {
        (self.crease_page.iter().filter(|p| **p != NO_BLOCK).count(), self.stored_blocks().0)
    }

    /// Lists, for each cell of a grid over the stored blocks, the outline's segments that can be
    /// the nearest to a point of the cell lying within the reach of the outline.
    ///
    /// **Not every segment within the reach of the cell, which is what this listed at first.**
    /// The reach runs as far as a ray can land off the outline, and a fillet reads tens of
    /// millimetres off: on an aerofoil 250 mm long under a 25 mm fillet a block listed 161 of the
    /// outline's 278 segments where its walls are, every exact read walked them all, and a still
    /// that finishes on the outline took 3.5 s on the card where the same still from the grid
    /// took 0.3 (`fieldform-gpu/examples/drafted_knife.rs`). So the sharp picture arrived seconds
    /// after the view stopped, and what was looked at meanwhile was the grid's.
    ///
    /// A segment further from the cell than any point of the cell can be from the outline is
    /// never the nearest to a point of it, and is left out; the read's answer is the same number,
    /// since the nearest segment to a point within the reach is still listed and anything listed
    /// is no nearer than the nearest. How far a point of the cell can be from the outline is
    /// bounded twice: by the cell's corners, whose distances the fine level already holds
    /// exactly, plus a diagonal; and by the furthest corner from whichever listed segment keeps
    /// all four nearest. That took the same lists to 12.
    ///
    /// **And the cells are as fine as the outline needs, not as coarse as the bake is.** A list's
    /// length is how many segments lie within about a cell of the cell, so a list on a grid made
    /// for a picture in flight -- four times the settled tolerance, a block 37 mm wide on that
    /// aerofoil -- was 102 segments again, and finishing a moving frame on the outline cost three
    /// times the frame. The lists are therefore laid on a grid of their own: a block to a cell
    /// where that keeps a list on the outline to [`LIST_LENGTH`] segments, and otherwise a half,
    /// a quarter or an eighth of one. A list cell's corners are fine samples either way, so the
    /// bound is the same arithmetic.
    fn index_segments(&mut self, points: &[Point2<f64>], lands: (f64, f64)) {
        let n = points.len();
        if n < 3 {
            return;
        }
        let area: f64 = (0..n).map(|i| {
            let (a, b) = (points[i], points[(i + 1) % n]);
            a.x * b.y - b.x * a.y
        }).sum();
        self.ccw = area > 0.0;
        let reach = LIST_REACH * self.margin + lands.0.abs().max(lands.1.abs());
        self.list_reach = reach;
        let mut per = BLOCK;
        loop {
            let (segs, seglist, on_the_outline) = self.lists_at(points, reach, per);
            if on_the_outline <= LIST_LENGTH || per == 1 {
                self.segs = segs;
                self.seglist = seglist;
                self.list_cells = per;
                return;
            }
            per /= 2;
        }
    }

    /// The lists on a grid of cells `per` fine cells to a side, as `segs` and `seglist` hold
    /// them, and how long a list is where the outline passes, in the mean.
    fn lists_at(&self, points: &[Point2<f64>], reach: f64, per: usize) -> (Vec<u32>, Vec<u32>, f64) {
        let n = points.len();
        let side = per as f64 * self.cell;
        let stride = BLOCK + 1;
        let to_block = BLOCK / per;
        let (lists_wide, lists_high) = (self.blocks_wide * to_block, self.blocks_high * to_block);
        let (wide, high) = (lists_wide as i64, lists_high as i64);
        let corner_of = |k: usize| {
            Point2::new(self.lo.x + (k % lists_wide) as f64 * side, self.lo.y + (k / lists_wide) as f64 * side)
        };
        // How far a segment may stand from each cell and still be listed: the reach, or how far
        // any point of the cell can be from the outline, whichever is less -- and nothing, for a
        // cell of a block that stores no samples. A point is no further from the outline than a
        // corner of its cell is, plus the way to that corner; the corners' own distances are fine
        // samples, kept as `f32`, which the hair added covers.
        let diagonal = side * std::f64::consts::SQRT_2;
        let mut nearest = vec![f64::INFINITY; lists_wide * lists_high];
        let mut limits: Vec<f64> = (0..lists_wide * lists_high)
            .map(|k| {
                let (ci, cj) = (k % lists_wide, k / lists_wide);
                let start = self.page[(cj / to_block) * self.blocks_wide + ci / to_block];
                if start == NO_BLOCK {
                    return -1.0;
                }
                let (i, j) = ((ci % to_block) * per, (cj % to_block) * per);
                let at = |i: usize, j: usize| f64::from(self.fine[start as usize + j * stride + i]).abs();
                let least = at(i, j).min(at(i + per, j)).min(at(i, j + per)).min(at(i + per, j + per));
                nearest[k] = least;
                reach.min(least * (1.0 + 1e-6) + diagonal + 1e-6)
            })
            .collect();
        // Each segment against the cells its own box, widened by the reach, covers -- not every
        // cell against every segment, which cost the lens's bake sixty times itself (3.2 to
        // 195 ms at Full, `knife_scale`) -- and against most of those only box to box, which is a
        // few comparisons where the distance to the segment itself is a search.
        let mut lists: Vec<Vec<(u32, f64)>> = vec![Vec::new(); lists_wide * lists_high];
        let cell_of = |v: f64, origin: f64| ((v - origin) / side).floor() as i64;
        for i in 0..n {
            let (a, b) = (points[i], points[(i + 1) % n]);
            if (b - a).norm_squared() == 0.0 {
                continue;
            }
            let (alo, ahi) = (Point2::new(a.x.min(b.x), a.y.min(b.y)), Point2::new(a.x.max(b.x), a.y.max(b.y)));
            let (ci0, ci1) = (cell_of(alo.x - reach, self.lo.x).max(0), cell_of(ahi.x + reach, self.lo.x).min(wide - 1));
            let (cj0, cj1) = (cell_of(alo.y - reach, self.lo.y).max(0), cell_of(ahi.y + reach, self.lo.y).min(high - 1));
            for cj in cj0..=cj1 {
                for ci in ci0..=ci1 {
                    let k = (cj * wide + ci) as usize;
                    if limits[k] < 0.0 {
                        continue;
                    }
                    let lo = corner_of(k);
                    let hi = Point2::new(lo.x + side, lo.y + side);
                    let dx = (lo.x - ahi.x).max(alo.x - hi.x).max(0.0);
                    let dy = (lo.y - ahi.y).max(alo.y - hi.y).max(0.0);
                    if dx.hypot(dy) > limits[k] {
                        continue;
                    }
                    let away = segment_box_distance(a, b, lo, hi);
                    if away <= limits[k] {
                        lists[k].push((i as u32, away));
                    }
                }
            }
        }
        // And then by the listed segment that keeps the whole cell nearest: no point of the cell
        // is further from the outline than the cell's furthest corner is from that one segment,
        // the distance to a segment being greatest at a corner of a box.
        let to_segment = |p: Point2<f64>, i: usize| {
            let (a, b) = (points[i], points[(i + 1) % n]);
            let ab = b - a;
            let t = ((p - a).dot(&ab) / ab.norm_squared()).clamp(0.0, 1.0);
            (p - (a + ab * t)).norm()
        };
        let (mut on_the_outline, mut cells_on_it) = (0usize, 0usize);
        for (k, list) in lists.iter_mut().enumerate() {
            if list.is_empty() {
                continue;
            }
            let lo = corner_of(k);
            let corners = [lo, Point2::new(lo.x + side, lo.y), Point2::new(lo.x + side, lo.y + side), Point2::new(lo.x, lo.y + side)];
            let held = list
                .iter()
                .map(|(i, _)| corners.iter().map(|c| to_segment(*c, *i as usize)).fold(0.0f64, f64::max))
                .fold(f64::INFINITY, f64::min);
            limits[k] = limits[k].min(held * (1.0 + 1e-9) + 1e-9);
            list.retain(|(_, away)| *away <= limits[k]);
            if nearest[k] <= side {
                on_the_outline += list.len();
                cells_on_it += 1;
            }
        }
        let mut segs = vec![0u32; 2 * lists.len()];
        let mut seglist: Vec<u32> = Vec::new();
        for (k, list) in lists.iter().enumerate() {
            segs[2 * k] = seglist.len() as u32;
            segs[2 * k + 1] = list.len() as u32;
            seglist.extend(list.iter().map(|(i, _)| *i));
        }
        (segs, seglist, on_the_outline as f64 / cells_on_it.max(1) as f64)
    }

    /// The segments one list cell lists, for a test that holds the lists to the outline.
    pub fn listed_in(&self, ci: usize, cj: usize) -> &[u32] {
        let k = cj * self.lists().0 + ci;
        let (start, count) = (self.segs[2 * k] as usize, self.segs[2 * k + 1] as usize);
        &self.seglist[start..start + count]
    }

    /// The grid the lists are laid on, as (cells wide, cells high, a cell's side in mm, the
    /// grid's corner). Nothing wide for a bake that lists nothing.
    pub fn lists(&self) -> (usize, usize, f64, Point2<f64>) {
        if self.segs.is_empty() {
            return (0, 0, self.list_cells as f64 * self.cell, self.lo);
        }
        let to_block = BLOCK / self.list_cells;
        (self.blocks_wide * to_block, self.blocks_high * to_block, self.list_cells as f64 * self.cell, self.lo)
    }

    /// The block grid, as (blocks wide, blocks high, the block's side in mm, the grid's corner).
    pub fn blocks(&self) -> (usize, usize, f64, Point2<f64>) {
        (self.blocks_wide, self.blocks_high, BLOCK as f64 * self.cell, self.lo)
    }

    /// Whether the block `(bi, bj)` stores fine samples.
    pub fn stores(&self, bi: usize, bj: usize) -> bool {
        self.page[bj * self.blocks_wide + bi] != NO_BLOCK
    }

    /// The same grid over any exact distance in a plane, of which a profile's is the first and
    /// a wall's the second.
    ///
    /// `bounds` is the box the zero set lies in, and `distance` the exact reading at a point.
    /// **What the grid needs of it is what the margins were worked out from, and nothing about
    /// a boundary of points**: that it is exact where it is sampled, and that it rises no faster
    /// than a millimetre a millimetre. The first is what makes the band's choice of blocks
    /// tight, the second what makes half a cell's diagonal enough to subtract, and the box is
    /// what the reading outside the grid leans on. A sampled function that is itself a grid, or
    /// a bound rather than a distance, would satisfy the type and none of the three.
    pub(crate) fn of(
        bounds: (Point2<f64>, Point2<f64>),
        distance: impl Fn(Point2<f64>) -> f64 + Sync,
        cells: usize,
        reads: (f64, f64),
    ) -> Self {
        // Coarsen until the band fits the budget, rather than storing a band that stops short.
        // Laying the grid out and choosing the blocks is cheap -- one walk per block corner --
        // and each halving makes the next attempt four times cheaper, so this settles fast.
        let mut cells = cells.max(2);
        loop {
            let plan = Plan::lay_out(bounds, &distance, cells, reads);
            if plan.kept.len() <= MAX_BLOCKS || cells <= 32 {
                return plan.fill(&distance);
            }
            cells /= 2;
        }
    }

    /// The exact signed distance from the block's own listed segments, where they are near enough
    /// to be the answer, and `None` where they are not -- the shader's `outline_distance_local`,
    /// step for step, so the field read on this side finishes on the outline as a still does.
    ///
    /// **Without it the field the exporter meshes is the grid, and the grid is a bound.** A
    /// reading less its margin is never more than the truth, which is right for a ray and wrong
    /// for an output: every baked wall stands out by up to a margin, all of them the same way.
    /// Measured on a reference part at the coarser export presets: a cut 0.3 % larger than drawn,
    /// and the part 1.1 to 1.3 % short of its own volume, from walls that each sat about 0.2 mm
    /// proud. The sign at a vertex is the two edges' outward normals summed, as the shader takes
    /// it, which is exact for a polygon and needs no walk round the whole outline.
    pub fn outline_distance_local(&self, q: Point2<f64>, points: &[Point2<f64>]) -> Option<f64> {
        let n = points.len();
        if self.segs.is_empty() || n < 3 {
            return None;
        }
        let x = (q.x - self.lo.x) / self.cell;
        let y = (q.y - self.lo.y) / self.cell;
        if x < 0.0 || y < 0.0 || x >= (self.wide - 1) as f64 || y >= (self.high - 1) as f64 {
            return None;
        }
        let (lists_wide, lists_high, _, _) = self.lists();
        let ci = ((x / self.list_cells as f64).floor() as usize).min(lists_wide - 1);
        let cj = ((y / self.list_cells as f64).floor() as usize).min(lists_high - 1);
        let k = cj * lists_wide + ci;
        let (first, count) = (self.segs[2 * k] as usize, self.segs[2 * k + 1] as usize);
        let next = |i: usize| if i + 1 == n { 0 } else { i + 1 };
        let mut best = (f64::INFINITY, 0usize, 0.0f64);
        for &i in &self.seglist[first..first + count] {
            let i = i as usize;
            let (a, b) = (points[i], points[next(i)]);
            let ab = b - a;
            let len2 = ab.norm_squared();
            if len2 <= 0.0 {
                continue;
            }
            let t = ((q - a).dot(&ab) / len2).clamp(0.0, 1.0);
            let d = (q - (a + ab * t)).norm();
            if d < best.0 {
                best = (d, i, t);
            }
        }
        let (d, i, t) = best;
        if !(d <= self.list_reach) {
            return None;
        }
        let (a, b) = (points[i], points[next(i)]);
        let inside = if t > 1e-5 && t < 1.0 - 1e-5 {
            let left = (b.x - a.x) * (q.y - a.y) - (b.y - a.y) * (q.x - a.x) > 0.0;
            left == self.ccw
        } else {
            let (v, e_in, e_out) = if t <= 1e-5 {
                (a, a - points[if i == 0 { n - 1 } else { i - 1 }], b - a)
            } else {
                (b, b - a, points[next(next(i))] - b)
            };
            let outward = |e: nalgebra::Vector2<f64>| {
                let o = if self.ccw { nalgebra::Vector2::new(e.y, -e.x) } else { nalgebra::Vector2::new(-e.y, e.x) };
                o.try_normalize(0.0).unwrap_or_else(nalgebra::Vector2::zeros)
            };
            (q - v).dot(&(outward(e_in) + outward(e_out))) < 0.0
        };
        Some(if inside { -d } else { d })
    }

    /// No grid at all, and the pairs of walls a section carries: what a section too fine to
    /// bake hands the shader, which walks its outline and still reads the pairs
    /// ([`crate::Profile::shader_bake`]). For the shader only -- a reading of it here is
    /// nothing -- and a shader is told by `ShaderBake::wide` being nought.
    pub(crate) fn pairs_only(thin: std::sync::Arc<crate::thin_walls::ThinGrid>) -> Self {
        BakedProfile {
            lo: Point2::origin(),
            cell: 1.0,
            wide: 0,
            high: 0,
            blocks_wide: 0,
            blocks_high: 0,
            coarse: Vec::new(),
            page: Vec::new(),
            fine: Vec::new(),
            margin: 0.0,
            coarse_margin: 0.0,
            segs: Vec::new(),
            seglist: Vec::new(),
            list_cells: BLOCK,
            list_reach: 0.0,
            ccw: true,
            crease_page: Vec::new(),
            crease: Vec::new(),
            thin: Some(thin),
        }
    }

    /// The pairs of walls the section's profile carries, for the shader this is handed to.
    pub(crate) fn set_thin(&mut self, thin: Option<std::sync::Arc<crate::thin_walls::ThinGrid>>) {
        self.thin = thin;
    }

    /// Whether there is a grid here at all: `false` for one that carries a section's pairs of
    /// walls and nothing else ([`Self::pairs_only`]), which the shader walks like any section
    /// without a bake.
    pub fn has_grid(&self) -> bool {
        self.wide > 0
    }

    /// The margin subtracted from a reading near the surface, in millimetres.
    ///
    /// Reported because it is the accuracy of this bake where accuracy matters — the coarse
    /// level's own margin is wider, and applies only where the surface is not.
    pub fn margin(&self) -> f64 {
        self.margin
    }

    /// How many numbers it holds, for anyone weighing a resolution against memory.
    pub fn samples(&self) -> usize {
        self.coarse.len() + self.fine.len() + self.page.len()
    }

    /// How many blocks carry fine data, against how many there are.
    pub fn stored_blocks(&self) -> (usize, usize) {
        (
            self.page.iter().filter(|p| **p != NO_BLOCK).count(),
            self.page.len(),
        )
    }

    /// The whole thing laid out for a shader.
    pub fn for_shader(&self) -> ShaderBake<'_> {
        ShaderBake {
            lo: self.lo,
            cell: self.cell,
            wide: self.wide,
            high: self.high,
            block: BLOCK,
            blocks_wide: self.blocks_wide,
            blocks_high: self.blocks_high,
            margin: self.margin,
            coarse_margin: self.coarse_margin,
            coarse: &self.coarse,
            page: &self.page,
            fine: &self.fine,
            thin: self.thin.as_deref(),
            segs: &self.segs,
            list_cells: self.list_cells,
            seglist: &self.seglist,
            list_reach: self.list_reach,
            ccw: self.ccw,
            crease_page: &self.crease_page,
            crease: &self.crease,
        }
    }

    /// The distance to the profile, never more than the truth.
    pub fn distance(&self, q: Point2<f64>) -> f64 {
        self.read(q, false)
    }

    /// The distance to the outline `points` this was baked from, exact near it and the grid's
    /// bound further off -- what the field reads on this side, where the grid alone would stand
    /// every wall out by its margin (see [`Self::outline_distance_local`]).
    ///
    /// **Two things make the join between the two clean, and both were measured missing.** A
    /// reading that went from exact to the grid's at the edge of the lists stepped by up to two
    /// margins there: 23 mm per millimetre across a drafted wall's contours, which a ray steps
    /// through, and half a millimetre more room than a slot had once the section was cut out,
    /// because past the edge the depth was still being read from a surface a margin away from
    /// the exact one. So past the lists the fine level's margin is taken toward nought, a bound on
    /// the depth as well as the distance -- safe there, since the sign is four margins clear of
    /// changing -- and over the last two margins of the lists' reach the exact reading is blended
    /// into the grid's. Each is a lower bound, so the blend is; the exact one is the larger, so
    /// leaving it can only slow the reading's rise, never speed it.
    pub fn distance_to_outline(&self, q: Point2<f64>, points: &[Point2<f64>]) -> f64 {
        if self.segs.is_empty() {
            return self.distance(q);
        }
        let Some(exact) = self.outline_distance_local(q, points) else {
            return self.read(q, true);
        };
        let blend = 2.0 * self.margin;
        let toward_exact = ((self.list_reach - exact.abs()) / blend).clamp(0.0, 1.0);
        if toward_exact >= 1.0 {
            return exact;
        }
        toward_exact * exact + (1.0 - toward_exact) * self.read(q, true)
    }

    /// The grid's reading, with the fine level's margin down on both sides or, `toward_nought`,
    /// off whichever sign the reading has as the coarse level's always is.
    fn read(&self, q: Point2<f64>, toward_nought: bool) -> f64 {
        let last = (self.wide - 1) as f64;
        let tall = (self.high - 1) as f64;
        let x = (q.x - self.lo.x) / self.cell;
        let y = (q.y - self.lo.y) / self.cell;

        let cx = x.clamp(0.0, last);
        let cy = y.clamp(0.0, tall);
        let here = self.sample(cx, cy, toward_nought);

        // **Outside the grid, Pythagoras against the nearest point on it.** The profile lies
        // inside the box and the clamp is componentwise, so on every axis where the query is
        // outside, its gap to any interior point is the gap to the clamp *plus* the clamp's own,
        // with the two the same sign — squaring and summing gives the bound.
        if x < 0.0 || y < 0.0 || x > last || y > tall {
            let away = ((x - cx) * self.cell).hypot((y - cy) * self.cell);
            return away.hypot(here.max(0.0));
        }
        here
    }

    /// Bilinear at a position already on the grid: from the block if there is one, else coarse.
    fn sample(&self, x: f64, y: f64, toward_nought: bool) -> f64 {
        let bi = ((x / BLOCK as f64).floor() as usize).min(self.blocks_wide - 1);
        let bj = ((y / BLOCK as f64).floor() as usize).min(self.blocks_high - 1);
        let start = self.page[bj * self.blocks_wide + bi];
        if start != NO_BLOCK {
            let lx = x - (bi * BLOCK) as f64;
            let ly = y - (bj * BLOCK) as f64;
            let i = (lx.floor() as usize).min(BLOCK - 1);
            let j = (ly.floor() as usize).min(BLOCK - 1);
            let stride = BLOCK + 1;
            let base = start as usize + j * stride + i;
            let read = |k: usize| self.fine[k] as f64;
            let (fx, fy) = (lx - i as f64, ly - j as f64);
            let top = read(base) * (1.0 - fx) + read(base + 1) * fx;
            let bottom = read(base + stride) * (1.0 - fx) + read(base + stride + 1) * fx;
            let here = top * (1.0 - fy) + bottom * fy;
            return if toward_nought && here < 0.0 { here + self.margin } else { here - self.margin };
        }

        // No block here, so the surface is not either: the coarse reading is enough, with the
        // wider margin a wider cell owes.
        let stride = self.blocks_wide + 1;
        let (gx, gy) = (x / BLOCK as f64, y / BLOCK as f64);
        let i = (gx.floor() as usize).min(self.blocks_wide - 1);
        let j = (gy.floor() as usize).min(self.blocks_high - 1);
        let base = j * stride + i;
        let read = |k: usize| self.coarse[k] as f64;
        let (fx, fy) = (gx - i as f64, gy - j as f64);
        let top = read(base) * (1.0 - fx) + read(base + 1) * fx;
        let bottom = read(base + stride) * (1.0 - fx) + read(base + stride + 1) * fx;
        let here = top * (1.0 - fy) + bottom * fy;
        // **Toward nought, not down.** Outside that is the margin subtracted, as it always was.
        // Inside it is the margin taken off the *depth*, where subtracting it made the section
        // deeper than it is — see the head of this file for what that cost a cut.
        if here < 0.0 {
            here + self.coarse_margin
        } else {
            here - self.coarse_margin
        }
    }
}


/// A grid laid out and its band chosen, before the expensive part.
///
/// Separate from filling it because the choice of how fine to be depends on how many blocks the
/// band comes to, and that is only known once the coarse level has been walked. Walking the
/// coarse level is one sample per block corner; filling the fine level is eighty-one per block,
/// so trying a layout costs a small fraction of committing to it.
struct Plan {
    lo: Point2<f64>,
    cell: f64,
    wide: usize,
    high: usize,
    blocks_wide: usize,
    blocks_high: usize,
    coarse: Vec<f32>,
    page: Vec<u32>,
    kept: Vec<usize>,
    margin: f64,
    coarse_margin: f64,
}

impl Plan {
    fn lay_out(
        bounds: (Point2<f64>, Point2<f64>),
        distance: &(impl Fn(Point2<f64>) -> f64 + Sync),
        cells: usize,
        reads: (f64, f64),
    ) -> Self {
        let (lo, hi) = bounds;
        let span = (hi - lo).max().max(1e-6);
        let pad = bake_padding(span, reads);
        // The same rounding the padding used, so the band and the box it sits in are laid out
        // from one number rather than two that agree until they do not.
        let (want_lo, want_hi) = band_range(span, reads);
        let lo = Point2::new(lo.x - pad, lo.y - pad);
        let hi = Point2::new(hi.x + pad, hi.y + pad);

        let cells = cells.max(2);
        let cell = ((hi - lo).max()) / cells as f64;
        let blocks_wide = (((hi.x - lo.x) / cell).ceil() as usize).div_ceil(BLOCK).max(1);
        let blocks_high = (((hi.y - lo.y) / cell).ceil() as usize).div_ceil(BLOCK).max(1);
        let wide = blocks_wide * BLOCK + 1;
        let high = blocks_high * BLOCK + 1;

        let at = |i: usize, j: usize| Point2::new(lo.x + i as f64 * cell, lo.y + j as f64 * cell);

        // The coarse level first: one sample per block corner, over the whole box.
        //
        // **In parallel, because every sample is an independent walk of the boundary** and the
        // walk is linear in the segment count -- so a tessellated curve makes this the whole
        // cost of a bake. Measured on a 500-segment loop at the finest display setting: 2445 ms
        // in one thread. Nothing here reads another sample, so there is no order to keep.
        let across = blocks_wide + 1;
        let mut coarse = vec![0.0f32; across * (blocks_high + 1)];
        coarse.par_iter_mut().enumerate().for_each(|(k, v)| {
            *v = distance(at((k % across) * BLOCK, (k / across) * BLOCK)) as f32;
        });

        let margin = cell * std::f64::consts::SQRT_2 * 0.5;
        let coarse_margin = margin * BLOCK as f64;

        // Then the fine level, only where a contour the caller reads can pass. A block's own
        // corners settle that exactly: every point in a block is within one diagonal of a
        // corner, so a block whose values all sit a diagonal clear of the wanted range cannot
        // contain any of it. Tight rather than generous, and it can be, because these samples
        // are the boundary walked exactly -- `coarse_margin` is what interpolating *between*
        // them costs at read time and has no business in this test. Adding it here made the
        // band two-thirds of the box.
        let reach = (BLOCK as f64 * cell) * std::f64::consts::SQRT_2;
        let per_block = (BLOCK + 1) * (BLOCK + 1);
        let mut page = vec![NO_BLOCK; blocks_wide * blocks_high];
        let mut kept: Vec<usize> = Vec::new();
        for bj in 0..blocks_high {
            for bi in 0..blocks_wide {
                let corners = [
                    coarse[bj * across + bi] as f64,
                    coarse[bj * across + bi + 1] as f64,
                    coarse[(bj + 1) * across + bi] as f64,
                    coarse[(bj + 1) * across + bi + 1] as f64,
                ];
                let low = corners.iter().fold(f64::INFINITY, |a, v| a.min(*v));
                let high = corners.iter().fold(f64::NEG_INFINITY, |a, v| a.max(*v));
                if low - reach > want_hi || high + reach < want_lo {
                    continue;
                }
                page[bj * blocks_wide + bi] = (kept.len() * per_block) as u32;
                kept.push(bj * blocks_wide + bi);
            }
        }

        Self {
            lo,
            cell,
            wide,
            high,
            blocks_wide,
            blocks_high,
            coarse,
            page,
            kept,
            margin,
            coarse_margin,
        }
    }

    fn fill(self, distance: &(impl Fn(Point2<f64>) -> f64 + Sync)) -> BakedProfile {
        let stride = BLOCK + 1;
        let per_block = stride * stride;
        let at = |i: usize, j: usize| {
            Point2::new(self.lo.x + i as f64 * self.cell, self.lo.y + j as f64 * self.cell)
        };
        // One sample past the block's own edge in each direction, so interpolating inside a
        // block never has to reach into the next one.
        let mut fine = vec![0.0f32; self.kept.len() * per_block];
        let blocks_wide = self.blocks_wide;
        fine.par_chunks_mut(per_block).zip(self.kept.par_iter()).for_each(
            |(block, at_block)| {
                let (bi, bj) = (at_block % blocks_wide, at_block / blocks_wide);
                for j in 0..=BLOCK {
                    for i in 0..=BLOCK {
                        block[j * stride + i] =
                            distance(at(bi * BLOCK + i, bj * BLOCK + j)) as f32;
                    }
                }
            },
        );

        BakedProfile {
            lo: self.lo,
            cell: self.cell,
            wide: self.wide,
            high: self.high,
            blocks_wide: self.blocks_wide,
            blocks_high: self.blocks_high,
            coarse: self.coarse,
            page: self.page,
            fine,
            segs: Vec::new(),
            seglist: Vec::new(),
            list_cells: BLOCK,
            list_reach: 0.0,
            ccw: true,
            crease_page: Vec::new(),
            crease: Vec::new(),
            thin: None,
            margin: self.margin,
            coarse_margin: self.coarse_margin,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Near its outline a bake reads the outline, out to the contours it is baked for** (backlog
    /// item 142). The grid alone is a bound, short by its margin everywhere, so a wall meshed off it
    /// stands proud by that much; the exact read from the block's own segments is the walk's own
    /// number. Read on the outline, inside and out, and at a drafted wall's contour 3 mm off; the
    /// grid's own reading is the control, short by more than a hundredth somewhere.
    #[test]
    fn near_its_outline_a_bake_reads_the_outline_out_to_its_contours() {
        let n = 240;
        let ring: Vec<Point2<f64>> = (0..n)
            .map(|i| {
                let a = i as f64 / n as f64 * std::f64::consts::TAU;
                Point2::new(20.0 * a.cos(), 13.0 * a.sin())
            })
            .collect();
        let profile = Profile::new(ring).unwrap();
        let reads = (0.0, 3.0);
        let cells = bake_cells(40.0, 0.8, reads).expect("bakes");
        let baked = BakedProfile::new(&profile, cells, reads);
        let mut short = 0.0f64;
        for i in 0..997 {
            let a = i as f64 * 0.0063;
            for off in [-0.4, 0.0, 0.3, 1.7, 3.0] {
                let q = Point2::new((20.0 + off) * a.cos(), (13.0 + off) * a.sin());
                let walked = profile.walk(q);
                let read = baked.distance_to_outline(q, profile.points());
                assert!((read - walked).abs() < 1e-9, "at {q:?} the bake reads {read} where the outline is {walked}");
                short = short.max(walked - baked.distance(q));
            }
        }
        assert!(short > 0.01, "the grid alone should be short somewhere, and was short by at most {short}");
    }

    /// The lens of the owner's wing, with its three sharp corners, drawn anticlockwise.
    fn lens() -> Profile {
        Profile::new(vec![
            Point2::new(-20.0, 0.0),
            Point2::new(0.0, -4.35),
            Point2::new(20.0, 0.0),
            Point2::new(10.0, 5.0),
            Point2::new(0.0, 12.3),
            Point2::new(-10.0, 5.0),
        ])
        .unwrap()
    }

    /// An aerofoil of `n` segments, 250 mm long: blunt at one end and drawn to a thin wedge at
    /// the other, its walls smooth between.
    fn aerofoil(n: usize) -> Profile {
        Profile::new(
            (0..n)
                .map(|i| {
                    let a = i as f64 / n as f64 * std::f64::consts::TAU;
                    let taper = 0.5 * (1.0 + a.cos());
                    Point2::new(125.0 * a.cos(), 15.0 * a.sin() * (0.15 + 0.85 * taper))
                })
                .collect(),
        )
        .unwrap()
    }

    /// **The nearest segment to any point within reach of the outline is in its cell's list, and
    /// the lists are short** (backlog item 115). The lens at the bake Full gives it: over a
    /// lattice of points in every cell of a stored block, the segment a walk of the whole outline
    /// finds nearest is listed wherever it is within the reach, which is all the exact read asks
    /// of a list -- and no cell lists more than a handful, which is what makes that read cheap.
    /// The outline's turn is read as anticlockwise, which is how it was drawn.
    #[test]
    fn the_nearest_segment_to_a_point_within_reach_is_in_its_cells_list() {
        let lens = lens();
        let baked = BakedProfile::new(&lens, 1765, (0.0, 3.0));
        assert!(baked.ccw, "drawn anticlockwise");
        let (stored, longest) = nearest_is_listed(&baked, lens.points());
        assert!(stored > 100, "{stored} cells in stored blocks");
        assert!(longest <= 6, "the longest list is {longest} segments of six");
    }

    /// **A reach of tens of millimetres does not make the lists long** -- the fault this listing
    /// had. A fillet reads a section far off its outline, the reach follows it, and a list of
    /// everything within the reach of a block was most of the outline: on an aerofoil of 240
    /// segments read 90 mm off, 133 a block where the walls are. Listed by what can be nearest it
    /// is 8.5, and still every point's nearest segment.
    #[test]
    fn a_long_reach_does_not_make_the_lists_long() {
        let n = 240;
        let profile = aerofoil(n);
        let reads = (-90.0, 90.0);
        let cells = bake_cells(250.0, 1.6, reads).expect("bakes");
        let baked = BakedProfile::new(&profile, cells, reads);
        assert!(baked.list_reach > 90.0, "the reach follows what is read: {}", baked.list_reach);
        nearest_is_listed(&baked, profile.points());
        let (mean, was, on_walls) = lists_on_the_walls(&baked, &profile);
        assert!(on_walls > 100, "{on_walls} cells on the walls");
        assert!(was > 100.0, "the premise: within the reach of a cell on a wall lie {was:.0} segments of {n}");
        assert!(mean < 16.0, "a cell on a wall lists {mean:.0} segments of {n}, where the reach holds {was:.0}");
    }

    /// **A coarse bake's lists are as short as a fine one's.** A list is as long as the segments
    /// within about a cell of its cell, so on the grid a picture in flight is drawn from -- four
    /// times the settled tolerance -- a list a block was most of a wall again, and the exact read
    /// cost a moving frame three times itself. The lists take a grid of their own, finer than the
    /// blocks where the blocks are wide: the same aerofoil at four times the tolerance lists
    /// what the settled one does, where a block to a list would hold several times that.
    #[test]
    fn a_coarse_bakes_lists_are_as_short_as_a_fine_ones() {
        let n = 240;
        let profile = aerofoil(n);
        let reads = (-30.0, 30.0);
        let settled = BakedProfile::new(&profile, bake_cells(250.0, 1.6, reads).expect("bakes"), reads);
        let in_flight = BakedProfile::new(&profile, bake_cells(250.0, 12.8, reads).expect("bakes"), reads);
        assert_eq!(settled.list_cells, BLOCK, "a settled bake keeps a block to a list");
        assert!(in_flight.list_cells < BLOCK, "a coarse one divides its blocks: {}", in_flight.list_cells);
        nearest_is_listed(&in_flight, profile.points());
        let (fine, _, _) = lists_on_the_walls(&settled, &profile);
        let (coarse, _, on_walls) = lists_on_the_walls(&in_flight, &profile);
        assert!(on_walls > 20, "{on_walls} cells on the walls");
        // The control: the same bake with a block to a list, which is what it was.
        let (_, _, a_block) = in_flight.lists_at(profile.points(), in_flight.list_reach, BLOCK);
        assert!(a_block > 40.0, "the premise: a block of the coarse bake lists {a_block:.0} segments on the outline");
        assert!(coarse < 2.0 * fine + 4.0, "the coarse bake lists {coarse:.0} a cell on a wall and the settled one {fine:.0}");
    }

    /// **The lists reach as far as a ray lands and no further.** A bake made for the display is
    /// read 60 mm and more off its outline by the occlusion, and nothing lands out there: listed
    /// to that, every step of a reflected ray through the open space about a part walked a list.
    /// Made to where a ray lands, a cell beyond it lists nothing, and within it every point's
    /// nearest segment is still listed.
    #[test]
    fn the_lists_reach_as_far_as_a_ray_lands_and_no_further() {
        let profile = aerofoil(240);
        let (reads, lands) = ((-90.0, 90.0), (-8.0, 0.0));
        let cells = bake_cells(250.0, 1.6, reads).expect("bakes");
        let display = BakedProfile::landing(&profile, cells, reads, lands);
        let field = BakedProfile::new(&profile, cells, reads);
        assert!((display.list_reach - (8.0 + LIST_REACH * display.margin())).abs() < 1e-9);
        assert_eq!(display.stored_blocks(), field.stored_blocks(), "the band is the display's either way");
        nearest_is_listed(&display, profile.points());
        let (wide, high, side, lo) = display.lists();
        let (mut beyond, mut listing) = (0, 0);
        for cj in 0..high {
            for ci in 0..wide {
                let centre = Point2::new(lo.x + (ci as f64 + 0.5) * side, lo.y + (cj as f64 + 0.5) * side);
                if profile.walk(centre).abs() > display.list_reach + side {
                    beyond += 1;
                    listing += usize::from(!display.listed_in(ci, cj).is_empty());
                }
            }
        }
        assert!(beyond > 1000, "{beyond} cells beyond the reach");
        assert_eq!(listing, 0, "of {beyond} cells beyond where a ray lands, {listing} list segments");
        assert!(display.seglist.len() * 4 < field.seglist.len(), "{} entries against {}", display.seglist.len(), field.seglist.len());
    }

    /// **A crease in the distance is marked, and a smooth wall is not.** The lens's three corners
    /// each send a ridge inward along their bisector, where the grid's gradient is a mixture of
    /// two walls'; those are marked whole. Its straight walls, and an ellipse's curved one with a
    /// joint every degree and a half, are not: the grid's gradient is right there, and reading a
    /// polyline's own facets instead is what bands a curved wall.
    #[test]
    fn a_crease_in_the_distance_is_marked_and_a_smooth_wall_is_not() {
        let lens = lens();
        let baked = BakedProfile::new(&lens, 1765, (-3.0, 3.0));
        let (creased, stored) = baked.creased_blocks();
        assert!(creased > 0 && creased < stored, "{creased} of {stored} blocks carry a crease");
        // Along the bisector in from the corner at (-20, 0), between the walls to (0, -4.35)
        // and (-10, 5): equally far from both, which is where the ridge is.
        let toward = |p: (f64, f64)| (Point2::new(p.0, p.1) - Point2::new(-20.0, 0.0)).normalize();
        let bisector = (toward((0.0, -4.35)) + toward((-10.0, 5.0))).normalize();
        for along in [0.5, 1.0, 2.0, 4.0] {
            let q = Point2::new(-20.0, 0.0) + bisector * along;
            assert!(lens.walk(q) < 0.0, "the premise: {q:?} is inside");
            assert_eq!(baked.crease_weight(q), 1.0, "on the ridge {along} mm in from the corner");
        }
        // The middle of each straight wall, on it and a millimetre either side.
        let points = lens.points();
        for i in 0..points.len() {
            let (a, b) = (points[i], points[(i + 1) % points.len()]);
            let normal = nalgebra::Vector2::new((b - a).y, -(b - a).x).normalize();
            for off in [-1.0, 0.0, 1.0] {
                let q = a + (b - a) * 0.5 + normal * off;
                assert_eq!(baked.crease_weight(q), 0.0, "the middle of wall {i}, {off} mm off it");
            }
        }
        // A curved wall, a joint every degree and a half: nothing on it is a crease.
        let ring = Profile::new(
            (0..240)
                .map(|i| {
                    let a = i as f64 / 240.0 * std::f64::consts::TAU;
                    Point2::new(20.0 * a.cos(), 13.0 * a.sin())
                })
                .collect(),
        )
        .unwrap();
        let reads = (-1.0, 1.0);
        let baked = BakedProfile::new(&ring, bake_cells(40.0, 0.8, reads).expect("bakes"), reads);
        for i in 0..997 {
            let a = i as f64 * 0.0063;
            for off in [-0.5, 0.0, 0.5] {
                let q = Point2::new((20.0 + off) * a.cos(), (13.0 + off) * a.sin());
                assert_eq!(baked.crease_weight(q), 0.0, "the ellipse's wall at {q:?}");
            }
        }
    }

    /// How long a list is where the walls are -- the cells a ray lands in -- and how many
    /// segments lie within the reach of such a cell, which is what a list was: the means, and
    /// over how many cells.
    fn lists_on_the_walls(baked: &BakedProfile, profile: &Profile) -> (f64, f64, usize) {
        let points = profile.points();
        let n = points.len();
        let (wide, high, side, lo) = baked.lists();
        let (mut on_walls, mut listed, mut in_reach) = (0usize, 0usize, 0usize);
        for cj in 0..high {
            for ci in 0..wide {
                let clo = Point2::new(lo.x + ci as f64 * side, lo.y + cj as f64 * side);
                let chi = Point2::new(clo.x + side, clo.y + side);
                let centre = Point2::new(clo.x + 0.5 * side, clo.y + 0.5 * side);
                if !baked.listed_in(ci, cj).is_empty() && profile.walk(centre).abs() <= side {
                    on_walls += 1;
                    listed += baked.listed_in(ci, cj).len();
                    in_reach += (0..n)
                        .filter(|i| segment_box_distance(points[*i], points[(*i + 1) % n], clo, chi) <= baked.list_reach)
                        .count();
                }
            }
        }
        (listed as f64 / on_walls.max(1) as f64, in_reach as f64 / on_walls.max(1) as f64, on_walls)
    }

    /// Over a lattice of points in every list cell of a stored block: the segment nearest each,
    /// by a walk of the whole outline, is in the cell's list wherever it is within the bake's
    /// reach. Returns how many such cells there are and the longest list.
    fn nearest_is_listed(baked: &BakedProfile, points: &[Point2<f64>]) -> (usize, usize) {
        let (wide, high, side, lo) = baked.lists();
        let per_block = BLOCK / baked.list_cells;
        let n = points.len();
        let (mut stored, mut longest) = (0, 0);
        for cj in 0..high {
            for ci in 0..wide {
                let listed = baked.listed_in(ci, cj);
                if !baked.stores(ci / per_block, cj / per_block) {
                    assert!(listed.is_empty());
                    continue;
                }
                stored += 1;
                longest = longest.max(listed.len());
                for s in 0..=6 {
                    for t in 0..=6 {
                        let q = Point2::new(lo.x + (ci as f64 + s as f64 / 6.0) * side, lo.y + (cj as f64 + t as f64 / 6.0) * side);
                        let to = |i: usize| {
                            let (a, b) = (points[i], points[(i + 1) % n]);
                            let ab = b - a;
                            let along = ((q - a).dot(&ab) / ab.norm_squared()).clamp(0.0, 1.0);
                            (q - (a + ab * along)).norm()
                        };
                        let nearest = (0..n).map(to).fold(f64::INFINITY, f64::min);
                        if nearest > baked.list_reach {
                            continue;
                        }
                        let found = listed.iter().map(|i| to(*i as usize)).fold(f64::INFINITY, f64::min);
                        assert!(
                            found <= nearest + 1e-9,
                            "cell ({ci}, {cj}) at {q:?}: the nearest segment is {nearest:.4} mm off and the nearest listed {found:.4}",
                        );
                    }
                }
            }
        }
        (stored, longest)
    }

    fn square(half: f64) -> Profile {
        Profile::new(vec![
            Point2::new(-half, -half),
            Point2::new(half, -half),
            Point2::new(half, half),
            Point2::new(-half, half),
        ])
        .expect("a square is a profile")
    }

    /// A baked profile never says a point is further from the boundary than it is.
    ///
    /// **The property everything else depends on.** A ray marches by the distance it is told, so
    /// a reading that is too large steps straight through the surface — the failure is a hole in
    /// the model, not a rough edge. Interpolation overstates across a crease by its nature, which
    /// is why the margins exist, and this is what says they are enough. Over both levels at once:
    /// near the boundary, where the fine blocks answer, and far from it, where the coarse grid
    /// does — and the join between them, which is the part a two-level scheme gets wrong.
    ///
    /// **From outside, and from inside.** This asserted `told <= truth` for every point until
    /// 2026-10-02, which reads as "never overstates" and for a point inside the profile means
    /// the opposite: a told depth of 24 mm against a true one of 20 passes it. A section cut
    /// out of a block is marched by exactly that depth. So it is said per side: outside, the
    /// reading is no more than the distance; inside, the depth is no more than the true depth
    /// wherever the coarse level answers, and within two fine margins of it in the band, where
    /// the margin is kept one-sided so the section has one surface.
    #[test]
    fn a_baked_profile_never_overstates_the_distance() {
        let exact = square(20.0);
        // Twice, because at the first resolution a block is a fifth of the square across and the
        // band is the whole of its inside: nothing in there is answered by the coarse level, so
        // the coarse level's depth went untested for as long as this was the only grid tried.
        for (cells, wants_deep) in [(64, false), (256, true)] {
            let baked = BakedProfile::new(&exact, cells, (0.0, 0.0));

            let (mut over_outside, mut over_inside, mut over_deep) = (0.0f64, 0.0f64, 0.0f64);
            let mut worst_near: f64 = 0.0;
            // Deeper than the fine band can reach: a block's diagonal past the surface, and a
            // second for the block the probe itself is in.
            let band = baked.margin() * 2.0 * (BLOCK as f64) * 2.0;
            let mut deep_points = 0;
            for i in 0..200 {
                for j in 0..200 {
                    let q = Point2::new(-40.0 + i as f64 * 0.4, -40.0 + j as f64 * 0.4);
                    let told = baked.distance(q);
                    let truth = exact.distance(q);
                    if truth >= 0.0 {
                        over_outside = over_outside.max(told - truth);
                    } else {
                        over_inside = over_inside.max(told.abs() - truth.abs());
                        if truth < -band {
                            deep_points += 1;
                            over_deep = over_deep.max(told.abs() - truth.abs());
                        }
                    }
                    // Near the surface is where the fine level answers and where the accuracy
                    // claim applies; further out the coarse level is deliberately looser.
                    if truth.abs() < 3.0 {
                        worst_near = worst_near.max(truth - told);
                    }
                }
            }
            assert!(over_outside <= 0.0, "{cells} cells: overstated by {over_outside:.4} mm outside");
            assert!(
                !wants_deep || deep_points > 100,
                "{cells} cells: only {deep_points} probes were past the band, so the coarse \
                 level's depth was not tested",
            );
            assert!(
                over_deep <= 0.0,
                "{cells} cells: claimed {over_deep:.4} mm more depth than there is, past the band",
            );
            assert!(
                over_inside <= baked.margin() * 2.0,
                "{cells} cells: claimed {over_inside:.4} mm more depth than there is, against a \
                 margin of {:.4}",
                baked.margin(),
            );
            assert!(
                worst_near < baked.margin() * 3.0,
                "{cells} cells: understated by {worst_near:.4} mm near the surface, against a \
                 margin of {:.4}",
                baked.margin(),
            );
        }
    }

    /// The sign survives baking, which is what says a solid is still solid.
    #[test]
    fn a_baked_profile_agrees_about_inside_and_outside() {
        let exact = square(20.0);
        let baked = BakedProfile::new(&exact, 128, (0.0, 0.0));
        for (q, inside) in [
            (Point2::new(0.0, 0.0), true),
            (Point2::new(10.0, 10.0), true),
            (Point2::new(30.0, 0.0), false),
            (Point2::new(0.0, -35.0), false),
        ] {
            assert_eq!(baked.distance(q) < 0.0, inside, "at {q:?}");
        }
    }

    /// The fine level follows the boundary, so most of the box holds nothing.
    ///
    /// **The whole reason for two levels.** A dense grid fine enough to matter is unaffordable
    /// and a band of the same fineness is not, but only while the band stays a band. If this ever
    /// stops holding, the bake has quietly become a square again — and the memory would say so
    /// long before anybody noticed the pictures.
    #[test]
    fn only_the_blocks_the_boundary_passes_through_are_stored() {
        // At a fine resolution, which is the regime a band exists for. A block is wide enough
        // to be a fair share of a coarse grid, so at 128 cells the band *is* most of the box and
        // the two levels buy nothing -- the saving arrives as the grid gets finer, because the
        // band's width stays a few blocks while the box grows as the square of the resolution.
        let baked = BakedProfile::new(&square(20.0), 1024, (0.0, 0.0));
        let (stored, total) = baked.stored_blocks();
        assert!(
            stored * 5 < total,
            "stored {stored} blocks of {total}: the band is not a band",
        );
    }
}

// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! A field written as arithmetic -- the Expression block's value on the CPU (backlog item 40,
//! the expression field spec §3).
//!
//! **The contract is the spec.** `ScalarField::distance` must never overestimate the distance,
//! and an arbitrary expression honours that by construction nowhere, so the value is the
//! expression over its divisor `k` -- the bound on how fast it changes per millimetre that the
//! person supplies, one for a field written in the distance idiom -- and cut to its region by a
//! box, which is what bounds the trace and what makes `x` alone finite enough to draw. What
//! it claims, distance or lower bound, is the person's claim too, and the verify action is how
//! it is checked ([`crate::gradient_deviation`], [`crate::overstatement`]).
//!
//! **Emitted as written, nothing clamped.** `log` of a negative is not a number here, exactly as
//! in the shader; a value that is not finite is reported as the largest distance there is, so a
//! ray meets no surface in it rather than a NaN that blanks the viewport, and the verify action
//! counts such points so the person is told where their formula has no value.

use crate::{Normalization, ScalarField};
use fieldform_scene::{Document, Expr, Expression, Node, ParamId, Program, WrittenClaim, WrittenDivisor};
use nalgebra::{Point3, Vector3};
use rayon::prelude::*;
use std::collections::HashMap;

/// **How far from one a measured slope may stand and the text still be read as written to rise
/// a millimetre a millimetre.** A text in the distance idiom measures one to nine places, and
/// has to be divided by exactly one: a margin on it would make every written distance read
/// short of itself and every blend against it a little wide.
pub const UNIT_SLOPE: f64 = 2e-3;

/// **What a measured slope that is not one is taken up by**, for what the measurement did not
/// land on. The search reads the slope at [`SLOPE_LATTICE`]³ places of a lattice that reaches
/// the region's faces, where a polynomial is steepest, and [`SLOPE_SCATTER`] scattered through
/// it, and climbs from the steepest [`SLOPE_CLIMBS`] of them; `written_divisor_probe` holds what
/// that finds to a reading at every node of a lattice a hundred and sixty a side, and the table
/// in it is what this number was chosen from.
pub const SLOPE_MARGIN: f64 = 0.02;

/// Places a side of the lattice the search for the steepest slope starts from.
pub const SLOPE_LATTICE: usize = 9;
/// Places scattered through the region beside the lattice's.
pub const SLOPE_SCATTER: usize = 1800;
/// How many of the steepest places found are climbed from.
pub const SLOPE_CLIMBS: usize = 8;

/// The slope of `expression`'s value at `p`, its parameters as `values`: the length of its
/// gradient, by central differences `h` either side. `None` where a reading has no value.
///
/// Read through `program`, the text laid out once for the thousands of readings a measurement
/// takes: the same values as the tree's, to the bit ([`Program`]).
fn slope_at(program: &Program, p: Point3<f64>, h: f64) -> Option<f64> {
    let raw = |q: Point3<f64>| program.value_at([q.x, q.y, q.z]).filter(|v| v.is_finite());
    let along = |axis: usize| -> Option<f64> {
        let mut o = Vector3::zeros();
        o[axis] = h;
        Some((raw(p + o)? - raw(p - o)?) / (2.0 * h))
    };
    let slope = Vector3::new(along(0)?, along(1)?, along(2)?).norm();
    slope.is_finite().then_some(slope)
}

/// How many times as long the step is that a slope is read over again, to tell it from a jump.
const JUMP_STEP: f64 = 8.0;

/// **Over how many times the wider reading a slope is a jump.** Read over a step eight times as
/// long, a slope is the same slope, and across a crease something between the slopes either
/// side, never under half the steeper; a jump is an eighth, since the same difference is
/// divided by eight times the step.
const JUMP_RATIO: f64 = 4.0;

/// Whether the `slope` read at `p` over a step of `h` is a jump in the value and not a slope:
/// see [`JUMP_RATIO`]. A reading that is rounding and nothing else is one by the same test,
/// which is right: neither is a rate a divisor can cover.
fn jumps_at(program: &Program, p: Point3<f64>, h: f64, slope: f64) -> bool {
    slope_at(program, p, h * JUMP_STEP).is_some_and(|wide| slope > JUMP_RATIO * wide)
}

/// What [`steepest_slope`] found of a text over its region.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Steepest {
    /// The steepest the value rises, a millimetre, and where in the block's own frame. `None`
    /// where the text has no value anywhere it was read, or rises nowhere.
    pub slope: Option<(f64, Point3<f64>)>,
    /// A place where the value jumps, where one was met among the steepest read. A jump is
    /// not a slope and no divisor covers it, so it is left out of the slope and reported.
    pub jump: Option<Point3<f64>>,
}

/// **The steepest the text's value rises over its region, a millimetre, and where**: the
/// number its divisor has to cover, and the place in the block's own frame, which is what tells
/// a person whose field reads short whether the steep place is on their shape or in a corner of
/// a region drawn too large.
///
/// **A jump is not a slope.** A text that switches by `sign` or `floor` can step from one value
/// to another, and a difference taken across the step reads as a slope of millions that grows
/// as the step shrinks; divided by that the field would read nought everywhere. So a place is
/// read again over a longer step, and one whose slope does not stand is left out and reported
/// ([`Steepest::jump`]). Whether a jump breaks the claim is the verify action's to say: one that
/// steps towards the surface does, and one off away from it harms nothing.
///
/// Measured, not proved, as a thin wall's rate is. The slope is read on a lattice that
/// includes the region's faces, edges and corners and at places scattered through it, and
/// the steepest few are climbed from by a search that tries a step each way along each axis
/// and halves the step when none is steeper -- so a steepest place between the places read is
/// reached and not merely neighboured. The same places every time, so the same text over the
/// same numbers measures the same to the bit, on whichever thread.
///
/// **What it does not find is a steep place smaller than the places are apart** -- a bump
/// under a millimetre across in a region of sixty read as if it were not there
/// (`written_divisor_probe`) -- and a slope with no limit, a root at nought, is read as
/// whatever the differences make of it. The verify action is still how a claim is checked.
pub fn steepest_slope(
    expression: &Expression,
    values: &HashMap<ParamId, f64>,
    size: Vector3<f64>,
) -> Steepest {
    let half = size * 0.5;
    let span = size.max();
    let program = &expression.program(&|id| values.get(&id).copied());
    // Small against any feature a text can have at a size worth drawing, and large against
    // what a double loses of a value the size of the region.
    let h = (span * 1e-6).max(1e-9);
    let n = SLOPE_LATTICE;
    let lattice = (0..n * n * n).map(|i| {
        let at = |k: usize| -1.0 + 2.0 * k as f64 / (n - 1) as f64;
        Vector3::new(at(i % n), at(i / n % n), at(i / (n * n)))
    });
    // The additive recurrence on the plastic number's powers: even through a box, and off
    // every lattice a text is likely to have been written on.
    let scatter = (1..=SLOPE_SCATTER).map(|i| {
        let u = |a: f64| 2.0 * (i as f64 * a).fract() - 1.0;
        Vector3::new(u(0.819_172_513_396_164_4), u(0.671_043_606_703_789_2), u(0.549_700_477_901_970_3))
    });
    let places: Vec<Point3<f64>> = lattice.chain(scatter).map(|u| Point3::from(u.component_mul(&half))).collect();
    let mut found: Vec<(f64, usize)> = places
        .par_iter()
        .enumerate()
        .filter_map(|(i, p)| slope_at(program, *p, h).map(|s| (s, i)))
        .collect();
    // Steepest first, and by place where two are as steep, so the order is the same every run.
    found.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let first = half / (n - 1) as f64 * 2.0;
    // The steepest that are slopes, in order; what is passed over on the way is a jump.
    let mut jump = None;
    let mut starts = Vec::with_capacity(SLOPE_CLIMBS);
    for (slope, i) in &found {
        if starts.len() == SLOPE_CLIMBS {
            break;
        }
        if jumps_at(program, places[*i], h, *slope) {
            jump.get_or_insert(places[*i]);
        } else {
            starts.push((*slope, *i));
        }
    }
    let slope = starts
        .par_iter()
        .map(|(start, i)| {
            let (mut best, mut at, mut step) = (*start, places[*i], first);
            // Forty halvings of a ninth of the region is past what a double tells apart.
            for _ in 0..80 {
                if step.max() < h {
                    break;
                }
                let mut moved = None;
                for axis in 0..3 {
                    for way in [-1.0, 1.0] {
                        let mut q = at;
                        q[axis] = (q[axis] + way * step[axis]).clamp(-half[axis], half[axis]);
                        if let Some(s) = slope_at(program, q, h)
                            && s > moved.map_or(best, |(s, _)| s)
                            && !jumps_at(program, q, h, s)
                        {
                            moved = Some((s, q));
                        }
                    }
                }
                match moved {
                    Some((s, q)) => (best, at) = (s, q),
                    None => step *= 0.5,
                }
            }
            (best, at)
        })
        // The first of two as steep, so the place is the same every run too.
        .reduce_with(|a, b| if b.0 > a.0 { b } else { a })
        .filter(|(slope, _)| *slope > 1e-12);
    Steepest { slope, jump }
}

/// The divisor a measured slope asks for: one for a text that rises a millimetre a millimetre
/// to within [`UNIT_SLOPE`] and for one that does not rise at all, and otherwise the slope
/// and [`SLOPE_MARGIN`] of it again.
pub fn divisor_for_slope(slope: Option<f64>) -> f64 {
    match slope {
        Some(s) if (s - 1.0).abs() <= UNIT_SLOPE => 1.0,
        Some(s) if s > 1e-12 && s.is_finite() => s * (1.0 + SLOPE_MARGIN),
        _ => 1.0,
    }
}

/// The measurements kept, by what was measured: a text is measured once for each set of
/// numbers it is read over, and a rebuild that changes none of them asks again for nothing.
static MEASURED: std::sync::Mutex<Vec<(u64, f64)>> = std::sync::Mutex::new(Vec::new());

/// How many measurements are kept: a document's written fields and the last few values of a
/// number being dragged.
const MEASURED_KEPT: usize = 64;

/// The tree, the numbers its parameters stand for and the region, as one number to keep a
/// measurement by. A parameter is hashed as its value and not its id: the same arithmetic.
fn measurement_key(expression: &Expression, values: &HashMap<ParamId, f64>, size: Vector3<f64>) -> u64 {
    use std::hash::{Hash, Hasher};
    fn walk(e: &Expr, values: &HashMap<ParamId, f64>, h: &mut impl Hasher) {
        match e {
            Expr::Number(v) => (0u8, v.to_bits()).hash(h),
            Expr::Param(id) => (1u8, values.get(id).map(|v| v.to_bits())).hash(h),
            Expr::Coord(axis) => (2u8, *axis as u8).hash(h),
            Expr::Neg(x) => {
                3u8.hash(h);
                walk(x, values, h);
            }
            Expr::Binary(op, l, r) => {
                (4u8, *op as u8).hash(h);
                walk(l, values, h);
                walk(r, values, h);
            }
            Expr::Call(function, args) => {
                (5u8, *function as u8, args.len()).hash(h);
                args.iter().for_each(|a| walk(a, values, h));
            }
        }
    }
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    walk(expression.tree(), values, &mut hasher);
    size.iter().for_each(|s| s.to_bits().hash(&mut hasher));
    hasher.finish()
}

/// **The measured divisor of a text over its numbers and its region**
/// ([`steepest_slope`], [`divisor_for_slope`]), kept by what was measured. The one number both
/// compilers divide by, the shading puts back and the panel shows.
pub fn measured_divisor(expression: &Expression, values: &HashMap<ParamId, f64>, size: Vector3<f64>) -> f64 {
    let key = measurement_key(expression, values, size);
    if let Some((_, k)) = MEASURED.lock().ok().and_then(|kept| kept.iter().find(|(at, _)| *at == key).copied()) {
        return k;
    }
    let k = divisor_for_slope(steepest_slope(expression, values, size).slope.map(|(slope, _)| slope));
    if let Ok(mut kept) = MEASURED.lock() {
        if kept.len() >= MEASURED_KEPT {
            kept.remove(0);
        }
        kept.push((key, k));
    }
    k
}

/// **What an Expression block's value is divided by, now**: a typed divisor resolved, a
/// measured one measured. `None` for a node that is not an Expression block, a text that is
/// not parsed, and a number that does not resolve -- each of which the compile refuses by name.
pub fn written_divisor(document: &Document, node: &Node) -> Option<f64> {
    let Node::Expression { text, size, divisor, .. } = node else { return None };
    written_divisor_of(document, text, size, divisor)
}

/// The steepest the text of Expression block `node` rises over its region and where, in the
/// block's own frame ([`steepest_slope`]), and a place it jumps where it does: what Verify and
/// `check` report beside the divisor. The text's own slope, before any divisor. `None` for a
/// block whose text or numbers cannot be read.
pub fn written_steepest(document: &Document, node: &Node) -> Option<Steepest> {
    let Node::Expression { text, size, .. } = node else { return None };
    let expression = text.expression()?;
    let mut values = HashMap::new();
    for id in expression.references() {
        values.insert(id, document.parameter_value(id)?);
    }
    let side = |r: &fieldform_scene::ParamRef| document.resolve(r).filter(|s| s.is_finite() && *s > 0.0);
    Some(steepest_slope(expression, &values, Vector3::new(side(&size[0])?, side(&size[1])?, side(&size[2])?)))
}

/// [`written_divisor`] of a block's fields, for a reader that has them apart.
pub fn written_divisor_of(
    document: &Document,
    text: &fieldform_scene::Written,
    size: &[fieldform_scene::ParamRef; 3],
    divisor: &WrittenDivisor,
) -> Option<f64> {
    match divisor {
        WrittenDivisor::Typed(r) => document.resolve(r),
        WrittenDivisor::Measured => {
            let expression = text.expression()?;
            let mut values = HashMap::new();
            for id in expression.references() {
                values.insert(id, document.parameter_value(id)?);
            }
            let side = |r: &fieldform_scene::ParamRef| document.resolve(r).filter(|s| s.is_finite() && *s > 0.0);
            Some(measured_divisor(expression, &values, Vector3::new(side(&size[0])?, side(&size[1])?, side(&size[2])?)))
        }
    }
}

/// The Expression block's field, in its own frame: the region's box is about the origin.
#[derive(Clone, Debug)]
pub struct WrittenField {
    /// The text over the value of every parameter it reads -- a slot in the shader, a number
    /// here, resolved once at compile time -- laid out once to be read at every point: what
    /// [`Self::raw`] runs.
    program: Program,
    /// The Lipschitz divisor, over nought.
    divisor: f64,
    /// Half the region's extent along each axis.
    half: Vector3<f64>,
    claim: WrittenClaim,
}

impl WrittenField {
    /// Refused when the divisor is not over nought, when a side of the region is not, or when
    /// a parameter the text reads has no value.
    pub fn new(
        expression: Expression,
        values: HashMap<ParamId, f64>,
        divisor: f64,
        size: Vector3<f64>,
        claim: WrittenClaim,
    ) -> Result<Self, String> {
        if !(divisor > 0.0) || !divisor.is_finite() {
            return Err(format!("the divisor must be a number over nought, not {divisor}"));
        }
        if size.iter().any(|s| !(*s > 0.0) || !s.is_finite()) {
            return Err("the region needs a size over nought on every axis".into());
        }
        for id in expression.references() {
            if !values.get(&id).is_some_and(|v| v.is_finite()) {
                return Err("a parameter the text reads has no value".into());
            }
        }
        let program = expression.program(&|id| values.get(&id).copied());
        Ok(Self { program, divisor, half: size * 0.5, claim })
    }

    /// The expression's own value at `p`, before the divisor and the region: `None` where a
    /// step of it is not a number.
    ///
    /// **Through the program, not the tree.** A reading walked the tree: a parameter looked up
    /// by name wherever the text names it and a list allocated for every call, at every point a
    /// mesh asks about. Laid out once, the bundled trefoil knot reads in a fraction of the time
    /// and its Coarse tessellation with it (`benchmarks/stress`, `leaf-expression-knot`), and
    /// the value is the tree's to the bit, which `the_program_reads_the_text_as_the_tree_does`
    /// holds here and `fieldform-scene`'s own test holds over every operator.
    pub fn raw(&self, p: Point3<f64>) -> Option<f64> {
        self.program.value_at([p.x, p.y, p.z]).filter(|v| v.is_finite())
    }

    /// The region's own distance: an axis-aligned box about the origin.
    pub fn region(&self, p: Point3<f64>) -> f64 {
        crate::Cuboid { centre: Point3::origin(), size: self.half * 2.0 }.distance(p)
    }

    /// The Lipschitz divisor the expression's value is read over, always above nought.
    pub fn divisor(&self) -> f64 {
        self.divisor
    }

    /// Half the region's extent along each axis, millimetres: the box is `±half` about the origin.
    pub fn half(&self) -> Vector3<f64> {
        self.half
    }
}

impl ScalarField for WrittenField {
    fn distance(&self, p: Point3<f64>) -> f64 {
        let region = self.region(p);
        match self.raw(p) {
            // The written value over its divisor, cut to the region: `max` with a distance
            // keeps a lower bound a lower bound, since `max` reads only which is nearer.
            Some(v) => (v / self.divisor).max(region),
            // No value here: no surface here. Far rather than NaN, so a ray steps past.
            None => f64::MAX.sqrt(),
        }
    }

    fn normalization(&self) -> Normalization {
        match self.claim {
            WrittenClaim::Distance => Normalization::Distance,
            WrittenClaim::LowerBound => Normalization::LowerBound,
        }
    }

    // One by the person's own claim about `k`; the region is a distance.
    fn lipschitz(&self) -> f64 {
        1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fieldform_scene::Expression;

    fn written(text: &str, k: f64, size: f64, claim: WrittenClaim) -> WrittenField {
        let radius = ParamId::new();
        let expression = Expression::parse_field(text, &|n| (n == "radius").then_some(radius)).unwrap();
        let mut values = HashMap::new();
        values.insert(radius, 5.0);
        WrittenField::new(expression, values, k, Vector3::repeat(size), claim).unwrap()
    }

    /// Scattered through the region, off every lattice, and away from the box's own faces.
    fn probes() -> Vec<Point3<f64>> {
        (0..400)
            .map(|i| {
                let t = i as f64 + 0.37;
                Point3::new(7.0 * (t * 0.618).sin(), 7.0 * (t * 0.271).cos(), 7.0 * (t * 0.173).sin())
            })
            .collect()
    }

    /// The field's own reading is the tree walk's, to the bit, in and out of the region and
    /// where the text has no value: a root of a negative, a division by nought.
    #[test]
    fn the_program_reads_the_text_as_the_tree_does() {
        for text in [
            "sqrt(x*x + y*y + z*z) - radius",
            "sin(x * 36) + cos(y * 36) * sin(z * 36) - radius / 10",
            "sqrt(x - 1) + 1 / y + log(z)",
            "max(abs(mod(x + radius/6, radius/3) - radius/6), abs(mod(y + radius/6, radius/3) - radius/6)) - radius/18",
        ] {
            let field = written(text, 1.0, 30.0, WrittenClaim::LowerBound);
            // The tree walk the program replaced, over the values `written` gives the field.
            let radius = ParamId::new();
            let tree = Expression::parse_field(text, &|n| (n == "radius").then_some(radius)).unwrap();
            let by_the_tree = |p: Point3<f64>| {
                tree.evaluate_at(&|id| (id == radius).then_some(5.0), [p.x, p.y, p.z]).ok().filter(|v| v.is_finite())
            };
            for p in probes().into_iter().chain([Point3::origin(), Point3::new(1.0, 0.0, -2.0), Point3::new(40.0, 0.0, 0.0)]) {
                assert_eq!(
                    field.raw(p).map(f64::to_bits),
                    by_the_tree(p).map(f64::to_bits),
                    "{text} at {p:?}"
                );
            }
        }
    }

    /// The D8 property, applied to a source whose correctness is the person's rather than ours:
    /// a sphere written in the distance idiom is a distance, and a raw gyroid claiming the same
    /// is not -- its gradient reaches well past one.
    #[test]
    fn a_written_sphere_is_a_distance_and_a_raw_gyroid_claiming_one_is_not() {
        let sphere = written("sqrt(x*x + y*y + z*z) - radius", 1.0, 30.0, WrittenClaim::Distance);
        assert_eq!(sphere.normalization(), Normalization::Distance);
        let d = crate::gradient_deviation(&sphere, &probes(), 1e-4);
        assert!(d < 1e-6, "a written sphere's gradient is unit: {d}");
        assert!((sphere.distance(Point3::new(8.0, 0.0, 0.0)) - 3.0).abs() < 1e-12);

        let gyroid = written(
            "sin(x * 36) * cos(y * 36) + sin(y * 36) * cos(z * 36) + sin(z * 36) * cos(x * 36)",
            1.0,
            30.0,
            WrittenClaim::Distance,
        );
        let d = crate::gradient_deviation(&gyroid, &probes(), 1e-4);
        assert!(d > 0.3, "a raw gyroid reads like a distance: {d}");
    }

    /// The contract itself: a written sphere with `k = 1` never claims more room than there is,
    /// a raw gyroid with `k = 1` does, and divided by its own gradient bound it does not.
    #[test]
    fn overstatement_is_nought_for_a_written_sphere_and_not_for_a_raw_gyroid_until_it_is_divided() {
        let sphere = written("sqrt(x*x + y*y + z*z) - radius", 1.0, 30.0, WrittenClaim::LowerBound);
        let outside: Vec<Point3<f64>> = probes().into_iter().filter(|p| sphere.distance(*p) > 0.0).collect();
        let over = crate::overstatement(&sphere, &outside, &crate::probe_directions(), 0.01, 1.2);
        assert!(over < 1e-6, "the written sphere claimed {over} mm too much");

        let text = "sin(x * 36) * cos(y * 36) + sin(y * 36) * cos(z * 36) + sin(z * 36) * cos(x * 36) + 0.3";
        let raw = written(text, 1.0, 30.0, WrittenClaim::LowerBound);
        let outside: Vec<Point3<f64>> = probes().into_iter().filter(|p| raw.distance(*p) > 0.0).collect();
        let over = crate::overstatement(&raw, &outside, &crate::probe_directions(), 0.01, 1.2);
        assert!(over > 1e-3, "a raw gyroid at k = 1 must overstate: {over}");
        // The gradient of each term is 36 degrees a millimetre as radians, times the sqrt(6)
        // the three products reach together: the provable bound, and anything above it holds.
        let k = 36f64.to_radians() * 6f64.sqrt();
        let divided = written(text, k * 1.01, 30.0, WrittenClaim::LowerBound);
        let outside: Vec<Point3<f64>> = probes().into_iter().filter(|p| divided.distance(*p) > 0.0).collect();
        let over = crate::overstatement(&divided, &outside, &crate::probe_directions(), 0.01, 1.2);
        assert!(over < 1e-6, "divided by its bound the gyroid still claimed {over} mm too much");
    }

    fn parsed(text: &str) -> (Expression, HashMap<ParamId, f64>) {
        let radius = ParamId::new();
        let expression = Expression::parse_field(text, &|n| (n == "radius").then_some(radius)).unwrap();
        (expression, HashMap::from([(radius, 5.0)]))
    }

    /// **A text in the distance idiom is divided by exactly one.** Its slope measures one to
    /// many places and a margin on that would make every written distance read short of itself:
    /// the sphere, a torus, a cube by `max`.
    #[test]
    fn a_text_written_as_a_distance_measures_a_divisor_of_exactly_one() {
        for text in [
            "sqrt(x*x + y*y + z*z) - radius",
            "sqrt((sqrt(x*x + y*y) - 20)^2 + z*z) - radius",
            "max(max(abs(x), abs(y)), abs(z)) - 20",
        ] {
            let (expression, values) = parsed(text);
            let (slope, _) = steepest_slope(&expression, &values, Vector3::repeat(60.0)).slope.expect("it has a slope");
            assert!((slope - 1.0).abs() < 1e-6, "`{text}` rises {slope} a millimetre");
            assert_eq!(measured_divisor(&expression, &values, Vector3::repeat(60.0)), 1.0, "`{text}`");
        }
    }

    /// **The steepest place is found in a corner and between the places read.** A product of
    /// the three coordinates is steepest in the region's corners, where a scatter through the
    /// region never lands; a gyroid is steepest at one place of every period, between the
    /// lattice's nodes, and the climb reaches it: `sqrt(3)` times the angle's rate, to six places.
    #[test]
    fn the_steepest_slope_is_found_in_a_corner_and_between_the_places_read() {
        let (product, values) = parsed("x*y*z/900 - 5");
        let (slope, at) = steepest_slope(&product, &values, Vector3::repeat(80.0)).slope.expect("it has a slope");
        let corner = 3f64.sqrt() * 40.0 * 40.0 / 900.0;
        assert!((slope - corner).abs() < 1e-6, "{slope} against {corner} in the corner");
        assert!(at.iter().all(|c| (c.abs() - 40.0).abs() < 1e-9), "and the place is a corner: {at}");

        let (gyroid, values) = parsed("sin(x * 36) * cos(y * 36) + sin(y * 36) * cos(z * 36) + sin(z * 36) * cos(x * 36)");
        let (slope, _) = steepest_slope(&gyroid, &values, Vector3::repeat(60.0)).slope.expect("it has a slope");
        let bound = 36f64.to_radians() * 3f64.sqrt();
        assert!((slope / bound - 1.0).abs() < 1e-6, "{slope} against {bound}");
    }

    /// **Under a measured divisor a text divided or multiplied by any number is the same
    /// field, and it keeps the contract.** Which is what ends dividing in the text: an
    /// eight-faced solid as a sum of three coordinates, written plain, over five and times
    /// seven, reads the same at every probe and never claims more room than there is.
    #[test]
    fn a_text_scaled_by_any_number_is_the_same_field_under_a_measured_divisor() {
        let field = |text: &str| {
            let (expression, values) = parsed(text);
            let k = measured_divisor(&expression, &values, Vector3::repeat(60.0));
            WrittenField::new(expression, values, k, Vector3::repeat(60.0), WrittenClaim::LowerBound).unwrap()
        };
        let plain = field("abs(x) + abs(y) + abs(z) - 20");
        assert!((plain.divisor() / (3f64.sqrt() * (1.0 + SLOPE_MARGIN)) - 1.0).abs() < 1e-6, "{}", plain.divisor());
        for scaled in [field("(abs(x) + abs(y) + abs(z) - 20) / 5"), field("(abs(x) + abs(y) + abs(z) - 20) * 7")] {
            for p in probes() {
                assert!((plain.distance(p) - scaled.distance(p)).abs() < 1e-9, "at {p}");
            }
        }
        let outside: Vec<Point3<f64>> = probes().into_iter().filter(|p| plain.distance(*p) > 0.0).collect();
        let over = crate::overstatement(&plain, &outside, &crate::probe_directions(), 0.01, 1.2);
        assert!(over < 1e-9, "measured, it claimed {over} mm too much");
    }

    /// The same text over the same numbers measures the same to the bit, kept or not, and a
    /// text that rises nowhere or has no value anywhere is divided by one.
    #[test]
    fn a_measurement_is_the_same_every_time_and_nothing_to_measure_is_one() {
        let (expression, values) = parsed("abs(x*y) / 7 + z*z / radius");
        let size = Vector3::new(40.0, 50.0, 60.0);
        let first = steepest_slope(&expression, &values, size).slope.expect("it has a slope");
        let again = steepest_slope(&expression, &values, size).slope.expect("it has a slope");
        assert_eq!(first.0.to_bits(), again.0.to_bits());
        assert_eq!(first.1, again.1);
        assert_eq!(measured_divisor(&expression, &values, size), measured_divisor(&expression, &values, size));
        assert_eq!(measured_divisor(&expression, &values, size), first.0 * (1.0 + SLOPE_MARGIN));
        // A number the text reads is part of what was measured: another value, another divisor.
        let moved = HashMap::from([(values.keys().copied().next().unwrap(), 2.0)]);
        assert!(measured_divisor(&expression, &moved, size) > measured_divisor(&expression, &values, size));

        let (flat, values) = parsed("7");
        assert_eq!(measured_divisor(&flat, &values, size), 1.0, "nothing rises");
        let (none, values) = parsed("log(-1 - x*x)");
        assert!(steepest_slope(&none, &values, size).slope.is_none());
        assert_eq!(measured_divisor(&none, &values, size), 1.0, "nothing to read");
    }

    /// **A jump is not a slope, and is left out of the divisor and reported.** An eight-faced
    /// solid whose value steps by ten across the plane `x = 0` rises 1.73 a millimetre
    /// everywhere else; a difference taken across the step reads as millions, and divided by
    /// that the field would read nought. The slope found is the solid's own, and the place of
    /// the jump is on the plane it jumps across.
    #[test]
    fn a_jump_in_the_value_is_left_out_of_the_slope_and_reported() {
        let (stepped, values) = parsed("abs(x) + abs(y) + abs(z) - 20 + 10 * max(sign(x), 0)");
        let found = steepest_slope(&stepped, &values, Vector3::repeat(60.0));
        let (slope, _) = found.slope.expect("it has a slope");
        assert!((slope - 3f64.sqrt()).abs() < 1e-6, "the solid's own slope and not the step's: {slope}");
        let jump = found.jump.expect("the step is met: the lattice stands on its plane");
        assert!(jump.x.abs() < 1e-9, "on the plane it steps across: {jump}");
        let (smooth, values) = parsed("abs(x) + abs(y) + abs(z) - 20");
        assert!(steepest_slope(&smooth, &values, Vector3::repeat(60.0)).jump.is_none(), "a crease is not a jump");
    }

    #[test]
    fn a_step_with_no_value_is_no_surface_and_the_region_cuts_the_field() {
        let field = written("log(x)", 1.0, 20.0, WrittenClaim::LowerBound);
        assert!(field.raw(Point3::new(-1.0, 0.0, 0.0)).is_none(), "log of a negative has no value");
        assert!(field.distance(Point3::new(-1.0, 0.0, 0.0)) > 1e6);
        // `x` alone is a half-space; the region's box is what bounds it.
        let plane = written("x", 1.0, 20.0, WrittenClaim::Distance);
        assert!((plane.distance(Point3::new(-3.0, 0.0, 0.0)) + 3.0).abs() < 1e-12);
        assert!(plane.distance(Point3::new(-3.0, 0.0, 40.0)) > 0.0, "outside the region is outside");
        assert!(WrittenField::new(
            Expression::parse_field("x", &|_| None).unwrap(),
            HashMap::new(),
            0.0,
            Vector3::repeat(1.0),
            WrittenClaim::Distance
        )
        .is_err());
    }
}

// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! A pattern's bound over a box, its detail in a box and its normal, folded to the copies the
//! box or the point looks at: each held to what walking every copy answers.
//!
//! The value has folded since a pattern was first made to cost what three copies do. These three
//! went on walking every copy, which a mesher pays for at every cell it judges, and now look
//! where the value looks. What a fold can get wrong is leaving out a copy that mattered, and
//! nothing reports that: the bound is a little too narrow, the mesher prunes a cell with
//! surface in it, and a hole appears somewhere in a row of four hundred. So every answer here
//! is asked twice, the second time with every copy walked, and the two are held to the bit.

use super::compile::EVERY_COPY;
use super::*;
use fieldform_scene::{
    Axis, Continuity, Document, Fillet, Frame, Node, ParamRef, PatternKind, PatternOptions,
    PatternSecond, Place,
};
use nalgebra::{Point3, Vector3};

fn lit(v: f64) -> ParamRef {
    ParamRef::Literal(v)
}

/// The patterns the fold has a case for, each over a body that does not sit on the origin: a
/// row, a row with copies left out, a row whose joins are rounded, a ring about an axis the
/// body stands off, a ring about an axis through the box of copies, part of a turn, a grid
/// with square steps and one whose second step leans.
fn patterns() -> Vec<(&'static str, GraphField)> {
    let doc = Document::new();
    let hard = Fillet::hard;
    let of = |body: Node, count: f64, kind: PatternKind, options: PatternOptions, fillet: Fillet| {
        let mut graph = fieldform_scene::Graph::empty();
        let body = graph.add(body);
        graph.add(Node::Pattern {
            options,
            input: body.into(),
            count: lit(count),
            kind,
            join: true,
            fillet,
        });
        GraphField::compile_graph(&doc, &graph, 1e-3).expect("the pattern compiles")
    };
    let build = |body: [f64; 3],
                 radius: f64,
                 count: f64,
                 kind: PatternKind,
                 options: PatternOptions,
                 fillet: Fillet| {
        let ball = Node::Sphere {
            centre: Place::At([lit(body[0]), lit(body[1]), lit(body[2])]),
            radius: lit(radius),
        };
        of(ball, count, kind, options, fillet)
    };
    // A body with corners, so each copy's box is another box turned, and a bound over it is
    // looser for one copy than for the next.
    let bar = || Node::Cuboid {
        edge: Fillet::hard(),
        centre: Place::At([lit(40.0), lit(3.0), lit(-1.0)]),
        size: [lit(9.0), lit(2.5), lit(4.0)],
        turn: fieldform_scene::no_turn(),
    };
    let row = || PatternKind::Linear { step: [lit(10.0), lit(1.0), lit(0.5)] };
    let ring = |at: [f64; 3]| PatternKind::Radial {
        frame: Frame::at_along(Axis::Z, [lit(at[0]), lit(at[1]), lit(at[2])]),
    };
    vec![
        ("a row of 40", build([-180.0, 3.0, 1.0], 3.5, 40.0, row(), Default::default(), hard())),
        (
            "a row of 40, six left out",
            build(
                [-180.0, 3.0, 1.0],
                3.5,
                40.0,
                row(),
                PatternOptions { skip: vec![5, 6, 7, 21, 38, 39], ..Default::default() },
                hard(),
            ),
        ),
        (
            "a row of 40, joins rounded",
            build(
                [-180.0, 3.0, 1.0],
                5.5,
                40.0,
                row(),
                Default::default(),
                Fillet { radius: lit(1.5), continuity: Continuity::G1, second: None },
            ),
        ),
        (
            "a ring of 36 about an axis it stands off",
            build([60.0, 5.0, 2.0], 4.0, 36.0, ring([3.0, -2.0, 0.0]), Default::default(), hard()),
        ),
        (
            "a ring of 12 of bodies that overlap",
            build([14.0, 0.0, 0.0], 6.0, 12.0, ring([0.0, 0.0, 0.0]), Default::default(), hard()),
        ),
        (
            "part of a turn, 20 over 250 degrees",
            build(
                [45.0, -8.0, 0.0],
                3.0,
                20.0,
                ring([-4.0, 6.0, 0.0]),
                PatternOptions { angle: lit(250.0), ..Default::default() },
                hard(),
            ),
        ),
        (
            "a ring of 30 bars",
            of(bar(), 30.0, ring([2.0, 1.0, 0.0]), Default::default(), hard()),
        ),
        (
            "a row of 25 bars along a leaning step",
            of(
                bar(),
                25.0,
                PatternKind::Linear { step: [lit(6.0), lit(5.0), lit(1.0)] },
                Default::default(),
                hard(),
            ),
        ),
        (
            "a grid of 12 by 9",
            build(
                [-30.0, -20.0, 0.0],
                2.5,
                12.0,
                PatternKind::Linear { step: [lit(7.0), lit(0.0), lit(0.0)] },
                PatternOptions {
                    second: Some(PatternSecond {
                        step: [lit(0.0), lit(6.0), lit(0.0)],
                        count: lit(9.0),
                    }),
                    ..Default::default()
                },
                hard(),
            ),
        ),
        (
            "a grid of 12 by 9 whose second step leans, two left out",
            build(
                [-30.0, -20.0, 0.0],
                2.5,
                12.0,
                PatternKind::Linear { step: [lit(7.0), lit(0.0), lit(0.0)] },
                PatternOptions {
                    second: Some(PatternSecond {
                        step: [lit(3.5), lit(6.0), lit(1.0)],
                        count: lit(9.0),
                    }),
                    skip: vec![3, 11],
                    ..Default::default()
                },
                hard(),
            ),
        ),
    ]
}

/// A run of numbers that is the same run every time, between nought and one.
struct Numbers(u64);

impl Numbers {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    /// A point in a cube of the given half size about the origin.
    fn point(&mut self, half: f64) -> Point3<f64> {
        Point3::new(
            (self.next() * 2.0 - 1.0) * half,
            (self.next() * 2.0 - 1.0) * half,
            (self.next() * 2.0 - 1.0) * half,
        )
    }
}

/// Boxes of every size a mesher asks about, from one that holds the whole pattern to one
/// smaller than a copy, some of them far outside it and some of them on the origin, where a
/// ring's axis is.
fn boxes() -> Vec<(Point3<f64>, Point3<f64>)> {
    let mut numbers = Numbers(7);
    let mut boxes = Vec::new();
    for &size in &[400.0, 90.0, 25.0, 8.0, 2.0, 0.3] {
        for _ in 0..400 {
            let centre = numbers.point(230.0);
            let half = Vector3::new(numbers.next(), numbers.next(), numbers.next()) * size * 0.5;
            boxes.push((centre - half, centre + half));
        }
        // Octree cells have corners on round numbers, and a ring's axis goes through some.
        for _ in 0..40 {
            let lo = Point3::new(
                (numbers.next() * 8.0 - 4.0).round() * size,
                (numbers.next() * 8.0 - 4.0).round() * size,
                (numbers.next() * 2.0 - 1.0).round() * size,
            );
            boxes.push((lo, lo + Vector3::repeat(size)));
        }
    }
    boxes
}

/// The answer with every copy walked, which is what each of these was before it folded.
fn walked<T>(ask: impl FnOnce() -> T) -> T {
    EVERY_COPY.with(|every| every.set(true));
    let answer = ask();
    EVERY_COPY.with(|every| every.set(false));
    answer
}

/// **A pattern's bound over a box says of the box what every copy together says of it**:
/// whether the surface can be in it, and how far inside or outside it is where that is read.
///
/// Not the same two numbers always, and the two ways they differ are both on the side of a box
/// the pattern is nowhere near:
///
/// - **The upper end can come out higher over a box that is in no copy.** The copy that stays
///   least far from *all* of a distant box need not be the nearest to any one point of it, and
///   it is the nearest the fold keeps. Higher is still a bound, and nothing asks more of an
///   upper end above nought than that it is above nought; where the box is inside a copy, which
///   is where the upper end is below nought and is read, it is the same number.
/// - **The lower end can come out higher over a box outside a ring.** A ring's copies are each
///   the body turned, and the bound over a turned box is taken over the box that holds it, which
///   is larger by an amount that goes with the angle; so a copy on the far side of the ring can
///   claim to be nearer a big distant box than the copies beside the box do. Left out, the
///   bound is the tighter and the truer. Both ends above nought either way: outside is outside.
///   Along a row or over a grid no copy is turned and the lower end is the same number.
#[test]
fn a_patterns_bound_over_a_box_says_what_walking_every_copy_says() {
    for (name, field) in patterns() {
        let turned = name.contains("ring") || name.contains("turn");
        for (lo, hi) in boxes() {
            let folded = field.interval(lo, hi);
            let whole = walked(|| field.interval(lo, hi));
            assert!(
                folded.0 == whole.0 || (turned && folded.0 > whole.0 && whole.0 > 0.0),
                "{name}: over {lo:?} to {hi:?} the fold's lower end is {} and every copy's {}",
                folded.0,
                whole.0
            );
            assert!(
                folded.1 == whole.1 || (whole.1 >= 0.0 && folded.1 > whole.1),
                "{name}: over {lo:?} to {hi:?} the fold's upper end is {} and every copy's {}",
                folded.1,
                whole.1
            );
        }
    }
}

/// **And a pattern meshes to the same mesh, to the bit, with its answers folded as with every
/// copy walked**: a row, a grid whose step leans, a ring of round bodies, a ring of bodies with
/// corners and part of a turn. This is what the two differences above come to in the one place
/// they could matter. On one thread, because walking every copy is switched on for the thread
/// that asks, and a mesher on several asks from all of them.
#[test]
fn a_pattern_meshes_to_the_same_mesh_folded_as_with_every_copy_walked() {
    let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().expect("a pool of one");
    let tolerance =
        crate::MeshTolerance { chord_mm: 0.1, angle_deg: 20.0, max_edge_mm: 0.0, min_cell_mm: 0.8 };
    for (name, field) in patterns() {
        if !["a row of 40", "leans", "stands off", "bars", "part of a turn"]
            .iter()
            .any(|part| name.contains(part))
        {
            continue;
        }
        // Wide enough for the longest row and deep enough for the one that climbs.
        let bounds = (Point3::new(-232.0, -231.0, -31.0), Point3::new(233.0, 230.0, 32.0));
        let meshed = |every: bool| {
            one.install(|| {
                EVERY_COPY.with(|walked| walked.set(every));
                let mesh = crate::mesh_field_adaptive(&field, bounds, &tolerance);
                EVERY_COPY.with(|walked| walked.set(false));
                let bits: Vec<[u64; 3]> =
                    mesh.positions.iter().map(|p| [p.x.to_bits(), p.y.to_bits(), p.z.to_bits()]).collect();
                (bits, mesh.triangles)
            })
        };
        let (folded, whole) = (meshed(false), meshed(true));
        assert!(folded.1.len() > 1000, "{name}: only {} triangles, which is no mesh", folded.1.len());
        assert!(folded.1 == whole.1, "{name}: the triangles differ");
        assert!(folded.0 == whole.0, "{name}: a vertex is somewhere else");
    }
}

/// **And the detail in a box is the finest any copy has there.**
#[test]
fn a_patterns_detail_in_a_box_is_the_finest_of_every_copy_walked() {
    for (name, field) in patterns() {
        for (lo, hi) in boxes() {
            let folded = field.detail_within(lo, hi);
            let whole = walked(|| field.detail_within(lo, hi));
            assert!(
                folded == whole,
                "{name}: in {lo:?} to {hi:?} the fold finds {folded:?} and every copy {whole:?}"
            );
        }
    }
}

/// **A pattern's normal is the nearest copy's, whichever way the nearest is looked for**: at
/// points all through the pattern and round it, at points on a ring's own axis, where every copy
/// is exactly as near as every other, and on the planes half way between two copies.
#[test]
fn a_patterns_normal_is_the_nearest_copys_however_it_is_found() {
    for (name, field) in patterns() {
        let mut numbers = Numbers(11);
        let mut points: Vec<Point3<f64>> = (0..4000).map(|_| numbers.point(230.0)).collect();
        points.extend((0..2000).map(|_| numbers.point(70.0)));
        // The axes the rings turn about, and round numbers, which a mesher's corners are.
        for z in [-3.0, 0.0, 0.25, 7.0] {
            points.push(Point3::new(0.0, 0.0, z));
            points.push(Point3::new(3.0, -2.0, z));
            points.push(Point3::new(-4.0, 6.0, z));
            points.push(Point3::new(-175.0, 3.5, z));
            points.push(Point3::new(35.0, 0.0, z));
        }
        for p in points {
            let folded = field.normal(p);
            let whole = walked(|| field.normal(p));
            assert!(folded == whole, "{name}: at {p:?} the fold says {folded:?} and every copy {whole:?}");
        }
    }
}

/// **A fold that leaves a copy out is a hole in a mesh, so the premise is checked too**: the
/// bound really is one. Every value the pattern takes at points of a box lies inside what the
/// fold says of the box.
#[test]
fn a_patterns_folded_bound_holds_every_value_in_its_box() {
    for (name, field) in patterns() {
        let mut numbers = Numbers(23);
        for (lo, hi) in boxes().into_iter().step_by(7) {
            let (least, most) = field.interval(lo, hi);
            for _ in 0..24 {
                let p = Point3::new(
                    lo.x + (hi.x - lo.x) * numbers.next(),
                    lo.y + (hi.y - lo.y) * numbers.next(),
                    lo.z + (hi.z - lo.z) * numbers.next(),
                );
                let value = field.distance(p);
                assert!(
                    value >= least - 1e-9 && value <= most + 1e-9,
                    "{name}: {value} at {p:?} is outside {least}..{most}, the bound over its box"
                );
            }
        }
    }
}

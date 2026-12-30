// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! **A body drawn toward a curve is drawn where its field says it is, in reach of the curve and
//! out of it** (backlog item 223). The shader looks for the nearest point of an attractor's curve
//! only as far as the attractor reaches, and leaves a point further than that as it found it. A
//! ball with a curve passing close by one side of it, most of the ball out of the curve's reach:
//! every hit lies on the kernel's own surface and faces the way the kernel's normal does, the
//! pulled side and the untouched side alike.
//!
//! **The normal is turned at the point the ray stands at, not at the point the pull carried it
//! to** (backlog item 225). The warp's factors are those of the distance from the curve to the
//! point asked about; read at the point pushed away, which is further out, every pulled hit of
//! this ball was lit by a normal up to 13.7 degrees from its surface's.

use fieldform_field::{GraphField, ScalarField};
use fieldform_gpu::{generate, Camera, CurveUse, RenderError, Renderer};
use fieldform_scene::{Attractor, Curve, CurveId, Document, Graph, Node, ParamRef, Place};
use nalgebra::{Point3, Vector3};

const SIZE: u32 = 300;
const STRENGTH: f64 = 0.9;
const FALLOFF: f64 = 6.0;

/// A quarter turn about the ball, 14 mm from its centre: 2 mm outside it at the nearest, in
/// enough legs for the shader to index them.
fn path() -> Vec<Point3<f64>> {
    (0..=48)
        .map(|i| {
            let a = f64::from(i) / 48.0 * std::f64::consts::FRAC_PI_2;
            Point3::new(14.0 * a.cos(), 14.0 * a.sin(), 3.0 * a)
        })
        .collect()
}

#[test]
fn a_body_drawn_toward_a_curve_is_drawn_where_its_field_is() {
    let lit = ParamRef::Literal;
    let mut doc = Document::new();
    let id = CurveId::new();
    doc.curves.insert(id, Curve::polyline(id, "attractor", path(), false).expect("a curve"));
    let mut graph = Graph::empty();
    let ball = graph.add(Node::Sphere { centre: Place::At([lit(0.0), lit(0.0), lit(0.0)]), radius: lit(12.0) });
    graph.add(Node::Attract {
        input: ball.into(),
        toward: Attractor::Curve(id),
        strength: lit(STRENGTH),
        falloff: lit(FALLOFF),
    });
    let field = GraphField::compile_graph(&doc, &graph, 1e-3).expect("compiles");
    let program = generate(&doc, &graph).expect("generates");
    let curves: Vec<_> = program
        .curves
        .iter()
        .map(|what| match what {
            CurveUse::Spine(_) => (path(), None),
            // The marks of the walk's corners, which ride with every spine.
            CurveUse::Corners(id) => (fieldform_field::corner_polyline(&doc.curves[id], &path()), None),
            other => panic!("an attractor reads a spine and its corners: {other:?}"),
        })
        .collect();
    let renderer = match pollster::block_on(Renderer::new(&program, &[], &curves, &[], 32, 1.0)) {
        Ok(renderer) => renderer,
        // No adapter: nothing to say about a shader that cannot run.
        Err(RenderError::NoAdapter) => return,
        Err(e) => panic!("the renderer would not build: {e}"),
    };
    let values: Vec<f32> = program
        .params
        .iter()
        .map(|p| match p {
            ParamRef::Literal(v) => *v as f32,
            _ => unreachable!("literals only"),
        })
        .collect();
    renderer.set_params(&values);

    let (mut judged, mut pulled) = (0usize, 0usize);
    // From the curve's side, where the pull shows, and from behind, where nothing is in reach.
    for eye in [Point3::new(70.0, 60.0, 30.0), Point3::new(-70.0, -60.0, -20.0)] {
        let camera = Camera::looking_at(eye, Point3::origin(), Vector3::z(), (Point3::origin(), 22.0), 35.0, 1.0);
        let hits = renderer.render(&camera, SIZE, SIZE, 2048).expect("renders");
        for (i, hit) in hits.iter().enumerate().filter(|(_, hit)| hit.is_hit()) {
            let (px, py) = ((i as u32 % SIZE) as f64 + 0.5, (i as u32 / SIZE) as f64 + 0.5);
            let u = (px / f64::from(SIZE) * 2.0 - 1.0) * camera.half_height * camera.aspect;
            let v = (1.0 - py / f64::from(SIZE) * 2.0) * camera.half_height;
            let at = camera.eye + (camera.forward + camera.right * u + camera.up * v).normalize() * hit.depth;
            // The reading is the distance over the stretch, so this is at most 0.03 mm off.
            let reading = field.distance(at);
            assert!(reading.abs() < 0.015, "the hit at {at:?} reads {reading} mm");
            // The ball as it was is 12 mm from the origin all over: a hit that is not was pulled.
            let moved = (at.coords.norm() - 12.0).abs() > 0.1;
            pulled += usize::from(moved);
            judged += 1;
            // A pixel on the outline grazes the surface and its normal is the least sure.
            let normal = field.normal(at).expect("a ball drawn toward a curve has a normal");
            let facing = -normal.dot(&camera.forward);
            if facing > 0.2 {
                let apart = hit.normal.normalize().dot(&normal).clamp(-1.0, 1.0).acos().to_degrees();
                assert!(apart < 0.5, "the normal at {at:?} stands {apart} degrees from the field's");
            }
        }
    }
    assert!(judged > 20_000, "the ball fills the two pictures: {judged} hits");
    assert!(pulled > 1500 && pulled * 4 < judged, "{pulled} of {judged} hits are on what the curve pulled");
}

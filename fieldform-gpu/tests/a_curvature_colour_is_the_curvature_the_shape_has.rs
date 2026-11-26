// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! The curvature colour map paints each pixel the colour its surface's curvature has on the
//! scale, for every measure, against shapes whose curvature is closed form at every point.
//!
//! A torus seen from straight above along its axis is the one surface here that has all four
//! measures doing something different: the tube's own curvature `1/r` one way, and `cos θ / ρ`
//! the other -- positive on the outer half, nought on the top circle, negative on the inner half,
//! where the Gaussian goes negative and the surface is a saddle. Every pixel knows its `ρ`, the
//! distance from the axis its ray passes at, and so `cos θ = (ρ − R) / r` and both principal
//! curvatures exactly. The painted colour is held to the scale's colour of that curvature.
//!
//! Then a sphere, where every measure is `1/R` and the colour can be read back into a number:
//! the curvature the map shows, against the one the sphere has.
//!
//! Pixels within a tenth of the tube's radius of grazing are not judged: there a step between
//! two pixels is a long way along the surface, and the curvature read from it is the average
//! over that long way, which is the honest limit of reading it from neighbours.
//!
//! No adapter is a skip, said out loud, as the other GPU tests here do.

use std::io::Write;

use fieldform_gpu::{
    cpu_march::pixel_ray, generate, BodyPaint, Camera, CurvatureColour, Look, Paint, RenderError, Renderer,
    ShadingResources,
};
use fieldform_scene::{CurvatureMeasure, Document, Graph, Material, Node, ParamRef, Place};
use nalgebra::{Point3, Vector3};

const SIZE: u32 = 512;
const MAJOR: f64 = 20.0;
const MINOR: f64 = 8.0;
const SPHERE: f64 = 20.0;
const HALF: f64 = 30.0;

fn lit(v: f64) -> ParamRef {
    ParamRef::Literal(v)
}

fn torus() -> Graph {
    let mut g = Graph::empty();
    g.add(Node::Torus {
        centre: Place::At([lit(0.0), lit(0.0), lit(0.0)]),
        major_radius: lit(MAJOR),
        minor_radius: lit(MINOR),
        turn: fieldform_scene::no_turn(),
    });
    g
}

fn sphere() -> Graph {
    let mut g = Graph::empty();
    g.add(Node::Sphere { centre: Place::At([lit(0.0), lit(0.0), lit(0.0)]), radius: lit(SPHERE) });
    g
}

/// Straight down the Z axis, orthographic.
fn camera() -> Camera {
    let mut camera = Camera::looking_at(
        Point3::new(0.0, 0.0, 100.0),
        Point3::origin(),
        Vector3::y(),
        (Point3::origin(), MAJOR + MINOR),
        45.0,
        1.0,
    );
    camera.orthographic = true;
    camera.half_height = HALF;
    camera
}

fn paint(graph: &Graph, colour: CurvatureColour) -> Result<Vec<u8>, RenderError> {
    let program = generate(&Document::new(), graph).map_err(|e| RenderError::Shader(e.to_string()))?;
    let renderer = pollster::block_on(Renderer::new(&program, &[], &[], &[], 32, 1.0))?;
    let values: Vec<f32> = program
        .params
        .iter()
        .map(|p| match p {
            ParamRef::Literal(v) => *v as f32,
            _ => unreachable!("literals only"),
        })
        .collect();
    renderer.set_params(&values);
    let camera = camera();
    let maps = fieldform_gpu::EnvironmentChoice::Studio.bake();
    let mut shading = ShadingResources::new(renderer.device(), renderer.queue(), &maps)?;
    let mut look = Look::studio(Material::default(), camera.forward, camera.right, camera.up);
    look.paints = vec![BodyPaint { body: 0, paint: Paint::Curvature(colour) }];
    renderer.present(&mut shading, &camera, SIZE, SIZE, 512, &look, 0)?;
    renderer.device().poll(wgpu::PollType::wait_indefinitely()).map_err(|_| RenderError::Readback)?;
    Ok(renderer.read_display(&shading)?.rgba)
}

/// The pixel's ray's distance from the Z axis, mm.
fn rho(x: u32, y: u32) -> f64 {
    let (o, _) = pixel_ray(&camera(), (SIZE, SIZE), x, y);
    f64::from(o.x).hypot(f64::from(o.y))
}

/// The torus's principal curvatures where a pixel sees its top half, or `None` off it or near
/// grazing: the tube's `1/r`, and `cos θ / ρ` round the axis.
fn torus_curvatures(x: u32, y: u32) -> Option<(f64, f64)> {
    let rho = rho(x, y);
    let cos = (rho - MAJOR) / MINOR;
    (cos.abs() < 0.9).then(|| (1.0 / MINOR, cos / rho))
}

fn measured(measure: CurvatureMeasure, (a, b): (f64, f64)) -> f64 {
    match measure {
        CurvatureMeasure::Gaussian => (a * b).signum() * (a * b).abs().sqrt(),
        CurvatureMeasure::Mean => 0.5 * (a + b),
        CurvatureMeasure::Maximum => a.max(b),
        CurvatureMeasure::Minimum => a.min(b),
    }
}

fn skip(name: &str) {
    let _ = writeln!(
        std::io::stderr(),
        "SKIPPED {name}: no GPU adapter on this machine, so the curvature map was not exercised"
    );
}

#[test]
fn a_curvature_colour_is_the_curvature_the_shape_has() {
    for measure in CurvatureMeasure::ALL {
        // A scale whose ends are past everything the torus has, so no pixel saturates and every
        // one is judged on the slope of the ramp.
        let colour = CurvatureColour { measure, limit: 0.15 };
        let rgba = match paint(&torus(), colour) {
            Ok(f) => f,
            Err(RenderError::NoAdapter) => return skip("a_curvature_colour_is_the_curvature_the_shape_has"),
            Err(e) => panic!("the renderer would not start on an adapter that exists: {e}"),
        };
        let (mut judged, mut close, mut worst) = (0usize, 0usize, 0i32);
        let (mut negative, mut positive) = (0usize, 0usize);
        for y in 1..SIZE - 1 {
            for x in 1..SIZE - 1 {
                let Some(k) = torus_curvatures(x, y) else { continue };
                let value = measured(measure, k);
                let want = colour.colour(value);
                let i = ((y * SIZE + x) * 4) as usize;
                let off = (0..3)
                    .map(|c| (i32::from(rgba[i + c]) - (want[c] * 255.0).round() as i32).abs())
                    .max()
                    .unwrap();
                judged += 1;
                worst = worst.max(off);
                if off <= 3 {
                    close += 1;
                }
                if value < -0.01 {
                    negative += 1;
                } else if value > 0.01 {
                    positive += 1;
                }
            }
        }
        println!(
            "{}: {judged} pixels judged, {close} within 3 levels of the scale's colour, worst {worst} levels; \
             {negative} clearly negative and {positive} clearly positive",
            measure.label()
        );
        assert!(judged > 20_000, "{}: the torus fills some of the frame: {judged}", measure.label());
        assert_eq!(close, judged, "{}: pixels more than 3 levels from their curvature's colour (worst {worst})", measure.label());
        if matches!(measure, CurvatureMeasure::Gaussian | CurvatureMeasure::Minimum) {
            assert!(negative > 1000, "{}: the inner half reads negative: {negative}", measure.label());
        }
    }
}

#[test]
fn a_sphere_reads_its_own_curvature_back_off_the_map() {
    // The sphere's 1/R sits a quarter of the way from yellow to red on this scale, on the one
    // stretch of the ramp where green alone moves, so the green channel reads straight back into
    // a curvature: there `at = 3 + (0.85 − g) / 0.70`, and the value is `(at / 2 − 1) · limit`.
    let limit = 1.6 / SPHERE;
    for measure in CurvatureMeasure::ALL {
        let rgba = match paint(&sphere(), CurvatureColour { measure, limit }) {
            Ok(f) => f,
            Err(RenderError::NoAdapter) => return skip("a_sphere_reads_its_own_curvature_back_off_the_map"),
            Err(e) => panic!("the renderer would not start on an adapter that exists: {e}"),
        };
        let mut errors = Vec::new();
        for y in 1..SIZE - 1 {
            for x in 1..SIZE - 1 {
                // Within 0.9 of the radius: clear of the grazing rim.
                if rho(x, y) > 0.9 * SPHERE {
                    continue;
                }
                let g = f64::from(rgba[((y * SIZE + x) * 4 + 1) as usize]) / 255.0;
                let at = 3.0 + (CurvatureColour::RAMP[3][1] as f64 - g) / (CurvatureColour::RAMP[3][1] - CurvatureColour::RAMP[4][1]) as f64;
                let read = (at / 2.0 - 1.0) * limit;
                errors.push((read * SPHERE - 1.0).abs());
            }
        }
        errors.sort_by(f64::total_cmp);
        let median = errors[errors.len() / 2];
        let p99 = errors[errors.len() * 99 / 100];
        println!(
            "{}: {} pixels, curvature read back off the map within {:.2} % at the median, {:.2} % at the 99th percentile, {:.2} % worst",
            measure.label(),
            errors.len(),
            median * 100.0,
            p99 * 100.0,
            errors.last().unwrap() * 100.0
        );
        assert!(errors.len() > 50_000, "the sphere fills some of the frame: {}", errors.len());
        // One level of green is 1/0.7/255 of a quarter-stop, about 0.9 % of the curvature here, so
        // under 1 % is every pixel on the level the sphere's own curvature rounds to or the next.
        let worst = *errors.last().unwrap();
        assert!(
            worst < 0.01,
            "{}: a pixel reads {:.2} % off (median {:.2} %, 99th percentile {:.2} %)",
            measure.label(),
            worst * 100.0,
            median * 100.0,
            p99 * 100.0
        );
    }
}

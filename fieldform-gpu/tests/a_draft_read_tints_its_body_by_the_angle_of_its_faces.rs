// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! A draft read tints the body it names by the closed form of its faces' draft, over the light it
//! would have had, and leaves every other body as it was.
//!
//! Two spheres side by side, seen square on down Y in an orthographic frame, so every pixel's ray
//! and the sphere's normal where it lands are known exactly. The pull is +Z, so a face's draft is
//! the arcsine of its normal's Z: the read's colour is the pass colour above the angle asked for,
//! the fail colour below it and a smoothstep between over the tolerance, laid over the lit frame at
//! the read's opacity. So each pixel of the read sphere is predicted from the same pixel of a frame
//! with no read, and every pixel of the other sphere is that frame's byte for byte. Then the other
//! sphere, so the test is not passing because one body happens to be first.
//!
//! No adapter is a skip, said out loud, as the other GPU tests here do.

use std::io::Write;

use fieldform_gpu::{
    cpu_march::pixel_ray, generate, BodyPaint, Camera, Draft, Look, Paint, RenderError, Renderer,
    ShadingResources,
};
use fieldform_scene::{Document, Graph, Material, Node, ParamRef, Place};
use nalgebra::{Point3, Vector3};

const SIZE: u32 = 400;
const RADIUS: f64 = 20.0;
const CENTRES: [f64; 2] = [-25.0, 25.0];
const ANGLE: f32 = 20.0;
const TOLERANCE: f32 = 4.0;

fn camera() -> Camera {
    let mut camera = Camera::looking_at(
        Point3::new(0.0, -100.0, 0.0),
        Point3::origin(),
        Vector3::z(),
        (Point3::origin(), 50.0),
        45.0,
        1.0,
    );
    camera.orthographic = true;
    camera.half_height = 50.0;
    camera
}

/// The frame with the sphere at `CENTRES[sphere]` read for draft along +Z, or with no read.
fn frame(sphere: Option<usize>) -> Result<Vec<u8>, RenderError> {
    let lit = ParamRef::Literal;
    let mut g = Graph::empty();
    let ids: Vec<_> = CENTRES
        .iter()
        .map(|&x| g.add(Node::Sphere { centre: Place::At([lit(x), lit(0.0), lit(0.0)]), radius: lit(RADIUS) }))
        .collect();
    let doc = Document::new();
    let program = generate(&doc, &g).map_err(|e| RenderError::Shader(e.to_string()))?;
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
    let grey = Material { base_color: [0.5, 0.5, 0.5], ..Material::default() };
    let mut look = Look::studio(grey, camera.forward, camera.right, camera.up);
    if let Some(sphere) = sphere {
        // Ids are drawn at random, so which sphere is folded first is not which was made first.
        let body = doc.folded_bodies(&g).iter().position(|id| *id == ids[sphere]).expect("a root") as u32;
        look.paints = vec![BodyPaint { body, paint: Paint::Draft(Draft::new(Vector3::z(), ANGLE, TOLERANCE)) }];
    }
    renderer.present(&mut shading, &camera, SIZE, SIZE, 512, &look, 0)?;
    renderer.device().poll(wgpu::PollType::wait_indefinitely()).map_err(|_| RenderError::Readback)?;
    Ok(renderer.read_display(&shading)?.rgba)
}

/// The draft of the face a pixel sees on sphere `k`, in degrees, where it is clear of the rim.
fn draft_at(k: usize, x: u32, y: u32) -> Option<f64> {
    let (o, _) = pixel_ray(&camera(), (SIZE, SIZE), x, y);
    let (dx, dz) = (f64::from(o.x) - CENTRES[k], f64::from(o.z));
    if dx.hypot(dz) >= RADIUS - 1.0 {
        return None;
    }
    // The normal's Z is the hit's height over the radius, whichever way the ray came.
    Some((dz / RADIUS).asin().to_degrees())
}

/// What the read makes of a lit value `lit` (0 to 255) on a face of `draft` degrees.
fn predicted(lit: u8, channel: usize, draft: f64) -> f64 {
    let read = Draft::new(Vector3::z(), ANGLE, TOLERANCE);
    let (a, t) = (f64::from(read.angle_deg), f64::from(read.tolerance_deg));
    let s = ((draft - (a - t)) / (2.0 * t)).clamp(0.0, 1.0);
    let enough = s * s * (3.0 - 2.0 * s);
    let tint = f64::from(read.fail[channel]) + (f64::from(read.pass[channel]) - f64::from(read.fail[channel])) * enough;
    let o = f64::from(read.opacity);
    (f64::from(lit) * (1.0 - o) + tint * 255.0 * o).clamp(0.0, 255.0)
}

#[test]
fn a_draft_read_tints_its_body_by_the_angle_of_its_faces() {
    let start = |sphere| match frame(sphere) {
        Ok(f) => Some(f),
        Err(RenderError::NoAdapter) => None,
        Err(e) => panic!("the renderer would not start on an adapter that exists: {e}"),
    };
    let Some(lit) = start(None) else {
        let _ = writeln!(
            std::io::stderr(),
            "SKIPPED a_draft_read_tints_its_body_by_the_angle_of_its_faces: no GPU adapter on this machine"
        );
        return;
    };
    for read in [1usize, 0] {
        let tinted = start(Some(read)).expect("an adapter a moment ago");
        // A channel is the closed form to within its two roundings: the lit frame's, carried
        // through the mix, and the tinted frame's own. The blurred band is tallied apart because
        // it is where the slope is steep -- a tenth of a degree of error in the march's normal
        // would be a few levels there -- and it holds the same bound: measured, 0.76 of a level
        // in the band and 0.75 clear of it.
        let (mut clear, mut band) = ((0usize, 0.0f64), (0usize, 0.0f64));
        let mut other = (0usize, 0usize);
        for y in 0..SIZE {
            for x in 0..SIZE {
                let i = ((y * SIZE + x) * 4) as usize;
                if let Some(draft) = draft_at(read, x, y) {
                    let in_band = (draft - f64::from(ANGLE)).abs() < f64::from(TOLERANCE) + 0.5;
                    for c in 0..3 {
                        let off = (f64::from(tinted[i + c]) - predicted(lit[i + c], c, draft)).abs();
                        let tally = if in_band { &mut band } else { &mut clear };
                        tally.0 += 1;
                        tally.1 = tally.1.max(off);
                    }
                }
                if draft_at(1 - read, x, y).is_some() {
                    other.0 += 1;
                    if tinted[i..i + 3] != lit[i..i + 3] {
                        other.1 += 1;
                    }
                }
            }
        }
        println!(
            "sphere {read} read: {} channels clear of the band, worst {:.2} levels; {} in it, worst {:.2}; \
             the other sphere {} pixels, {} changed",
            clear.0, clear.1, band.0, band.1, other.0, other.1
        );
        assert!(clear.0 > 30_000 && clear.1 <= 1.5, "clear of the band, the closed form: {clear:?}");
        assert!(band.0 > 3_000 && band.1 <= 1.5, "in the band, the closed form: {band:?}");
        assert!(other.0 > 10_000 && other.1 == 0, "the other body is lit as it was: {other:?}");
    }
}

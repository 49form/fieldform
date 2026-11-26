// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! A surface read paints the body it names and leaves every other body lit.
//!
//! Two red spheres side by side, one of them painted with isophotes by its position in the order
//! the program folds the part's bodies -- the document's `folded_bodies`, which is the order the
//! owners buffer numbers them in and the one the application asks for. Every pixel of the painted
//! sphere is one of the read's two greys or between them; every pixel of the other is the red
//! light gives it, and not grey. Then the other sphere, so the test is not passing because one
//! body happens to be first.
//!
//! No adapter is a skip, said out loud, as the other GPU tests here do.

use std::io::Write;

use fieldform_gpu::{
    cpu_march::pixel_ray, generate, BodyPaint, Camera, Isophotes, Look, Paint, RenderError, Renderer,
    ShadingResources,
};
use fieldform_scene::{Document, Graph, Material, Node, ParamRef, Place};
use nalgebra::{Point3, Vector3};

const SIZE: u32 = 400;
const RADIUS: f64 = 20.0;
const CENTRES: [f64; 2] = [-25.0, 25.0];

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

/// Paints the sphere at `CENTRES[sphere]` with isophotes and reads the frame back.
fn frame(sphere: usize) -> Result<Vec<u8>, RenderError> {
    let lit = ParamRef::Literal;
    let mut g = Graph::empty();
    let ids: Vec<_> = CENTRES
        .iter()
        .map(|&x| g.add(Node::Sphere { centre: Place::At([lit(x), lit(0.0), lit(0.0)]), radius: lit(RADIUS) }))
        .collect();
    let doc = Document::new();
    // Ids are drawn at random, so which sphere is folded first is not which was made first.
    let body = doc.folded_bodies(&g).iter().position(|id| *id == ids[sphere]).expect("a root") as u32;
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
    let red = Material { base_color: [0.8, 0.05, 0.05], ..Material::default() };
    let mut look = Look::studio(red, camera.forward, camera.right, camera.up);
    look.paints = vec![BodyPaint { body, paint: Paint::Isophotes(Isophotes::new(-camera.forward, 16, false)) }];
    renderer.present(&mut shading, &camera, SIZE, SIZE, 512, &look, 0)?;
    renderer.device().poll(wgpu::PollType::wait_indefinitely()).map_err(|_| RenderError::Readback)?;
    Ok(renderer.read_display(&shading)?.rgba)
}

/// For each sphere, how many of its pixels are grey and how many are not, clear of its rim.
fn tally(rgba: &[u8]) -> [(usize, usize); 2] {
    let camera = camera();
    let mut out = [(0, 0); 2];
    for y in 0..SIZE {
        for x in 0..SIZE {
            let (o, _) = pixel_ray(&camera, (SIZE, SIZE), x, y);
            for (k, c) in CENTRES.iter().enumerate() {
                if (f64::from(o.x) - c).hypot(f64::from(o.z)) < RADIUS - 1.0 {
                    let i = ((y * SIZE + x) * 4) as usize;
                    let p = &rgba[i..i + 3];
                    if p[0] == p[1] && p[1] == p[2] && p[0] <= 128 {
                        out[k].0 += 1;
                    } else {
                        out[k].1 += 1;
                    }
                }
            }
        }
    }
    out
}

#[test]
fn a_read_paints_its_own_body_and_no_other() {
    for painted in [1usize, 0] {
        let rgba = match frame(painted) {
            Ok(f) => f,
            Err(RenderError::NoAdapter) => {
                let _ = writeln!(
                    std::io::stderr(),
                    "SKIPPED a_read_paints_its_own_body_and_no_other: no GPU adapter on this machine"
                );
                return;
            }
            Err(e) => panic!("the renderer would not start on an adapter that exists: {e}"),
        };
        let counts = tally(&rgba);
        println!("sphere {painted} painted: (grey, not grey) per sphere {counts:?}");
        let (p, other) = (counts[painted], counts[1 - painted]);
        assert!(p.0 > 1000 && p.1 == 0, "sphere {painted}, the painted one, is all grey: {p:?}");
        assert!(other.0 == 0 && other.1 > 1000, "the other body is lit, never grey: {other:?}");
    }
}

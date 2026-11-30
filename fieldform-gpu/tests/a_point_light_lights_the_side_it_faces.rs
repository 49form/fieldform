// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! **A point light lights the side of a part it faces, and nothing past its reach** (backlog item
//! 164). A grey sphere seen from the front, with every other light and the room turned off, is lit
//! by one point light off to its right: the right of its face is bright and the left dark. The same
//! light reaching less than its distance to the sphere lights nothing at all.

use fieldform_gpu::{generate, Camera, Look, PointLight, RenderError, Renderer, ShadingResources};
use fieldform_scene::{Document, Graph, Material, Node, ParamRef, Place};
use nalgebra::{Point3, Vector3};

const SIZE: u32 = 400;
const RADIUS: f64 = 20.0;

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

/// The frame of the sphere lit by one point light `reach` millimetres long, off to its right.
fn frame(reach: f32) -> Result<Vec<u8>, RenderError> {
    let lit = ParamRef::Literal;
    let mut g = Graph::empty();
    g.add(Node::Sphere { centre: Place::At([lit(0.0), lit(0.0), lit(0.0)]), radius: lit(RADIUS) });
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
    let grey = Material { base_color: [0.5, 0.5, 0.5], roughness: 0.8, ..Material::default() };
    let mut look = Look::studio(grey, camera.forward, camera.right, camera.up);
    for light in &mut look.lights {
        light.intensity = 0.0;
    }
    look.environment_intensity = 0.0;
    look.points = vec![PointLight { position: [80.0, -60.0, 0.0], color: [1.0; 3], intensity: 3.0, reach }];
    renderer.present(&mut shading, &camera, SIZE, SIZE, 512, &look, 0)?;
    renderer.device().poll(wgpu::PollType::wait_indefinitely()).map_err(|_| RenderError::Readback)?;
    Ok(renderer.read_display(&shading)?.rgba)
}

/// How bright the pixel `mm` to the right of the sphere's middle is, as the sum of its channels.
fn brightness(rgba: &[u8], mm: f64) -> u32 {
    // Four pixels a millimetre: the orthographic frame is a hundred millimetres tall.
    let x = (SIZE as f64 / 2.0 + mm * SIZE as f64 / 100.0) as usize;
    let y = SIZE as usize / 2;
    let i = (y * SIZE as usize + x) * 4;
    rgba[i] as u32 + rgba[i + 1] as u32 + rgba[i + 2] as u32
}

#[test]
fn a_point_light_lights_the_side_it_faces_and_nothing_past_its_reach() {
    let reaching = match frame(0.0) {
        Ok(rgba) => rgba,
        // No adapter: nothing to say about a shader that cannot run.
        Err(RenderError::NoAdapter) => return,
        Err(e) => panic!("the frame would not draw: {e}"),
    };
    let (facing, away) = (brightness(&reaching, 0.5 * RADIUS), brightness(&reaching, -0.5 * RADIUS));
    assert!(facing > away + 60, "the side facing the light reads {facing}, the side away {away}");
    let short = frame(20.0).expect("draws");
    let (facing_short, away_short) = (brightness(&short, 0.5 * RADIUS), brightness(&short, -0.5 * RADIUS));
    assert!(
        facing_short < facing / 2 && facing_short.abs_diff(away_short) < 12,
        "a light reaching 20 mm, 70 mm from the sphere, still lights it: {facing_short} against {away_short}"
    );
}

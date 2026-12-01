// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! **The headlight lights what faces the viewer, and a face darkens only as it turns away**
//! (backlog item 116). A grey sphere seen from the front under the Headlight choice: its middle,
//! which faces the eye, is brighter than a point near its rim; and the same frame with the
//! headlight's strength at nought is darker everywhere -- the control that the light reaches the
//! picture at all. And a chrome sphere is lit the same way: a metal has no diffuse for one light
//! from the eye to show, so the headlight draws every material matte.

use fieldform_gpu::{generate, Camera, EnvironmentChoice, Look, RenderError, Renderer, ShadingResources};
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

/// The sphere under the headlight, with its light at `scale` of its strength.
fn frame(scale: f32, material: Material) -> Result<Vec<u8>, RenderError> {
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
    let maps = EnvironmentChoice::Headlight.bake();
    let mut shading = ShadingResources::new(renderer.device(), renderer.queue(), &maps)?;
    let mut look = Look::for_environment(EnvironmentChoice::Headlight, material, camera.forward, camera.right, camera.up);
    for light in &mut look.lights {
        light.intensity *= scale;
    }
    renderer.present(&mut shading, &camera, SIZE, SIZE, 512, &look, 0)?;
    renderer.device().poll(wgpu::PollType::wait_indefinitely()).map_err(|_| RenderError::Readback)?;
    Ok(renderer.read_display(&shading)?.rgba)
}

/// How bright the pixel `mm` to the right of the sphere's middle is, as the sum of its channels.
fn brightness(rgba: &[u8], mm: f64) -> u32 {
    let x = (SIZE as f64 / 2.0 + mm * SIZE as f64 / 100.0) as usize;
    let y = SIZE as usize / 2;
    let i = (y * SIZE as usize + x) * 4;
    rgba[i] as u32 + rgba[i + 1] as u32 + rgba[i + 2] as u32
}

#[test]
fn the_headlight_lights_what_faces_the_viewer_and_darkens_what_turns_away() {
    let grey = || Material { base_color: [0.5, 0.5, 0.5], roughness: 0.8, ..Material::default() };
    let on = match frame(1.0, grey()) {
        Ok(rgba) => rgba,
        Err(RenderError::NoAdapter) => return,
        Err(e) => panic!("the frame would not draw: {e}"),
    };
    let off = frame(0.0, grey()).expect("draws");
    let (middle, rim) = (brightness(&on, 0.0), brightness(&on, 0.9 * RADIUS));
    let (middle_off, rim_off) = (brightness(&off, 0.0), brightness(&off, 0.9 * RADIUS));
    eprintln!("headlight: middle {middle} rim {rim}; at nought: middle {middle_off} rim {rim_off}");
    assert!(middle > middle_off + 60, "the headlight reaches the face toward the eye: {middle} against {middle_off} without it");
    assert!(middle > rim + 60, "a face darkens as it turns away: middle {middle}, near the rim {rim}");
    let chrome = frame(1.0, Material::preset("Chrome").expect("a preset")).expect("draws");
    let (chrome_middle, chrome_rim) = (brightness(&chrome, 0.0), brightness(&chrome, 0.9 * RADIUS));
    eprintln!("chrome: middle {chrome_middle} rim {chrome_rim}");
    assert!(chrome_middle > chrome_rim + 60, "chrome is drawn matte, lit where it faces the eye: {chrome_middle} against {chrome_rim}");
}

// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! **A point light's shadow falls on the plane below the part, and only where the part hides the
//! light** (backlog item 164). A sphere hangs 20 mm over a plane facing up, with a point light
//! straight above it; seen from in front and above, on a light grey background, the plane just in
//! front of the sphere's foot is in its shadow and darker, a point on the plane well clear of it is
//! the background as it was, and a catcher whose darkness is nought darkens nothing.

use fieldform_gpu::{generate, Camera, Look, Occlusion, RenderError, Renderer, ShadingResources, ShadowCatcher};
use fieldform_scene::{Document, Graph, Material, Node, ParamRef, Place};
use nalgebra::{Point3, Vector3};

const SIZE: u32 = 360;

fn camera() -> Camera {
    Camera::looking_at(
        Point3::new(0.0, -150.0, 60.0),
        Point3::origin(),
        Vector3::z(),
        (Point3::new(0.0, 0.0, 10.0), 40.0),
        45.0,
        1.0,
    )
}

/// The still of the sphere over the plane, with a catcher whose shadow is `darkness` dark, or none.
fn frame(darkness: Option<f64>) -> Result<Vec<u8>, RenderError> {
    let lit = ParamRef::Literal;
    let mut g = Graph::empty();
    g.add(Node::Sphere { centre: Place::At([lit(0.0), lit(0.0), lit(20.0)]), radius: lit(10.0) });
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
    let mut camera = camera();
    camera.occlusion = Some(Occlusion::for_scene(Vector3::new(-0.3, -0.4, 0.86), 40.0));
    let light = [0.0, 0.0, 100.0];
    camera.shadows = darkness.map(|darkness| {
        let mut lights = [([0.0; 3], 0.0, 0.0); ShadowCatcher::MAX_LIGHTS];
        lights[0] = (light, 3.0, 0.0);
        ShadowCatcher {
            normal: Vector3::z(),
            origin: Point3::origin(),
            centre: Point3::origin(),
            radius: 200.0,
            darkness,
            // The block's own default: soft-edged, and faded over fifty millimetres from what casts it.
            falloff: 5.0,
            lights,
            count: 1,
        }
    });
    let maps = fieldform_gpu::EnvironmentChoice::Studio.bake();
    let mut shading = ShadingResources::new(renderer.device(), renderer.queue(), &maps)?;
    let mut look = Look::studio(Material::default(), camera.forward, camera.right, camera.up);
    look.background = [0.8, 0.8, 0.8];
    renderer.present(&mut shading, &camera, SIZE, SIZE, 512, &look, 0)?;
    renderer.device().poll(wgpu::PollType::wait_indefinitely()).map_err(|_| RenderError::Readback)?;
    Ok(renderer.read_display(&shading)?.rgba)
}

/// The brightness of the pixel that sees the plane at `(x, y, 0)`, as the sum of its channels.
fn brightness_at(rgba: &[u8], x: f64, y: f64) -> u32 {
    let camera = camera();
    let v = Point3::new(x, y, 0.0) - camera.eye;
    let depth = v.dot(&camera.forward);
    let u = v.dot(&camera.right) / (depth * camera.half_height * camera.aspect);
    let w = v.dot(&camera.up) / (depth * camera.half_height);
    let px = (((u + 1.0) * 0.5) * SIZE as f64) as usize;
    let py = (((1.0 - w) * 0.5) * SIZE as f64) as usize;
    let i = (py.min(SIZE as usize - 1) * SIZE as usize + px.min(SIZE as usize - 1)) * 4;
    rgba[i] as u32 + rgba[i + 1] as u32 + rgba[i + 2] as u32
}

#[test]
fn a_point_lights_shadow_falls_on_the_plane_below_and_nowhere_else() {
    let shadowed = match frame(Some(0.9)) {
        Ok(rgba) => rgba,
        // No adapter: nothing to say about a shader that cannot run.
        Err(RenderError::NoAdapter) => return,
        Err(e) => panic!("the frame would not draw: {e}"),
    };
    let plain = frame(None).expect("draws");
    let faded = frame(Some(0.0)).expect("draws");
    // In front of the sphere's foot, inside its shadow: the light is straight above a sphere 10 mm
    // across 20 mm up, so its shadow on the plane is about 12 mm across.
    let (under, under_plain) = (brightness_at(&shadowed, 0.0, -7.0), brightness_at(&plain, 0.0, -7.0));
    assert!(under + 150 < under_plain, "the plane in the sphere's shadow reads {under} against {under_plain} with no catcher");
    // Well clear of it, the background as it was.
    let (clear, clear_plain) = (brightness_at(&shadowed, 40.0, -30.0), brightness_at(&plain, 40.0, -30.0));
    assert!(clear.abs_diff(clear_plain) <= 6, "the plane clear of the shadow reads {clear} against {clear_plain}");
    // A catcher whose shadow has no darkness darkens nothing.
    let under_faded = brightness_at(&faded, 0.0, -7.0);
    assert!(under_faded.abs_diff(under_plain) <= 6, "a shadow nought dark reads {under_faded} against {under_plain}");
}

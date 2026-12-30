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
    camera_about((Point3::new(0.0, 0.0, 10.0), 40.0))
}

/// The camera, told that every surface lies inside `scene`.
fn camera_about(scene: (Point3<f64>, f64)) -> Camera {
    Camera::looking_at(Point3::new(0.0, -150.0, 60.0), Point3::origin(), Vector3::z(), scene, 45.0, 1.0)
}

/// The sphere that just holds the part, which is a ball of 10 mm about `(0, 0, 20)`.
const TIGHT: ([f64; 3], f64) = ([0.0, 0.0, 20.0], 10.25);

/// The still of the sphere over the plane, with a catcher whose shadow is `darkness` dark, or none.
fn frame(darkness: Option<f64>) -> Result<Vec<u8>, RenderError> {
    frame_of(darkness, false, 5.0, camera())
}

/// The same through `camera`, its shadow as soft as a light `falloff` wide makes it; and with
/// `bounded` the shader is told the sphere every surface lies inside, as the application tells it
/// for a part with no unbounded body: the floor's shadow is then marched only where that sphere
/// could shade the plane.
fn frame_of(darkness: Option<f64>, bounded: bool, falloff: f64, mut camera: Camera) -> Result<Vec<u8>, RenderError> {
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
    camera.start_at_scene = bounded;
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
            // Five is the block's own default: soft-edged, and faded over fifty millimetres from
            // what casts it.
            falloff,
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

/// **The floor's shadow marched only where the part could shade it is the shadow marched whole.**
/// Told the sphere the part lies inside, the catcher reads the field only along the stretch of
/// each ray that the sphere is near enough to darken, and reads nothing at all for a point of the
/// plane no such stretch reaches. The picture is the one it was: the same dark under the ball, the
/// same soft edge, and the plane clear of it untouched.
///
/// **With the sphere that just holds the ball, and a light wide enough to shade well outside it.**
/// A soft shadow darkens the plane where a ray passes near the part without meeting it, so the
/// stretch reaches out of the sphere by the ray's own length over the softness. In a roomy sphere
/// under a sharp light, a stretch cut off at the sphere itself drew the same picture, and this
/// test could not tell the two apart; here the edge is mostly outside the sphere's own shadow.
#[test]
fn the_floors_shadow_marched_in_its_span_is_the_shadow_marched_whole() {
    let about = || camera_about((Point3::from(TIGHT.0), TIGHT.1));
    // Fifty wide a hundred up: the softest a shadow is drawn.
    let falloff = 50.0;
    let whole = match frame_of(Some(0.9), false, falloff, about()) {
        Ok(rgba) => rgba,
        Err(RenderError::NoAdapter) => return,
        Err(e) => panic!("the frame would not draw: {e}"),
    };
    let spanned = frame_of(Some(0.9), true, falloff, about()).expect("draws");
    let plain = frame_of(None, true, falloff, about()).expect("draws");
    // Not vacuous: there is a shadow, most of it the soft edge that is neither dark nor clear.
    let sum = |rgba: &[u8], i: usize| rgba[i] as i32 + rgba[i + 1] as i32 + rgba[i + 2] as i32;
    let (mut dark, mut edge) = (0, 0);
    let (mut worst, mut apart) = (0, 0);
    // The plane alone: a pixel the ball covers is the ball's, and a camera that starts its rays at
    // the eye, as the whole march's does, draws a ball this near its sphere differently.
    let ground = [plain[0], plain[1], plain[2]];
    for i in (0..whole.len()).step_by(4) {
        if plain[i..i + 3] != ground {
            continue;
        }
        let fall = sum(&plain, i) - sum(&whole, i);
        dark += usize::from(fall > 150);
        edge += usize::from((20..=150).contains(&fall));
        let off = (0..3).map(|c| (whole[i + c] as i32 - spanned[i + c] as i32).abs()).max().unwrap_or(0);
        worst = worst.max(off);
        apart += usize::from(off > 2);
    }
    assert!(edge > 2000, "a shadow with a wide soft edge: {dark} dark pixels and {edge} on its edge");
    // A reading is taken at other places along a ray that starts where the stretch begins, so a
    // pixel of the soft edge may differ by a level or two; none by as much as would show.
    assert!(worst <= 6, "a pixel differs by {worst} of 255 between the two marches");
    assert!(apart * 20 < edge, "{apart} pixels differ by more than 2 of 255, of {edge} on the edge");
}

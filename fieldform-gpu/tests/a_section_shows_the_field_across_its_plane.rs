// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! A section that shows the field paints its plane with the field's own reading, and the reading
//! is the one the closed form gives.
//!
//! A sphere of 20 mm cut by the plane through its middle, looked at straight along the plane's
//! normal with parallel rays, so every pixel knows how far from the axis its ray runs and the
//! sphere's distance there is that less the radius, exactly. From the side the section cuts away
//! every ray inside the scene's sphere comes to the plane first and rests on it: negative inside
//! the ball, nought on its outline, positive out to the edge of the scene. From the side it
//! keeps, a ray that meets the ball stops on the ball as it always did, and only the rays that
//! pass it reach the plane.
//!
//! Then the picture: the inside warm and the outside cool, the surface white, a line at each band.
//!
//! And a row of balls, for the tile cull: a plane's reading is of the field wherever the plane
//! lies, which out between two balls is the distance to one that no ray of the pixel's tile can
//! reach, so it is read with the tile's mask put down.
//!
//! No adapter is a skip, said out loud, as the other GPU tests here do.

use std::io::Write;

use fieldform_gpu::{
    cpu_march::pixel_ray, generate, Camera, Look, RenderError, Renderer, Sections, ShadingResources, FIELD_PLANE,
};
use fieldform_scene::{Document, Graph, Material, Node, ParamRef, Place};
use nalgebra::{Point3, Vector3};

const SIZE: u32 = 384;
const BALL: f64 = 20.0;
const SCENE: f64 = 40.0;
const HALF: f64 = 45.0;
const STEP: f64 = 5.0;

fn lit(v: f64) -> ParamRef {
    ParamRef::Literal(v)
}

fn renderer() -> Result<Renderer, RenderError> {
    renderer_of(&[(0.0, BALL)])
}

/// A renderer of balls along the X axis, each `(x, radius)`, every one a body of its own.
fn renderer_of(balls: &[(f64, f64)]) -> Result<Renderer, RenderError> {
    let mut graph = Graph::empty();
    for (x, radius) in balls {
        graph.add(Node::Sphere { centre: Place::At([lit(*x), lit(0.0), lit(0.0)]), radius: lit(*radius) });
    }
    let program = generate(&Document::new(), &graph).map_err(|e| RenderError::Shader(e.to_string()))?;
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
    Ok(renderer)
}

/// Along the Z axis with parallel rays, from above or from below, the section through z = 0
/// keeping what is below it.
fn camera(from_above: bool, showing: bool) -> Camera {
    let z = if from_above { 100.0 } else { -100.0 };
    let mut camera =
        Camera::looking_at(Point3::new(0.0, 0.0, z), Point3::origin(), Vector3::y(), (Point3::origin(), SCENE), 45.0, 1.0);
    camera.orthographic = true;
    camera.half_height = HALF;
    // As the viewport draws a bounded part: rays start where they enter the scene's sphere, and
    // a field plane is the disc that sphere cuts from it.
    camera.start_at_scene = true;
    camera.sections = Sections::of(&[(Vector3::z(), 0.0)]);
    camera.field_planes = u8::from(showing);
    camera.field_step = STEP;
    camera
}

/// How far from the Z axis a pixel's ray runs, mm.
fn rho(camera: &Camera, x: u32, y: u32) -> f64 {
    let (o, _) = pixel_ray(camera, (SIZE, SIZE), x, y);
    f64::from(o.x).hypot(f64::from(o.y))
}

fn skip(name: &str) {
    let _ = writeln!(
        std::io::stderr(),
        "SKIPPED {name}: no GPU adapter on this machine, so the field plane was not exercised"
    );
}

#[test]
fn a_section_shows_the_field_across_its_plane() {
    let renderer = match renderer() {
        Ok(r) => r,
        Err(RenderError::NoAdapter) => return skip("a_section_shows_the_field_across_its_plane"),
        Err(e) => panic!("the renderer would not start on an adapter that exists: {e}"),
    };
    // A pixel's width, which is how far a ray can stand from where its pixel is judged to be.
    let edge = 2.0 * HALF / f64::from(SIZE);

    // From the side the section cuts away: the plane is all there is to see.
    let above = camera(true, true);
    let hits = renderer.render(&above, SIZE, SIZE, 512).expect("renders");
    let (mut on_plane, mut inside, mut outside, mut worst) = (0usize, 0usize, 0usize, 0.0f64);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let hit = &hits[(y * SIZE + x) as usize];
            let rho = rho(&above, x, y);
            if rho > SCENE + edge {
                assert!(!hit.is_hit(), "past the scene's sphere there is no plane: pixel ({x}, {y}) at {rho:.2} mm");
                continue;
            }
            if rho > SCENE - edge {
                continue;
            }
            let reading = hit.field().unwrap_or_else(|| panic!("pixel ({x}, {y}) at {rho:.2} mm rests on the plane: body {}", hit.body));
            assert!((hit.depth - 100.0).abs() < 1e-3, "and the plane is where the section is: depth {}", hit.depth);
            worst = worst.max((reading - (rho - BALL)).abs());
            on_plane += 1;
            inside += usize::from(reading < 0.0);
            outside += usize::from(reading > 0.0);
        }
    }
    println!("from the cut side: {on_plane} pixels on the plane, {inside} inside the ball and {outside} outside; the reading is off the closed form by {worst:.5} mm at most");
    assert!(inside > 15_000 && outside > 50_000, "{inside} inside, {outside} outside");
    assert!(worst < 2e-3, "the plane reads {worst:.5} mm off the sphere's own distance");

    // From the side it keeps: the ball stands before the plane where a ray meets it.
    let below = camera(false, true);
    let hits = renderer.render(&below, SIZE, SIZE, 512).expect("renders");
    let (mut ball, mut plane) = (0usize, 0usize);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let hit = &hits[(y * SIZE + x) as usize];
            let rho = rho(&below, x, y);
            if rho < BALL - edge {
                assert!(hit.is_hit() && hit.body == 0 && hit.field().is_none(), "pixel ({x}, {y}) at {rho:.2} mm is the ball's: body {}", hit.body);
                ball += 1;
            } else if rho > BALL + edge && rho < SCENE - edge {
                let reading = hit.field().unwrap_or_else(|| panic!("pixel ({x}, {y}) at {rho:.2} mm passes the ball and rests on the plane"));
                assert!((reading - (rho - BALL)).abs() < 2e-3, "{reading} at {rho:.2} mm");
                plane += 1;
            }
        }
    }
    assert!(ball > 15_000 && plane > 50_000, "{ball} on the ball, {plane} on the plane");

    // And a section that does not show the field cuts solid, as it did: a cap and nothing else.
    let plain = camera(true, false);
    let hits = renderer.render(&plain, SIZE, SIZE, 512).expect("renders");
    let planar = hits.iter().filter(|h| h.body == FIELD_PLANE).count();
    let cap = hits.iter().filter(|h| h.is_hit() && h.body == 0).count();
    assert_eq!(planar, 0, "no pixel rests on a plane nobody asked to see");
    assert!(cap > 15_000 && cap < 25_000, "the cap is the ball's own section: {cap} pixels");
}

/// **The plane reads every body, whatever its pixel's tile can reach.** Six balls in a row, each
/// a body, looked down on with parallel rays: a tile's rays run straight down past one ball or
/// two, the cull rules the rest out for that tile, and a point of the plane half way to a ball
/// further along is nearer to that ball than to any the tile kept. Read under the tile's mask it
/// answered the distance to the kept ones.
#[test]
fn a_field_plane_reads_the_bodies_its_tile_cannot_reach() {
    const ROW: [f64; 6] = [-50.0, -30.0, -10.0, 10.0, 30.0, 50.0];
    const SMALL: f64 = 6.0;
    let balls: Vec<(f64, f64)> = ROW.iter().map(|x| (*x, SMALL)).collect();
    let renderer = match renderer_of(&balls) {
        Ok(r) => r,
        Err(RenderError::NoAdapter) => return skip("a_field_plane_reads_the_bodies_its_tile_cannot_reach"),
        Err(e) => panic!("the renderer would not start on an adapter that exists: {e}"),
    };
    let scene = 70.0;
    let mut camera =
        Camera::looking_at(Point3::new(0.0, 0.0, 200.0), Point3::origin(), Vector3::y(), (Point3::origin(), scene), 45.0, 1.0);
    camera.orthographic = true;
    camera.half_height = 75.0;
    camera.start_at_scene = true;
    camera.sections = Sections::of(&[(Vector3::z(), 0.0)]);
    camera.field_planes = 1;
    assert!(camera.cull, "the cull is on, as the viewport draws");
    let hits = renderer.render(&camera, SIZE, SIZE, 512).expect("renders");
    let (mut read, mut worst, mut at) = (0usize, 0.0f64, (0.0, 0.0));
    for y in 0..SIZE {
        for x in 0..SIZE {
            let (o, _) = pixel_ray(&camera, (SIZE, SIZE), x, y);
            let (px, py) = (f64::from(o.x), f64::from(o.y));
            if px.hypot(py) > scene - 1.0 {
                continue;
            }
            let reading = hits[(y * SIZE + x) as usize].field().expect("on the plane");
            let field = ROW.iter().map(|c| (px - c).hypot(py) - SMALL).fold(f64::INFINITY, f64::min);
            if (reading - field).abs() > worst {
                worst = (reading - field).abs();
                at = (px, py);
            }
            read += 1;
        }
    }
    println!("{read} pixels on the plane; the reading is off the nearest ball's distance by {worst:.5} mm at most, at {at:?}");
    assert!(read > 50_000, "{read} pixels on the plane");
    assert!(worst < 2e-3, "the plane reads {worst:.4} mm off the nearest ball's distance at {at:?}");
}

#[test]
fn a_field_plane_is_warm_inside_cool_outside_and_white_on_the_surface() {
    let renderer = match renderer() {
        Ok(r) => r,
        Err(RenderError::NoAdapter) => return skip("a_field_plane_is_warm_inside_cool_outside_and_white_on_the_surface"),
        Err(e) => panic!("the renderer would not start on an adapter that exists: {e}"),
    };
    let mut camera = camera(true, true);
    let maps = fieldform_gpu::EnvironmentChoice::Studio.bake();
    let mut shading = ShadingResources::new(renderer.device(), renderer.queue(), &maps).expect("the lighting pass");
    let look = Look::studio(Material::default(), camera.forward, camera.right, camera.up);
    let row = SIZE / 2;
    let mut drawn = |camera: &Camera| -> Vec<u8> {
        renderer.present(&mut shading, camera, SIZE, SIZE, 512, &look, 0).expect("presents");
        renderer.device().poll(wgpu::PollType::wait_indefinitely()).expect("the device answers");
        renderer.read_display(&shading).expect("reads back").rgba
    };
    let rgba = drawn(&camera);
    // Along the row through the middle, from the axis outward: the colour where the ray runs
    // `at` millimetres from the axis.
    let read = |rgba: &[u8], camera: &Camera, at: f64| -> [i32; 3] {
        let x = (SIZE / 2..SIZE)
            .min_by(|a, b| (rho(camera, *a, row) - at).abs().total_cmp(&(rho(camera, *b, row) - at).abs()))
            .expect("a pixel");
        let i = ((row * SIZE + x) * 4) as usize;
        [i32::from(rgba[i]), i32::from(rgba[i + 1]), i32::from(rgba[i + 2])]
    };
    let colour = |at: f64| read(&rgba, &camera, at);
    // The middle of a band inside the ball, and of one outside it.
    let inside = colour(BALL - 1.5 * STEP);
    let outside = colour(BALL + 2.5 * STEP);
    assert!(inside[0] > inside[2] + 80, "inside the ball is warm: {inside:?}");
    assert!(outside[2] > outside[0] + 80, "outside it is cool: {outside:?}");
    // The surface, where the reading is nought.
    let surface = colour(BALL);
    assert!(surface.iter().all(|c| *c > 215), "the surface is white: {surface:?}");
    // A band's edge carries a line, darker than the band beside it, and every fifth a heavier one.
    let (line, beside) = (colour(BALL + 2.0 * STEP), colour(BALL + 2.5 * STEP));
    assert!(line[2] < beside[2] - 25, "a band's edge is a line: {line:?} beside {beside:?}");
    // Past the scene's sphere there is no plane, and the backdrop shows.
    let i = ((row * SIZE + SIZE - 2) * 4) as usize;
    let backdrop = [i32::from(rgba[i]), i32::from(rgba[i + 1]), i32::from(rgba[i + 2])];
    assert!(backdrop.iter().all(|c| *c < 90), "past the scene the backdrop shows: {backdrop:?}");

    // At bands 2 mm apart the fifth line is the one at 10 mm, and it is heavier than the fourth.
    camera.field_step = 2.0;
    let rgba = drawn(&camera);
    let (fifth, fourth) = (read(&rgba, &camera, BALL + 10.0), read(&rgba, &camera, BALL + 8.0));
    assert!(fifth[2] < fourth[2] - 25, "every fifth line is heavier: {fifth:?} against {fourth:?}");
}

/// **A faded plane shows what is behind it.** Asked for as a picture is, a ray from the side cut
/// away goes on past the plane wherever it has begun to fade: onto the ball's own cut face where it
/// meets the ball, and away past the scene where it does not. The middle of the disc is still the
/// plane, and from the side kept nothing changes, there being nothing behind the plane to see.
#[test]
fn a_faded_field_plane_shows_the_body_behind_it() {
    let renderer = match renderer() {
        Ok(r) => r,
        Err(RenderError::NoAdapter) => return skip("a_faded_field_plane_shows_the_body_behind_it"),
        Err(e) => panic!("the renderer would not start on an adapter that exists: {e}"),
    };
    let edge = 2.0 * HALF / f64::from(SIZE);
    // Where the fade begins: three tenths of the way out of the disc.
    let whole = 0.3 * SCENE;
    let mut above = camera(true, true);
    above.field_fade = true;
    let hits = renderer.render(&above, SIZE, SIZE, 512).expect("renders");
    let (mut plane, mut cap, mut past) = (0usize, 0usize, 0usize);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let hit = &hits[(y * SIZE + x) as usize];
            let rho = rho(&above, x, y);
            if rho < whole - edge {
                assert!(hit.field().is_some(), "pixel ({x}, {y}) at {rho:.2} mm is the plane: body {}", hit.body);
                plane += 1;
            } else if rho > whole + 3.0 && rho < BALL - edge {
                assert!(hit.is_hit() && hit.body == 0 && hit.field().is_none(), "pixel ({x}, {y}) at {rho:.2} mm is the ball's cut face: body {}", hit.body);
                assert!((hit.depth - 100.0).abs() < 1e-2, "which stands where the section is: depth {}", hit.depth);
                cap += 1;
            } else if rho > BALL + edge && rho < SCENE - edge && rho > whole + 3.0 {
                assert!(!hit.is_hit(), "pixel ({x}, {y}) at {rho:.2} mm passes the ball and finds nothing: body {}", hit.body);
                past += 1;
            }
        }
    }
    assert!(plane > 5_000 && cap > 5_000 && past > 30_000, "{plane} on the plane, {cap} on the cap, {past} past");

    // In the picture the cut face is there under the paint: not the backdrop, and not the paint
    // of a solid disc. The scene is drawn close about the ball, so that its rim is where the
    // plane has all but gone.
    let close = |fade: bool| {
        let mut camera = Camera::looking_at(Point3::new(0.0, 0.0, 100.0), Point3::origin(), Vector3::y(), (Point3::origin(), 22.0), 45.0, 1.0);
        camera.orthographic = true;
        camera.half_height = HALF;
        camera.start_at_scene = true;
        camera.sections = Sections::of(&[(Vector3::z(), 0.0)]);
        camera.field_planes = 1;
        camera.field_step = STEP;
        camera.field_fade = fade;
        camera
    };
    let above = close(true);
    let maps = fieldform_gpu::EnvironmentChoice::Studio.bake();
    let mut shading = ShadingResources::new(renderer.device(), renderer.queue(), &maps).expect("the lighting pass");
    let look = Look::studio(Material::default(), above.forward, above.right, above.up);
    let mut drawn = |camera: &Camera| -> Vec<u8> {
        renderer.present(&mut shading, camera, SIZE, SIZE, 512, &look, 0).expect("presents");
        renderer.device().poll(wgpu::PollType::wait_indefinitely()).expect("the device answers");
        renderer.read_display(&shading).expect("reads back").rgba
    };
    let faded = drawn(&above);
    let solid = drawn(&close(false));
    let row = SIZE / 2;
    let at = |rgba: &[u8], mm: f64| -> [i32; 3] {
        let x = (SIZE / 2..SIZE)
            .min_by(|a, b| (rho(&above, *a, row) - mm).abs().total_cmp(&(rho(&above, *b, row) - mm).abs()))
            .expect("a pixel");
        let i = ((row * SIZE + x) * 4) as usize;
        [i32::from(rgba[i]), i32::from(rgba[i + 1]), i32::from(rgba[i + 2])]
    };
    let apart = |a: [i32; 3], b: [i32; 3]| a.iter().zip(b).map(|(a, b)| (a - b).abs()).sum::<i32>();
    let (on_cap, past_it, disc) = (at(&faded, BALL - 2.0), at(&faded, BALL + 1.5), at(&solid, BALL - 2.0));
    assert!(apart(on_cap, disc) > 30, "the plane has faded: {on_cap:?} against {disc:?}");
    assert!(apart(on_cap, past_it) > 30, "and the face shows through it: {on_cap:?} against {past_it:?} beside");
}

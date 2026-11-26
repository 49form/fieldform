// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! Both line reads -- isophotes and highlight lines -- are drawn where their closed forms say,
//! as wide as they are asked to be.
//!
//! A sphere seen orthographically is the one surface whose every point and normal is closed form:
//! the pixel whose ray passes at `(x, z)` sees the point `(x, -sqrt(R^2 - x^2 - z^2), z)` with the
//! normal pointing out from the centre. So every pixel of the disc knows each read's value there
//! in lines, exactly, and from its neighbours how fast that moves -- and so how far it is from the
//! nearest line in pixels. The painted frame is held to that: exactly the line's grey within a
//! fifth of a pixel of a line's centre, exactly the surface's beyond two and a half pixels of
//! every line, and along the row through the middle each line's coverage adds up to the width
//! asked for, centred where the arithmetic puts it. Each read is checked both ways round, which is
//! what the inversion is.
//!
//! The closed forms here are written from the definitions, not from the shader or from the types
//! that feed it: an isophote is where the angle to the direction is the middle of one of `count`
//! steps of the half-turn, and a highlight line is where the normal, carried on, meets one of the
//! lights in their plane.
//!
//! No adapter is a skip, said out loud, as the other GPU tests here do.

use std::io::Write;

use fieldform_gpu::{
    cpu_march::pixel_ray, generate, BodyPaint, Camera, Highlights, Isophotes, Look, Paint, RenderError, Renderer,
    ShadingResources,
};
use fieldform_scene::{Document, Graph, Material, Node, ParamRef, Place};
use nalgebra::{Point3, Vector3};

const SIZE: u32 = 512;
const RADIUS: f64 = 20.0;
/// Half the frame's height in millimetres: the sphere's radius is 0.8 of it.
const HALF: f64 = 25.0;
const LINES: u32 = 16;
const WIDTH_PX: f32 = 1.5;
/// The highlight rig hangs over a sphere of this radius about the origin, with its plane twice
/// this out, so its lights are twice this over `LINES` apart.
const RIG_RADIUS: f64 = 25.0;

fn sphere() -> Graph {
    let mut g = Graph::empty();
    let lit = ParamRef::Literal;
    g.add(Node::Sphere { centre: Place::At([lit(0.0), lit(0.0), lit(0.0)]), radius: lit(RADIUS) });
    g
}

fn camera() -> Camera {
    let mut camera = Camera::looking_at(
        Point3::new(0.0, -100.0, 0.0),
        Point3::origin(),
        Vector3::z(),
        (Point3::origin(), RADIUS * 1.25),
        45.0,
        1.0,
    );
    camera.orthographic = true;
    camera.half_height = HALF;
    camera
}

fn paint(read: Paint) -> Result<Vec<u8>, RenderError> {
    let doc = Document::new();
    let program = generate(&doc, &sphere()).map_err(|e| RenderError::Shader(e.to_string()))?;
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
    look.selected = None;
    look.paints = vec![BodyPaint { body: 0, paint: read }];
    look.line_width = WIDTH_PX;
    renderer.present(&mut shading, &camera, SIZE, SIZE, 512, &look, 0)?;
    renderer.device().poll(wgpu::PollType::wait_indefinitely()).map_err(|_| RenderError::Readback)?;
    let image = renderer.read_display(&shading)?;
    assert_eq!((image.width, image.height), (SIZE, SIZE));
    Ok(image.rgba)
}

/// The point and normal a pixel's ray finds on the sphere, or `None` off it.
fn on_sphere(camera: &Camera, x: u32, y: u32) -> Option<(Vector3<f64>, Vector3<f64>)> {
    let (o, _) = pixel_ray(camera, (SIZE, SIZE), x, y);
    let (px, pz) = (f64::from(o.x), f64::from(o.z));
    let under = RADIUS * RADIUS - px * px - pz * pz;
    (under > 0.0).then(|| {
        let p = Vector3::new(px, -under.sqrt(), pz);
        (p, p / RADIUS)
    })
}

struct Verdict {
    on_line: usize,
    on_line_wrong: usize,
    between: usize,
    between_wrong: usize,
    worst_centre_px: f64,
    widths: Vec<f64>,
}

/// Holds a painted frame to a read whose value in lines at a point and normal is `value`: a
/// line's centre wherever that is a whole number and a half.
fn judge(rgba: &[u8], greys: (f32, f32), value: &dyn Fn(Vector3<f64>, Vector3<f64>) -> Option<f64>) -> Verdict {
    let camera = camera();
    let mm_per_px = 2.0 * HALF / f64::from(SIZE);
    let surface = i32::from((greys.0 * 255.0).round() as u8);
    let line = i32::from((greys.1 * 255.0).round() as u8);
    let at = |x: u32, y: u32| on_sphere(&camera, x, y).and_then(|(p, n)| value(p, n));
    // Lines per pixel along each axis, by central differences of the closed form.
    let rates = |x: u32, y: u32| -> Option<(f64, f64)> {
        let dx = (at(x + 1, y)? - at(x - 1, y)?) / 2.0;
        let dy = (at(x, y + 1)? - at(x, y - 1)?) / 2.0;
        Some((dx, dy))
    };
    let mut v = Verdict {
        on_line: 0,
        on_line_wrong: 0,
        between: 0,
        between_wrong: 0,
        worst_centre_px: 0.0,
        widths: Vec::new(),
    };
    for y in 1..SIZE - 1 {
        for x in 1..SIZE - 1 {
            let Some((p, _)) = on_sphere(&camera, x, y) else { continue };
            // Clear of the silhouette, where the frame's coverage is partial.
            if p.x.hypot(p.z) > RADIUS - 4.0 * mm_per_px {
                continue;
            }
            let (Some(here), Some((dx, dy))) = (at(x, y), rates(x, y)) else { continue };
            let rate = dx.hypot(dy);
            let period_px = 1.0 / rate;
            // Only where the lines are far enough apart to be lines rather than a fade.
            if period_px < 6.0 {
                continue;
            }
            let lines = here - 0.5;
            let off_px = (lines - lines.round()).abs() * period_px;
            let i = ((y * SIZE + x) * 4) as usize;
            let px = &rgba[i..i + 3];
            assert!(px[0] == px[1] && px[1] == px[2], "a line read's pixel is grey, not {px:?}");
            let got = i32::from(px[0]);
            // A 1.5-pixel line centred within a quarter pixel covers this pixel wholly; judged
            // inside a fifth, since the shader reads the rate from its neighbours and a percent
            // of it moves a pixel at 0.247 to a coverage of 0.996, one level of 255.
            if off_px < 0.2 {
                v.on_line += 1;
                if got != line {
                    v.on_line_wrong += 1;
                }
            } else if off_px > 2.5 {
                v.between += 1;
                if got != surface {
                    v.between_wrong += 1;
                }
            }
        }
    }
    // Along the row through the middle: each line's coverage, summed across it, is its width,
    // and its centroid is where the arithmetic says.
    let row = SIZE / 2;
    let mut lines: std::collections::BTreeMap<i64, (f64, f64)> = Default::default();
    for x in 1..SIZE - 1 {
        let (Some(here), Some((dx, _))) = (at(x, row), rates(x, row)) else { continue };
        let period_px = 1.0 / dx.abs();
        if period_px < 8.0 {
            continue;
        }
        let k = (here - 0.5).round();
        // Signed pixels from the line's centre along the row.
        let signed_px = (here - 0.5 - k) / dx;
        if signed_px.abs() > 0.4 * period_px {
            continue;
        }
        let i = ((row * SIZE + x) * 4) as usize;
        let coverage = (f64::from(rgba[i]) - f64::from(surface)) / f64::from(line - surface);
        let entry = lines.entry(k as i64 * 2 + i64::from(dx > 0.0)).or_default();
        entry.0 += coverage;
        entry.1 += coverage * signed_px;
    }
    for (sum, moment) in lines.values() {
        v.widths.push(*sum);
        v.worst_centre_px = v.worst_centre_px.max((moment / sum.max(1e-9)).abs());
    }
    v
}

fn report_and_check(what: &str, v: &Verdict) {
    println!(
        "{what}: {} pixels on a line ({} wrong), {} between lines ({} wrong), widths along the \
         middle row {:?} px, worst centre {:.3} px off",
        v.on_line,
        v.on_line_wrong,
        v.between,
        v.between_wrong,
        v.widths.iter().map(|w| (w * 100.0).round() / 100.0).collect::<Vec<_>>(),
        v.worst_centre_px,
    );
    assert!(v.on_line > 500, "{what}: the lines cover some of the disc: {} pixels", v.on_line);
    assert!(v.between > 30_000, "{what}: the grey between them is most of it: {} pixels", v.between);
    assert_eq!(v.on_line_wrong, 0, "{what}: pixels on a line's centre that are not the line's grey");
    assert_eq!(v.between_wrong, 0, "{what}: pixels clear of every line that are not the surface's grey");
    assert!(v.widths.len() >= 5, "{what}: lines judged along the middle row: {}", v.widths.len());
    for w in &v.widths {
        assert!((w - f64::from(WIDTH_PX)).abs() < 0.05, "{what}: a line {w:.3} px wide, asked for {WIDTH_PX}");
    }
    assert!(v.worst_centre_px < 0.1, "{what}: a line's centre {:.3} px from the arithmetic's", v.worst_centre_px);
}

/// Runs `read` both ways round and holds each frame to `value`; `false` where there is no adapter.
fn check(name: &str, read: impl Fn(bool) -> Paint, value: &dyn Fn(Vector3<f64>, Vector3<f64>) -> Option<f64>) -> bool {
    for inverted in [false, true] {
        let read = read(inverted);
        let rgba = match paint(read) {
            Ok(f) => f,
            Err(RenderError::NoAdapter) => {
                let _ = writeln!(
                    std::io::stderr(),
                    "SKIPPED {name}: no GPU adapter on this machine, so the line read was not exercised"
                );
                return false;
            }
            Err(e) => panic!("the renderer would not start on an adapter that exists: {e}"),
        };
        let v = judge(&rgba, read.greys(), value);
        report_and_check(&format!("{name}, inverted {inverted}"), &v);
    }
    true
}

#[test]
fn an_isophote_lies_where_the_angle_says() {
    // Toward the camera, so the angle at a pixel is the sphere's own polar angle there.
    let toward = Vector3::new(0.0, -1.0, 0.0);
    let step = std::f64::consts::PI / f64::from(LINES);
    check(
        "isophotes",
        |inverted| Paint::Isophotes(Isophotes::new(toward, LINES, inverted)),
        &|_, n| Some(n.angle(&toward) / step),
    );
}

#[test]
fn a_highlight_line_lies_where_the_light_says() {
    // Lights in the plane y = -2R facing the camera's way, running along Z, so they lie across X.
    let toward = Vector3::new(0.0, -1.0, 0.0);
    let plane_y = -2.0 * RIG_RADIUS;
    let spacing = 2.0 * RIG_RADIUS / f64::from(LINES);
    check(
        "highlight lines",
        |inverted| {
            Paint::Highlights(Highlights {
                height: -plane_y,
                ..Highlights::over(Point3::origin(), RIG_RADIUS, toward, Vector3::z(), LINES, inverted)
            })
        },
        &|p, n| {
            // Where the line from p along n reaches the plane, going forward.
            let s = (plane_y - p.y) / n.y;
            (s > 0.0).then(|| (p.x + n.x * s) / spacing)
        },
    );
}

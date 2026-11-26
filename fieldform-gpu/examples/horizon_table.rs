// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! The horizon on chrome, from the elevation table and from the cubes it replaced: two stills of
//! the same scene written to a folder, with a table of how sharp the reflected line is in each.
//!
//! Two shots. **Parts**: a chrome sphere and a chrome block with rounded edges, framed whole, so
//! the line runs across a surface of one curvature and across a fillet's change of curvature.
//! **Panel**: the side of a sphere 1.5 m in radius from a metre away with a narrow lens, where the
//! line falls — a gently curved panel seen as closely as a surface is judged, where half a degree
//! of reflection is several millimetres of surface and tens of pixels. "Sharp" is read off the
//! pictures themselves: the largest step in brightness between two neighbouring pixels on the
//! part, and the hundredth and thousandth largest, which are the line rather than one lucky
//! pixel.
//!
//! ```text
//! cargo run -p fieldform-gpu --example horizon_table -- <out dir>
//! ```

use fieldform_gpu::{
    generate, halton_jitter, Camera, EnvironmentChoice, EnvironmentMaps, Look, Renderer,
    ShadingResources,
};
use fieldform_scene::{Continuity, Document, Fillet, Graph, Material, Node, ParamRef};
use nalgebra::{Point3, Vector3};
use std::path::{Path, PathBuf};

const WIDTH: u32 = 1200;
const HEIGHT: u32 = 800;
const FRAMES: u32 = 8;

fn lit(v: f64) -> ParamRef {
    ParamRef::Literal(v)
}

fn at(x: f64, y: f64, z: f64) -> fieldform_scene::Place {
    fieldform_scene::Place::At([lit(x), lit(y), lit(z)])
}

#[derive(Clone, Copy)]
enum Shot {
    Parts,
    Panel,
}

impl Shot {
    fn name(self) -> &'static str {
        match self {
            Shot::Parts => "parts",
            Shot::Panel => "panel",
        }
    }

    fn graph(self) -> Graph {
        let mut g = Graph::empty();
        match self {
            Shot::Parts => {
                g.add(Node::Sphere { centre: at(-30.0, 0.0, 0.0), radius: lit(26.0) });
                g.add(Node::Cuboid {
                    centre: at(32.0, 0.0, 0.0),
                    size: [lit(40.0), lit(40.0), lit(40.0)],
                    turn: fieldform_scene::no_turn(),
                    edge: Fillet { radius: lit(8.0), continuity: Continuity::G1, second: None },
                });
            }
            Shot::Panel => {
                g.add(Node::Sphere { centre: at(0.0, 0.0, 0.0), radius: lit(1500.0) });
            }
        }
        g
    }

    fn camera(self) -> Camera {
        let aspect = f64::from(WIDTH) / f64::from(HEIGHT);
        match self {
            Shot::Parts => {
                Camera::framing((Point3::new(-60.0, -30.0, -30.0), Point3::new(60.0, 30.0, 30.0)), aspect)
            }
            // Looking level at the side of the sphere, at the height where its normal leans up
            // 3.5°: there a level view reflects to 7°, the line.
            Shot::Panel => {
                let tilt = 3.5f64.to_radians();
                let target = Point3::new(-1500.0 * tilt.cos(), 0.0, 1500.0 * tilt.sin());
                let eye = target + Vector3::new(-1000.0, 0.0, 0.0);
                Camera::looking_at(eye, target, Vector3::z(), (Point3::origin(), 1500.0), 8.0, aspect)
            }
        }
    }
}

struct Still {
    rgba: Vec<u8>,
    width: u32,
    height: u32,
}

fn still(shot: Shot, maps: &EnvironmentMaps) -> Result<Still, String> {
    let doc = Document::new();
    let graph = shot.graph();
    let program = generate(&doc, &graph).map_err(|e| e.to_string())?;
    let renderer = pollster::block_on(Renderer::new(&program, &[], &[], &[], 32, 1.0)).map_err(|e| e.to_string())?;
    let values: Vec<f32> = program
        .params
        .iter()
        .map(|p| match p {
            ParamRef::Literal(v) => *v as f32,
            _ => unreachable!("literals only"),
        })
        .collect();
    renderer.set_params(&values);
    let mut camera = shot.camera();
    let chrome = Material::preset("Chrome").ok_or("no chrome preset")?;
    let look = Look::for_environment(EnvironmentChoice::Horizon, chrome, camera.forward, camera.right, camera.up);
    let mut shading = ShadingResources::new(renderer.device(), renderer.queue(), maps).map_err(|e| e.to_string())?;
    for frame in 0..FRAMES {
        camera.jitter = halton_jitter(frame);
        renderer.present(&mut shading, &camera, WIDTH, HEIGHT, 512, &look, frame).map_err(|e| e.to_string())?;
    }
    renderer.device().poll(wgpu::PollType::wait_indefinitely()).map_err(|_| "the device did not finish".to_string())?;
    let image = renderer.read_display(&shading).map_err(|e| e.to_string())?;
    Ok(Still { rgba: image.rgba, width: image.width, height: image.height })
}

fn luma(s: &Still, x: u32, y: u32) -> f64 {
    let i = ((y * s.width + x) * 4) as usize;
    let p = &s.rgba[i..i + 3];
    0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2])
}

/// The steps in display brightness between horizontal and vertical neighbours, both on the
/// part (neither the backdrop), largest first. A shot the part fills has no backdrop.
fn steps(s: &Still, whole: bool) -> Vec<f64> {
    let luma = |x: u32, y: u32| luma(s, x, y);
    // The backdrop is the one colour every corner shows.
    let backdrop = &s.rgba[0..3].to_vec();
    let on_part = |x: u32, y: u32| {
        let i = ((y * s.width + x) * 4) as usize;
        whole || s.rgba[i..i + 3].iter().zip(backdrop).any(|(a, b)| a.abs_diff(*b) > 2)
    };
    let mut out = Vec::new();
    for y in 1..s.height - 1 {
        for x in 1..s.width - 1 {
            if !on_part(x, y) {
                continue;
            }
            for (nx, ny) in [(x + 1, y), (x, y + 1)] {
                // Two pixels in from any silhouette, so the part's own outline is not counted.
                let inside = (-2i32..=2).all(|d| on_part((nx as i32 + d).clamp(0, s.width as i32 - 1) as u32, ny))
                    && (-2i32..=2).all(|d| on_part(nx, (ny as i32 + d).clamp(0, s.height as i32 - 1) as u32));
                if inside {
                    out.push((luma(x, y) - luma(nx, ny)).abs());
                }
            }
        }
    }
    out.sort_by(|a, b| b.total_cmp(a));
    out
}

fn write_png(path: &Path, s: &Still) {
    image::RgbaImage::from_raw(s.width, s.height, s.rgba.clone())
        .expect("the picture read back is the right size")
        .save(path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
}

fn main() {
    let Some(out) = std::env::args().nth(1).map(PathBuf::from) else {
        eprintln!("usage: horizon_table <out dir>");
        std::process::exit(2);
    };
    std::fs::create_dir_all(&out).expect("the output folder");
    let started = std::time::Instant::now();
    let table = EnvironmentChoice::Horizon.bake();
    let table_ms = started.elapsed().as_secs_f64() * 1e3;
    let started = std::time::Instant::now();
    let cubes = EnvironmentChoice::Horizon.bake_as_cubes();
    let cubes_ms = started.elapsed().as_secs_f64() * 1e3;
    assert!(table.elevation.is_some() && cubes.elevation.is_none());
    println!("Baked in {table_ms:.0} ms as a table, {cubes_ms:.0} ms as cubes.\n");
    println!("| shot | lit from | largest step | 100th largest | 1000th largest | pixels differing |");
    println!("|---|---|---|---|---|---|");
    for shot in [Shot::Parts, Shot::Panel] {
        let mut pictures = Vec::new();
        for (name, maps) in [("table", &table), ("cubes", &cubes)] {
            let s = match still(shot, maps) {
                Ok(s) => s,
                Err(why) => {
                    println!("| {} | {name} | did not render: {why} |", shot.name());
                    std::process::exit(1);
                }
            };
            write_png(&out.join(format!("{}-{name}.png", shot.name())), &s);
            pictures.push((name, s));
        }
        let (a, b) = (&pictures[0].1.rgba, &pictures[1].1.rgba);
        let differing = a.chunks_exact(4).zip(b.chunks_exact(4)).filter(|(p, q)| p != q).count();
        if let Shot::Panel = shot {
            // The line's own rows, four times over, the table's above the cubes'.
            let (x0, y0, w, h, k) = (500u32, 340u32, 200u32, 100u32, 4u32);
            let mut crop = image::RgbaImage::new(w * k, 2 * h * k + 8);
            for (n, (_, still)) in pictures.iter().enumerate() {
                for y in 0..h * k {
                    for x in 0..w * k {
                        let i = (((y0 + y / k) * still.width + x0 + x / k) * 4) as usize;
                        let p = &still.rgba[i..i + 4];
                        crop.put_pixel(x, y + n as u32 * (h * k + 8), image::Rgba([p[0], p[1], p[2], 255]));
                    }
                }
            }
            crop.save(out.join("panel-crop.png")).expect("the crop");
            println!("\nDown the middle column of the panel, display brightness by row (table, cubes):");
            for y in (360..=430).step_by(2) {
                let (a, b) = (luma(&pictures[0].1, WIDTH / 2, y), luma(&pictures[1].1, WIDTH / 2, y));
                println!("  row {y}: {a:.1} {b:.1}");
            }
            println!();
        }
        for (name, s) in &pictures {
            let steps = steps(s, matches!(shot, Shot::Panel));
            let nth = |k: usize| steps.get(k).copied().unwrap_or(0.0);
            println!(
                "| {} | {name} | {:.1} | {:.1} | {:.1} | {differing} of {} |",
                shot.name(),
                nth(0),
                nth(99),
                nth(999),
                a.len() / 4
            );
        }
    }
}

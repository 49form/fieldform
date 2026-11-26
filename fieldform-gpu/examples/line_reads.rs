// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! The two line reads -- isophotes and highlight lines -- on three surfaces whose continuity is
//! known: a sphere, a block rounded at G1 and the same block rounded at G2, side by side, written
//! to a folder as stills.
//!
//! What to look for: across the G1 block's fillets the lines *kink* where the flat faces meet the
//! round, because curvature steps there; across the G2 block's they bend without a corner. The
//! isophotes are smooth circles on the sphere and leave the flat faces bare; the highlight lines
//! cross the flat faces as straight parallel lines and bend where the surface curves. Isophotes at
//! 32, inverted, 8 and 256 lines, leaning toward the camera; highlight lines from lights overhead
//! running along X, 16 at the height a rig starts at, and 16, inverted and 48 hung low. Then the
//! curvature map, and the draft read pulled up +Z at 3 degrees, tinted over the light: the tops
//! blue, the walls and everything below the equator red.
//!
//! ```text
//! cargo run --release -p fieldform-gpu --example line_reads -- <out dir>
//! ```

use fieldform_gpu::{
    generate, halton_jitter, BodyPaint, Camera, CurvatureColour, Draft, EnvironmentChoice, Highlights, Isophotes, Look,
    Paint, Renderer, ShadingResources,
};
use fieldform_scene::{Continuity, CurvatureMeasure, Document, Fillet, Graph, Material, Node, ParamRef};
use nalgebra::{Point3, Vector3};
use std::path::PathBuf;

const WIDTH: u32 = 1500;
const HEIGHT: u32 = 700;
const FRAMES: u32 = 8;

fn lit(v: f64) -> ParamRef {
    ParamRef::Literal(v)
}

fn at(x: f64, y: f64, z: f64) -> fieldform_scene::Place {
    fieldform_scene::Place::At([lit(x), lit(y), lit(z)])
}

fn scene() -> Graph {
    let mut g = Graph::empty();
    g.add(Node::Sphere { centre: at(-70.0, 0.0, 0.0), radius: lit(24.0) });
    for (x, continuity) in [(0.0, Continuity::G1), (70.0, Continuity::G2)] {
        g.add(Node::Cuboid {
            centre: at(x, 0.0, 0.0),
            size: [lit(44.0), lit(44.0), lit(44.0)],
            turn: fieldform_scene::no_turn(),
            edge: Fillet { radius: lit(12.0), continuity, second: None },
        });
    }
    g
}

fn main() {
    let out = PathBuf::from(std::env::args().nth(1).unwrap_or_else(|| "line-reads".to_string()));
    std::fs::create_dir_all(&out).expect("the output folder");
    let doc = Document::new();
    let program = generate(&doc, &scene()).expect("the scene generates");
    let renderer = pollster::block_on(Renderer::new(&program, &[], &[], &[], 32, 1.0)).expect("a renderer");
    let values: Vec<f32> = program
        .params
        .iter()
        .map(|p| match p {
            ParamRef::Literal(v) => *v as f32,
            _ => unreachable!("literals only"),
        })
        .collect();
    renderer.set_params(&values);
    let aspect = f64::from(WIDTH) / f64::from(HEIGHT);
    // From the front and a little above, so the three stand side by side and fill the frame.
    let eye = Point3::from(Vector3::new(0.25, -1.0, 0.45).normalize() * 300.0);
    let mut camera = Camera::looking_at(eye, Point3::origin(), Vector3::z(), (Point3::origin(), 110.0), 25.0, aspect);
    let maps = EnvironmentChoice::Horizon.bake();
    let mut shading = ShadingResources::new(renderer.device(), renderer.queue(), &maps).expect("shading");
    // Fixed in the world, leaning toward where the camera stands.
    let direction = Vector3::new(0.3, -1.0, 0.8);
    // Over the scene's own bounds, as the application hangs them when the read is turned on, at
    // the height a rig starts at and lowered to 40 mm over the middle -- 18 above the blocks'
    // tops -- where the 12 mm fillets' lines spread far enough apart to read.
    let lights = |count, inverted, height| {
        Paint::Highlights(Highlights {
            height,
            ..Highlights::over(Point3::origin(), 110.0, Vector3::z(), Vector3::x(), count, inverted)
        })
    };
    let hung = fieldform_scene::SurfaceRead::HEIGHT_PER_RADIUS * 110.0;
    // Saturating at the fillets' own 1/12 mm, so the blocks' flat faces are green, the fillets'
    // middles red, and the sphere's 1/24 halfway.
    let coloured = |measure| Paint::Curvature(CurvatureColour { measure, limit: 1.0 / 12.0 });
    let reads = [
        ("isophotes-32", Paint::Isophotes(Isophotes::new(direction, 32, false))),
        ("isophotes-32-inverted", Paint::Isophotes(Isophotes::new(direction, 32, true))),
        ("isophotes-8", Paint::Isophotes(Isophotes::new(direction, 8, false))),
        ("isophotes-256", Paint::Isophotes(Isophotes::new(direction, 256, false))),
        ("highlights-16", lights(16, false, hung)),
        ("highlights-16-low", lights(16, false, 40.0)),
        ("highlights-16-low-inverted", lights(16, true, 40.0)),
        ("highlights-48-low", lights(48, false, 40.0)),
        ("curvature-mean", coloured(CurvatureMeasure::Mean)),
        ("curvature-gaussian", coloured(CurvatureMeasure::Gaussian)),
        ("curvature-maximum", coloured(CurvatureMeasure::Maximum)),
        ("draft-3", Paint::Draft(Draft::new(Vector3::z(), 3.0, 1.0))),
    ];
    for (name, read) in reads {
        let mut look = Look::studio(Material::default(), camera.forward, camera.right, camera.up);
        // Every body painted alike; one body at a time is what the application asks for.
        look.paints = (0..3).map(|body| BodyPaint { body, paint: read }).collect();
        let start = std::time::Instant::now();
        for frame in 0..FRAMES {
            camera.jitter = halton_jitter(frame);
            renderer
                .present(&mut shading, &camera, WIDTH, HEIGHT, 512, &look, frame)
                .expect("a frame");
        }
        renderer.device().poll(wgpu::PollType::wait_indefinitely()).expect("the device finishes");
        let ms = start.elapsed().as_secs_f64() * 1e3;
        let image = renderer.read_display(&shading).expect("the frame reads back");
        let path = out.join(format!("{name}.png"));
        image::RgbaImage::from_raw(image.width, image.height, image.rgba)
            .expect("the buffer is the image's size")
            .save(&path)
            .expect("the image saves");
        println!("{name:>26}: {FRAMES} frames in {ms:.0} ms -> {}", path.display());
    }
}

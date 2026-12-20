// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! A written field's text may divide itself by anything that keeps its bound, and the surface
//! is the same surface. So is what a still measures beyond it: how open each pixel is and how
//! much of the key light reaches it.
//!
//! The occlusion takes a reading short of its sample's height for material nearby, and a field
//! that reads a third of the distance reads short everywhere: an eight-faced solid written as a
//! sum of three coordinates over five was occluded to black on every face, with nothing near
//! any of them. The block's divisor says nothing of a division in the text, so the pass reads
//! the field's rate beside each hit of a body that holds a written field (`body_reads_short`,
//! `open_and_lit`). Held here two ways: the divided solid is as open and as lit as the same
//! solid written to read true, and a crease in a written field is as dark divided as not --
//! measuring a rate must not measure a crease away.

use std::io::Write;

use fieldform_gpu::{generate, Camera, EnvironmentChoice, Look, Occlusion, RenderError, Renderer, ShadingResources};
use fieldform_scene::{Document, Graph, Material, Node, ParamRef, WrittenClaim};
use nalgebra::{Point3, Vector3};

const WIDTH: u32 = 320;
const HEIGHT: u32 = 240;
const BUDGET: u32 = 2048;

/// One written field, a body alone, cut to a cube of `side`.
fn written(text: &str, side: f64) -> (Document, Graph) {
    let mut graph = Graph::empty();
    let lit = ParamRef::Literal;
    graph.add(Node::Expression {
        text: fieldform_scene::Written::parse(text, &|_| None).expect("the text parses"),
        frame: fieldform_scene::Frame::default(),
        size: [lit(side), lit(side), lit(side)],
        divisor: fieldform_scene::WrittenDivisor::Typed(lit(1.0)),
        claim: WrittenClaim::LowerBound,
    });
    (Document::new(), graph)
}

/// How open and how lit every pixel of a still of `text` is, `None` at a miss; or `None` for
/// the whole of it on a machine with no adapter.
fn measured(text: &str, side: f64, from: Vector3<f64>) -> Option<Vec<Option<[f32; 2]>>> {
    let (doc, graph) = written(text, side);
    let program = generate(&doc, &graph).expect("the part generates");
    let renderer = match pollster::block_on(Renderer::new(&program, &[], &[], &[], 32, 1.0)) {
        Ok(r) => r,
        Err(RenderError::NoAdapter) => return None,
        Err(e) => panic!("the renderer would not start on an adapter that exists: {e}"),
    };
    let values: Vec<f32> = program.params.iter().map(|p| if let ParamRef::Literal(v) = p { *v as f32 } else { 0.0 }).collect();
    renderer.set_params(&values);
    let centre = Point3::origin();
    let radius = side * 0.5 * 3f64.sqrt();
    let fov = 30.0f64;
    let eye = centre + from.normalize() * (radius / (fov.to_radians() * 0.5).sin() * 1.1);
    let mut camera =
        Camera::looking_at(eye, centre, Vector3::z(), (centre, radius), fov, f64::from(WIDTH) / f64::from(HEIGHT));
    let look = Look::for_environment(EnvironmentChoice::Studio, Material::default(), camera.forward, camera.right, camera.up);
    camera.occlusion = Some(Occlusion::for_scene(look.lights[0].direction, radius));
    camera.jitter = [0.0, 0.0];
    let maps = EnvironmentChoice::Studio.bake();
    let mut shading = ShadingResources::new(renderer.device(), renderer.queue(), &maps).expect("the lighting pipeline builds");
    renderer.present(&mut shading, &camera, WIDTH, HEIGHT, BUDGET, &look, 0).expect("the frame presents");
    let extras = renderer.read_extras(&shading).expect("the extras read back");
    let hits = renderer.render(&camera, WIDTH, HEIGHT, BUDGET).expect("the hits read back");
    Some(hits.iter().zip(&extras).map(|(hit, read)| hit.is_hit().then_some(*read)).collect())
}

fn skipped(test: &str) {
    let _ = writeln!(
        std::io::stderr(),
        "SKIPPED {test}: no GPU adapter on this machine, so a written field's still was not measured"
    );
}

/// The pixels both stills hit, as pairs of readings.
fn both<'a>(
    a: &'a [Option<[f32; 2]>],
    b: &'a [Option<[f32; 2]>],
) -> impl Iterator<Item = ([f32; 2], [f32; 2])> + 'a {
    a.iter().zip(b).filter_map(|(p, q)| Some(((*p)?, (*q)?)))
}

#[test]
fn a_written_field_divided_is_as_open_and_as_lit_as_the_field_that_reads_true() {
    // Eight faces, nothing near any of them. The first reads the distance over each face; the
    // second is the same solid reading 0.35 of it, as a text divided to keep a bound does.
    let from = Vector3::new(1.0, -0.6, 0.7);
    let Some(exact) = measured("(abs(x) + abs(y) + abs(z) - 30) * 0.5773502691896258", 80.0, from) else {
        return skipped("a_written_field_divided_is_as_open_and_as_lit_as_the_field_that_reads_true");
    };
    let divided = measured("(abs(x) + abs(y) + abs(z) - 30) / 5", 80.0, from).expect("the adapter is still there");

    let pairs: Vec<_> = both(&exact, &divided).collect();
    assert!(pairs.len() > 3000, "the solid fills a fair part of the frame, {} pixels", pairs.len());
    let open_apart = pairs.iter().filter(|(e, d)| (e[0] - d[0]).abs() > 0.05).count();
    let lit_apart = pairs.iter().filter(|(e, d)| (e[1] - d[1]).abs() > 0.1).count();
    let mean = |of: &dyn Fn(&([f32; 2], [f32; 2])) -> f32| pairs.iter().map(of).sum::<f32>() / pairs.len() as f32;
    let (open_true, open_divided) = (mean(&|(e, _)| e[0]), mean(&|(_, d)| d[0]));
    // An open face reads open: this is what read nought, everywhere, before the rate was measured.
    assert!(open_true > 0.95, "the solid that reads true is open, {open_true}");
    assert!(open_divided > 0.95, "and so is the same solid divided, {open_divided}");
    assert!(
        open_apart * 100 < pairs.len(),
        "{open_apart} of {} pixels are more than 0.05 apart in how open they are",
        pairs.len()
    );
    assert!(
        lit_apart * 50 < pairs.len(),
        "{lit_apart} of {} pixels are more than 0.1 apart in how lit they are",
        pairs.len()
    );
}

#[test]
fn a_crease_in_a_written_field_is_as_dark_divided_as_not() {
    // A floor and a wall meeting in an inside corner, looked at from the open side. The least
    // of two plane distances is the distance out there, so the first reads true.
    let from = Vector3::new(1.0, -0.4, 0.8);
    let Some(exact) = measured("min(z + 10, x + 10)", 60.0, from) else {
        return skipped("a_crease_in_a_written_field_is_as_dark_divided_as_not");
    };
    let divided = measured("min(z + 10, x + 10) / 4", 60.0, from).expect("the adapter is still there");

    let pairs: Vec<_> = both(&exact, &divided).collect();
    assert!(pairs.len() > 3000, "the corner fills a fair part of the frame, {} pixels", pairs.len());
    let dark = |of: usize| pairs.iter().filter(|pair| [pair.0, pair.1][of][0] < 0.6).count();
    let (dark_true, dark_divided) = (dark(0), dark(1));
    assert!(dark_true > 100, "the corner darkens the field that reads true, {dark_true} pixels");
    // Within a tenth of one another: the pixels a sample's width from the crease are where the
    // rate is read across it, and there the divided field is the lighter.
    assert!(
        dark_divided * 10 >= dark_true * 9 && dark_divided * 9 <= dark_true * 10,
        "{dark_divided} pixels are dark divided, against {dark_true} undivided"
    );
    let apart = pairs.iter().filter(|(e, d)| (e[0] - d[0]).abs() > 0.1).count();
    assert!(apart * 20 < pairs.len(), "{apart} of {} pixels are more than 0.1 apart in how open they are", pairs.len());
}

// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! What a saved document costs the viewport: the shader's compile, a draft frame and a still-sized
//! frame, with every loft in it described -- its sections' resampled counts, stations, tilts,
//! stretch and bend -- so a report of "it is very slow" can be measured on the very scene it was
//! made about rather than on a scene built to resemble it.
//!
//! Run with: `cargo run -p fieldform-gpu --example document_cost -- path/to/file.fform`
//!
//! Loads the document as the application does (`fieldform_io::open`), takes each part's graph as
//! the application draws it -- its hidden bodies left out, its shown ingredients drawn, a body
//! that fails to build on its own left out -- and supplies the shader's bindings the way
//! `traced/rebuild.rs` does: spines and
//! frames, a loft's own, and since 2026-10-13 the profiles of extrudes, sweeps and revolves and
//! the walls and corners of thin ones, without which a sweep of a closed profile -- the usual
//! kind -- could not be measured here at all. Numbers are the least of three runs of twenty
//! frames.
//!
//! **The compile is timed cold, and can be timed with a piece cut out.** Every run salts the
//! march's one field reading so the driver cannot answer from its cache (`FIELDFORM_SALT=<n>`
//! to choose the salt); `FIELDFORM_VARIANT=<name>` cuts a named piece out of the source before
//! the build, so its share of the compile is the difference against a plain run -- the list is
//! at the `match` below; `FIELDFORM_DUMP_WGSL=<path>` writes the source as compiled. The still's
//! own `occlude` entry is compiled and timed as well, since `Renderer::new` does not make it.
//! This is how four partial revolves' 106 s was laid at their normal's door
//! (the round chamfer spec §4.4).
//!
//! **And a frame can be timed finishing on the outline, from the grid the viewport bakes.**
//! `FIELDFORM_EXACT_FINISH=1` finishes every ray on its section's outline, as a still does;
//! `FIELDFORM_PROFILE_TOLERANCE_MM=<mm>` bakes the sections to that tolerance in place of this
//! example's own, and `FIELDFORM_DISPLAY_READS=1` widens the band by the occlusion's reach as the
//! application does -- together the grid a rung of the display gives the document, which is what
//! the exact read's lists are as long as. `FIELDFORM_FOV=<degrees>` narrows the timed frames' view
//! from 45, for a part that stands small in a frame fitted to a loose box.
//!
//! **And every hit of one view can be judged against the field.** `FIELDFORM_HITS=<stem>` draws
//! one frame looking at `FIELDFORM_HITS_AT=x,y,z` from the direction `FIELDFORM_HITS_FROM=x,y,z`
//! (`FIELDFORM_HITS_FAR` millimetres off, `FIELDFORM_HITS_FOV` degrees wide), and for each hit
//! asks the CPU field how far the point is from its surface and which way its gradient points:
//! the picture is written lit by the shader's normals, red by how far each stands from the
//! gradient and blue where the hit is off the surface, and the counts are printed. Nothing is
//! timed in such a run. It is how a strip of wrong shading along a thin edge is told from a
//! strip of real surface. `FIELDFORM_HITS_PLANE=nx,ny,nz,offset` cuts the view with that plane
//! and shows the field across it (`Camera::field_planes`): every pixel resting on the plane is
//! then judged by what the shader read there against what the CPU field reads at the same
//! point, which is the two fields compared over a whole slice rather than along a surface.
//! A hit whose normal is not a number is counted and the first dozen are listed by pixel and
//! point; `FIELDFORM_HITS_PIXELS=x,y;x,y` prints the normal at named pixels as the shader left it,
//! and `FIELDFORM_LOAD_WGSL=<path>` compiles a source edited by hand in place of the generated one,
//! so a value the normal pass computes can be marked and read back. That is how a cone's normal of
//! nought on its own surface was found under a vase's NaN hits.

use fieldform_gpu::{generate, Camera, Renderer};
use fieldform_scene::{Node, ParamRef};
use nalgebra::{Point3, Vector3};

/// The cells along a baked leaf's longest edge: what the viewport settles a cage at, its
/// `BAKE_RESOLUTION` in `traced/mod.rs`.
const BAKE_CELLS: usize = 128;

/// What the part's field is compiled to, and a cage subdivided to before it is baked.
const TOLERANCE_MM: f64 = 0.25;

/// The viewport's own numbers, from `traced/mod.rs`.
const STEP_BUDGET: f64 = 512.0;
const STEP_HEADROOM: f64 = 2.0;
const MAX_STEP_BUDGET: u32 = 16_384;
/// What a profile is flattened and baked to, as `sweep_cost` reads one.
const PROFILE_TOLERANCE_MM: f64 = 0.5;

/// The still's one loop over the occlusion's samples and the shadow's steps, as `march.wgsl`
/// writes it: what the variants that empty one half or both of it cut.
const STILL_LOOP: &str =
    "for (var i = select(RATE_TURNS, 0u, measured); i < RATE_TURNS + OCCLUSION_SAMPLES + SHADOW_STEPS; i = i + 1u) {";

/// The entry points a still's reflections are compiled from.
const REFLECT_ENTRIES: [&str; 2] = ["reflect_march", "reflect_normals"];

/// Three numbers from an environment variable, or `or` when it is not set.
fn triple(name: &str, or: [f64; 3]) -> Vector3<f64> {
    let read: Vec<f64> = std::env::var(name)
        .map(|v| v.split(',').map(|n| n.trim().parse().expect("a number")).collect())
        .unwrap_or_else(|_| or.to_vec());
    Vector3::new(read[0], read[1], read[2])
}

/// One frame of one view, each hit judged against the CPU field: how far off its surface the hit
/// stands, and how far the shader's normal stands from the field's gradient there.
fn judge_hits(
    renderer: &Renderer,
    cpu: &fieldform_field::GraphField,
    stem: &str,
    scene: (Point3<f64>, f64),
    budget: u32,
    value_scale: f64,
) {
    use fieldform_field::ScalarField;
    use rayon::prelude::*;
    let number = |name: &str, or: f64| std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(or);
    let target = Point3::from(triple("FIELDFORM_HITS_AT", [scene.0.x, scene.0.y, scene.0.z]));
    let from = triple("FIELDFORM_HITS_FROM", [1.6, 1.2, 0.9]).normalize();
    let eye = target + from * number("FIELDFORM_HITS_FAR", scene.1 * 2.0);
    let (w, h) = (900u32, 900u32);
    let mut camera = Camera::looking_at(eye, target, Vector3::z(), scene, number("FIELDFORM_HITS_FOV", 30.0), 1.0);
    camera.value_scale = value_scale;
    camera.exact_finish = std::env::var_os("FIELDFORM_EXACT_FINISH").is_some();
    if let Ok(plane) = std::env::var("FIELDFORM_HITS_PLANE") {
        let n: Vec<f64> = plane.split(',').map(|v| v.trim().parse().expect("a number")).collect();
        camera.sections = fieldform_gpu::Sections::of(&[(Vector3::new(n[0], n[1], n[2]).normalize(), n[3])]);
        camera.field_planes = 1;
        camera.start_at_scene = true;
    }
    let started = std::time::Instant::now();
    let hits = renderer.render(&camera, w, h, budget).expect("renders");
    println!("the judged frame: {:.1} ms, read back", started.elapsed().as_secs_f64() * 1000.0);
    let ray_of = |i: usize| {
        let (px, py) = ((i as u32 % w) as f64 + 0.5, (i as u32 / w) as f64 + 0.5);
        let u = (px / f64::from(w) * 2.0 - 1.0) * camera.half_height * camera.aspect;
        let v = (1.0 - py / f64::from(h) * 2.0) * camera.half_height;
        (camera.forward + camera.right * u + camera.up * v).normalize()
    };
    // For each hit: the field's reading there, and the angle from its gradient to the normal.
    let judged: Vec<Option<(f64, f64)>> = hits
        .par_iter()
        .enumerate()
        .map(|(i, hit)| {
            if !hit.is_hit() {
                return None;
            }
            let at = camera.eye + ray_of(i) * hit.depth;
            let step = 0.01;
            let gradient = Vector3::new(
                cpu.distance(at + Vector3::x() * step) - cpu.distance(at - Vector3::x() * step),
                cpu.distance(at + Vector3::y() * step) - cpu.distance(at - Vector3::y() * step),
                cpu.distance(at + Vector3::z() * step) - cpu.distance(at - Vector3::z() * step),
            );
            let turned = gradient
                .try_normalize(1e-12)
                .map_or(180.0, |g| g.dot(&hit.normal).clamp(-1.0, 1.0).acos().to_degrees());
            Some((cpu.distance(at), turned))
        })
        .collect();
    // The plane's pixels, where there are any: the shader's reading against the CPU's at the
    // same point, signs first, since a sign is a solid where there is none.
    let slice: Vec<(usize, f64, f64)> = hits
        .par_iter()
        .enumerate()
        .filter_map(|(i, hit)| hit.field().map(|read| (i, read, cpu.distance(camera.eye + ray_of(i) * hit.depth))))
        .collect();
    if !slice.is_empty() {
        let mut rgb = vec![24u8; hits.len() * 3];
        let (mut apart, mut other_sign, mut over) = (Vec::with_capacity(slice.len()), 0usize, 0usize);
        for (i, read, field) in &slice {
            let wrong = (*read < 0.0) != (*field < 0.0) && read.abs().max(field.abs()) > 0.05;
            other_sign += usize::from(wrong);
            over += usize::from(*read > *field + 0.05);
            apart.push(read - field);
            let shade = if wrong { [255, 0, 0] } else if *field < 0.0 { [214, 134, 60] } else { [70, 126, 198] };
            // Darker in alternate 10 mm bands of the CPU's reading, so the slice can be read.
            let band = if (field / 10.0).floor().rem_euclid(2.0) < 0.5 { 1.0 } else { 0.82 };
            for (c, v) in shade.iter().enumerate() {
                rgb[i * 3 + c] = (f64::from(*v) * if wrong { 1.0 } else { band }) as u8;
            }
        }
        apart.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let file = format!("{stem}-plane.png");
        image::save_buffer(&file, &rgb, w, h, image::ColorType::Rgb8).expect("writable");
        println!(
            "the plane: {} pixels; the shader's reading less the field's is {:.3} / {:.3} / {:.3} mm (least, median, most); \
             {other_sign} read the other sign and {over} read more than the field does; wrote {file}",
            slice.len(),
            apart[0],
            apart[apart.len() / 2],
            apart[apart.len() - 1],
        );
    }
    let light = (camera.forward * -1.0 + camera.up * 0.6 + camera.right * 0.35).normalize();
    let mut rgb = Vec::with_capacity(hits.len() * 3);
    let mut turns: Vec<f64> = Vec::new();
    let mut readings: Vec<f64> = Vec::new();
    let mut depths: Vec<f64> = Vec::new();
    let (mut off, mut away) = (0usize, 0usize);
    for (i, (hit, judged)) in hits.iter().zip(&judged).enumerate() {
        let Some((reading, turned)) = judged else {
            rgb.extend_from_slice(&[24, 26, 30]);
            continue;
        };
        turns.push(*turned);
        readings.push(*reading);
        depths.push(hit.depth);
        off += usize::from(reading.abs() > 0.05);
        away += usize::from(hit.normal.dot(&ray_of(i)) > 0.0);
        let shade = 0.15 + 0.85 * hit.normal.dot(&light).max(0.0);
        let grey = (shade * 170.0) as u8;
        let red = (turned / 30.0).min(1.0);
        let blue = if reading.abs() > 0.05 { 1.0 } else { 0.0 };
        rgb.extend_from_slice(&[
            (f64::from(grey) + (255.0 - f64::from(grey)) * red) as u8,
            (f64::from(grey) * (1.0 - red) * (1.0 - blue)) as u8,
            (f64::from(grey) * (1.0 - red) + (255.0 - f64::from(grey)) * blue) as u8,
        ]);
    }
    turns.sort_by(f64::total_cmp);
    // A normal that is no direction at all sorts past every angle, and is counted and not judged.
    let none = turns.iter().filter(|t| t.is_nan()).count();
    turns.truncate(turns.len() - none);
    // `FIELDFORM_HITS_PIXELS=x,y;x,y` prints the normal the shader left at those pixels, as it
    // left it, which is what a marked source loaded by `FIELDFORM_LOAD_WGSL` reports through.
    if let Ok(list) = std::env::var("FIELDFORM_HITS_PIXELS") {
        for pair in list.split(';') {
            let xy: Vec<u32> = pair.split(',').map(|v| v.trim().parse().expect("a pixel")).collect();
            let hit = &hits[(xy[1] * w + xy[0]) as usize];
            println!("  pixel ({}, {}): normal ({:?}, {:?}, {:?})", xy[0], xy[1], hit.normal.x, hit.normal.y, hit.normal.z);
        }
    }
    if none > 0 {
        println!("{none} hits have no normal: what the shader left there is not a number");
        // Where they are, so the pass that left them can be found: the pixel, the point, what
        // the field reads there and its gradient by differences, which is a direction wherever
        // the surface has one.
        for (i, hit) in hits.iter().enumerate().filter(|(_, h)| h.is_hit() && !h.normal.iter().all(|c| c.is_finite())).take(12) {
            let at = camera.eye + ray_of(i) * hit.depth;
            let step = 0.01;
            let g = Vector3::new(
                cpu.distance(at + Vector3::x() * step) - cpu.distance(at - Vector3::x() * step),
                cpu.distance(at + Vector3::y() * step) - cpu.distance(at - Vector3::y() * step),
                cpu.distance(at + Vector3::z() * step) - cpu.distance(at - Vector3::z() * step),
            )
            .try_normalize(1e-12)
            .unwrap_or_else(Vector3::zeros);
            println!(
                "  pixel ({}, {}): at ({:.3}, {:.3}, {:.3}), field {:.4} mm, gradient ({:.3}, {:.3}, {:.3}), body {}",
                i as u32 % w,
                i as u32 / w,
                at.x,
                at.y,
                at.z,
                cpu.distance(at),
                g.x,
                g.y,
                g.z,
                hit.body,
            );
        }
    }
    let at = |f: f64| turns.get(((turns.len() as f64 - 1.0) * f) as usize).copied().unwrap_or(0.0);
    let over = |deg: f64| turns.iter().filter(|t| **t > deg).count();
    readings.sort_by(|a, b| a.partial_cmp(b).unwrap());
    depths.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let spread = |v: &[f64]| match (v.first(), v.get(v.len() / 2), v.last()) {
        (Some(least), Some(middle), Some(most)) => format!("{least:.3} / {middle:.3} / {most:.3}"),
        _ => String::from("none"),
    };
    println!(
        "the field at the hits, least / median / most: {} mm; their depths: {} mm",
        spread(&readings),
        spread(&depths),
    );
    let file = format!("{stem}.png");
    image::save_buffer(&file, &rgb, w, h, image::ColorType::Rgb8).expect("writable");
    println!(
        "hits: {} of {}; {off} more than 0.05 mm off the surface, {away} normals facing away; the normal stands from the \
         field's gradient by a median {:.2}\u{b0}, {:.2}\u{b0} at the 90th percentile, {:.2}\u{b0} at the 99th, {:.1}\u{b0} at \
         most; {} over 5\u{b0} and {} over 20\u{b0}; wrote {file}",
        turns.len(),
        hits.len(),
        at(0.5),
        at(0.9),
        at(0.99),
        at(1.0),
        over(5.0),
        over(20.0),
    );
}

/// How wide the timed frames look, in degrees: 45, or what `FIELDFORM_FOV` names. A part whose
/// box is loose stands small in a frame fitted to the box, and narrower is nearer how it is
/// looked at.
fn field_of_view() -> f64 {
    std::env::var("FIELDFORM_FOV").ok().and_then(|v| v.parse().ok()).unwrap_or(45.0)
}

/// What a section is baked to: this example's own tolerance, or the one a run names.
fn profile_tolerance() -> f64 {
    std::env::var("FIELDFORM_PROFILE_TOLERANCE_MM").ok().and_then(|v| v.parse().ok()).unwrap_or(PROFILE_TOLERANCE_MM)
}

/// The CPU's compile of what the application would draw, and how long it took: `drawn` with
/// every body that fails to build on its own taken out, by the application's rule -- the whole
/// first; only if that fails, each body alone; those that fail alone are left out, unless every
/// one does or the rest still fail together, when nothing is. Written out here because an
/// example cannot reach the application, which is where the rule lives.
fn drawn_as_the_application_compiles(
    doc: &fieldform_scene::Document,
    drawn: fieldform_scene::Graph,
) -> (fieldform_scene::Graph, (Result<fieldform_field::GraphField, fieldform_field::CompileError>, f64)) {
    let compiling = std::time::Instant::now();
    let took = |since: std::time::Instant| since.elapsed().as_secs_f64() * 1000.0;
    let whole = fieldform_field::GraphField::compile_graph(doc, &drawn, TOLERANCE_MM);
    let roots = drawn.roots();
    if whole.is_ok() || roots.len() < 2 {
        return (drawn, (whole, took(compiling)));
    }
    let refused: Vec<fieldform_scene::NodeId> = roots
        .iter()
        .copied()
        .filter(|body| {
            let mut alone = drawn.clone();
            for other in roots.iter().filter(|r| *r != body) {
                alone.remove_body_and_its_own(*other);
            }
            fieldform_field::GraphField::compile_graph(doc, &alone, TOLERANCE_MM).is_err()
        })
        .collect();
    if refused.is_empty() || refused.len() == roots.len() {
        return (drawn, (whole, took(compiling)));
    }
    let mut rest = drawn.clone();
    for body in &refused {
        rest.remove_body_and_its_own(*body);
    }
    match fieldform_field::GraphField::compile_graph(doc, &rest, TOLERANCE_MM) {
        Ok(field) => {
            println!("  left out, failing on their own: {refused:?}");
            (rest, (Ok(field), took(compiling)))
        }
        Err(_) => (drawn, (whole, took(compiling))),
    }
}

fn main() {
    let path = std::env::args().nth(1).expect("a .fform path");
    let (doc, _archive) = fieldform_io::open(std::path::Path::new(&path)).expect("the document opens");
    for part in doc.parts.values() {
        // **What the application draws, not the part as saved.** A hidden body is left out and
        // a shown ingredient is drawn as a body of its own (`display_graph_with_stand_ins`),
        // and a body that fails to build on its own is left out while the rest draw, as the
        // application's compile does it. Measured on the saved graph instead, a lattice chair
        // whose second body was hidden read a 15.6 s compile where the application drew its
        // first picture in under 4, because three of its four lattices were never on screen.
        let (drawn, _) = fieldform_field::display_graph_with_stand_ins(&doc, &part.graph, &|_| false);
        let (drawn, cpu) = drawn_as_the_application_compiles(&doc, drawn);
        let left_out = part.graph.roots().len() as isize - drawn.roots().len() as isize;
        // **Read through the rewrite the shader reads first** (backlog item 113): a joined
        // mirror of a section touching its plane is one extrude there, and its section is a
        // curve only the rewritten document holds -- as `TracedView::rebuild` resolves it.
        let merged = fieldform_field::with_shared_faces_merged(&doc, &drawn);
        let (doc, graph) = match &merged {
            Some((merged_doc, merged_graph)) => (merged_doc, merged_graph),
            None => (&doc, &drawn),
        };
        println!(
            "=== part {:?}: {} nodes, {} of the {} saved bodies drawn{} ===",
            part.name,
            graph.nodes().count(),
            drawn.roots().len(),
            part.graph.roots().len(),
            match left_out {
                0 => String::new(),
                n if n > 0 => format!(" ({n} hidden or refused)"),
                n => format!(" ({} shown ingredients added)", -n),
            }
        );
        if graph.roots().is_empty() {
            println!("nothing is drawn");
            continue;
        }
        // What each curve costs to walk at the profile's turn, which every reader of a loft or
        // a sweep pays per section curve per build.
        let mut walk_total = 0.0;
        for curve in doc.curves.values() {
            let floor = (curve.length(0.5) * 1e-5).max(1e-4);
            let timing = std::time::Instant::now();
            let points = curve.tessellate_to_angle(fieldform_field::PROFILE_TURN_DEGREES, floor);
            let ms = timing.elapsed().as_secs_f64() * 1000.0;
            walk_total += ms;
            println!("  curve {:?}: degree {}, {} control points -> {} points in {ms:.2} ms", curve.name, curve.degree(), curve.control_points().len(), points.len());
        }
        println!("  all curves walked: {walk_total:.1} ms");
        // And what each loft section's loop walk costs, which samples more than its own curves.
        for (_, node) in graph.nodes() {
            let Node::Loft { sections, spine, .. } = node else { continue };
            for (k, section) in sections.iter().enumerate() {
                let timing = std::time::Instant::now();
                let found = fieldform_field::profile_loop_turning(
                    doc,
                    section.curve().expect("a section that names its curve"),
                    fieldform_field::PROFILE_TURN_DEGREES,
                    *spine,
                );
                let ms = timing.elapsed().as_secs_f64() * 1000.0;
                println!(
                    "  section {k}: loop of {} curves, {} points, walked in {ms:.1} ms",
                    found.as_ref().map(|f| f.curves.len()).unwrap_or(0),
                    found.as_ref().map(|f| f.points.len()).unwrap_or(0)
                );
            }
        }

        // Every loft, described as the panel describes it.
        for (id, node) in graph.nodes() {
            let Node::Loft { rims: _, sections, spine, smooth } = node else { continue };
            // The build in its two halves: walking the sections' curves into polylines and
            // deriving the centerline (`loft_parts`), then the correspondence, the frame and
            // the bound (`build_loft`) -- the second measured on a build the memo has not seen.
            let walking = std::time::Instant::now();
            let parts = fieldform_field::loft_parts(
                doc,
                sections,
                *spine,
                fieldform_field::PROFILE_TURN_DEGREES,
                fieldform_field::DEFAULT_TOLERANCE_MM,
            );
            let walk_ms = walking.elapsed().as_secs_f64() * 1000.0;
            let building = std::time::Instant::now();
            let built = fieldform_field::loft_built(doc, sections, *spine, *smooth);
            let build_ms = building.elapsed().as_secs_f64() * 1000.0;
            let again = std::time::Instant::now();
            let _ = fieldform_field::loft_built(doc, sections, *spine, *smooth);
            let again_ms = again.elapsed().as_secs_f64() * 1000.0;
            println!(
                "  walking the sections and deriving the centerline {walk_ms:.1} ms; the whole build                  {build_ms:.1} ms (the walk again, then the correspondence, frame and bound); asked a                  second time, memo in hand, {again_ms:.1} ms{}",
                parts.map(|_| String::new()).unwrap_or_else(|e| format!(" -- parts failed: {e}"))
            );
            match built {
                Some(l) => {
                    let counts: Vec<usize> = (0..l.section_count()).map(|k| l.section_points(k).len()).collect();
                    let drawn: Vec<usize> = sections
                        .iter()
                        .map(|o| {
                            fieldform_field::profile_loop_turning(
                                doc,
                                o.curve().expect("a section that names its curve"),
                                fieldform_field::PROFILE_TURN_DEGREES,
                                *spine,
                            )
                            .map(|found| found.points.len())
                            .unwrap_or(0)
                        })
                        .collect();
                    println!(
                        "loft {id:?}: {:?}, centerline {} ({} samples, {:.1} mm), sections drawn as {:?} points, \
                         resampled to {:?}; stations {:?}; tilts {:?}; stretch {:.3}, bend {:.3} of the fold, \
                         overshoot {:.2} mm; built in {build_ms:.1} ms",
                        smooth,
                        if spine.is_some() { "named" } else { "derived" },
                        l.spine.points().len(),
                        l.spine.length(),
                        drawn,
                        counts,
                        l.stations().iter().map(|a| (a * 10.0).round() / 10.0).collect::<Vec<_>>(),
                        l.tilts().iter().map(|t| (t * 10.0).round() / 10.0).collect::<Vec<_>>(),
                        l.stretch(),
                        l.bend_share(),
                        l.overshoot(),
                    );
                }
                None => println!("loft {id:?} cannot be built"),
            }
        }

        let generating = std::time::Instant::now();
        let mut program = match generate(doc, graph) {
            Ok(p) => p,
            Err(e) => {
                println!("the part does not generate: {e}");
                continue;
            }
        };
        let gen_ms = generating.elapsed().as_secs_f64() * 1000.0;
        let (cpu, cpu_ms) = &cpu;
        let cpu_ms = *cpu_ms;
        if let Err(e) = cpu {
            println!("the part does not compile on the CPU: {e}");
        }
        // **Framed on what is bounded, as the application frames it**: a plane or an unconfined
        // lattice has no box and does not veto the bodies that do (`App::pick_bounds`). A part
        // with nothing bounded at all is framed on a 200 mm cube about the origin, so that every
        // document is measured rather than nine of the owner's sixty-six being skipped.
        let extent = match fieldform_field::part_extent(doc, graph) {
            fieldform_field::Extent::Bounded { lo, hi } => (lo, hi),
            _ => {
                let boxes: Vec<(Point3<f64>, Point3<f64>)> = graph
                    .roots()
                    .into_iter()
                    .filter_map(|root| fieldform_field::graph_extent(doc, graph, root).as_box())
                    .collect();
                let framed = boxes.iter().copied().reduce(|a, b| {
                    (
                        Point3::new(a.0.x.min(b.0.x), a.0.y.min(b.0.y), a.0.z.min(b.0.z)),
                        Point3::new(a.1.x.max(b.1.x), a.1.y.max(b.1.y), a.1.z.max(b.1.z)),
                    )
                });
                let framed = framed.unwrap_or((Point3::new(-100.0, -100.0, -100.0), Point3::new(100.0, 100.0, 100.0)));
                println!(
                    "the part is unbounded; framed on {}",
                    if boxes.is_empty() { "a 200 mm cube about the origin".to_string() } else { format!("its {} bounded bodies", boxes.len()) }
                );
                framed
            }
        };
        let size = (extent.1 - extent.0).norm();

        let loft_of = |node: fieldform_scene::NodeId| {
            let Some(Node::Loft { rims: _, sections, spine, smooth }) = graph.node(node) else {
                unreachable!("a loft binding belongs to a loft");
            };
            fieldform_field::loft_built(doc, sections, *spine, *smooth).expect("builds")
        };
        let curves: Vec<(Vec<Point3<f64>>, Option<fieldform_field::BakedProfile>)> = program
            .curves
            .iter()
            .map(|use_of| match *use_of {
                fieldform_gpu::CurveUse::Spine(id) => {
                    (doc.curves[&id].tessellate(fieldform_field::DEFAULT_TOLERANCE_MM), None)
                }
                // The corners of that same walk, as the application hands them back.
                fieldform_gpu::CurveUse::Corners(id) => {
                    let curve = &doc.curves[&id];
                    (fieldform_field::corner_polyline(curve, &curve.tessellate(fieldform_field::DEFAULT_TOLERANCE_MM)), None)
                }
                fieldform_gpu::CurveUse::Frame(node) => match graph.node(node) {
                    Some(Node::Sweep { outline, spine, .. }) => {
                        let spine = &spine.source().expect("a sweep that names its path");
                        let path = doc.curves[spine].tessellate(fieldform_field::DEFAULT_TOLERANCE_MM);
                        (
                            fieldform_field::sweep_frame(doc, outline, *spine, &path)
                                .expect("a spine with a direction"),
                            None,
                        )
                    }
                    Some(Node::Loft { .. }) => (
                        loft_of(node).frame_packed(),
                        None,
                    ),
                    _ => unreachable!("a frame belongs to a sweep or a loft"),
                },
                fieldform_gpu::CurveUse::LoftSpine(node) => (loft_of(node).spine.points().to_vec(), None),
                fieldform_gpu::CurveUse::LoftSlope(node, k) => (
                    loft_of(node).section_slopes(k).iter().map(|m| Point3::new(m.x, m.y, 0.0)).collect(),
                    None,
                ),
                fieldform_gpu::CurveUse::LoftSection(node, k) => (loft_of(node).section_packed(k), None),
                // A closed section, read as the application reads it (`profile_points` in
                // `traced/rebuild.rs`): the loop walked from the block's curve, flattened about
                // the point a sweep's path carries it by or into an extrude's fitted plane, and
                // baked to the display tolerance. Without it a sweep of a closed profile, the
                // usual kind, could not be measured here at all.
                fieldform_gpu::CurveUse::Profile(node) => {
                    let (curve, ignore) = match graph.node(node) {
                        Some(Node::Extrude { outline, sweep, .. }) => (outline.curve(), sweep.source()),
                        Some(Node::Sweep { outline, spine, .. }) => (outline.curve(), spine.source()),
                        Some(Node::Revolve { outline, frame, .. }) => (outline.curve(), frame.curve_source()),
                        _ => unimplemented!("this example reads the profiles of extrudes, sweeps and revolves"),
                    };
                    let turn = fieldform_field::PROFILE_TURN_DEGREES;
                    let curve = curve.expect("a section that names its curve");
                    let world = fieldform_field::profile_loop_turning(doc, curve, turn, ignore)
                        .expect("a closed loop")
                        .points;
                    let numbers = |r: &ParamRef| r.resolve(&|id| doc.parameter_value(id));
                    let (origin, rotation) = match graph.node(node) {
                        Some(Node::Sweep { outline, spine, .. }) => {
                            let spine = spine.source().expect("a sweep that names its path");
                            let laid = fieldform_field::sweep_outline_section(doc, outline, spine, turn)
                                .expect("the section lays out");
                            (laid.origin.coords, fieldform_field::rotation_from_z(laid.normal))
                        }
                        Some(Node::Revolve { frame, .. }) => {
                            fieldform_field::resolve_frame(doc, graph, frame, &numbers).expect("an axis")
                        }
                        _ => {
                            let (origin, normal) = fieldform_field::plane_of(&world).expect("planar");
                            (origin.coords, fieldform_field::rotation_from_z(normal))
                        }
                    };
                    let into = move |p: Point3<f64>| {
                        Point3::from(rotation.inverse_transform_vector(&(p.coords - origin)))
                    };
                    let profile = match graph.node(node) {
                        Some(Node::Revolve { angle, sides, .. }) => fieldform_field::Profile::about_axis(
                            &world,
                            into,
                            fieldform_field::revolve_is_whole(doc, angle, sides),
                        ),
                        _ => fieldform_field::Profile::in_plane(&world, into, PROFILE_TOLERANCE_MM),
                    }
                    .expect("planar");
                    let points: Vec<Point3<f64>> =
                        profile.points().iter().map(|p| Point3::new(p.x, p.y, 0.0)).collect();
                    let lands = fieldform_field::profile_reads_out_to(doc, graph, node);
                    let mut reads = lands;
                    if std::env::var_os("FIELDFORM_DISPLAY_READS").is_some() {
                        reads = fieldform_field::reads_widened(reads, fieldform_gpu::Occlusion::reach(size * 0.5));
                    }
                    let (lo, hi) = profile.bounds();
                    let profile = match fieldform_field::bake_cells((hi - lo).max(), profile_tolerance(), reads) {
                        Some(cells) => profile.baked_landing(cells, reads, lands),
                        None => profile,
                    };
                    let bake = fieldform_field::extrude_thinned(doc, graph, node, profile).shader_bake();
                    (points, bake)
                }
                // A wall's three polylines and a mitred draft's corners, from the kernel's own
                // readings, as the application supplies them.
                fieldform_gpu::CurveUse::Wall(node, part) => {
                    let built = fieldform_field::outline_wall_baked(
                        doc,
                        graph,
                        node,
                        fieldform_field::PROFILE_TURN_DEGREES,
                        PROFILE_TOLERANCE_MM,
                        0.0,
                    )
                    .expect("the wall builds");
                    let grid = match part {
                        fieldform_field::WallPart::Chain => built.bake().cloned(),
                        _ => None,
                    };
                    (built.packed(part), grid)
                }
                fieldform_gpu::CurveUse::Miters(node) => (
                    fieldform_field::outline_miters(doc, graph, node, fieldform_field::PROFILE_TURN_DEGREES)
                        .expect("the corners read"),
                    None,
                ),
                ref other => unimplemented!("this example supplies lofts, sweeps and profiles, not {other:?}"),
            })
            .collect();

        // **Where a shader's compile time goes, by cutting a piece out and timing what is left.**
        // Four partial revolves took the driver 106 s where one took 4 s (spec
        // the round chamfer spec §4.4, 2026-10-18), and no profiler reads a driver's optimizer;
        // `FIELDFORM_VARIANT` names a piece of the source to cut before the build, so its share is
        // the difference: `no_outline` reads the bake where the march would read the outline,
        // `no_exact_normal` the same in the normal pass, `no_back` leaves out the step back
        // out of an outline a ray reads itself inside, `no_thin` reads a drafted section plainly
        // behind an edge its draft has eaten,
        // `no_wedge_normal` returns a constant for a wedge's differenced normal, `no_normal` for
        // every normal, `no_wedge_outside` reads the wedge's own section where the hard caps would
        // land, `no_rim` makes every rim read the hard corner, `no_shadow` and `no_occlusion` cut
        // a half of the still's loop and `no_still_loop` all of it. `FIELDFORM_DUMP_WGSL=<path>`
        // writes the source as compiled.
        //
        // **Every compile here is cold, and that is arranged.** The driver keeps a cache keyed on
        // an entry point's compiled bytes, and answers from it in under a second where the cold
        // compile took 106 s -- which read as two variants costing nothing when what they had
        // changed was the still's loops, not the march. So the march's one field reading is
        // salted with a number that is new each run (`FIELDFORM_SALT` to choose it): a real
        // addition the optimizer cannot fold, of a size no reading can notice, and different bytes
        // every time -- and every entry point with it, below. The salt is the first cut, so a
        // variant's text is matched after it.
        let variant = std::env::var("FIELDFORM_VARIANT").unwrap_or_default();
        let salt = std::env::var("FIELDFORM_SALT").ok().and_then(|s| s.parse::<u32>().ok()).unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.subsec_nanos() % 1_000_000)
                .unwrap_or(1)
                .max(1)
        });
        {
            let salted = format!("    let d = field(p) + {:.1}e-30;", salt as f64);
            let n = program.source.matches("    let d = field(p);").count();
            assert_eq!(n, 1, "the march reads the field once in `field_here`");
            program.source = program.source.replace("    let d = field(p);", &salted);
            // **And every entry point is salted, not only the march.** The line above is the
            // march's, and an entry that never reaches it -- the hits' normals, the fills, the
            // reflected normals, on a document whose normals do not read the field there -- came
            // back from the cache in 5 to 20 ms wherever the same text had been compiled before,
            // beside a cold march of hundreds: a patterned revolve's fills cost 0.6 s cold and read
            // 8 ms. So each entry first compares a slot with a number no slot holds, new each
            // run: different bytes in every entry, and a branch no pixel takes. No entry has a
            // barrier for the early return to strand.
            let guard = format!("\n    if params[0] == {:.6e} {{ return; }}", -(1.0e30 + salt as f64 * 1.0e24));
            let mut guarded = String::with_capacity(program.source.len() + 1024);
            let mut rest = program.source.as_str();
            let mut entries = 0;
            while let Some(at) = rest.find("@compute") {
                let open = at + rest[at..].find('{').expect("an entry point has a body");
                guarded.push_str(&rest[..=open]);
                guarded.push_str(&guard);
                rest = &rest[open + 1..];
                entries += 1;
            }
            guarded.push_str(rest);
            program.source = guarded;
            println!("  salt {salt}, in the march's reading and at the head of {entries} entry points");
            let cut = |src: &mut String, from: &str, to: &str| {
                let n = src.matches(from).count();
                *src = src.replace(from, to);
                println!("  variant {variant}: {n} x {from:?}");
            };
            let stub = |signature: &str, body: &str| -> (String, String) {
                let (name, rest) = signature.split_once('(').expect("a signature");
                (signature.to_string(), format!("{signature} {body} }}\n{name}_unused({rest}"))
            };
            match variant.as_str() {
                "no_outline" => cut(&mut program.source, "if (exact_reads) {", "if (false) {"),
                // A field plane read from the bake, as a ray's every other reading is, where it
                // would walk the outline whole (`whole_reads`).
                "no_whole" => cut(&mut program.source, "whole_reads = true;", "whole_reads = false;"),
                // A drafted section read against the edges its walls leave (`thin_lift`), cut: the
                // plain reading behind an edge the draft has eaten, in both passes.
                "no_thin" => cut(&mut program.source, "if (depth.thin > 0.5) {", "if (false) {"),
                // A ray that reads itself inside an outline backing out of it (`EXACT_BACKS`), cut:
                // what the branch costs a march that never takes it.
                "no_back" => cut(
                    &mut program.source,
                    "if HAS_OUTLINES && exact_reads && d < -epsilon && backs < EXACT_BACKS {",
                    "if false {",
                ),
                // What the normal pass pays to read the outline near a crease and the samples
                // without their margin, for a ray that finished on the outline.
                "no_exact_normal" => cut(
                    &mut program.source,
                    "if (exact_reads && block_lists_segments(span, q)) {",
                    "if (false) {",
                ),
                // The polyline walk a profile without a bake falls back to, cut out: every
                // profile solid's section is baked, so this asks what the dead path costs.
                "no_fallback" => cut(&mut program.source, "    if (span.count < 3u) {", "    if (true) { return 1e30; }\n    if (span.count < 3u) {"),
                // The wedge's differenced normal reading the section's bake alone -- no outline
                // walk (`normal_from_bake`), and no polyline fallback either
                // (`normal_from_bake_only`) -- as a second copy of the wedge reading that the
                // normal's loop calls, so the value pass is untouched. Asks what the normal pass
                // pays for the exact finish it does not need.
                "normal_from_bake" | "normal_from_bake_only" => {
                    let only = variant == "normal_from_bake_only";
                    let head = "fn revolve_wedge_rim_distance(";
                    let start = program.source.find(head).expect("the wedge reading");
                    let end = start + program.source[start..].find("\nfn ").expect("a function after it");
                    let copy = program.source[start..end]
                        .replacen(head, "fn revolve_wedge_rim_distance_bake(", 1)
                        .replace("profile_distance(", "profile_distance_bake(");
                    let reader = if only {
                        "fn profile_distance_bake(index: u32, q: vec2<f32>) -> f32 {\n    let span = curve_spans[index];\n    if (span.bake_wide > 0u) { return baked_profile_distance(span, q); }\n    return 1e30;\n}\n"
                    } else {
                        "fn profile_distance_bake(index: u32, q: vec2<f32>) -> f32 {\n    let span = curve_spans[index];\n    if (span.bake_wide > 0u) { return baked_profile_distance(span, q); }\n    return profile_distance(index, q);\n}\n"
                    };
                    program.source.insert_str(start, &format!("{reader}{copy}\n"));
                    cut(&mut program.source, 
                        "n[axis] += weight * revolve_wedge_rim_distance(",
                        "n[axis] += weight * revolve_wedge_rim_distance_bake(",
                    );
                }
                "no_wedge_normal" => {
                    let (from, to) = stub(
                        "fn revolve_wedge_rim_normal(index: u32, p: vec3<f32>, begins: f32, sweep: f32, rim: vec4<f32>, euler: vec3<f32>) -> vec3<f32> {",
                        "return vec3<f32>(0.0, 0.0, 1.0);",
                    );
                    cut(&mut program.source, &from, &to);
                }
                "no_normal" => {
                    let (from, to) = stub("fn field_normal(p: vec3<f32>) -> vec3<f32> {", "return vec3<f32>(0.0, 0.0, 1.0);");
                    cut(&mut program.source, &from, &to);
                }
                "no_wedge_outside" => {
                    cut(&mut program.source, "cap_distance(profile_distance(index, vec2<f32>(r * cos(psi_a), p.z)), r * sin(psi_a))", "cap_distance(x, r * sin(psi_a))");
                    cut(&mut program.source, "cap_distance(profile_distance(index, vec2<f32>(r * cos(psi_b), p.z)), r * sin(psi_b))", "cap_distance(x, r * sin(psi_b))");
                }
                // The normal fold's own value reads of each wedge made constants, so the fold
                // picks by nothing: what those four copies cost beside the twenty in `field`.
                // A second, never-taken call of `field_normal` in the march's entry: if the
                // driver inlines a function called once into the entry and keeps one called
                // twice as a call, the compile drops and that is the whole of the cost.
                "normal_twice" => cut(
                    &mut program.source,
                    "    let found = trace_primary(gid);",
                    "    let found = trace_primary(gid);\n    if (camera.frame.w > 7u) { output[0] = vec4<f32>(field_normal(vec3<f32>(f32(gid.x))), 0.0); }",
                ),
                // The `_bake` copies of the sweep and loft families cut out of the prelude, for a
                // document that calls none of them: whether a copy nothing calls still costs the
                // driver anything.
                "no_unused_copies" => {
                    let names = fieldform_gpu::bake_copy_names();
                    let from = names.iter().position(|n| n == "wall_extrude_rim_normal").expect("the first region") + 1;
                    let mut cut_count = 0;
                    for name in &names[from..] {
                        let head = format!("fn {name}_bake(");
                        if let Some(start) = program.source.find(&head) {
                            let end = start + program.source[start..].find("\n}").expect("closes") + 2;
                            program.source.replace_range(start..end, "");
                            cut_count += 1;
                        }
                    }
                    println!("  variant {variant}: {cut_count} copies cut");
                }
                // The value pass a sphere, the normal pass as it is: the normal pass's own cost.
                "no_field" => {
                    let (from, to) = stub("fn field(p: vec3<f32>) -> f32 {", "return length(p) - 10.0;");
                    cut(&mut program.source, &from, &to);
                }
                // Every wedge reading in the normal pass from the bake alone, value and
                // differences both.
                "normal_all_bake_only" | "normal_all_bake" => {
                    let only = variant == "normal_all_bake_only";
                    let head = "fn revolve_wedge_rim_distance(";
                    let start = program.source.find(head).expect("the wedge reading");
                    let end = start + program.source[start..].find("\nfn ").expect("a function after it");
                    let copy = program.source[start..end]
                        .replacen(head, "fn revolve_wedge_rim_distance_bake(", 1)
                        .replace("profile_distance(", "profile_distance_bake(");
                    let fallback = if only { "return 1e30;" } else { "return profile_distance(index, q);" };
                    let reader = format!("fn profile_distance_bake(index: u32, q: vec2<f32>) -> f32 {{\n    let span = curve_spans[index];\n    if (span.bake_wide > 0u) {{ return baked_profile_distance(span, q); }}\n    {fallback}\n}}\nfn revolve_wedge_distance_bake(index: u32, p: vec3<f32>, begins: f32, sweep: f32) -> f32 {{\n    return revolve_wedge_rim_distance_bake(index, p, begins, sweep, NO_RIM);\n}}\n");
                    program.source.insert_str(start, &format!("{reader}{copy}\n"));
                    cut(&mut program.source, "n[axis] += weight * revolve_wedge_rim_distance(", "n[axis] += weight * revolve_wedge_rim_distance_bake(");
                    let mut n = 0;
                    program.source = program
                        .source
                        .lines()
                        .map(|l| {
                            let t = l.trim_start();
                            if t.starts_with("let v") && t.contains("= revolve_wedge_distance(") {
                                n += 1;
                                l.replacen("= revolve_wedge_distance(", "= revolve_wedge_distance_bake(", 1)
                            } else {
                                l.to_string()
                            }
                        })
                        .collect::<Vec<_>>()
                        .join("\n");
                    println!("  variant {variant}: {n} value reads from the bake");
                }
                "no_normal_value" | "no_normal_both" => {
                    if variant == "no_normal_both" {
                        let (from, to) = stub(
                            "fn revolve_wedge_rim_normal(index: u32, p: vec3<f32>, begins: f32, sweep: f32, rim: vec4<f32>, euler: vec3<f32>) -> vec3<f32> {",
                            "return vec3<f32>(0.0, 0.0, 1.0);",
                        );
                        cut(&mut program.source, &from, &to);
                    }
                    let mut n = 0;
                    program.source = program
                        .source
                        .lines()
                        .map(|l| {
                            let t = l.trim_start();
                            if t.starts_with("let v") && t.contains("= revolve_wedge_distance(") {
                                n += 1;
                                let name = t.split_whitespace().nth(1).unwrap_or("v");
                                format!("    let {name} = 0.0;")
                            } else {
                                l.to_string()
                            }
                        })
                        .collect::<Vec<_>>()
                        .join("\n");
                    println!("  variant {variant}: {n} value reads made constant");
                }
                "no_rim" => cut(&mut program.source,"fn rim_join(x: f32, y: f32, rim: vec4<f32>) -> f32 {", "fn rim_join(x: f32, y: f32, rim: vec4<f32>) -> f32 {\n    return max(x, y);"),
                // The wedge normal's six-count made one the driver cannot know, to ask whether
                // it unrolled the literal: a difference here is the unrolling's cost.
                "opaque_normal_bound" => {
                    let body = program.source.find("n[axis] += weight * revolve_wedge_rim_distance").expect("the wedge normal's loop");
                    let bound = program.source[..body].rfind("k < 6u;").expect("its literal bound");
                    program.source.replace_range(bound..bound + 7, "k < 6u + u32(sweep > 1e30);");
                    println!("  variant {variant}: the wedge normal's bound made opaque");
                }
                // The still's one loop takes the occlusion's samples and then the shadow's steps:
                // ended after the first, started past them, or never run. Its one reading of the
                // scene is compiled either way; only `no_still_loop` leaves it unreachable.
                "no_shadow" => cut(
                    &mut program.source,
                    STILL_LOOP,
                    "for (var i = select(RATE_TURNS, 0u, measured); i < RATE_TURNS + OCCLUSION_SAMPLES; i = i + 1u) {",
                ),
                "no_occlusion" => cut(
                    &mut program.source,
                    STILL_LOOP,
                    "for (var i = RATE_TURNS + OCCLUSION_SAMPLES; i < RATE_TURNS + OCCLUSION_SAMPLES + SHADOW_STEPS; i = i + 1u) {",
                ),
                "no_still_loop" => cut(&mut program.source, STILL_LOOP, "for (var i = 0u; i < 0u; i = i + 1u) {"),
                "" => {}
                other => panic!("no variant named {other}"),
            }
        }
        // `FIELDFORM_LOAD_WGSL=<path>` compiles a hand-edited source in place of the generated
        // one, which is how a pass is asked which of its values went wrong: dump, mark, load.
        if let Some(path) = std::env::var_os("FIELDFORM_LOAD_WGSL") {
            program.source = std::fs::read_to_string(&path).expect("the load path is readable");
            println!("  loaded {}", path.to_string_lossy());
        }
        if let Some(path) = std::env::var_os("FIELDFORM_DUMP_WGSL") {
            std::fs::write(&path, &program.source).expect("the dump path is writable");
            println!("  wrote {}", path.to_string_lossy());
        }
        // Whether the normal pass will read bakes alone, or keep the walk for a section the
        // tolerance could not bake -- which decides the compile time as much as anything here.
        let unbaked = program
            .curves
            .iter()
            .zip(curves.iter())
            .filter(|(use_, (_, bake))| {
                matches!(use_, fieldform_gpu::CurveUse::Profile(_) | fieldform_gpu::CurveUse::Wall(..))
                    && bake.is_none()
            })
            .count();
        println!("  sections without a bake: {unbaked} (the normal pass walks when any)");
        // **Every baked leaf baked, as the viewport bakes one** (`traced/rebuild.rs` in the
        // application): a cage over its hull and a twentieth of the hull's diagonal on every
        // side, subdivided to this example's tolerance for a box that size; an imported mesh
        // over its extent and the same margin. Handed no bake the atlas is empty and a cage
        // draws as nothing at all: until 2026-12-29 a part of cages alone had its frames timed
        // on rays that crossed an empty scene, and one judged by `FIELDFORM_HITS` had no hit to
        // judge. One band for every leaf, the widest's, where the application gives each its
        // own, since `Renderer::new` takes one.
        let fielding = std::time::Instant::now();
        let padded = |lo: Point3<f64>, hi: Point3<f64>| {
            let margin = (hi - lo).norm() * 0.05;
            let m = Vector3::new(margin, margin, margin);
            (lo - m, hi + m)
        };
        let leaves: Vec<(Box<dyn fieldform_field::ScalarField + Sync>, (Point3<f64>, Point3<f64>))> = program
            .baked
            .iter()
            .map(|leaf| -> (Box<dyn fieldform_field::ScalarField + Sync>, (Point3<f64>, Point3<f64>)) {
                match leaf {
                    fieldform_gpu::BakedLeaf::Cage(id) => {
                        let cage = doc.cage(*id).expect("a cage the program names is a solid in the document");
                        let at: Vec<Point3<f64>> = cage.vertex_ids().map(|v| cage.vertex_position(v)).collect();
                        let lo = at.iter().fold(Point3::new(f64::MAX, f64::MAX, f64::MAX), |lo, p| lo.inf(p));
                        let hi = at.iter().fold(Point3::new(f64::MIN, f64::MIN, f64::MIN), |hi, p| hi.sup(p));
                        let bounds = padded(lo, hi);
                        let levels = fieldform_field::levels_for_tolerance((bounds.1 - bounds.0).norm(), TOLERANCE_MM);
                        let field = fieldform_field::CageField::from_cage(cage, levels).expect("the cage builds");
                        (Box::new(field), bounds)
                    }
                    fieldform_gpu::BakedLeaf::Mesh(id) => {
                        let data = &doc.meshes[id];
                        let positions: Vec<Point3<f64>> =
                            data.positions.iter().map(|p| Point3::new(p[0], p[1], p[2])).collect();
                        let (lo, hi) = data.bounds().expect("a mesh the program names has points");
                        let bounds = padded(Point3::from(lo), Point3::from(hi));
                        let field = fieldform_field::MeshField::from_mesh(positions, data.triangles.clone())
                            .expect("the mesh is closed");
                        (Box::new(field), bounds)
                    }
                }
            })
            .collect();
        let baked: Vec<(&(dyn fieldform_field::ScalarField + Sync), (Point3<f64>, Point3<f64>))> =
            leaves.iter().map(|(field, bounds)| (field.as_ref(), *bounds)).collect();
        let band = baked.iter().map(|(_, (lo, hi))| (hi - lo).norm() * 0.15).fold(f64::NAN, f64::max);
        let band = if band.is_nan() { size * 0.15 } else { band };
        if !baked.is_empty() {
            println!(
                "  baked leaves: {}, their fields built in {:.0} ms, each baked at {BAKE_CELLS} cells or what the atlas holds",
                baked.len(),
                fielding.elapsed().as_secs_f64() * 1000.0
            );
        }
        let compiling = std::time::Instant::now();
        let renderer = match pollster::block_on(Renderer::new(&program, &baked, &curves, &[], BAKE_CELLS, band)) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("no GPU available ({e})");
                return;
            }
        };
        let compile_ms = compiling.elapsed().as_secs_f64() * 1000.0;
        // The still's own entry, which the application compiles only when a still first asks
        // for it, so `Renderer::new` above has not timed it.
        let (module_ms, occlude_ms) = renderer.time_occlude_pipeline(&|s| s.to_string());
        let occlude_module_ms = module_ms;
        println!(
            "  occlude pipeline: module {module_ms:.0} ms, pipeline {occlude_ms:.0} ms{}",
            if variant.is_empty() { String::new() } else { format!(" ({variant})") }
        );
        // And the shadow catcher's, which only a document with a light-and-shadow block's plane
        // asks for, compiled beside the occlusion's.
        let (module_ms, catcher_ms) = renderer.time_catcher_pipeline();
        println!("  catcher pipeline: module {module_ms:.0} ms, pipeline {catcher_ms:.0} ms");
        // And the reflected march's, which a still of a chrome, glossy or clear-coated part asks
        // for beside the occlusion's: each entry point it is made of, since each is a pipeline
        // and they are compiled side by side.
        let reflect_ms: Vec<f64> = REFLECT_ENTRIES
            .iter()
            .map(|entry| renderer.time_entry_pipeline(entry, &|s| s.to_string()).1)
            .collect();
        let reflect: Vec<String> =
            REFLECT_ENTRIES.iter().zip(&reflect_ms).map(|(entry, ms)| format!("{entry} {ms:.0}")).collect();
        println!("  reflect pipelines: {} ms", reflect.join(", "));
        let values: Vec<f32> = program
            .params
            .iter()
            .map(|p| match p {
                ParamRef::Literal(v) => *v as f32,
                ParamRef::Named(id) => doc.parameter_value(*id).unwrap_or(0.0) as f32,
                ParamRef::Field(_) => 0.0,
            })
            .collect();
        renderer.set_params(&values);

        let multiplier = fieldform_field::step_multiplier(doc, graph);
        let budget = ((STEP_BUDGET * multiplier * STEP_HEADROOM).ceil() as u32)
            .clamp(STEP_BUDGET as u32, MAX_STEP_BUDGET);
        let centre = nalgebra::center(&extent.0, &extent.1);
        let radius = size * 0.5;
        println!(
            "shader: {} curves, {} params, {} lines; generate {gen_ms:.1} ms, CPU compile {cpu_ms:.1} ms, \
             pipeline {compile_ms:.0} ms; step multiplier {multiplier:.2}, budget {budget}",
            program.curves.len(),
            program.params.len(),
            program.source.lines().count(),
        );
        // **The build's own cost, which is what the application waits for.** `pipeline` above is
        // this example's whole `Renderer::new`, and that opens a device of its own first -- 0.8
        // to 1.1 s here, in every row, which the application pays once at startup and never
        // again. The four pipelines are compiled side by side, so their wall time is about the
        // longest of them.
        let cost = renderer.build_cost();
        println!(
            "build: module {:.0} ms, pipelines {:.0} ms (march {:.0}, normals {:.0}, skip fill {:.0}, tile cull {:.0}, side by side)",
            cost.module_ms,
            cost.pipelines_ms,
            cost.pipeline_parts_ms[0],
            cost.pipeline_parts_ms[1],
            cost.pipeline_parts_ms[2],
            cost.pipeline_parts_ms[3],
        );
        if let (Ok(stem), Ok(cpu)) = (std::env::var("FIELDFORM_HITS"), cpu.as_ref()) {
            // `FIELDFORM_HITS_WALKED` judges against the field compiled too fine to bake, every
            // profile walked: what a reading far from any surface is to be held to, where the
            // compile at a quarter of a millimetre answers from a bake of its own.
            let walked = std::env::var_os("FIELDFORM_HITS_WALKED")
                .map(|_| fieldform_field::GraphField::compile_graph(doc, graph, 1e-6).expect("compiles walked"));
            let cpu = walked.as_ref().unwrap_or(cpu);
            judge_hits(&renderer, cpu, &stem, (centre, radius), budget, fieldform_field::value_scale_with(doc, graph, &[]));
            continue;
        }
        // **Every rung of the draft ladder, because the question P10 asks is about the floor.**
        // The viewport shrinks a draft until it fits `DRAFT_BUDGET_MS` (50 ms, a fifth of a
        // second at four frames); the ladder's last rung is 240 px, and a document whose draft
        // misses the budget *there* is one the interface cannot outrun -- every frame queues a
        // march the swapchain's present waits for, which is the "sluggish" of the loop spec's
        // §1 row 4. So the row to read in this table is the 240 one.
        let mut frames: Vec<(&str, f64)> = Vec::new();
        for (label, w, h) in [
            ("draft 720", 720u32, 720u32),
            ("draft 480", 480, 480),
            ("draft 360", 360, 360),
            ("draft 240 (ladder floor)", 240, 240),
            ("still 1600x900", 1600, 900),
        ] {
            let eye = centre + Vector3::new(1.6, 1.2, 0.9) * radius;
            let mut camera =
                Camera::looking_at(eye, centre, Vector3::z(), (centre, radius), field_of_view(), w as f64 / h as f64);
            camera.value_scale = fieldform_field::value_scale_with(doc, graph, &[]);
            camera.exact_finish = std::env::var_os("FIELDFORM_EXACT_FINISH").is_some();
            let _ = renderer.render(&camera, w, h, budget);
            let mut ms = f64::INFINITY;
            for _ in 0..3 {
                let start = std::time::Instant::now();
                for _ in 0..20 {
                    renderer.render(&camera, w, h, budget).expect("renders");
                }
                ms = ms.min(start.elapsed().as_secs_f64() * 1000.0 / 20.0);
            }
            // Against the two budgets that matter: a draft's own 50 ms, and the 16 ms an
            // interface frame has if it is to keep 60 a second while a march is queued ahead of
            // its present.
            let against = if ms > 50.0 {
                " -- over the 50 ms draft budget"
            } else if ms > 16.0 {
                " -- inside the draft budget, over a 16 ms interface frame"
            } else {
                ""
            };
            println!(
                "{label}: {ms:.1} ms/frame ({:.1} us per 1000 steps){against}",
                ms / budget as f64 * 1000.0
            );
            frames.push((label, ms));
        }
        // **The same numbers on one line a program can read**, for `benchmarks/stress/run.py`,
        // which runs this over a folder of documents and joins each row to the CPU's
        // (`fieldform-io`'s `stress_cost`). Written by hand rather than through a JSON crate this
        // example would otherwise not need; every value is a number or a plain name.
        let frame = |label: &str| frames.iter().find(|(l, _)| *l == label).map_or(f64::NAN, |(_, ms)| *ms);
        println!(
            "row: {{\"part\": {:?}, \"lines\": {}, \"chars\": {}, \"generate_ms\": {gen_ms:.2}, \
             \"module_ms\": {:.1}, \"pipelines_ms\": {:.1}, \"march_ms\": {:.1}, \"normals_ms\": {:.1}, \
             \"skip_fill_ms\": {:.1}, \"tile_cull_ms\": {:.1}, \"occlude_module_ms\": {occlude_module_ms:.1}, \
             \"occlude_ms\": {occlude_ms:.1}, \"catcher_ms\": {catcher_ms:.1}, \"reflect_march_ms\": {:.1}, \
             \"reflect_normals_ms\": {:.1}, \"step_multiplier\": {multiplier:.3}, \"budget\": {budget}, \
             \"draft_720_ms\": {:.3}, \"draft_240_ms\": {:.3}, \"still_ms\": {:.3}}}",
            part.name,
            program.source.lines().count(),
            program.source.len(),
            cost.module_ms,
            cost.pipelines_ms,
            cost.pipeline_parts_ms[0],
            cost.pipeline_parts_ms[1],
            cost.pipeline_parts_ms[2],
            cost.pipeline_parts_ms[3],
            reflect_ms.first().copied().unwrap_or(f64::NAN),
            reflect_ms.get(1).copied().unwrap_or(f64::NAN),
            frame("draft 720"),
            frame("draft 240 (ladder floor)"),
            frame("still 1600x900"),
        );
    }
}

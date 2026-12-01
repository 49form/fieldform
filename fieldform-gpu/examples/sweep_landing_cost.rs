// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! What a sweep's shader costs to compile and to draw, by how its section is held.
//!
//! Nine sweeps of one square along the display check's cubic, which bends in two planes: held
//! square, parallel and flush, with no law, turned a right angle over a window or scaled to a
//! third over it, at 200 mm and at 60 mm. For each: the pipeline compiled cold (the march's one
//! field reading salted, as `document_cost` salts it, so the driver cannot answer from its
//! cache), the still's own occlusion pipeline, compiled and not drawn, and the least of three runs
//! of twenty frames at 720 x 720 and at 1600 x 900. A process's first compile carries the
//! device's own start, which is why the first scene is a control.
//!
//! **Built from two trees and run turn about** is how it compares them. **With pieces cut out of
//! the generated source at run time** is how it says where one tree's cost is, the same binary
//! with nothing cut being its own control. `FIELDFORM_CUT` takes a comma list of:
//!
//! - `nowalk`: a flush section lands as the first landing did, slid from its nearest place, so
//!   the plane walk and everything carried along it is gone;
//! - `noclear`: the bound kept along the walk stays at nought, so the reading's `max` never takes
//!   it;
//! - `nokept`: the section's own reading is never let go toward where its planes close in;
//! - `leanonly`: a flush section's divisor is its lean alone, what a straight path divides by.
//!
//! Every cut but `nowalk` lets the field claim more room than it may somewhere, so a cut's frame
//! time is the most that piece could give back, not a picture to trust; and a cut that finds
//! nothing to cut stops the run, since the source it was written against has moved.
//! `FIELDFORM_SCENE` keeps the scenes whose names contain any of a `;` list, and
//! `FIELDFORM_LABEL` names the rows.
//!
//! `cargo run --release -p fieldform-gpu --example sweep_landing_cost`
use fieldform_gpu::{generate, Camera, Renderer};
use fieldform_scene::{Curve, CurveId, Document, Graph, Node, Outline, ParamRef, Section, SweepLaw, Taper};
use nalgebra::{Point3, Vector3};

const STEP_BUDGET: f64 = 512.0;
const STEP_HEADROOM: f64 = 2.0;
const MAX_STEP_BUDGET: u32 = 16_384;
const SPINE_DEGREES: f64 = 1.0;
const TOLERANCE_MM: f64 = 0.5;

fn cubic(doc: &mut Document, p: [(f64, f64, f64); 4]) -> CurveId {
    let id = CurveId::new();
    doc.curves.insert(
        id,
        Curve::new(
            id,
            "Path",
            3,
            p.iter().map(|&(x, y, z)| Point3::new(x, y, z)).collect(),
            vec![1.0; 4],
            vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            false,
        )
        .expect("a cubic"),
    );
    id
}

fn square(doc: &mut Document, half: f64) -> CurveId {
    let id = CurveId::new();
    doc.curves.insert(
        id,
        Curve::polyline(
            id,
            "Section",
            vec![
                Point3::new(-half, -half, 0.0),
                Point3::new(half, -half, 0.0),
                Point3::new(half, half, 0.0),
                Point3::new(-half, half, 0.0),
            ],
            true,
        )
        .expect("closed"),
    );
    id
}

/// The display check's sweep: a square along a cubic bending in two planes.
fn swept(section: Section, law: SweepLaw, half: f64) -> (Document, Graph) {
    let mut doc = Document::new();
    let profile = square(&mut doc, half);
    let path = cubic(
        &mut doc,
        [(0.0, 0.0, -300.0), (-150.0, -150.0, 50.0), (150.0, 100.0, 100.0), (350.0, 300.0, 350.0)],
    );
    let mut graph = Graph::empty();
    graph.add(Node::Sweep {
        rims: Default::default(),
        outline: Outline::closed(profile),
        spine: path.into(),
        section,
        law,
    });
    (doc, graph)
}

fn main() {
    let lit = ParamRef::Literal;
    let window = [lit(20.0), lit(75.0)];
    let turned = SweepLaw { twist: lit(90.0), extent: window, ..Default::default() };
    let scaled = SweepLaw { taper: Taper::Scale(lit(0.34)), extent: window, ..Default::default() };
    let scenes: Vec<(&str, (Document, Graph))> = vec![
        ("square 200, no law (control)", swept(Section::Square, SweepLaw::default(), 100.0)),
        ("square 200, turned", swept(Section::Square, turned.clone(), 100.0)),
        ("square 200, scaled", swept(Section::Square, scaled.clone(), 100.0)),
        ("parallel 200, no law", swept(Section::Parallel, SweepLaw::default(), 100.0)),
        ("parallel 200, scaled", swept(Section::Parallel, scaled.clone(), 100.0)),
        ("flush 200, no law", swept(Section::Skewed, SweepLaw::default(), 100.0)),
        ("flush 60, no law", swept(Section::Skewed, SweepLaw::default(), 30.0)),
        ("flush 60, turned a right angle", swept(Section::Skewed, turned.clone(), 30.0)),
        ("square 60, no law (control)", swept(Section::Square, SweepLaw::default(), 30.0)),
    ];
    let only = std::env::var("FIELDFORM_SCENE").ok();
    let label = std::env::var("FIELDFORM_LABEL").unwrap_or_else(|_| "?".into());
    for (name, (doc, graph)) in scenes {
        if only.as_deref().is_some_and(|o| !o.split(';').any(|o| name.contains(o))) {
            continue;
        }
        let mut program = match generate(&doc, &graph) {
            Ok(p) => p,
            Err(e) => {
                println!("COST {label} | {name} | not generated: {e:?}");
                continue;
            }
        };
        let extent = match fieldform_field::part_extent(&doc, &graph) {
            fieldform_field::Extent::Bounded { lo, hi } => (lo, hi),
            _ => panic!("bounded"),
        };
        let size = (extent.1 - extent.0).norm();
        let floor = (size * 1e-5).max(1e-4);
        let spine_points = |id: &CurveId| doc.curves[id].tessellate_to_angle(SPINE_DEGREES, floor);
        let mut segments = 0usize;
        let curves: Vec<(Vec<Point3<f64>>, Option<fieldform_field::BakedProfile>)> = program
            .curves
            .iter()
            .map(|use_of| match *use_of {
                fieldform_gpu::CurveUse::Spine(id) => {
                    let points = spine_points(&id);
                    segments = points.len().saturating_sub(1);
                    (points, None)
                }
                // The corners of that same walk, as the application hands them back.
                fieldform_gpu::CurveUse::Corners(id) => {
                    (fieldform_field::corner_polyline(&doc.curves[&id], &spine_points(&id)), None)
                }
                fieldform_gpu::CurveUse::Frame(node) => {
                    let Some(Node::Sweep { outline, spine, .. }) = graph.node(node) else {
                        unreachable!("a frame belongs to a sweep");
                    };
                    let spine = spine.source().expect("names its curve");
                    let points = spine_points(&spine);
                    let frame = fieldform_field::sweep_frame(&doc, outline, spine, &points).expect("a direction");
                    (frame, None)
                }
                fieldform_gpu::CurveUse::Profile(node) => {
                    let (curve, ignore) = match graph.node(node) {
                        Some(Node::Sweep { outline, spine, .. }) => (outline.curve(), spine.source()),
                        _ => unreachable!("a profile belongs to a sweep here"),
                    };
                    let world = fieldform_field::profile_loop_turning(&doc, curve.expect("names its curve"), SPINE_DEGREES, ignore)
                        .expect("a closed loop")
                        .points;
                    let (origin, normal) = fieldform_field::plane_of(&world).expect("planar");
                    let rotation = fieldform_field::rotation_from_z(normal);
                    let into = move |p: Point3<f64>| Point3::from(rotation.inverse_transform_vector(&(p.coords - origin.coords)));
                    let profile = fieldform_field::Profile::in_plane(&world, into, TOLERANCE_MM).expect("planar");
                    let points: Vec<Point3<f64>> = profile.points().iter().map(|p| Point3::new(p.x, p.y, 0.0)).collect();
                    let reads = fieldform_field::profile_reads_out_to(&doc, &graph, node);
                    let (lo, hi) = profile.bounds();
                    let bake = fieldform_field::bake_cells((hi - lo).max(), TOLERANCE_MM, reads)
                        .map(|cells| profile.baked(cells, reads))
                        .and_then(|p| p.bake().cloned());
                    (points, bake)
                }
                _ => unreachable!("these scenes bind a spine, a frame and a profile"),
            })
            .collect();

        // Cold, as `document_cost` arranges it: the march's one field reading salted with a
        // number that is new each run, so the driver cannot answer from its cache.
        let salt = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.subsec_nanos() % 1_000_000)
            .unwrap_or(1)
            .max(1);
        let n = program.source.matches("    let d = field(p);").count();
        assert_eq!(n, 1, "the march reads the field once");
        program.source = program.source.replace("    let d = field(p);", &format!("    let d = field(p) + {:.1}e-30;", salt as f64));
        // Pieces cut out of the flush landing at run time, so one binary is every arm and the
        // control is the same binary with nothing cut.
        let cuts = std::env::var("FIELDFORM_CUT").unwrap_or_default();
        for cut in cuts.split(',').filter(|c| !c.is_empty()) {
            let (from, to) = match cut {
                // The plane walk gone: a flush section lands as the first landing did.
                "nowalk" => ("    if held > 0.5 {
        return sweep_landing_flush", "    if held > 99.0 {
        return sweep_landing_flush"),
                // The bound past the closing planes gone: it stays at nought, and the reading's
                // `max` never takes it.
                "noclear" => ("    reach: f32,
) -> vec2<f32> {
    if state.y > 0.5 {", "    reach: f32,
) -> vec2<f32> {
    if true { return vec2<f32>(0.0, state.y); }
    if state.y > 0.5 {"),
                // The section's reading never let go toward where the planes close in.
                "nokept" => ("        var kept = 1.0;
        if at_the_reach > 0.0 {", "        var kept = 1.0;
        if at_the_reach > 1e30 {"),
                // The divisor's bend terms gone: what a straight path would divide by.
                "leanonly" => ("    if at.how > 2.5 {
        let rate = -bend.x - 1.0;", "    if at.how > 2.5 {
        if true { return max(at.leans, 1.0); }
        let rate = -bend.x - 1.0;"),
                other => panic!("no cut called {other}"),
            };
            // The prelude is checked out with either line ending; the cut is the same either way.
            let (from, to) = if program.source.contains(from) {
                (from.to_string(), to.to_string())
            } else {
                (from.replace('\n', "\r\n"), to.replace('\n', "\r\n"))
            };
            let n = program.source.matches(from.as_str()).count();
            assert!(n >= 1, "cut {cut} found nothing");
            program.source = program.source.replace(from.as_str(), to.as_str());
            eprintln!("cut {cut}: {n} places");
        }

        let compiling = std::time::Instant::now();
        let renderer = match pollster::block_on(Renderer::new(&program, &[], &curves, &[], 64, size * 0.15)) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("no GPU available ({e})");
                return;
            }
        };
        let pipeline_ms = compiling.elapsed().as_secs_f64() * 1000.0;
        let (module_ms, occlude_ms) = renderer.time_occlude_pipeline(&|s| s.to_string());
        let values: Vec<f32> = program
            .params
            .iter()
            .map(|p| match p {
                ParamRef::Literal(v) => *v as f32,
                _ => 0.0,
            })
            .collect();
        renderer.set_params(&values);
        let multiplier = fieldform_field::step_multiplier(&doc, &graph);
        let budget = ((STEP_BUDGET * multiplier * STEP_HEADROOM).ceil() as u32).clamp(STEP_BUDGET as u32, MAX_STEP_BUDGET);
        let centre = nalgebra::center(&extent.0, &extent.1);
        let radius = size * 0.5;
        let mut frames = Vec::new();
        for (w, h) in [(720u32, 720u32), (1600, 900)] {
            let eye = centre + Vector3::new(1.6, 1.2, 0.9) * radius;
            let mut camera = Camera::looking_at(eye, centre, Vector3::z(), (centre, radius), 45.0, w as f64 / h as f64);
            camera.value_scale = fieldform_field::value_scale_with(&doc, &graph, &[]);
            let _ = renderer.render(&camera, w, h, budget);
            let mut ms = f64::INFINITY;
            for _ in 0..3 {
                let start = std::time::Instant::now();
                for _ in 0..20 {
                    renderer.render(&camera, w, h, budget).expect("renders");
                }
                ms = ms.min(start.elapsed().as_secs_f64() * 1000.0 / 20.0);
            }
            frames.push(ms);
        }
        println!(
            "COST {label} | {name} | segments {segments} | budget {budget} | pipeline {pipeline_ms:.0} | occlude {:.0} | draft720 {:.2} | still1600 {:.2}",
            module_ms + occlude_ms,
            frames[0],
            frames[1]
        );
    }
}

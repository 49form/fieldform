// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! Whether a part drawn by its units' programs is the picture its one program draws, and what a
//! frame of it costs.
//!
//! A part cut into units is compiled sooner, a program a unit on every thread
//! (`unit_compile_cost`). This asks the other half: each program marches into the one set of
//! targets and a pixel keeps the nearest hit (`present_units`), which is a dispatch a unit where
//! a frame was one, each over the stretch of the frame its bodies can be seen in. So for each
//! scene here the part is drawn both ways at the draft's two sizes, the two readings are
//! compared a pixel at a time -- the depth, the owner and the normal, and the lit picture -- and
//! a frame of each is timed, the two turn about, with the units marched over the whole frame
//! beside them to say what the stretches are for.
//!
//! **What a frame of units costs is its dispatches, not its pixels.** The card runs one dispatch
//! at a time, and a dispatch is as long as its longest ray however few pixels it covers, about
//! fifteen microseconds a step on the card this was written on: a unit is a third of a
//! millisecond to a millisecond and a half of every frame. A part of a few heavy bodies carries
//! that; sixteen do not, and bodies that stand in front of one another are drawn sooner cut,
//! since each ray then reads one body's field and not all of them.
//!
//! The scenes are bodies whose bindings this example can make for itself: lofts, which are the
//! heavy kind the cut exists for; balls, which are gathered; and imported meshes, each a body,
//! which one walk draws when they are one program and which are cut a body a unit here to ask
//! what many light units cost a frame.
//!
//! Run with: `cargo run --release -p fieldform-gpu --example unit_frame_cost`

use std::sync::Arc;
use std::time::Instant;

use fieldform_gpu::{
    generate, present_units, render_units, units_of, unit_graph, BakeSettings, Camera, DrawnUnit, EnvironmentMaps, Hit,
    Look, Renderer, ShadingResources, Studio, Unit,
};
use fieldform_scene::{Curve, CurveId, Document, Graph, LoftSmooth, Material, Node, NodeId, Outline, ParamRef, Place};
use nalgebra::Point3;

const DRAFT: (u32, u32) = (720, 405);
const FLOOR: (u32, u32) = (240, 135);
const MESH_BAKE_CELLS: usize = 32;
const STEP_BUDGET: f64 = 512.0;
const STEP_HEADROOM: f64 = 2.0;
const MAX_STEP_BUDGET: u32 = 16_384;
const PITCH_MM: f64 = 30.0;
const ROUNDS: usize = 3;

fn lit(v: f64) -> ParamRef {
    ParamRef::Literal(v)
}

/// A document and a graph to add bodies to, stamped in the order they are added.
struct Part {
    doc: Document,
    graph: Graph,
    made: u64,
    lo: Point3<f64>,
    hi: Point3<f64>,
}

impl Part {
    fn new() -> Self {
        Self {
            doc: Document::new(),
            graph: Graph::empty(),
            made: 0,
            lo: Point3::new(f64::MAX, f64::MAX, f64::MAX),
            hi: Point3::new(f64::MIN, f64::MIN, f64::MIN),
        }
    }

    fn placed(&mut self, id: NodeId, at: Point3<f64>, reach: f64) {
        self.made += 1;
        self.doc.created.insert(id, 1_700_000_000_000_000 + self.made);
        let r = nalgebra::Vector3::repeat(reach);
        self.lo = self.lo.inf(&(at - r));
        self.hi = self.hi.sup(&(at + r));
    }

    fn square(&mut self, at: Point3<f64>, half: f64, z: f64) -> CurveId {
        let id = CurveId::new();
        let points = [[-half, -half], [half, -half], [half, half], [-half, half]]
            .iter()
            .map(|o| Point3::new(at.x + o[0], at.y + o[1], at.z + z))
            .collect();
        self.doc.curves.insert(id, Curve::polyline(id, "a square", points, true).expect("a polyline"));
        id
    }

    fn loft(&mut self, at: Point3<f64>, top: f64) {
        let (below, above) = (self.square(at, 4.0, -5.0), self.square(at, top, 5.0));
        let id = self.graph.add(Node::Loft {
            rims: Default::default(),
            sections: vec![Outline::closed(below), Outline::closed(above)],
            spine: None,
            smooth: LoftSmooth::G1,
        });
        self.placed(id, at, 8.0);
    }

    fn ball(&mut self, at: Point3<f64>) {
        let id = self.graph.add(Node::Sphere { centre: Place::At([lit(at.x), lit(at.y), lit(at.z)]), radius: lit(5.0) });
        self.placed(id, at, 6.0);
    }

    fn mesh(&mut self, at: Point3<f64>) {
        let r = 9.0;
        let v = |x: f64, y: f64, z: f64| [at.x + x * r, at.y + y * r, at.z + z * r];
        let id = self.doc.add_mesh(fieldform_scene::MeshData {
            name: "octahedron".into(),
            positions: vec![v(1.0, 0.0, 0.0), v(-1.0, 0.0, 0.0), v(0.0, 1.0, 0.0), v(0.0, -1.0, 0.0), v(0.0, 0.0, 1.0), v(0.0, 0.0, -1.0)],
            triangles: vec![[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]],
            tolerance_mm: None,
            open_edges: 0,
            source: None,
            edges: Vec::new(),
        });
        let node = self.graph.add(Node::Mesh(id));
        self.placed(node, at, r);
    }
}

/// The `k`-th place of a square grid, `PITCH_MM` apart.
fn place(k: usize, across: usize) -> Point3<f64> {
    Point3::new((k % across) as f64 * PITCH_MM, (k / across) as f64 * PITCH_MM, 0.0)
}

/// The loft `node` is, built as the field builds it.
fn loft_of(doc: &Document, graph: &Graph, node: NodeId) -> Arc<fieldform_field::Lofted> {
    let Some(Node::Loft { sections, spine, smooth, .. }) = graph.node(node) else {
        unreachable!("a loft binding belongs to a loft");
    };
    fieldform_field::loft_built(doc, sections, *spine, *smooth).expect("a loft that compiled builds")
}

type Curves = Vec<(Vec<Point3<f64>>, Option<fieldform_field::BakedProfile>)>;

/// What a program's bindings are handed, for the bodies these scenes hold: each imported mesh
/// baked from its own triangles, and each loft's centerline, frame and sections from the loft.
fn bindings(doc: &Document, graph: &Graph, program: &fieldform_gpu::ShaderProgram) -> (Vec<Arc<fieldform_gpu::BakedField>>, Curves) {
    let bakes = program
        .baked
        .iter()
        .map(|leaf| match leaf {
            fieldform_gpu::BakedLeaf::Mesh(id) => {
                let data = &doc.meshes[id];
                let positions: Vec<Point3<f64>> = data.positions.iter().map(|p| Point3::new(p[0], p[1], p[2])).collect();
                let lo = positions.iter().fold(Point3::new(f64::MAX, f64::MAX, f64::MAX), |lo, p| lo.inf(p));
                let hi = positions.iter().fold(Point3::new(f64::MIN, f64::MIN, f64::MIN), |hi, p| hi.sup(p));
                let pad = (hi - lo) * 0.05;
                let cell = (hi - lo).max() * 1.1 / MESH_BAKE_CELLS as f64;
                let field = fieldform_field::MeshField::from_mesh(positions, data.triangles.clone()).expect("the mesh is closed");
                Arc::new(fieldform_gpu::BakedField::new(&field, (lo - pad, hi + pad), MESH_BAKE_CELLS, cell * 3.0))
            }
            other => panic!("these scenes bake meshes, not {other:?}"),
        })
        .collect();
    let curves = program
        .curves
        .iter()
        .map(|use_of| match use_of {
            fieldform_gpu::CurveUse::Frame(node) => (loft_of(doc, graph, *node).frame_packed(), None),
            fieldform_gpu::CurveUse::LoftSpine(node) => (loft_of(doc, graph, *node).spine.points().to_vec(), None),
            fieldform_gpu::CurveUse::LoftSection(node, k) => (loft_of(doc, graph, *node).section_packed(*k), None),
            fieldform_gpu::CurveUse::LoftSlope(node, k) => {
                (loft_of(doc, graph, *node).section_slopes(*k).iter().map(|m| Point3::new(m.x, m.y, 0.0)).collect(), None)
            }
            other => panic!("these scenes bind lofts, not {other:?}"),
        })
        .collect();
    (bakes, curves)
}

/// A renderer for `graph` on the one device, with its numbers set.
fn renderer(device: &wgpu::Device, queue: &wgpu::Queue, doc: &Document, graph: &Graph) -> Renderer {
    let program = generate(doc, graph).expect("the graph generates");
    let (bakes, curves) = bindings(doc, graph, &program);
    let renderer =
        Renderer::with_device(device.clone(), queue.clone(), &program, &bakes, &curves, &[]).expect("the renderer builds");
    let values: Vec<f32> = program.params.iter().map(|p| if let ParamRef::Literal(v) = p { *v as f32 } else { 0.0 }).collect();
    renderer.set_params(&values);
    renderer
}

/// The least wall time of `runs` of `frame`, in milliseconds.
fn least_frame(runs: usize, mut frame: impl FnMut()) -> f64 {
    (0..runs)
        .map(|_| {
            let t = Instant::now();
            frame();
            t.elapsed().as_secs_f64() * 1e3
        })
        .fold(f64::INFINITY, f64::min)
}

/// How two pictures of one frame differ: how many pixels differ at all, how many by more than
/// four levels in a channel, and the most any channel differs by.
fn differ(a: &[u8], b: &[u8]) -> (usize, usize, u8) {
    let (mut any, mut far, mut most) = (0, 0, 0u8);
    for (p, q) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        let d = p.iter().zip(q).map(|(x, y)| x.abs_diff(*y)).max().unwrap_or(0);
        any += usize::from(d > 0);
        far += usize::from(d > 4);
        most = most.max(d);
    }
    (any, far, most)
}

/// How two readings of one frame differ, a pixel at a time: where one hit and the other did
/// not, where both hit and the depths part by more than a thousandth of the depth, where the
/// owners differ, and where the normals stand more than a degree apart.
fn hits_differ(a: &[Hit], b: &[Hit]) -> String {
    let (mut hit_or_miss, mut depth, mut owner, mut normal, mut hits) = (0, 0, 0, 0, 0);
    let mut worst_depth: f64 = 0.0;
    for (p, q) in a.iter().zip(b) {
        match (p.depth >= 0.0, q.depth >= 0.0) {
            (true, true) => {
                hits += 1;
                let apart = (p.depth - q.depth).abs();
                worst_depth = worst_depth.max(apart);
                depth += usize::from(apart > 1e-3 * p.depth.max(1.0));
                owner += usize::from(p.body != q.body);
                normal += usize::from(p.normal.dot(&q.normal) < (1.0f64).to_radians().cos());
            }
            (false, false) => {}
            _ => hit_or_miss += 1,
        }
    }
    format!(
        "of {hits} pixels both hit: {depth} depths apart (the most {worst_depth:.4} mm), {owner} owners, {normal} normals over a degree; {hit_or_miss} hit in one and not the other"
    )
}

fn main() {
    let maps = EnvironmentMaps::bake(&Studio::default(), BakeSettings::default());
    let mut seed = Part::new();
    seed.ball(Point3::origin());
    let first = generate(&seed.doc, &seed.graph).expect("a ball generates");
    let base = match pollster::block_on(Renderer::new(&first, &[], &[], &[], 32, 1.0)) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("no GPU available ({e}); nothing here can run without one.");
            return;
        }
    };
    let (device, queue) = (base.device().clone(), base.queue().clone());
    let mut shading = ShadingResources::new(&device, &queue, &maps).expect("the lighting pipeline builds");

    // The scenes, and for each how it is cut: as the generator cuts it, or a body a unit.
    let mut scenes: Vec<(&str, Part, bool)> = Vec::new();
    let mut lofts = Part::new();
    for k in 0..16 {
        lofts.loft(place(k, 4), 2.0 + 0.1 * k as f64);
    }
    scenes.push(("sixteen lofts, a unit each", lofts, false));
    let mut mixed = Part::new();
    for k in 0..20 {
        if k % 5 == 2 {
            mixed.loft(place(k, 5), 2.0 + 0.1 * k as f64);
        } else {
            mixed.ball(place(k, 5));
        }
    }
    scenes.push(("four lofts among sixteen balls, as the generator cuts them", mixed, false));
    let mut near = Part::new();
    for k in 0..9 {
        // Close enough to stand in front of one another from the camera's corner.
        let at = Point3::new((k % 3) as f64 * 9.0, (k / 3) as f64 * 9.0, (k % 2) as f64 * 6.0);
        near.loft(at, 2.0 + 0.2 * k as f64);
    }
    scenes.push(("nine lofts that overlap, a unit each", near, false));
    let mut meshes = Part::new();
    for k in 0..16 {
        meshes.mesh(place(k, 4));
    }
    scenes.push(("sixteen imported meshes, cut a unit a body", meshes, true));

    for (name, part, a_body_a_unit) in &scenes {
        let (doc, graph) = (&part.doc, &part.graph);
        let units: Vec<Unit> = if *a_body_a_unit {
            doc.folded_bodies(graph).into_iter().map(|body| Unit { bodies: vec![body], estimate_s: 0.0 }).collect()
        } else {
            units_of(doc, graph)
        };
        let whole = renderer(&device, &queue, doc, graph);
        // Each unit's renderer, and the box its bodies lie in, which is where it is marched.
        let drawn: Vec<(Renderer, u32, Option<(Point3<f64>, Point3<f64>)>)> = units
            .iter()
            .map(|unit| {
                let own = unit_graph(graph, unit);
                let bounds = match fieldform_field::part_extent(doc, &own) {
                    fieldform_field::Extent::Bounded { lo, hi } => Some((lo, hi)),
                    _ => None,
                };
                (renderer(&device, &queue, doc, &own), unit.bodies.len() as u32, bounds)
            })
            .collect();
        let together: Vec<DrawnUnit> =
            drawn
                .iter()
                .scan(0, |first, (renderer, bodies, bounds)| {
                    let first_body = *first;
                    *first += *bodies;
                    Some(DrawnUnit { renderer, first_body, bodies: *bodies, bounds: *bounds })
                })
                .collect();
        // The same with no boxes, every program marching the whole frame: what the boxes are for.
        let unboxed: Vec<DrawnUnit> = together.iter().map(|unit| DrawnUnit { bounds: None, ..*unit }).collect();

        let multiplier = fieldform_field::step_multiplier(doc, graph);
        let budget = ((STEP_BUDGET * multiplier * STEP_HEADROOM).ceil() as u32).clamp(STEP_BUDGET as u32, MAX_STEP_BUDGET);
        let value_scale = fieldform_field::value_scale_with(doc, graph, &[]);
        println!("\n=== {name}: {} bodies in {} units ===", doc.folded_bodies(graph).len(), units.len());

        for (w, h) in [DRAFT, FLOOR] {
            let mut camera = Camera::framing((part.lo, part.hi), w as f64 / h as f64);
            camera.value_scale = value_scale;
            let look = Look::studio(Material::default(), camera.forward, camera.right, camera.up);
            let wait = || device.poll(wgpu::PollType::wait_indefinitely()).expect("the GPU finishes");

            // The two pictures of the one frame.
            whole.present(&mut shading, &camera, w, h, budget, &look, 0).expect("the part presents");
            wait();
            let one = whole.read_display(&shading).expect("the picture reads back");
            present_units(&mut shading, &together, &camera, w, h, budget, &look, 0, 0..h).expect("the units present");
            wait();
            let cut = whole.read_display(&shading).expect("the picture reads back");
            let (any, far, most) = differ(&one.rgba, &cut.rgba);
            let pixels = (w * h) as usize;
            // And the geometry under the pictures: the depth, the owner and the normal a pixel.
            let as_one = whole.render(&camera, w, h, budget).expect("the part reads back");
            let as_units = render_units(&together, &camera, w, h, budget).expect("the units read back");
            println!("  {w}x{h}: {}", hits_differ(&as_one, &as_units));
            // And what a frame of each costs, turn about, the card kept busy between.
            let (mut one_ms, mut cut_ms, mut wide_ms) = (f64::INFINITY, f64::INFINITY, f64::INFINITY);
            // And the march alone by the card's own clock, which leaves out what the processor
            // spends recording a frame of many dispatches.
            let (mut one_card, mut cut_card) = (f32::INFINITY, f32::INFINITY);
            let on_card = |shading: &mut ShadingResources| {
                shading.costs().iter().filter_map(|(_, cost)| cost.march_ms).fold(f32::INFINITY, f32::min)
            };
            let _ = shading.costs();
            for round in 0..ROUNDS {
                let mut as_one = |shading: &mut ShadingResources| {
                    one_ms = one_ms.min(least_frame(5, || {
                        whole.present(shading, &camera, w, h, budget, &look, 0).expect("the part presents");
                        wait();
                    }));
                    one_card = one_card.min(on_card(shading));
                };
                let mut as_units = |shading: &mut ShadingResources| {
                    cut_ms = cut_ms.min(least_frame(5, || {
                        present_units(shading, &together, &camera, w, h, budget, &look, 0, 0..h).expect("the units present");
                        wait();
                    }));
                    cut_card = cut_card.min(on_card(shading));
                };
                if round % 2 == 0 {
                    as_one(&mut shading);
                    as_units(&mut shading);
                } else {
                    as_units(&mut shading);
                    as_one(&mut shading);
                }
                wide_ms = wide_ms.min(least_frame(5, || {
                    present_units(&mut shading, &unboxed, &camera, w, h, budget, &look, 0, 0..h).expect("the units present");
                    wait();
                }));
                let _ = shading.costs();
            }
            println!(
                "  {w}x{h}: {any} of {pixels} pixels differ at all, {far} by more than four levels, the most {most}; \
                 a frame {one_ms:.2} ms as one program, {cut_ms:.2} ms from its units ({:.2} times),                  {wide_ms:.2} ms were each to march the whole frame; the march on the card {one_card:.2} and {cut_card:.2} ms",
                cut_ms / one_ms,
            );
        }
    }
}

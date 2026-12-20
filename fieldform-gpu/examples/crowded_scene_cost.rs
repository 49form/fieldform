// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! What a crowded scene costs: to appear, to orbit, and to hold on the card.
//!
//! Stage 1 of the GPU optimisation pass: 1, 10, 50, 100, 250 and 500 top-level bodies in four
//! arrangements -- spread apart; overlapping in one cluster; three lattice-filled bodies among
//! plain ones; and one pattern of the same count, which is one body and the control. Every
//! column is taken the way the application takes it:
//!
//! **And three arrangements of bodies that are not plain primitives**, asked for by name
//! (`FIELDFORM_CROWDED_ARRANGEMENTS=pipes,extrudes,meshes`) and left out of the default table,
//! whose rows are a series with the baseline's: a bent pipe a body, a rectangle extruded a
//! body, and an imported mesh a body, which is what an assembly read from a file is. Each has a
//! curve or a bake of its own, handed to the renderer as the application hands it.
//!
//! - **generate**, the WGSL the part's graph becomes, and how many characters it is;
//! - **compile**, the driver's, with the source salted so its cache keyed on the compiled bytes
//!   cannot answer, then the same source again, which is what reopening a document costs; and
//!   the still's own `occlude` entry, which the application compiles when a still first asks;
//! - **draft**, a frame at 720 and at the ladder's floor of 240, no occlusion, the least of five,
//!   after a third of a second of marching to bring the card's clocks up (since 2026-12-06:
//!   tables before then read the floor's frames off a card the compile had left idle, and some
//!   of their 240 figures are dearer than the 720 beside them for that reason alone);
//! - **still**, the first frame of a 1920 by 1080 still with occlusion and its shadow, drawn in
//!   bands of rows as the application draws one, each band sized from the draft's cost so no
//!   submission nears the two seconds after which Windows resets the driver;
//! - **steps a pixel**, the primary march's mean at 720, read back by the `march-stats` capture
//!   when built with `--features march-stats`, `-` without it;
//! - **upload**, the parameters set after one radius changes, to the queue finishing.
//!
//! **Compile and march are separate questions**, so the last column says which a row fails:
//! slow to appear is a compile over two seconds, slow to orbit a draft over 50 ms.
//!
//! **And what it holds** (the spec's memory columns): the renderer's atlases, cage and profile
//! apart, and its parameter buffer, from its own allocations (`Renderer::bytes`); the frame
//! targets at 720 and at 1080 (`ShadingResources::target_bytes`); wgpu's allocator report after
//! the first still frame, total and reserved, `-` where the pinned wgpu and the backend give none;
//! and the same reading after the row's renderer is dropped, which must come back to the one
//! taken before the row. Every one is read after the row's timed samples, never between two.
//! The targets are allocated once before the first row, at both sizes, so a row's growth is the
//! renderer's alone and is held to what the table names: more than a tenth apart is flagged, as
//! is a row over 1 GB (`FIELDFORM_CROWDED_FLAG_MIB`, 1024 by default). The process's own working
//! set and private bytes are read at the same moments, after the compile and after the frames.
//!
//! **The timeline is a run of its own.** `FIELDFORM_CROWDED_TIMELINE=1` adds a thread sampling
//! the process every 100 ms and the card through `nvidia-smi` every half second, and writes
//! `crowded_scene_cost-memory.csv` with the phase each sample fell in -- where a compile's own
//! peak shows. A sampler running while frames are timed is a second measurement beside the
//! first, so a table from that run is for its memory and not its milliseconds.
//!
//! Run with:
//! `cargo run --release -p fieldform-gpu --example crowded_scene_cost --features march-stats`
//!
//! `FIELDFORM_CROWDED_COUNTS=1,10,50` and `FIELDFORM_CROWDED_ARRANGEMENTS=spread,pattern` run a
//! subset; `FIELDFORM_CROWDED_OUT=<folder>` says where the table goes (the current folder by
//! default). Close the application first. The same binary runs on another machine as it is.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use fieldform_gpu::{
    generate, BakeSettings, Camera, EnvironmentMaps, Look, Occlusion, Renderer, ShadingResources,
    Studio,
};
use fieldform_scene::{
    BooleanOp, CellMap, Continuity, Curve, CurveId, Document, Fillet, Frame, Graph, LatticeCell,
    LatticePhase, Material, Node, NodeId, ParamRef, PatternKind, PatternOptions, PatternSecond,
    Place,
};
use nalgebra::Point3;

const RADIUS_MM: f64 = 10.0;
/// How finely a spine is walked and a profile baked, from the application's traced view.
const SPINE_DEGREES: f64 = 1.0;
const TOLERANCE_MM: f64 = 0.5;
/// The cells a mesh is baked at along its longest side, and the band kept exact, in cells.
const MESH_BAKE_CELLS: usize = 32;
/// How long the card is marched before a row's frames are timed.
const WARM_SECONDS: f64 = 0.3;
/// Three radii between centres: apart, not touching.
const PITCH_MM: f64 = RADIUS_MM * 3.0;
/// The viewport's own numbers, from the application's traced view.
const STEP_BUDGET: f64 = 512.0;
const STEP_HEADROOM: f64 = 2.0;
const MAX_STEP_BUDGET: u32 = 16_384;
/// The loop spec's budgets.
const DRAFT_BUDGET_MS: f64 = 50.0;
const COMPILE_BUDGET_MS: f64 = 2000.0;
/// The application's own sizing of a still's bands (its traced view's `band_rows`), copied so
/// the still column costs what the viewport's still costs: a band sized to 100 ms by the dearest
/// row so far or the draft's cost a pixel times four, at least the pixels that fill the card,
/// at most half as large again as the band before it, and whole tiles of eight rows.
const BAND_BUDGET_MS: f64 = 100.0;
const MIN_BAND_PIXELS: u32 = 1 << 15;
const BAND_GROWTH: f64 = 1.5;
const DRAFT_TO_STILL: f64 = 4.0;
const TILE_ROWS: u32 = 8;
const DRAFT: (u32, u32) = (720, 405);
const FLOOR: (u32, u32) = (240, 135);
const STILL: (u32, u32) = (1920, 1080);
/// How near the reading before a row the one after its renderer is dropped must come.
const RESOLUTION_BYTES: u64 = 64 * 1024;

fn lit(v: f64) -> ParamRef {
    ParamRef::Literal(v)
}

fn mib(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

/// The operating system's reading of this process's memory: working set and private bytes.
#[cfg(windows)]
mod process_memory {
    /// `PROCESS_MEMORY_COUNTERS_EX`, as the system lays it out.
    #[repr(C)]
    #[derive(Default)]
    struct Counters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set: usize,
        working_set: usize,
        quota_peak_paged_pool: usize,
        quota_paged_pool: usize,
        quota_peak_non_paged_pool: usize,
        quota_non_paged_pool: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
        private_usage: usize,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> isize;
        fn K32GetProcessMemoryInfo(process: isize, counters: *mut Counters, cb: u32) -> i32;
    }

    /// The working set and the private bytes, or nought where the call fails.
    pub fn now() -> (u64, u64) {
        let mut c = Counters { cb: std::mem::size_of::<Counters>() as u32, ..Default::default() };
        // SAFETY: the pseudo-handle needs no closing, and the struct is the size it says it is.
        let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
        if ok == 0 { (0, 0) } else { (c.working_set as u64, c.private_usage as u64) }
    }
}

#[cfg(not(windows))]
mod process_memory {
    /// The resident set from `/proc`, and nought for private bytes, which Linux does not keep
    /// as one number.
    pub fn now() -> (u64, u64) {
        let rss = std::fs::read_to_string("/proc/self/statm")
            .ok()
            .and_then(|s| s.split_whitespace().nth(1).and_then(|p| p.parse::<u64>().ok()))
            .map_or(0, |pages| pages * 4096);
        (rss, 0)
    }
}

/// The card's memory in use in MiB from `nvidia-smi`, the whole card's, or `None`.
fn card_mib() -> Option<u64> {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    String::from_utf8_lossy(&out.stdout).lines().next()?.trim().parse().ok()
}

/// One sample of the opt-in timeline.
#[derive(Clone, Copy)]
struct Sample {
    ms: f64,
    working_set: u64,
    private: u64,
    card_mib: Option<u64>,
}

/// The phases of the run, and, when asked for, a thread sampling memory beside them.
struct Timeline {
    started: Instant,
    samples: Arc<Mutex<Vec<Sample>>>,
    phases: Vec<(String, f64, f64)>,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Timeline {
    fn start(sampling: bool) -> Self {
        let started = Instant::now();
        let samples = Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let thread = sampling.then(|| {
            let (s, st) = (Arc::clone(&samples), Arc::clone(&stop));
            std::thread::spawn(move || {
                let mut card = card_mib();
                let mut n = 0u64;
                while !st.load(Ordering::Relaxed) {
                    if n.is_multiple_of(5) && card.is_some() {
                        card = card_mib();
                    }
                    let (working_set, private) = process_memory::now();
                    let ms = started.elapsed().as_secs_f64() * 1e3;
                    s.lock().expect("the sampler's lock").push(Sample { ms, working_set, private, card_mib: card });
                    n += 1;
                    std::thread::sleep(std::time::Duration::from_millis(100));
                }
            })
        });
        Self { started, samples, phases: Vec::new(), stop, thread }
    }

    fn now(&self) -> f64 {
        self.started.elapsed().as_secs_f64() * 1e3
    }

    /// Runs `work` as the phase `name`.
    fn phase<T>(&mut self, name: String, work: impl FnOnce() -> T) -> T {
        let from = self.now();
        let out = work();
        self.phases.push((name, from, self.now()));
        out
    }

    /// Each phase's peaks from the timeline: working set and private bytes in MiB, the card's.
    fn peaks_by_phase(&self) -> Vec<(String, f64, f64, Option<u64>)> {
        let samples = self.samples.lock().expect("the sampler's lock");
        self.phases
            .iter()
            .map(|(name, from, to)| {
                // A phase shorter than a sample still has the samples either side of it.
                let within: Vec<&Sample> = samples.iter().filter(|s| s.ms >= from - 100.0 && s.ms <= to + 100.0).collect();
                (
                    name.clone(),
                    mib(within.iter().map(|s| s.working_set).max().unwrap_or(0)),
                    mib(within.iter().map(|s| s.private).max().unwrap_or(0)),
                    within.iter().filter_map(|s| s.card_mib).max(),
                )
            })
            .collect()
    }

    fn finish(mut self, out_dir: &std::path::Path) {
        self.stop.store(true, Ordering::Relaxed);
        let Some(thread) = self.thread.take() else { return };
        let _ = thread.join();
        let mut csv = String::from("ms,working_set_mib,private_mib,card_mib,phase\n");
        for s in self.samples.lock().expect("the sampler's lock").iter() {
            let phase = self.phases.iter().rev().find(|(_, a, b)| s.ms >= *a && s.ms <= *b).map_or("", |(n, _, _)| n.as_str());
            csv.push_str(&format!(
                "{:.0},{:.1},{:.1},{},{}\n",
                s.ms,
                mib(s.working_set),
                mib(s.private),
                s.card_mib.map_or(String::new(), |c| c.to_string()),
                phase.replace(',', ";")
            ));
        }
        println!("\npeaks by phase, from the timeline (working set / private / card MiB):");
        for (name, ws, private, card) in self.peaks_by_phase() {
            println!("  {name:<40} {ws:>7.0} {private:>7.0} {:>7}", card.map_or("-".to_string(), |c| c.to_string()));
        }
        let path = out_dir.join("crowded_scene_cost-memory.csv");
        match std::fs::write(&path, csv) {
            Ok(()) => println!("the memory timeline: {}", path.display()),
            Err(e) => eprintln!("the timeline could not be written to {}: {e}", path.display()),
        }
    }
}

fn sphere(graph: &mut Graph, at: Point3<f64>) -> NodeId {
    graph.add(Node::Sphere { centre: Place::At([lit(at.x), lit(at.y), lit(at.z)]), radius: lit(RADIUS_MM) })
}

/// `count` places on a cubic grid `PITCH_MM` apart.
fn grid(count: usize) -> Vec<Point3<f64>> {
    let side = (count as f64).cbrt().ceil() as usize;
    (0..count)
        .map(|i| {
            let (x, y, z) = (i % side, (i / side) % side, i / (side * side));
            Point3::new(x as f64 * PITCH_MM, y as f64 * PITCH_MM, z as f64 * PITCH_MM)
        })
        .collect()
}

/// `count` places in one ball small enough that the spheres overlap, each a few radii from many,
/// from a fixed generator so two machines draw the same cluster.
fn cluster(count: usize) -> Vec<Point3<f64>> {
    let reach = RADIUS_MM * (count as f64).cbrt() * 0.9;
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    };
    let mut out = Vec::with_capacity(count);
    while out.len() < count {
        let p = Point3::new(next(), next(), next());
        if p.coords.norm() <= 1.0 {
            out.push(Point3::from(p.coords * reach));
        }
    }
    out
}

fn bounds_of(places: &[Point3<f64>]) -> (Point3<f64>, Point3<f64>) {
    let r = nalgebra::Vector3::repeat(RADIUS_MM);
    let lo = places.iter().fold(Point3::new(f64::MAX, f64::MAX, f64::MAX), |lo, p| lo.inf(&(p - r)));
    let hi = places.iter().fold(Point3::new(f64::MIN, f64::MIN, f64::MIN), |hi, p| hi.sup(&(p + r)));
    (lo, hi)
}

/// Two counts whose product is `count`, as near square as they come.
fn rows_and_columns(count: usize) -> (usize, usize) {
    let mut a = (count as f64).sqrt().floor() as usize;
    while a > 1 && !count.is_multiple_of(a) {
        a -= 1;
    }
    (count / a.max(1), a.max(1))
}

/// What a program's bindings are handed: each curve walked or baked as the application's traced
/// view does it, and each imported mesh baked from its own triangles.
fn bindings(
    doc: &Document,
    graph: &Graph,
    program: &fieldform_gpu::ShaderProgram,
) -> (Vec<Arc<fieldform_gpu::BakedField>>, Vec<(Vec<Point3<f64>>, Option<fieldform_field::BakedProfile>)>) {
    let bakes = program
        .baked
        .iter()
        .map(|leaf| match leaf {
            fieldform_gpu::BakedLeaf::Mesh(id) => {
                let data = &doc.meshes[id];
                let positions: Vec<Point3<f64>> = data.positions.iter().map(|p| Point3::new(p[0], p[1], p[2])).collect();
                let lo = positions.iter().fold(Point3::new(f64::MAX, f64::MAX, f64::MAX), |lo, p| lo.inf(p));
                let hi = positions.iter().fold(Point3::new(f64::MIN, f64::MIN, f64::MIN), |hi, p| hi.sup(p));
                // A twentieth wider than the mesh, as a bake's box is.
                let pad = (hi - lo) * 0.05;
                let cell = (hi - lo).max() * 1.1 / MESH_BAKE_CELLS as f64;
                let field = fieldform_field::MeshField::from_mesh(positions, data.triangles.clone()).expect("the mesh is closed");
                Arc::new(fieldform_gpu::BakedField::new(&field, (lo - pad, hi + pad), MESH_BAKE_CELLS, cell * 3.0))
            }
            other => panic!("this table bakes meshes, not {other:?}"),
        })
        .collect();
    let floor = match fieldform_field::part_extent(doc, graph) {
        fieldform_field::Extent::Bounded { lo, hi } => ((hi - lo).norm() * 1e-5).max(1e-4),
        _ => 1e-4,
    };
    let curves = program
        .curves
        .iter()
        .map(|use_of| match *use_of {
            fieldform_gpu::CurveUse::Spine(id) => (doc.curves[&id].tessellate_to_angle(SPINE_DEGREES, floor), None),
            fieldform_gpu::CurveUse::Corners(id) => {
                let curve = &doc.curves[&id];
                (fieldform_field::corner_polyline(curve, &curve.tessellate_to_angle(SPINE_DEGREES, floor)), None)
            }
            // Flattened into its block's own frame with its narrow band baked, which is what the
            // application uploads: the polyline alone would be the walk the bake replaces.
            fieldform_gpu::CurveUse::Profile(node) => {
                let Some(Node::Extrude { outline, sweep, .. }) = graph.node(node) else {
                    unreachable!("every profile here belongs to an extrude");
                };
                let world = fieldform_field::profile_loop_turning(
                    doc,
                    outline.curve().expect("a block that names its curve"),
                    SPINE_DEGREES,
                    sweep.source(),
                )
                .expect("a closed loop")
                .points;
                let (origin, normal) = fieldform_field::plane_of(&world).expect("planar");
                let rotation = fieldform_field::rotation_from_z(normal);
                let into = move |p: Point3<f64>| Point3::from(rotation.inverse_transform_vector(&(p.coords - origin.coords)));
                let built = fieldform_field::Profile::in_plane(&world, into, TOLERANCE_MM).expect("planar");
                let points: Vec<Point3<f64>> = built.points().iter().map(|p| Point3::new(p.x, p.y, 0.0)).collect();
                let reads = fieldform_field::profile_reads_out_to(doc, graph, node);
                let (lo, hi) = built.bounds();
                let bake = fieldform_field::bake_cells((hi - lo).max(), TOLERANCE_MM, reads)
                    .map(|cells| built.baked(cells, reads))
                    .and_then(|p| p.bake().cloned());
                (points, bake)
            }
            other => panic!("this table walks spines and profiles, not {other:?}"),
        })
        .collect();
    (bakes, curves)
}

/// The scene: its document, its graph and the box it lies in.
fn scene(arrangement: &str, count: usize) -> (Document, Graph, (Point3<f64>, Point3<f64>)) {
    let (doc, graph, bounds) = match arrangement {
        "pipes" | "extrudes" | "meshes" => leaves(arrangement, count),
        _ => {
            let (graph, bounds) = primitives(arrangement, count);
            (Document::new(), graph, bounds)
        }
    };
    (doc, graph, bounds)
}

/// A body a place that is not a plain primitive, each within a sphere's reach of its place so
/// the rows sit in the box a row of spheres does: a bent pipe, a rectangle extruded, or an
/// octahedron brought in as a mesh.
fn leaves(arrangement: &str, count: usize) -> (Document, Graph, (Point3<f64>, Point3<f64>)) {
    let mut doc = Document::new();
    let mut graph = Graph::empty();
    let places = grid(count);
    for at in &places {
        let p = |x: f64, y: f64, z: f64| Point3::new(at.x + x, at.y + y, at.z + z);
        match arrangement {
            "pipes" => {
                let id = CurveId::new();
                doc.curves.insert(
                    id,
                    Curve::polyline(id, "spine", vec![p(-7.0, -3.0, -2.0), p(-2.0, 3.0, 1.0), p(3.0, -2.0, 3.0), p(7.0, 3.0, -1.0)], false)
                        .expect("a bent line"),
                );
                graph.add(Node::Pipe { curve: id.into(), radius: lit(2.5) });
            }
            "extrudes" => {
                let id = CurveId::new();
                doc.curves.insert(
                    id,
                    Curve::polyline(id, "outline", vec![p(-7.0, -4.0, -4.0), p(7.0, -4.0, -4.0), p(7.0, 4.0, -4.0), p(-7.0, 4.0, -4.0)], true)
                        .expect("a rectangle"),
                );
                graph.add(Node::Extrude {
                    rims: Default::default(),
                    outline: fieldform_scene::Outline::closed(id),
                    sweep: fieldform_scene::Sweep::Normal,
                    height: lit(8.0),
                    start: lit(0.0),
                    sides: fieldform_scene::Sides::One,
                    draft: lit(0.0),
                    corners: Default::default(),
                });
            }
            _ => {
                let r = RADIUS_MM * 0.9;
                let c = [at.x, at.y, at.z];
                let v = |x: f64, y: f64, z: f64| [c[0] + x * r, c[1] + y * r, c[2] + z * r];
                let id = doc.add_mesh(fieldform_scene::MeshData {
                    name: "octahedron".into(),
                    positions: vec![v(1.0, 0.0, 0.0), v(-1.0, 0.0, 0.0), v(0.0, 1.0, 0.0), v(0.0, -1.0, 0.0), v(0.0, 0.0, 1.0), v(0.0, 0.0, -1.0)],
                    triangles: vec![[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]],
                    tolerance_mm: None,
                    open_edges: 0,
                    source: None,
                    edges: Vec::new(),
                });
                graph.add(Node::Mesh(id));
            }
        }
    }
    (doc, graph, bounds_of(&places))
}

/// The four arrangements of plain spheres: the graph and the box it lies in.
fn primitives(arrangement: &str, count: usize) -> (Graph, (Point3<f64>, Point3<f64>)) {
    let mut graph = Graph::empty();
    match arrangement {
        "spread" | "cluster" => {
            let places = if arrangement == "spread" { grid(count) } else { cluster(count) };
            for p in &places {
                sphere(&mut graph, *p);
            }
            (graph, bounds_of(&places))
        }
        "lattice" => {
            // Three spheres filled with a gyroid sheet among the plain ones: a few dear bodies
            // among many cheap ones.
            let places = grid(count);
            for (i, p) in places.iter().enumerate() {
                let ball = sphere(&mut graph, *p);
                if i < 3 {
                    let gyroid = graph.add(Node::Lattice {
                        cell: LatticeCell::Gyroid,
                        frame: Frame::At { origin: [lit(p.x), lit(p.y), lit(p.z)], axis: [lit(0.0), lit(0.0), lit(1.0)] },
                        map: CellMap::Rectangular { cell: lit(6.0) },
                        phase: LatticePhase::Sheet { thickness: lit(0.8), offset: lit(0.0) },
                    });
                    graph.add(Node::Boolean { op: BooleanOp::Intersection, inputs: vec![ball.into(), gyroid.into()] });
                }
            }
            (graph, bounds_of(&places))
        }
        "pattern" => {
            // One body: a sphere repeated in rows and columns, the same pitch apart.
            let (a, b) = rows_and_columns(count);
            let one = sphere(&mut graph, Point3::origin());
            graph.add(Node::Pattern {
                options: PatternOptions {
                    second: (b > 1).then(|| PatternSecond { step: [lit(0.0), lit(PITCH_MM), lit(0.0)], count: lit(b as f64) }),
                    ..Default::default()
                },
                input: one.into(),
                count: lit(a as f64),
                kind: PatternKind::Linear { step: [lit(PITCH_MM), lit(0.0), lit(0.0)] },
                join: true,
                fillet: Fillet { radius: lit(0.0), continuity: Continuity::G1, second: None },
            });
            let places: Vec<Point3<f64>> =
                (0..a).flat_map(|i| (0..b).map(move |j| Point3::new(i as f64 * PITCH_MM, j as f64 * PITCH_MM, 0.0))).collect();
            (graph, bounds_of(&places))
        }
        other => panic!("no arrangement named {other}: spread, cluster, lattice, pattern, pipes, extrudes or meshes"),
    }
}

/// The least of `runs` frames, each waited on, in milliseconds.
fn least_frame(runs: usize, mut frame: impl FnMut()) -> f64 {
    (0..runs)
        .map(|_| {
            let t = Instant::now();
            frame();
            t.elapsed().as_secs_f64() * 1e3
        })
        .fold(f64::INFINITY, f64::min)
}

/// wgpu's allocator report, total and reserved, or `None` where the backend gives none.
///
/// **After the device is polled**, because wgpu frees what was dropped only when the device is
/// next maintained: read without it, a renderer dropped a moment ago is still counted, and every
/// row read as a leak of the one before it.
fn allocator(device: &wgpu::Device) -> Option<(u64, u64)> {
    device.poll(wgpu::PollType::wait_indefinitely()).expect("the GPU finishes");
    device.generate_allocator_report().map(|r| (r.total_allocated_bytes, r.total_reserved_bytes))
}

fn or_dash<T>(v: Option<T>, f: impl Fn(T) -> String) -> String {
    v.map_or("-".to_string(), f)
}

fn bytes(b: u64) -> String {
    if b >= 1 << 20 {
        format!("{:.1} MiB", mib(b))
    } else if b >= 1 << 10 {
        format!("{:.1} KiB", b as f64 / 1024.0)
    } else {
        format!("{b} B")
    }
}

fn main() {
    let counts: Vec<usize> = std::env::var("FIELDFORM_CROWDED_COUNTS")
        .ok()
        .map(|v| v.split(',').filter_map(|n| n.trim().parse().ok()).collect())
        .unwrap_or_else(|| vec![1, 10, 50, 100, 250, 500]);
    let arrangements: Vec<String> = std::env::var("FIELDFORM_CROWDED_ARRANGEMENTS")
        .ok()
        .map(|v| v.split(',').map(|s| s.trim().to_string()).collect())
        .unwrap_or_else(|| ["spread", "cluster", "lattice", "pattern"].map(String::from).to_vec());
    let out_dir = std::env::var_os("FIELDFORM_CROWDED_OUT").map(std::path::PathBuf::from).unwrap_or_else(|| ".".into());
    let flag_bytes = std::env::var("FIELDFORM_CROWDED_FLAG_MIB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(1024) * 1024 * 1024;
    let sampling = std::env::var_os("FIELDFORM_CROWDED_TIMELINE").is_some();
    // A salt new to every row of every run: a cluster and a spread of one count generate the same
    // text, every number being a parameter, and the second would be answered from the first's
    // compile -- which is what the first draft of this table measured for every cluster row.
    let run_salt = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64 % 1_000_000)
        .unwrap_or(1)
        .max(1);

    let mut timeline = Timeline::start(sampling);
    let maps = EnvironmentMaps::bake(&Studio::default(), BakeSettings::default());

    // The device, made once from the smallest scene, so every row's compile is its pipeline's
    // alone and not the adapter's start-up.
    let (first_doc, first_graph, first_bounds) = scene("spread", 1);
    let first = generate(&first_doc, &first_graph).expect("a sphere generates");
    let base = match pollster::block_on(Renderer::new(&first, &[], &[], &[], 32, 1.0)) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("no GPU available ({e}); nothing else here can run without one.");
            return;
        }
    };
    let (device, queue) = (base.device().clone(), base.queue().clone());
    let mut shading = ShadingResources::new(&device, &queue, &maps).expect("the lighting pipeline builds");
    // The adapter the renderer asks for, asked the same way, so the table says which card.
    let adapter = pollster::block_on(wgpu::Instance::default().request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .map(|a| {
        let i = a.get_info();
        format!("{} ({:?}, driver {} {})", i.name, i.backend, i.driver, i.driver_info)
    })
    .unwrap_or_else(|_| "an adapter that would not say".to_string());

    // The targets at both sizes the rows keep, allocated before the first row's reading so that
    // a row's growth on the card is its renderer's alone.
    for (w, h) in [DRAFT, STILL] {
        let camera = Camera::framing(first_bounds, w as f64 / h as f64);
        let look = Look::studio(Material::default(), camera.forward, camera.right, camera.up);
        base.present(&mut shading, &camera, w, h, 512, &look, 0).expect("the warm-up presents");
        device.poll(wgpu::PollType::wait_indefinitely()).expect("the GPU finishes");
        let _ = shading.costs();
    }
    let fixed = allocator(&device);
    let (ws0, private0) = process_memory::now();
    println!("adapter: {adapter}");
    println!(
        "os: {}; process at the start {:.0} MiB working set, {:.0} MiB private; wgpu before any row (device, the lighting pass, the targets at {}x{} and {}x{}): {}",
        std::env::consts::OS,
        mib(ws0),
        mib(private0),
        DRAFT.0,
        DRAFT.1,
        STILL.0,
        STILL.1,
        or_dash(fixed, |(t, r)| format!("{:.1} MiB allocated, {:.1} reserved", mib(t), mib(r))),
    );
    println!(
        "steps a pixel: {}{}\n",
        if cfg!(feature = "march-stats") { "the march-stats capture" } else { "not built (add --features march-stats)" },
        if sampling { "; the memory timeline is sampling, so read this run for memory and not milliseconds" } else { "" },
    );

    let mut table = String::from(concat!(
        "| arrangement | bodies | generate ms | chars | compile ms, salted | again, cached | still entry ms | ",
        "draft 720 ms | draft 240 ms | still 1080 ms (bands) | steps/px | upload ms | ",
        "cage atlas | profile atlas | params | targets 720 / 1080 | wgpu after still: total / reserved | after drop | ",
        "process MiB after compile / frames (private) | flags |\n",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n",
    ));
    print!("{table}");

    for (a_index, arrangement) in arrangements.iter().enumerate() {
        for (c_index, &count) in counts.iter().enumerate() {
            let label = format!("{arrangement} {count}");
            let (doc, graph, bounds) = scene(arrangement, count);
            let before_row = allocator(&device);

            let (mut program, gen_ms) = timeline.phase(format!("{label}: generate"), || {
                let t = Instant::now();
                let program = generate(&doc, &graph).expect("the scene generates");
                (program, t.elapsed().as_secs_f64() * 1e3)
            });
            let chars = program.source.len();
            // An addition the optimiser cannot fold, too small for any reading to notice.
            //
            // **A whole number under 2^24, so that it is the number the shader holds.** The salt
            // was the run's, a thousand times over, plus the count: nine digits, of which a
            // 32-bit float keeps seven, so two rows four bodies apart held one constant. That
            // went unseen while a row's text changed with its count; with a run of bodies walked
            // the text does not, and a row of eight came back from the driver's cache in 72 ms
            // on the strength of the row of four before it.
            let salt = (run_salt % 2048) * 8192 + a_index as u64 * 256 + c_index as u64 + 1;
            let salted = format!("    let d = field(p) + {:.1}e-30;", salt as f64);
            assert_eq!(program.source.matches("    let d = field(p);").count(), 1, "the march reads the field once");
            program.source = program.source.replace("    let d = field(p);", &salted);
            let (bakes, curves) = bindings(&doc, &graph, &program);

            let (renderer, compile_ms) = timeline.phase(format!("{label}: compile, salted"), || {
                let t = Instant::now();
                let r = Renderer::with_device(device.clone(), queue.clone(), &program, &bakes, &curves, &[]).expect("the renderer builds");
                (r, t.elapsed().as_secs_f64() * 1e3)
            });
            let cached_ms = timeline.phase(format!("{label}: compile, cached"), || {
                let t = Instant::now();
                let again = Renderer::with_device(device.clone(), queue.clone(), &program, &bakes, &curves, &[]).expect("the renderer builds again");
                let ms = t.elapsed().as_secs_f64() * 1e3;
                drop(again);
                ms
            });
            let (module_ms, occlude_ms) =
                timeline.phase(format!("{label}: still entry"), || renderer.time_occlude_pipeline(&|s| s.to_string()));
            let after_compile = process_memory::now();

            let values: Vec<f32> = program.params.iter().map(|p| if let ParamRef::Literal(v) = p { *v as f32 } else { 0.0 }).collect();
            renderer.set_params(&values);
            let multiplier = fieldform_field::step_multiplier(&doc, &graph);
            let budget = ((STEP_BUDGET * multiplier * STEP_HEADROOM).ceil() as u32).clamp(STEP_BUDGET as u32, MAX_STEP_BUDGET);
            let value_scale = fieldform_field::value_scale_with(&doc, &graph, &[]);

            let draft = |(w, h): (u32, u32), shading: &mut ShadingResources| {
                let mut camera = Camera::framing(bounds, w as f64 / h as f64);
                camera.value_scale = value_scale;
                let look = Look::studio(Material::default(), camera.forward, camera.right, camera.up);
                // One unwaited first frame, as the viewport's first draft after a compile.
                renderer.present(shading, &camera, w, h, budget, &look, 0).expect("the draft presents");
                device.poll(wgpu::PollType::wait_indefinitely()).expect("the GPU finishes");
                let _ = shading.costs();
                let ms = least_frame(5, || {
                    renderer.present(shading, &camera, w, h, budget, &look, 0).expect("the draft presents");
                    device.poll(wgpu::PollType::wait_indefinitely()).expect("the GPU finishes");
                });
                let _ = shading.costs();
                ms
            };
            // **The card is brought up to speed first.** A row's compile is seconds of the
            // processor's time with the card idle, and its clocks come down in that time and
            // answer only to a full queue: the floor's frames, light as they are, were then read
            // off a card half asleep, and a 240-pixel frame of meshes read dearer than its own
            // 720 (31 ms against 13). A third of a second of the 720 frame, as the application's
            // own warm-up march is, and discarded.
            timeline.phase(format!("{label}: warm"), || {
                let (w, h) = DRAFT;
                let mut camera = Camera::framing(bounds, w as f64 / h as f64);
                camera.value_scale = value_scale;
                let look = Look::studio(Material::default(), camera.forward, camera.right, camera.up);
                let began = Instant::now();
                while began.elapsed().as_secs_f64() < WARM_SECONDS {
                    renderer.present(&mut shading, &camera, w, h, budget, &look, 0).expect("the warm-up presents");
                    device.poll(wgpu::PollType::wait_indefinitely()).expect("the GPU finishes");
                    let _ = shading.costs();
                }
            });
            // The floor first, so the two sets the targets keep are 720 and 1080 when the row ends.
            let draft_240 = timeline.phase(format!("{label}: draft 240"), || draft(FLOOR, &mut shading));
            let draft_720 = timeline.phase(format!("{label}: draft 720"), || draft(DRAFT, &mut shading));

            // The still's first frame, in bands as the application sizes them.
            let (still_ms, bands) = timeline.phase(format!("{label}: still 1080"), || {
                let (w, h) = STILL;
                let mut camera = Camera::framing(bounds, w as f64 / h as f64);
                camera.value_scale = value_scale;
                camera.exact_finish = true;
                camera.jitter = [0.25, -0.25];
                let look = Look::studio(Material::default(), camera.forward, camera.right, camera.up);
                camera.occlusion = Some(Occlusion::for_scene(look.lights[0].direction, (bounds.1 - bounds.0).norm() * 0.5));
                let from_draft = draft_720 / f64::from(DRAFT.0 * DRAFT.1) * f64::from(w) * DRAFT_TO_STILL;
                let floor = MIN_BAND_PIXELS.div_ceil(w).clamp(1, h);
                let (mut dearest, mut last) = (None::<f64>, None::<u32>);
                let (mut row, mut total, mut bands) = (0u32, 0.0f64, 0u32);
                while row < h {
                    let rows = match (dearest.map(|d| d.max(from_draft)), last) {
                        (Some(per_row), Some(last)) => ((BAND_BUDGET_MS / per_row.max(1e-6)) as u32).min((f64::from(last) * BAND_GROWTH) as u32),
                        _ => floor,
                    }
                    .clamp(floor, h)
                    .next_multiple_of(TILE_ROWS)
                    .min(h);
                    let end = (row + rows).min(h);
                    let t = Instant::now();
                    renderer.present_rows(&mut shading, &camera, w, h, budget, &look, 0, row..end).expect("the band presents");
                    device.poll(wgpu::PollType::wait_indefinitely()).expect("the GPU finishes");
                    let ms = t.elapsed().as_secs_f64() * 1e3;
                    let _ = shading.costs();
                    total += ms;
                    bands += 1;
                    dearest = Some(dearest.map_or(ms / f64::from(end - row), |d| d.max(ms / f64::from(end - row))));
                    last = Some(end - row);
                    row = end;
                }
                (total, bands)
            });

            #[cfg(feature = "march-stats")]
            let steps = timeline.phase(format!("{label}: steps"), || {
                let mut camera = Camera::framing(bounds, f64::from(DRAFT.0) / f64::from(DRAFT.1));
                camera.value_scale = value_scale;
                renderer
                    .march_stats(&camera, DRAFT.0, DRAFT.1, budget)
                    .ok()
                    .map(|c| c.steps.iter().map(|s| f64::from(*s)).sum::<f64>() / c.steps.len().max(1) as f64)
            });
            #[cfg(not(feature = "march-stats"))]
            let steps: Option<f64> = None;

            let upload_ms = timeline.phase(format!("{label}: upload"), || {
                let mut moved = values.clone();
                if let Some(v) = moved.iter_mut().find(|v| (**v - RADIUS_MM as f32).abs() < 1e-6) {
                    *v *= 1.01;
                }
                let t = Instant::now();
                renderer.set_params(&moved);
                queue.submit([]);
                device.poll(wgpu::PollType::wait_indefinitely()).expect("the GPU finishes");
                let ms = t.elapsed().as_secs_f64() * 1e3;
                renderer.set_params(&values);
                ms
            });

            // **Read, not timed, and after every timed sample of the row.**
            let after_frames = process_memory::now();
            let own = renderer.bytes();
            let targets = shading.target_bytes();
            let at = |(w, h): (u32, u32)| targets.iter().find(|t| t.0 == w && t.1 == h).map(|t| t.2);
            let after_still = allocator(&device);
            drop(renderer);
            // **The lighting pass keeps its bindings to the last renderer that presented**, and
            // with them that renderer's buffers, until another one presents. So the base renderer
            // presents once, untimed, as it did last before the first row -- and the reading is
            // of what the row left behind, not of what the lighting pass was still holding.
            {
                let camera = Camera::framing(first_bounds, f64::from(STILL.0) / f64::from(STILL.1));
                let look = Look::studio(Material::default(), camera.forward, camera.right, camera.up);
                base.present(&mut shading, &camera, STILL.0, STILL.1, 512, &look, 0).expect("the base presents");
                let _ = shading.costs();
            }
            let after_drop = allocator(&device);

            let mut flags = Vec::new();
            if compile_ms > COMPILE_BUDGET_MS {
                flags.push("compile over 2 s".to_string());
            } else if compile_ms + module_ms + occlude_ms > COMPILE_BUDGET_MS {
                flags.push("compile over 2 s with the still's entry".to_string());
            }
            if draft_720 > DRAFT_BUDGET_MS {
                flags.push("draft over 50 ms at 720".to_string());
            }
            if draft_240 > DRAFT_BUDGET_MS {
                flags.push("draft over 50 ms at the floor".to_string());
            }
            if let (Some((before, _)), Some((after, _))) = (before_row, after_still) {
                // The row's growth against what the table names of it: its renderer's buffers
                // and atlas. The targets were there before the row.
                let named = own.cage_atlas + own.profile_atlas + own.params + own.other;
                let grown = after.saturating_sub(before);
                if (grown as f64 - named as f64).abs() > 0.1 * (named.max(grown) as f64) {
                    flags.push(format!("grew {} where it names {}", bytes(grown), bytes(named)));
                }
            }
            if after_still.is_some_and(|(t, _)| t > flag_bytes) {
                flags.push(format!("over {:.0} MiB", mib(flag_bytes)));
            }
            let returned = match (before_row, after_drop) {
                // Within the instrument's resolution: a frame's small buffers come and go by a few
                // hundred bytes either way (+768, -1072, -256 on three rows here), and the least a
                // row allocates of its own is its tables' 7.5 MiB.
                (Some((b, _)), Some((a, _))) if a.abs_diff(b) <= RESOLUTION_BYTES => {
                    if a == b { "back".to_string() } else { format!("back ({:+} B)", a as i64 - b as i64) }
                }
                (Some((b, _)), Some((a, _))) => {
                    // A leak goes to the soak test, not into this table's notes.
                    eprintln!("{label}: the allocator reads {a} bytes after the renderer is dropped against {b} before the row ({:+}) -- a leak for soak.rs", a as i64 - b as i64);
                    flags.push("does not come back: soak.rs".to_string());
                    format!("{} (before {})", bytes(a), bytes(b))
                }
                _ => "-".to_string(),
            };

            let line = format!(
                "| {arrangement} | {count} | {gen_ms:.1} | {chars} | {compile_ms:.0} | {cached_ms:.0} | {:.0} | {draft_720:.1} | {draft_240:.1} | {still_ms:.0} ({bands}) | {} | {upload_ms:.2} | {} | {} | {} | {} / {} | {} | {returned} | {:.0} / {:.0} ({:.0}) | {} |\n",
                module_ms + occlude_ms,
                or_dash(steps, |s| format!("{s:.1}")),
                bytes(own.cage_atlas),
                bytes(own.profile_atlas),
                bytes(own.params),
                or_dash(at(DRAFT), bytes),
                or_dash(at(STILL), bytes),
                or_dash(after_still, |(t, r)| format!("{} / {}", bytes(t), bytes(r))),
                mib(after_compile.0),
                mib(after_frames.0),
                mib(after_frames.1),
                if flags.is_empty() { "-".to_string() } else { flags.join("; ") },
            );
            print!("{line}");
            table.push_str(&line);
        }
    }

    let heading = format!(
        "adapter: {adapter}\n\nwgpu before any row: {}\n\n",
        or_dash(fixed, |(t, r)| format!("{:.1} MiB allocated, {:.1} reserved", mib(t), mib(r)))
    );
    // Named after the example, and built so: a bare `.md` name in the source reads as a pointer
    // at a document, which this is not -- it is the table the run writes.
    let md = out_dir.join(format!("{}-table.md", env!("CARGO_CRATE_NAME")));
    match std::fs::write(&md, format!("{heading}{table}")) {
        Ok(()) => println!("\nthe table: {}", md.display()),
        Err(e) => eprintln!("the table could not be written to {}: {e}", md.display()),
    }
    timeline.finish(&out_dir);
}

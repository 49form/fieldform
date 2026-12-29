// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! What a saved document costs the kernel on the CPU: its compile, one reading of its field, and
//! a tessellation of it stage by stage -- the CPU half of the stress suite in `benchmarks/stress`.
//!
//! The cost probes beside this one each answer one question about one scene built for it. This
//! asks the same few questions of *every* document it is handed, so that a document found slow
//! can be put beside the others and the column it is slow in read off: a compile that takes
//! seconds, a reading that takes microseconds, a mesher that spends its time outside the field.
//! The GPU half is `fieldform-gpu`'s `document_cost`, run over the same files by
//! `benchmarks/stress/run.py`, which joins the two into one table and holds it to a baseline.
//!
//! Run with:
//! `cargo run --release -p fieldform-io --example stress_cost -- [options] <file or folder>...`
//!
//! - `--detail coarse|normal|full|none` -- the Tessellate preset that is timed (`coarse`), or
//!   `none` to leave tessellation out.
//! - `--max-leaves <n>` -- a tessellation whose estimate is more surface leaves than this is
//!   reported by its estimate and not run (2 000 000).
//! - `--json <path>` -- one JSON object a document, a line each, for `run.py`.
//!
//! Every column is the least of the runs it names, on a machine doing nothing else; read a row
//! against the rows of its own run.
//!
//! **Every document is read before any is tessellated.** A reading is timed on one thread and a
//! tessellation runs on all of them, and a processor that has just had every core busy runs one
//! thread slower for a while after: read straight after the last document's tessellation, the
//! same field read in twice the time (a loft at 1 170 ns and at 2 330), and which documents
//! were "slower" was which had followed a long tessellation. So the readings are a pass of
//! their own, and the table is printed as the second pass tessellates.
//!
//! **What the columns are.**
//!
//! - *compile*: `GraphField::compile_graph` at a quarter of a millimetre, which is what picking,
//!   measuring and the viewport's own checks compile at -- cold, and then again with the leaves
//!   of the first kept (`LeafCache`), which is what an edit that moves no leaf costs.
//! - *reading*: one `distance` at a point drawn evenly from the part's box, on one thread, and
//!   one drawn within a hundredth of the box's diagonal of the surface, which is where a mesher
//!   and a bake do nearly all of their reading. *normal* and *interval* likewise, the interval
//!   over a box a thirty-second of the part across.
//! - *tessellate*: the default Tessellate block -- shape improved, not reduced -- as its stages:
//!   the compile for output, the tree and its contour, the weld, relaxation and the flips.
//!
//! **And two fingerprints, which are not costs.** `values` is a hash of the field's readings at
//! two thousand fixed points and `mesh` one of the tessellation's vertices and triangles, both
//! to the bit. A change to the kernel that is meant to cost less and answer the same leaves both
//! where they were, so `run.py` can say of every document whether its answer moved as well as
//! whether its time did. They are the same from run to run on one machine and one toolchain;
//! another machine's sines and powers may round differently and give others.

use std::time::Instant;

use fieldform_field::{
    improve_shape, mesh_field_adaptive, relax, weld, Cancel, GraphField, LeafCache, ScalarField,
};
use fieldform_scene::{Document, Graph, MeshDetail};
use nalgebra::{Point3, Vector3};

/// The tolerance the application's own CPU compile runs at for a part on screen.
const DISPLAY_TOLERANCE_MM: f64 = 0.25;
/// How long one column's readings may take; the count is cut to fit.
const READING_BUDGET_S: f64 = 0.6;

fn ms(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1e3
}

/// FNV-1a over 64-bit words: a fingerprint of numbers to the bit, not a measure of anything.
struct Fingerprint(u64);

impl Fingerprint {
    fn new() -> Self {
        Self(0xCBF2_9CE4_8422_2325)
    }

    fn word(&mut self, word: u64) {
        for byte in word.to_le_bytes() {
            self.0 = (self.0 ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01B3);
        }
    }

    fn hex(&self) -> String {
        format!("{:016x}", self.0)
    }
}

/// A small generator of its own, so the points are the same on every machine and every run.
struct Draws(u64);

impl Draws {
    fn next(&mut self) -> f64 {
        // xorshift64*, which is plenty for scattering probe points.
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn point(&mut self, lo: Point3<f64>, hi: Point3<f64>) -> Point3<f64> {
        Point3::new(
            lo.x + (hi.x - lo.x) * self.next(),
            lo.y + (hi.y - lo.y) * self.next(),
            lo.z + (hi.z - lo.z) * self.next(),
        )
    }
}

/// How many threads time a column at once; the least of them is the column.
const TIMERS: usize = 4;

/// Nanoseconds a call of `read` on one thread, over as many of `points` as fit the budget: the
/// least of three passes, on the least disturbed of [`TIMERS`] threads timing it side by side.
///
/// **Several threads for a one-thread number, because one thread's is a lottery.** Whatever
/// else the machine is doing lands on some core, and a timing thread that shares a core with it
/// -- or with its hyperthread -- reads the same field in twice the time: the same document read
/// at 3 400 ns and at 7 100 ns in two runs of one build, and at 18 and 35 microseconds in two
/// runs of another. Three passes on one thread do not help, since all three are on that core. A
/// few threads at once are on a few cores, the work is the same work on each, and the least of
/// them is what the reading costs when nothing is in its way, which is the number wanted.
fn ns_each(points: &[Point3<f64>], read: impl Fn(Point3<f64>) -> f64 + Sync) -> Option<f64> {
    if points.is_empty() {
        return None;
    }
    let one = || {
        // A first few to size the run, so a field that takes a millisecond a reading is not
        // asked twenty thousand times.
        let probe = points.len().min(64);
        let started = Instant::now();
        let mut sink = 0.0;
        for p in &points[..probe] {
            sink += read(*p);
        }
        let each = started.elapsed().as_secs_f64() / probe as f64;
        let count = ((READING_BUDGET_S / 3.0 / each.max(1e-9)) as usize).clamp(probe, points.len());
        let mut least = f64::INFINITY;
        for _ in 0..3 {
            let started = Instant::now();
            for p in &points[..count] {
                sink += read(*p);
            }
            least = least.min(started.elapsed().as_secs_f64() / count as f64);
        }
        std::hint::black_box(sink);
        least
    };
    let least = std::thread::scope(|scope| {
        let timers: Vec<_> = (0..TIMERS).map(|_| scope.spawn(one)).collect();
        timers.into_iter().map(|t| t.join().expect("a reading does not panic")).fold(f64::INFINITY, f64::min)
    });
    Some(least * 1e9)
}

/// The part's box as the application frames it: every bounded body's, or a 200 mm cube about the
/// origin where none is bounded.
fn bounds_of(doc: &Document, graph: &Graph) -> ((Point3<f64>, Point3<f64>), bool) {
    let boxes: Vec<(Point3<f64>, Point3<f64>)> = graph
        .roots()
        .into_iter()
        .filter_map(|root| fieldform_field::graph_extent(doc, graph, root).as_box())
        .collect();
    let whole = boxes.len() == graph.roots().len() && !boxes.is_empty();
    let framed = boxes
        .iter()
        .copied()
        .reduce(|a, b| (a.0.inf(&b.0), a.1.sup(&b.1)))
        .unwrap_or((Point3::new(-100.0, -100.0, -100.0), Point3::new(100.0, 100.0, 100.0)));
    (framed, whole)
}

/// One document's row, as numbers; `None` is a column that could not be taken.
#[derive(Default)]
struct Row {
    name: String,
    nodes: usize,
    bodies: usize,
    ops: usize,
    open_ms: f64,
    compile_ms: Option<f64>,
    recompile_ms: Option<f64>,
    reading_ns: Option<f64>,
    near_ns: Option<f64>,
    normal_ns: Option<f64>,
    interval_ns: Option<f64>,
    output_compile_ms: Option<f64>,
    leaves: Option<f64>,
    tree_ms: Option<f64>,
    weld_ms: Option<f64>,
    relax_ms: Option<f64>,
    flip_ms: Option<f64>,
    triangles: Option<usize>,
    /// The field's readings at fixed points, and the tessellation, each as a fingerprint.
    values: Option<String>,
    mesh: Option<String>,
    note: String,
}

impl Row {
    fn tessellate_ms(&self) -> Option<f64> {
        Some(self.output_compile_ms? + self.tree_ms? + self.weld_ms? + self.relax_ms? + self.flip_ms?)
    }

    fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "name": self.name,
            "nodes": self.nodes,
            "bodies": self.bodies,
            "ops": self.ops,
            "open_ms": self.open_ms,
            "compile_ms": self.compile_ms,
            "recompile_ms": self.recompile_ms,
            "reading_ns": self.reading_ns,
            "near_ns": self.near_ns,
            "normal_ns": self.normal_ns,
            "interval_ns": self.interval_ns,
            "output_compile_ms": self.output_compile_ms,
            "leaves": self.leaves,
            "tree_ms": self.tree_ms,
            "weld_ms": self.weld_ms,
            "relax_ms": self.relax_ms,
            "flip_ms": self.flip_ms,
            "tessellate_ms": self.tessellate_ms(),
            "triangles": self.triangles,
            "values": self.values,
            "mesh": self.mesh,
            "note": self.note,
        })
    }
}

/// The document at `path` and what the application draws of it: the first part with something
/// drawn, hidden bodies left out. `Err` is the note for a row that has neither.
fn opened(path: &std::path::Path) -> Result<(Document, Graph), String> {
    let (doc, _) = fieldform_io::open(path).map_err(|e| format!("does not open: {e}"))?;
    let graph = doc
        .parts_ordered()
        .into_iter()
        .find_map(|part| {
            let (drawn, _) = fieldform_field::display_graph_with_stand_ins(&doc, &part.graph, &|_| false);
            (!drawn.roots().is_empty()).then_some(drawn)
        })
        .ok_or_else(|| "nothing is drawn".to_string())?;
    Ok((doc, graph))
}

/// The first pass over a document, on one thread: its compile and what a reading of it costs.
fn read(path: &std::path::Path) -> Row {
    let mut row = Row {
        name: path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(),
        ..Default::default()
    };
    let opening = Instant::now();
    let (doc, graph) = match opened(path) {
        Ok(opened) => opened,
        Err(note) => {
            row.note = note;
            return row;
        }
    };
    row.open_ms = ms(opening);
    row.nodes = graph.nodes().count();
    row.bodies = graph.roots().len();

    let compiling = Instant::now();
    let field = match GraphField::compile_graph(&doc, &graph, DISPLAY_TOLERANCE_MM) {
        Ok(field) => field,
        Err(e) => {
            row.note = format!("does not compile: {e}");
            return row;
        }
    };
    row.compile_ms = Some(ms(compiling));
    row.ops = field.op_count();
    // With the leaves kept: the first fills the shelf, the second is an edit that moved none.
    let mut cache = LeafCache::default();
    if GraphField::compile_cached(&doc, &graph, DISPLAY_TOLERANCE_MM, &mut cache).is_ok() {
        let again = Instant::now();
        let _ = GraphField::compile_cached(&doc, &graph, DISPLAY_TOLERANCE_MM, &mut cache);
        row.recompile_ms = Some(ms(again));
    }

    let ((lo, hi), _) = bounds_of(&doc, &graph);
    let size = hi - lo;
    let diagonal = size.norm();
    let mut draws = Draws(0x9E37_79B9_7F4A_7C15);
    let anywhere: Vec<Point3<f64>> = (0..20_000).map(|_| draws.point(lo, hi)).collect();
    row.reading_ns = ns_each(&anywhere, |p| field.distance(p));
    let mut values = Fingerprint::new();
    for p in &anywhere[..2_000] {
        values.word(field.distance(*p).to_bits());
    }
    row.values = Some(values.hex());

    // Points near the surface, found by drawing until enough are; bounded, so a part that is
    // mostly empty box does not hold the run up looking for its surface.
    let near_within = diagonal * 0.01;
    let each = row.reading_ns.unwrap_or(1e3) * 1e-9;
    let tries = ((1.0 / each.max(1e-9)) as usize).clamp(2_000, 400_000);
    let mut near: Vec<Point3<f64>> = Vec::new();
    for _ in 0..tries {
        let p = draws.point(lo, hi);
        if field.distance(p).abs() < near_within {
            near.push(p);
            if near.len() == 4_000 {
                break;
            }
        }
    }
    if near.len() >= 50 {
        row.near_ns = ns_each(&near, |p| field.distance(p));
        row.normal_ns = ns_each(&near, |p| {
            field.normal(p).map_or(0.0, |n| n.x)
        });
    }
    let cell = size / 32.0;
    row.interval_ns = ns_each(&anywhere, |p| {
        let (a, b) = field.interval(p, p + cell);
        a + b
    });
    row
}

/// The second pass over a document, on every thread: the default Tessellate block at `detail`,
/// stage by stage, into the row its readings are already in.
fn tessellate(path: &std::path::Path, row: &mut Row, detail: MeshDetail, max_leaves: f64) {
    // A row whose first pass left a note has nothing to tessellate.
    let Ok((doc, graph)) = opened(path) else { return };
    if row.compile_ms.is_none() {
        return;
    }
    let ((lo, hi), whole) = bounds_of(&doc, &graph);
    let size = hi - lo;
    if !whole {
        row.note = "reaches to infinity: not tessellated".into();
        return;
    }
    let tolerance = detail.tolerance(size.x.max(size.y).max(size.z));
    let compiling = Instant::now();
    let field = match GraphField::compile_graph_for_output(&doc, &graph, (tolerance.min_cell_mm * 0.5).max(1e-4)) {
        Ok(field) => field,
        Err(e) => {
            row.note = format!("does not compile for output: {e}");
            return;
        }
    };
    row.output_compile_ms = Some(ms(compiling));
    let Some(estimate) = fieldform_field::estimate(&field, (lo, hi), &tolerance, true, false, &Cancel::new()) else {
        return;
    };
    row.leaves = Some(estimate.leaves.expected);
    if estimate.leaves.expected > max_leaves {
        row.note = format!("about {:.1} M leaves: not tessellated", estimate.leaves.expected / 1e6);
        return;
    }
    // Grown by a finest cell, as `tessellate` grows the box it is given.
    let pad = Vector3::repeat(tolerance.min_cell_mm);
    let started = Instant::now();
    let mut mesh = mesh_field_adaptive(&field, (lo - pad, hi + pad), &tolerance);
    row.tree_ms = Some(ms(started));
    let started = Instant::now();
    weld(&mut mesh, tolerance.min_cell_mm * 1e-6);
    row.weld_ms = Some(ms(started));
    let started = Instant::now();
    relax(&mut mesh, &field, tolerance.chord_mm);
    row.relax_ms = Some(ms(started));
    let started = Instant::now();
    improve_shape(&mut mesh, &field, tolerance.chord_mm);
    row.flip_ms = Some(ms(started));
    row.triangles = Some(mesh.triangles.len());
    let mut print = Fingerprint::new();
    for p in &mesh.positions {
        for k in 0..3 {
            print.word(p[k].to_bits());
        }
    }
    for t in &mesh.triangles {
        for corner in t {
            print.word(u64::from(*corner));
        }
    }
    row.mesh = Some(print.hex());
}

fn cell(v: Option<f64>, digits: usize) -> String {
    v.map_or_else(|| "-".to_string(), |v| format!("{v:.digits$}"))
}

fn main() {
    let mut detail = Some(MeshDetail::Coarse);
    let mut max_leaves = 2.0e6;
    let mut json: Option<std::path::PathBuf> = None;
    let mut files: Vec<std::path::PathBuf> = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--detail" => {
                detail = match args.next().as_deref() {
                    Some("coarse") => Some(MeshDetail::Coarse),
                    Some("normal") => Some(MeshDetail::Normal),
                    Some("full") => Some(MeshDetail::Full),
                    Some("none") => None,
                    other => panic!("--detail takes coarse, normal, full or none, not {other:?}"),
                }
            }
            "--max-leaves" => {
                max_leaves = args.next().and_then(|v| v.parse().ok()).expect("--max-leaves takes a number")
            }
            "--json" => json = Some(args.next().expect("--json takes a path").into()),
            path => {
                let path = std::path::PathBuf::from(path);
                if path.is_dir() {
                    let mut found: Vec<_> = std::fs::read_dir(&path)
                        .expect("the folder reads")
                        .filter_map(|e| e.ok().map(|e| e.path()))
                        .filter(|p| p.extension().is_some_and(|e| e == "fform"))
                        .collect();
                    found.sort();
                    files.extend(found);
                } else {
                    files.push(path);
                }
            }
        }
    }
    if files.is_empty() {
        eprintln!("usage: stress_cost [--detail coarse|normal|full|none] [--max-leaves n] [--json path] <file or folder>...");
        std::process::exit(2);
    }

    println!(
        "{} logical cores to this process; readings on one thread, tessellation on all.",
        std::thread::available_parallelism().map_or(1, |n| n.get())
    );
    println!(
        "\n{:<34} {:>5} {:>5} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} | {:>9} {:>9} {:>8} {:>8} {:>10}  note",
        "document", "nodes", "ops", "compile", "again", "reading", "near", "normal", "interval", "tree", "relax", "flip", "all", "triangles"
    );
    println!(
        "{:<34} {:>5} {:>5} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} | {:>9} {:>9} {:>8} {:>8} {:>10}",
        "", "", "", "ms", "ms", "ns", "ns", "ns", "ns", "ms", "ms", "ms", "ms", ""
    );
    // Every document's readings before any tessellation: see the note at the top.
    let mut rows: Vec<Row> = Vec::with_capacity(files.len());
    for (i, path) in files.iter().enumerate() {
        eprint!("\rreading {} of {}  ", i + 1, files.len());
        rows.push(read(path));
    }
    eprintln!();
    // Written a document at a time, so a run that is stopped keeps the rows it reached.
    let mut written = json.as_ref().map(|path| std::fs::File::create(path).expect("the JSON path is writable"));
    for (path, mut row) in files.iter().zip(rows) {
        if let Some(detail) = detail {
            tessellate(path, &mut row, detail, max_leaves);
        }
        println!(
            "{:<34} {:>5} {:>5} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} | {:>9} {:>9} {:>8} {:>8} {:>10}  {}",
            row.name.chars().take(34).collect::<String>(),
            row.nodes,
            row.ops,
            cell(row.compile_ms, 2),
            cell(row.recompile_ms, 2),
            cell(row.reading_ns, 0),
            cell(row.near_ns, 0),
            cell(row.normal_ns, 0),
            cell(row.interval_ns, 0),
            cell(row.tree_ms, 0),
            cell(row.relax_ms, 0),
            cell(row.flip_ms, 0),
            cell(row.tessellate_ms(), 0),
            row.triangles.map_or_else(|| "-".to_string(), |t| t.to_string()),
            row.note,
        );
        if let Some(file) = &mut written {
            use std::io::Write;
            writeln!(file, "{}", row.json()).and_then(|()| file.flush()).expect("the JSON path is writable");
        }
    }
    if let Some(path) = json {
        println!("\nwrote {}", path.display());
    }
}

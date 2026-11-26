// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! Where the kernel's CPU time goes, counted rather than guessed: the tables an optimisation
//! audit rests on.
//!
//! Every table here answers "what does this stage ask of the field, and how long does it take",
//! because on the CPU nearly everything dear is a field reading and the readings are what an
//! optimisation removes. A field is wrapped so its readings are counted, each stage of a
//! tessellation is run apart through the crate's public functions, and the leaves that answer the
//! readings are timed on their own.
//!
//! Run with:
//! `cargo run --release -p fieldform-field --example kernel_audit -- <table>`
//!
//! where `<table>` is `mesh` (a tessellation stage by stage, on bodies short enough to repeat),
//! `mesh-large` (the same at the size of a Full export), `mesh-reduce` (with the reduce pass),
//! `reduce` (the reduce pass by itself: what it leaves, how far that stands from the field, how
//! thin its triangles are, and what each limit on their thinness costs), `floor` (how far a mesh
//! stands from its field as meshed, as its smallest cell is halved), `leaves` (one reading of each kind of leaf), `crossings`
//! (how many of the crossing search's readings an edge needs), `repeat` (whether the same body
//! meshes to the same mesh twice), `solve` (placing a vertex, without the field), `uniform` (the
//! uniform mesher's crossings), `pattern` (a pattern's four answers by its count), `io` (a
//! document with a large mesh, saved and opened), `export` (a tessellation whole, with each of
//! the block's two switches), or `all`.
//!
//! Read a row against the rows of its own run: a timing taken while anything else is building or
//! drawing reads high, and the control rows are there to say by how much.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use fieldform_cage::Cage;
use fieldform_field::{
    improve_shape, mesh_field_adaptive, relax, simplify, weld, CageField, GraphField, MeshTolerance,
    Normalization, ScalarField,
};
use fieldform_scene::{
    BooleanOp, CellMap, Document, Fillet, Graph, LatticeCell, LatticePhase, MeshDetail, Node,
    ParamRef, PatternKind, Place,
};
use nalgebra::{Point3, Vector3};

/// A field with its readings counted, by kind.
struct Counted<'a> {
    inner: &'a (dyn ScalarField + Sync),
    distance: AtomicU64,
    normal: AtomicU64,
    interval: AtomicU64,
    detail: AtomicU64,
}

impl<'a> Counted<'a> {
    fn new(inner: &'a (dyn ScalarField + Sync)) -> Self {
        Self {
            inner,
            distance: AtomicU64::new(0),
            normal: AtomicU64::new(0),
            interval: AtomicU64::new(0),
            detail: AtomicU64::new(0),
        }
    }

    /// The counts so far, and nought again.
    fn take(&self) -> [u64; 4] {
        [
            self.distance.swap(0, Ordering::Relaxed),
            self.normal.swap(0, Ordering::Relaxed),
            self.interval.swap(0, Ordering::Relaxed),
            self.detail.swap(0, Ordering::Relaxed),
        ]
    }
}

impl ScalarField for Counted<'_> {
    fn distance(&self, p: Point3<f64>) -> f64 {
        self.distance.fetch_add(1, Ordering::Relaxed);
        self.inner.distance(p)
    }

    fn normal(&self, p: Point3<f64>) -> Option<Vector3<f64>> {
        self.normal.fetch_add(1, Ordering::Relaxed);
        self.inner.normal(p)
    }

    fn normalization(&self) -> Normalization {
        self.inner.normalization()
    }

    fn lipschitz(&self) -> f64 {
        self.inner.lipschitz()
    }

    fn feature_size(&self) -> Option<f64> {
        self.inner.feature_size()
    }

    fn detail_within(&self, lo: Point3<f64>, hi: Point3<f64>) -> Option<f64> {
        self.detail.fetch_add(1, Ordering::Relaxed);
        self.inner.detail_within(lo, hi)
    }

    fn interval(&self, lo: Point3<f64>, hi: Point3<f64>) -> (f64, f64) {
        self.interval.fetch_add(1, Ordering::Relaxed);
        self.inner.interval(lo, hi)
    }
}

/// A gyroid wall inside a ball, in closed form: the cheapest field that still gives the mesher a
/// surface everywhere, so what is timed is the mesher and not the leaf.
struct Infill;

impl ScalarField for Infill {
    fn distance(&self, p: Point3<f64>) -> f64 {
        let k = std::f64::consts::TAU / 8.0;
        let (x, y, z) = (p.x * k, p.y * k, p.z * k);
        let g = (x.sin() * y.cos() + y.sin() * z.cos() + z.sin() * x.cos()).abs() - 0.3;
        let wall = g / (k * 1.8);
        let ball = p.coords.norm() - 20.0;
        wall.max(ball)
    }

    fn normalization(&self) -> Normalization {
        Normalization::LowerBound
    }
}

fn lit(v: f64) -> ParamRef {
    ParamRef::Literal(v)
}

/// A cube cut by a gyroid, as the graph composes it: a boolean over a primitive and a lattice.
fn capped_gyroid() -> (Document, Graph, f64) {
    let doc = Document::new();
    let mut graph = Graph::empty();
    let cube = graph.add(Node::Cuboid {
        edge: Default::default(),
        centre: Place::At([lit(0.0); 3]),
        size: [lit(100.0); 3],
        turn: fieldform_scene::no_turn(),
    });
    let lattice = graph.add(Node::Lattice {
        frame: fieldform_scene::Frame::default(),
        cell: LatticeCell::Gyroid,
        map: CellMap::Rectangular { cell: lit(20.0) },
        phase: LatticePhase::sheet(lit(2.0)),
    });
    graph.add(Node::Boolean {
        op: BooleanOp::Intersection,
        inputs: vec![cube.into(), lattice.into()],
    });
    (doc, graph, 50.0)
}

/// A plate with a row of `count` balls cut out of it: a boolean over a primitive and a pattern,
/// the copies standing clear of each other so the fold reads three of them at a point.
fn drilled_plate(count: u32) -> (Document, Graph, f64) {
    let doc = Document::new();
    let mut graph = Graph::empty();
    let length = f64::from(count) * 10.0;
    let plate = graph.add(Node::Cuboid {
        edge: Default::default(),
        centre: Place::At([lit(0.0); 3]),
        size: [lit(length), lit(20.0), lit(6.0)],
        turn: fieldform_scene::no_turn(),
    });
    let ball = graph.add(Node::Sphere {
        centre: Place::At([lit(-length * 0.5 + 5.0), lit(0.0), lit(0.0)]),
        radius: lit(3.5),
    });
    let row = graph.add(Node::Pattern {
        options: Default::default(),
        input: ball.into(),
        count: lit(f64::from(count)),
        kind: PatternKind::Linear { step: [lit(10.0), lit(0.0), lit(0.0)] },
        join: true,
        fillet: Fillet::hard(),
    });
    graph.add(Node::Boolean {
        op: BooleanOp::Difference,
        inputs: vec![plate.into(), row.into()],
    });
    (doc, graph, length * 0.5)
}

/// A row of `count` balls and nothing else: a pattern as the whole body, so every reading and
/// every normal is the pattern's own to answer. Their joins rounded by `round`, or hard at nought.
fn ball_row(count: u32, round: f64) -> (Document, Graph) {
    let doc = Document::new();
    let mut graph = Graph::empty();
    let ball = graph.add(Node::Sphere {
        centre: Place::At([lit(-f64::from(count) * 5.0 + 5.0), lit(0.0), lit(0.0)]),
        radius: lit(3.5),
    });
    graph.add(Node::Pattern {
        options: Default::default(),
        input: ball.into(),
        count: lit(f64::from(count)),
        kind: PatternKind::Linear { step: [lit(10.0), lit(0.0), lit(0.0)] },
        join: true,
        fillet: if round > 0.0 {
            Fillet { radius: lit(round), continuity: fieldform_scene::Continuity::G1, second: None }
        } else {
            Fillet::hard()
        },
    });
    (doc, graph)
}

/// A ring revolved from a closed outline of `points` points: the body a turned part is, and the
/// one whose reading walks an outline.
fn revolved_ring(points: usize) -> (Document, Graph) {
    let mut doc = Document::new();
    let mut graph = Graph::empty();
    let id = fieldform_scene::CurveId::new();
    let outline: Vec<Point3<f64>> = (0..points)
        .map(|i| {
            let a = i as f64 / points as f64 * std::f64::consts::TAU;
            // Lobed, so the outline is not one a single circle would answer for.
            let r = 8.0 + 2.0 * (5.0 * a).cos();
            Point3::new(30.0 + r * a.cos(), 0.0, r * a.sin())
        })
        .collect();
    doc.curves.insert(
        id,
        fieldform_scene::Curve::polyline(id, "Outline".to_string(), outline, true).expect("closed"),
    );
    graph.add(Node::Revolve {
        rims: Default::default(),
        outline: fieldform_scene::Outline::closed(id),
        frame: fieldform_scene::Frame::at_along(fieldform_scene::Axis::Z, [lit(0.0); 3]),
        angle: lit(360.0),
        sides: fieldform_scene::AngleSides::One,
    });
    (doc, graph)
}

/// A grid of `columns` by `rows` balls on a skewed second step, two of them left out: the fold a
/// row does not take.
fn ball_grid(columns: u32, rows: u32) -> (Document, Graph) {
    let doc = Document::new();
    let mut graph = Graph::empty();
    let ball = graph.add(Node::Sphere { centre: Place::At([lit(0.0); 3]), radius: lit(4.0) });
    graph.add(Node::Pattern {
        options: fieldform_scene::PatternOptions {
            second: Some(fieldform_scene::PatternSecond {
                step: [lit(1.5), lit(7.0), lit(0.0)],
                count: lit(f64::from(rows)),
            }),
            skip: vec![3, 11],
            ..Default::default()
        },
        input: ball.into(),
        count: lit(f64::from(columns)),
        kind: PatternKind::Linear { step: [lit(7.0), lit(0.0), lit(0.0)] },
        join: true,
        fillet: Fillet::hard(),
    });
    (doc, graph)
}

fn ms(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1e3
}

/// What one stage of a tessellation left behind: how long it took, and the mesh as one number.
struct Stage {
    name: &'static str,
    ms: f64,
    triangles: usize,
    print: u64,
}

/// A body through every stage of a tessellation, each timed, and `after` called with the mesh as
/// each one leaves it.
fn stages(
    field: &(dyn ScalarField + Sync),
    bounds: (Point3<f64>, Point3<f64>),
    tol: &MeshTolerance,
    reduce: bool,
    mut after: impl FnMut(&'static str, &fieldform_field::FieldMesh),
) -> Vec<Stage> {
    let mut out = Vec::new();
    let mut done = |name: &'static str, started: Instant, mesh: &fieldform_field::FieldMesh| {
        out.push(Stage {
            name,
            ms: ms(started),
            triangles: mesh.triangles.len(),
            print: fingerprint(mesh),
        });
        after(name, mesh);
    };

    let started = Instant::now();
    let mut mesh = mesh_field_adaptive(field, bounds, tol);
    done("tree + contour", started, &mesh);

    let started = Instant::now();
    weld(&mut mesh, tol.min_cell_mm * 1e-6);
    done("weld", started, &mesh);

    // The improve passes on the mesh as welded, which is the default export (reduce off).
    let started = Instant::now();
    relax(&mut mesh, field, tol.chord_mm);
    done("relax", started, &mesh);

    let started = Instant::now();
    improve_shape(&mut mesh, field, tol.chord_mm);
    done("flip", started, &mesh);

    // And the reduce pass, on the improved mesh: not the export's order, which reduces first, but
    // what it costs is the same question and this way one tree serves every row. Only when asked
    // for: it is off in a default export, and it is minutes on a mesh of a million triangles.
    if reduce {
        let started = Instant::now();
        simplify(&mut mesh, field, tol.chord_mm);
        done("reduce", started, &mesh);
    }
    out
}

/// How many turns relaxation needs to accept a mesh's moves, and how many vertices each holds.
///
/// Relaxation accepts its moves in the order of the vertices' numbers, each judged against its
/// neighbours as they stand, so a vertex waits only on the neighbours numbered below it. Give each
/// a turn one later than the latest of those, and the vertices of one turn touch nothing of each
/// other's: they can be judged side by side. The count of turns is how often that has to be done.
fn relax_turns(mesh: &fieldform_field::FieldMesh) -> (usize, usize) {
    let mut below: Vec<Vec<u32>> = vec![Vec::new(); mesh.positions.len()];
    let mut touched = vec![false; mesh.positions.len()];
    for t in &mesh.triangles {
        for k in 0..3 {
            touched[t[k] as usize] = true;
            for o in [t[(k + 1) % 3], t[(k + 2) % 3]] {
                if o < t[k] && !below[t[k] as usize].contains(&o) {
                    below[t[k] as usize].push(o);
                }
            }
        }
    }
    let mut turn = vec![0u32; mesh.positions.len()];
    for v in 0..mesh.positions.len() {
        turn[v] = below[v].iter().map(|u| turn[*u as usize] + 1).max().unwrap_or(0);
    }
    let vertices = touched.iter().filter(|t| **t).count();
    let turns = (0..mesh.positions.len())
        .filter(|v| touched[*v])
        .map(|v| turn[v] as usize + 1)
        .max()
        .unwrap_or(0);
    (vertices, turns)
}

/// One body through every stage of a tessellation: each stage timed on one thread and on all of
/// them, the two meshes compared, and the stage's readings counted.
///
/// **Three runs, because each of the three spoils the others if they share one.** The timed runs
/// read the field bare. Counting a reading is an add to a number every core shares, and with
/// sixteen of them adding at once that add costs more than a cheap field's whole reading -- the
/// first version of this table counted while it timed, and read a stage that had been made ten
/// times quicker as barely changed. So the counts are taken on a run of their own, which is
/// sound because a tessellation is the same run every time (`repeat` below is what says so).
///
/// **One thread is the control.** A pool of one runs the same code with nothing side by side,
/// which is what every stage was before it was shared out; its mesh has to be the same mesh to
/// the bit, and its time is what the column beside it is a speed-up over.
fn mesh_stages(
    label: &str,
    field: &(dyn ScalarField + Sync),
    half: [f64; 3],
    tol: &MeshTolerance,
    reduce: bool,
) {
    // Grown by a finest cell, as `tessellate` grows the box it is given.
    let pad = tol.min_cell_mm;
    let bounds = (
        Point3::new(-half[0] - pad, -half[1] - pad, -half[2] - pad),
        Point3::new(half[0] + pad, half[1] + pad, half[2] + pad),
    );

    let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().expect("a pool of one");
    let alone = one.install(|| stages(field, bounds, tol, reduce, |_, _| {}));
    let shared = stages(field, bounds, tol, reduce, |_, _| {});

    let counted = Counted::new(field);
    let mut counts = Vec::new();
    let mut turns = (0, 0);
    let mut vertices = 1;
    stages(&counted, bounds, tol, reduce, |name, mesh| {
        counts.push(counted.take());
        if name == "weld" {
            turns = relax_turns(mesh);
            vertices = mesh.positions.len().max(1);
        }
    });

    println!("\n{label}  (chord {:.3} mm, floor {:.3} mm)", tol.chord_mm, tol.min_cell_mm);
    println!(
        "  {:<15} {:>10} {:>9} {:>6}  {:>11} {:>9} {:>9} {:>10}  the mesh",
        "stage", "one thread", "all", "x", "distance", "normal", "interval", "triangles"
    );
    for ((alone, shared), counts) in alone.iter().zip(&shared).zip(&counts) {
        println!(
            "  {:<15} {:>8.0}ms {:>7.0}ms {:>6.1}  {:>11} {:>9} {:>9} {:>10}  {:016x} {}",
            shared.name,
            alone.ms,
            shared.ms,
            alone.ms / shared.ms.max(1e-9),
            counts[0],
            counts[1],
            counts[2],
            shared.triangles,
            shared.print,
            if alone.print == shared.print { "the same on one thread" } else { "DIFFERENT on one thread" },
        );
    }
    let total = |rows: &[Stage]| rows.iter().map(|s| s.ms).sum::<f64>();
    println!(
        "  {:<15} {:>8.0}ms {:>7.0}ms {:>6.1}",
        "all of it",
        total(&alone),
        total(&shared),
        total(&alone) / total(&shared).max(1e-9)
    );
    println!(
        "  the tree asks {:.1} distance readings a vertex and {:.1} normals; relaxation settles {} \
         vertices in {} turns, {:.0} a turn",
        counts[0][0] as f64 / vertices as f64,
        counts[0][1] as f64 / vertices as f64,
        turns.0,
        turns.1,
        turns.0 as f64 / turns.1.max(1) as f64
    );
}

/// A bracket: a plate with its edges chamfered and four holes through it. Flat faces, straight
/// creases, a thin strip wherever a chamfer is and a round wall wherever a hole is -- what a
/// prismatic part is made of, and what the reduce pass used to hand back untouched.
fn bracket() -> (Document, Graph, [f64; 3]) {
    let doc = Document::new();
    let mut graph = Graph::empty();
    let plate = graph.add(Node::Cuboid {
        edge: Fillet {
            radius: lit(1.0),
            continuity: fieldform_scene::Continuity::Chamfer,
            second: None,
        },
        centre: Place::At([lit(0.0); 3]),
        size: [lit(120.0), lit(60.0), lit(10.0)],
        turn: fieldform_scene::no_turn(),
    });
    let mut inputs = vec![plate.into()];
    for (x, y) in [(-45.0, -18.0), (45.0, -18.0), (-45.0, 18.0), (45.0, 18.0)] {
        let hole = graph.add(Node::Cylinder {
            ends: fieldform_scene::Ends::between(
                Place::At([lit(x), lit(y), lit(-8.0)]),
                Place::At([lit(x), lit(y), lit(8.0)]),
            ),
            radius: lit(4.0),
            edge: Fillet::hard(),
        });
        inputs.push(hole.into());
    }
    graph.add(Node::Boolean { op: BooleanOp::Difference, inputs });
    (doc, graph, [60.0, 30.0, 5.0])
}

/// The smallest angle of a triangle, in degrees.
fn sharpest_corner(a: Point3<f64>, b: Point3<f64>, c: Point3<f64>) -> f64 {
    let mut least = 180.0f64;
    for (p, q, r) in [(a, b, c), (b, c, a), (c, a, b)] {
        let (Some(u), Some(v)) = ((q - p).try_normalize(1e-12), (r - p).try_normalize(1e-12)) else {
            return 0.0;
        };
        least = least.min(u.dot(&v).clamp(-1.0, 1.0).acos().to_degrees());
    }
    least
}

/// A mesh measured apart from the pass that made it.
struct Measured {
    /// The furthest any sample of any triangle stands from the field, in millimetres.
    worst: f64,
    /// The sharpest corner any triangle has, in degrees.
    sharpest: f64,
    /// The share of the triangles with a corner sharper than fifteen degrees.
    needles: f64,
    /// Each triangle's own worst, for counting those past a tolerance.
    each: Vec<f64>,
}

impl Measured {
    /// How many of the triangles stand further than `tolerance` from the field somewhere.
    fn past(&self, tolerance: f64) -> usize {
        self.each.iter().filter(|w| **w > tolerance).count()
    }
}

/// How far a mesh stands from its field, and how thin its triangles are.
///
/// **Sixty rows of samples across every triangle, which is five times what a collapse is judged
/// by**, so a triangle the pass let through on its twelve is held here to something it was not
/// shown. A triangle's own edges are sampled as finely as its middle.
fn measured(mesh: &fieldform_field::FieldMesh, field: &(dyn ScalarField + Sync)) -> Measured {
    use rayon::prelude::*;
    let each: Vec<(f64, f64)> = mesh
        .triangles
        .par_iter()
        .map(|t| {
            let [a, b, c] = t.map(|v| mesh.positions[v as usize]);
            (stands_off(field, a, b, c), sharpest_corner(a, b, c))
        })
        .collect();
    let count = each.len().max(1) as f64;
    Measured {
        worst: each.iter().map(|e| e.0).fold(0.0, f64::max),
        sharpest: each.iter().map(|e| e.1).fold(180.0, f64::min),
        needles: each.iter().filter(|e| e.1 < 15.0).count() as f64 / count,
        each: each.iter().map(|e| e.0).collect(),
    }
}

/// The furthest any of sixty rows of samples across a triangle stands from the field.
fn stands_off(field: &(dyn ScalarField + Sync), a: Point3<f64>, b: Point3<f64>, c: Point3<f64>) -> f64 {
    const ROWS: usize = 60;
    let mut worst = 0.0f64;
    for i in 0..=ROWS {
        for j in 0..=(ROWS - i) {
            let (u, v) = (i as f64 / ROWS as f64, j as f64 / ROWS as f64);
            worst = worst.max(field.distance(a + (b - a) * u + (c - a) * v).abs());
        }
    }
    worst
}

/// Of the triangles that stand past `tolerance`, how many would not if an edge they share with a
/// neighbour were the other diagonal of the two: the pair made again across it, both halves
/// within the tolerance.
///
/// **What asks this is a triangle whose three corners are on the surface and whose middle is
/// not.** Two flat faces meeting at a crease are meshed exactly by triangles that each lie on
/// one of them, and cut short by a pair that share an edge running from one face to the other.
/// Which of the two a quad is split into is the mesher's choice, so this counts how much of
/// what stands off is that choice and nothing else. Nothing is flipped; it is a count.
fn mended_by_the_other_diagonal(
    mesh: &fieldform_field::FieldMesh,
    field: &(dyn ScalarField + Sync),
    each: &[f64],
    tolerance: f64,
) -> usize {
    use rayon::prelude::*;
    let mut beside: std::collections::HashMap<(u32, u32), Vec<u32>> = std::collections::HashMap::new();
    for (t, corners) in mesh.triangles.iter().enumerate() {
        for i in 0..3 {
            let (a, b) = (corners[i], corners[(i + 1) % 3]);
            beside.entry((a.min(b), a.max(b))).or_default().push(t as u32);
        }
    }
    let at = |v: u32| mesh.positions[v as usize];
    (0..mesh.triangles.len())
        .into_par_iter()
        .filter(|t| each[*t] > tolerance)
        .filter(|t| {
            let corners = mesh.triangles[*t];
            (0..3).any(|i| {
                let (a, b, c) = (corners[i], corners[(i + 1) % 3], corners[(i + 2) % 3]);
                let Some(pair) = beside.get(&(a.min(b), a.max(b))) else { return false };
                // An edge with exactly two triangles on it, and the other one's far corner.
                let [first, second] = pair[..] else { return false };
                let other = if first as usize == *t { second } else { first };
                let Some(d) = mesh.triangles[other as usize].iter().copied().find(|v| *v != a && *v != b)
                else {
                    return false;
                };
                stands_off(field, at(c), at(d), at(a)) <= tolerance
                    && stands_off(field, at(c), at(d), at(b)) <= tolerance
            })
        })
        .count()
}

/// The reduce pass by itself, on the mesh as welded: the order an export runs it in, and an input
/// that is the same mesh whatever the passes after it do, so the mesh it leaves can be compared
/// from one build of this crate to another. Once for the fewest triangles the tolerance allows
/// and once keeping their shape, which is what a tessellation asked to improve as well gets.
fn reduce_alone(label: &str, field: &(dyn ScalarField + Sync), half: [f64; 3], tol: &MeshTolerance) {
    let pad = tol.min_cell_mm;
    let bounds = (
        Point3::new(-half[0] - pad, -half[1] - pad, -half[2] - pad),
        Point3::new(half[0] + pad, half[1] + pad, half[2] + pad),
    );
    let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().expect("a pool of one");
    // The control: what the mesher handed over, measured the same way. A mesh is not made to lie
    // closer to its field by taking triangles out of it, so what is asked of the reduce pass is
    // that these two columns are no worse after it than before.
    {
        let mut mesh = mesh_field_adaptive(field, bounds, tol);
        weld(&mut mesh, tol.min_cell_mm * 1e-6);
        let is = measured(&mesh, field);
        println!(
            "  {label:<38} {:<11} {:>8}    {:>8}  {:>8} {:>6} {:>7} {:>6}  {:>5.2} tol {:>7} {:>7} {:>7.3} {:>5.1}%",
            "as meshed",
            mesh.triangles.len(),
            "",
            "",
            "",
            "",
            "",
            is.worst / tol.chord_mm,
            is.past(tol.chord_mm),
            is.past(tol.chord_mm * 1.1),
            is.sharpest,
            is.needles * 100.0,
        );
    }
    for (shape, keep) in [("as it falls", false), ("kept", true)] {
        let run = || {
            let mut mesh = mesh_field_adaptive(field, bounds, tol);
            weld(&mut mesh, tol.min_cell_mm * 1e-6);
            let before = mesh.triangles.len();
            let started = Instant::now();
            let report = if keep {
                fieldform_field::simplify_keeping_shape(&mut mesh, field, tol.chord_mm)
            } else {
                simplify(&mut mesh, field, tol.chord_mm)
            };
            (ms(started), before, report, fingerprint(&mesh), mesh)
        };
        let alone = one.install(run);
        let shared = run();
        let is = measured(&shared.4, field);
        println!(
            "  {:<38} {shape:<11} {:>8} -> {:>8}  {:>8} {:>6} {:>7} {:>6}  {:>5.2} tol {:>7} {:>7} {:>7.3} {:>5.1}%  {:>7.0}ms {:>6.0}ms  {:016x} {}",
            "",
            shared.1,
            shared.2.triangles_after,
            shared.2.refused_for_error,
            shared.2.refused_for_topology,
            shared.2.refused_for_shape,
            shared.2.sweeps,
            is.worst / tol.chord_mm,
            is.past(tol.chord_mm),
            is.past(tol.chord_mm * 1.1),
            is.sharpest,
            is.needles * 100.0,
            alone.0,
            shared.0,
            shared.3,
            if alone.3 == shared.3 && alone.2 == shared.2 {
                "the same on one thread"
            } else {
                "DIFFERENT on one thread"
            },
        );
    }
}

/// What the limit on a long triangle's sharpest corner costs in triangles, limit by limit: the
/// table the limit a tessellation keeps was chosen from.
fn reduce_by_limit(label: &str, field: &(dyn ScalarField + Sync), half: [f64; 3], tol: &MeshTolerance) {
    let pad = tol.min_cell_mm;
    let bounds = (
        Point3::new(-half[0] - pad, -half[1] - pad, -half[2] - pad),
        Point3::new(half[0] + pad, half[1] + pad, half[2] + pad),
    );
    println!("  {label}");
    for limit in [0.0f64, 2.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0] {
        let mut mesh = mesh_field_adaptive(field, bounds, tol);
        weld(&mut mesh, tol.min_cell_mm * 1e-6);
        let before = mesh.triangles.len();
        let started = Instant::now();
        let report = if limit == 0.0 {
            simplify(&mut mesh, field, tol.chord_mm)
        } else {
            fieldform_field::simplify_no_sharper_than(&mut mesh, field, tol.chord_mm, limit.to_radians())
        };
        let took = ms(started);
        let is = measured(&mesh, field);
        println!(
            "    {:>12} {before:>8} -> {:>8}  in {:>3} sweeps, {:>7.3} deg sharpest, {:>5.1}% under fifteen, {:>5.2} tol off, {took:>6.0}ms",
            if limit == 0.0 { "as it falls".to_string() } else { format!("{limit:.0} degrees") },
            report.triangles_after,
            report.sweeps,
            is.sharpest,
            is.needles * 100.0,
            is.worst / tol.chord_mm,
        );
    }
}

fn reduce_tables() {
    println!("\n== The reduce pass by itself, on the mesh as welded ==");
    println!(
        "  {:<38} {:<11} {:>8}    {:>8}  {:>8} {:>6} {:>7} {:>6}  {:>9} {:>7} {:>7} {:>7} {:>6}  {:>9} {:>8}  the mesh",
        "body", "shape", "triangle", "reduced", "strayed", "broke", "thin", "sweeps", "worst off", "past it", "by 1/10", "sharp", "<15", "one thread", "all"
    );
    println!("  'strayed', 'broke' and 'thin' are the collapses refused, counted once for each sweep that refused them.");
    println!("  'worst off' is measured afterwards, at five times the samples a collapse is judged by; 'past it' is how");
    println!("  many triangles stand further than the tolerance from the field somewhere, and 'by 1/10' how many by more");
    println!("  than a tenth of it. 'sharp' is the sharpest corner of any triangle, in degrees, and '<15' the share of");
    println!("  triangles with a corner under fifteen.");
    let tol = MeshTolerance { chord_mm: 0.05, angle_deg: 15.0, max_edge_mm: 0.0, min_cell_mm: 0.3 };
    reduce_alone("gyroid wall in a ball, closed form", &Infill, [21.0; 3], &tol);

    let (doc, graph, half) = drilled_plate(40);
    let tol = MeshDetail::Normal.tolerance(half * 2.0);
    let plate =
        GraphField::compile_graph(&doc, &graph, (tol.min_cell_mm * 0.5).max(1e-4)).expect("compiles");
    reduce_alone("plate less a row of 40 balls, Normal", &plate, [half, 10.0, 3.0], &tol);
    let plate_tol = tol;

    let (doc, graph, half) = bracket();
    let tol = MeshDetail::Normal.tolerance(120.0);
    let bracket =
        GraphField::compile_graph(&doc, &graph, (tol.min_cell_mm * 0.5).max(1e-4)).expect("compiles");
    reduce_alone("bracket, chamfered, four holes, Normal", &bracket, half, &tol);
    let bracket_tol = tol;

    let tol = MeshDetail::Coarse.tolerance(100.0);
    let levels = fieldform_field::levels_for_tolerance(100.0, tol.chord_mm);
    let field = CageField::from_cage(&Cage::cube_of(100.0), levels).expect("a cube is a cage");
    reduce_alone("cube cage, Coarse", &field, [50.0; 3], &tol);

    println!("\n== The sharpest corner a collapse may leave a long triangle, and what each limit costs ==");
    reduce_by_limit("bracket, chamfered, four holes, Normal", &bracket, [60.0, 30.0, 5.0], &bracket_tol);
    reduce_by_limit("plate less a row of 40 balls, Normal", &plate, [200.0, 10.0, 3.0], &plate_tol);
}

/// A tessellation whole, as the Tessellate block runs it: meshed, welded, reduced if asked and
/// then improved if asked, in that order. The stage tables time each pass apart and on a mesh
/// that is the same whatever the others do; this is what somebody waits for and what they get.
fn export_tables() {
    println!("\n== A tessellation whole, as the block runs it ==");
    println!("  {:<40} {:<24} {:>10} {:>10} {:>9}", "body", "switches", "triangles", "meshed as", "all");
    let run = |label: &str, field: &(dyn ScalarField + Sync), half: [f64; 3], tol: &MeshTolerance| {
        let bounds = (Point3::new(-half[0], -half[1], -half[2]), Point3::new(half[0], half[1], half[2]));
        for (switches, improve, reduce) in [
            ("neither", false, false),
            ("improve", true, false),
            ("reduce", false, true),
            ("improve and reduce", true, true),
        ] {
            let started = Instant::now();
            let done = fieldform_field::tessellate(
                field,
                bounds,
                tol,
                improve,
                reduce,
                &fieldform_field::Cancel::new(),
                &fieldform_field::Progress::new(),
            )
            .expect("nothing stops it");
            println!(
                "  {label:<40} {switches:<24} {:>10} {:>10} {:>7.0}ms",
                done.mesh.triangles.len(),
                done.meshed,
                ms(started)
            );
        }
    };
    let tol = MeshTolerance { chord_mm: 0.02, angle_deg: 15.0, max_edge_mm: 0.0, min_cell_mm: 0.16 };
    run("gyroid wall in a ball, closed form", &Infill, [21.0; 3], &tol);
    let (doc, graph, half) = drilled_plate(40);
    let tol = MeshDetail::Normal.tolerance(half * 2.0);
    let field =
        GraphField::compile_graph(&doc, &graph, (tol.min_cell_mm * 0.5).max(1e-4)).expect("compiles");
    run("plate less a row of 40 balls, Normal", &field, [half, 10.0, 3.0], &tol);
    let (doc, graph, half) = bracket();
    let tol = MeshDetail::Normal.tolerance(120.0);
    let field =
        GraphField::compile_graph(&doc, &graph, (tol.min_cell_mm * 0.5).max(1e-4)).expect("compiles");
    run("bracket, chamfered, four holes, Normal", &field, half, &tol);
}

/// How far a mesh stands from its field as the mesher hands it over, by the smallest cell it is
/// allowed.
///
/// **What asks this is the reduce tables' rows as meshed**: the plate and the lattice are past
/// their tolerance before any pass has touched them. A mesh's smallest cell is a floor and not
/// something the tolerance works out, so where the surface turns in less than a cell the chord
/// cannot be held and is not. If that is all the excess is, it goes as the floor is lowered with
/// the tolerance left where it was; whatever stayed would be a fault in the mesher.
///
/// The box is the one the reduce tables use at every floor, so halving the floor halves the
/// smallest cell and moves nothing else.
fn floor_tables() {
    println!("\n== As meshed: how far the mesh stands from its field, by the smallest cell allowed ==");
    println!(
        "  {:<38} {:>9} {:>9} {:>10}  {:>9} {:>8} {:>8} {:>8} {:>8}  the triangle furthest off",
        "body", "floor mm", "cell mm", "triangles", "worst off", "past it", "by 1/10", "corner", "diagonal"
    );
    println!("  'corner' is how many of those past the tolerance have a corner of their own more than half a tolerance");
    println!("  off the surface; 'diagonal' how many would be within it if an edge they share were the other diagonal.");
    let run = |label: &str, field: &(dyn ScalarField + Sync), half: [f64; 3], tol: &MeshTolerance, halvings: u32| {
        let pad = tol.min_cell_mm;
        let bounds = (
            Point3::new(-half[0] - pad, -half[1] - pad, -half[2] - pad),
            Point3::new(half[0] + pad, half[1] + pad, half[2] + pad),
        );
        let across = 2.0 * (half[0].max(half[1]).max(half[2]) + pad);
        for halving in 0..=halvings {
            let floor = tol.min_cell_mm / f64::from(1u32 << halving);
            let at = MeshTolerance {
                chord_mm: tol.chord_mm,
                angle_deg: tol.angle_deg,
                max_edge_mm: tol.max_edge_mm,
                min_cell_mm: floor,
            };
            // A cell is divided while its halves would still be the floor or more.
            let mut cell = across;
            while cell * 0.5 >= floor {
                cell *= 0.5;
            }
            let mut mesh = mesh_field_adaptive(field, bounds, &at);
            weld(&mut mesh, at.min_cell_mm * 1e-6);
            let is = measured(&mesh, field);
            // The triangle that stands furthest off, said so that it can be told what kind of
            // thing it is: where it is, how long, and whether its own corners are on the surface.
            let worst = (0..is.each.len()).max_by(|a, b| is.each[*a].total_cmp(&is.each[*b]));
            let which = worst.map_or(String::new(), |t| {
                let [a, b, c] = mesh.triangles[t].map(|v| mesh.positions[v as usize]);
                let longest = (b - a).norm().max((c - b).norm()).max((a - c).norm());
                let corners = [a, b, c].map(|p| field.distance(p).abs() / tol.chord_mm);
                let middle = Point3::from((a.coords + b.coords + c.coords) / 3.0);
                format!(
                    "at ({:.2}, {:.2}, {:.2}), {:.2} mm long, corners {:.2} {:.2} {:.2} tol off",
                    middle.x, middle.y, middle.z, longest, corners[0], corners[1], corners[2]
                )
            });
            // And how the triangles past the tolerance divide: those with a corner of their own
            // off the surface, and of all of them those the other diagonal would bring back.
            let off_at_a_corner = (0..is.each.len())
                .filter(|t| is.each[*t] > tol.chord_mm)
                .filter(|t| {
                    mesh.triangles[*t]
                        .iter()
                        .any(|v| field.distance(mesh.positions[*v as usize]).abs() > tol.chord_mm * 0.5)
                })
                .count();
            let mended = mended_by_the_other_diagonal(&mesh, field, &is.each, tol.chord_mm);
            println!(
                "  {:<38} {floor:>9.4} {cell:>9.4} {:>10}  {:>5.2} tol {:>8} {:>8} {off_at_a_corner:>8} {mended:>8}  {which}",
                if halving == 0 { label } else { "" },
                mesh.triangles.len(),
                is.worst / tol.chord_mm,
                is.past(tol.chord_mm),
                is.past(tol.chord_mm * 1.1),
            );
        }
    };
    let (doc, graph, half) = drilled_plate(40);
    let tol = MeshDetail::Normal.tolerance(half * 2.0);
    let plate =
        GraphField::compile_graph(&doc, &graph, (tol.min_cell_mm * 0.125 * 0.5).max(1e-4)).expect("compiles");
    run("plate less a row of 40 balls, Normal", &plate, [half, 10.0, 3.0], &tol, 3);

    let (doc, graph, half) = bracket();
    let tol = MeshDetail::Normal.tolerance(120.0);
    let bracket =
        GraphField::compile_graph(&doc, &graph, (tol.min_cell_mm * 0.25 * 0.5).max(1e-4)).expect("compiles");
    run("bracket, chamfered, four holes, Normal", &bracket, half, &tol, 2);

    let tol = MeshTolerance { chord_mm: 0.05, angle_deg: 15.0, max_edge_mm: 0.0, min_cell_mm: 0.3 };
    run("gyroid wall in a ball, closed form", &Infill, [21.0; 3], &tol, 2);

    let tol = MeshDetail::Coarse.tolerance(100.0);
    let levels = fieldform_field::levels_for_tolerance(100.0, tol.chord_mm);
    let field = CageField::from_cage(&Cage::cube_of(100.0), levels).expect("a cube is a cage");
    run("cube cage, Coarse", &field, [50.0; 3], &tol, 2);
}

fn mesh_tables(large: bool, reduce: bool) {
    println!("== Tessellation, stage by stage ==");
    println!("Readings are what each stage asked of the field; 'normal' is an analytic normal asked");
    println!("for, and a field with none answers each with six more distance readings, counted.");
    println!("'x' is the stage on one thread over the stage on all of them.");

    // The floor sets the size of the mesh: 0.08 mm is two million triangles and the better part
    // of a minute, which is the size a Full export is; twice that is a run short enough to repeat.
    let infill = Infill;
    let floor = if large { 0.08 } else { 0.16 };
    let tol = MeshTolerance { chord_mm: 0.02, angle_deg: 15.0, max_edge_mm: 0.0, min_cell_mm: floor };
    mesh_stages("gyroid wall in a ball, closed form", &infill, [21.0; 3], &tol, reduce);

    let (doc, graph, half) = capped_gyroid();
    let detail = if large { MeshDetail::Normal } else { MeshDetail::Coarse };
    let tol = detail.tolerance(half * 2.0);
    let field = GraphField::compile_graph(&doc, &graph, (tol.min_cell_mm * 0.5).max(1e-4))
        .expect("compiles");
    mesh_stages(&format!("gyroid cut by a cube, composed, {detail:?}"), &field, [half; 3], &tol, false);

    let (doc, graph, half) = drilled_plate(40);
    let tol = MeshDetail::Normal.tolerance(half * 2.0);
    let field =
        GraphField::compile_graph(&doc, &graph, (tol.min_cell_mm * 0.5).max(1e-4)).expect("compiles");
    mesh_stages(
        "plate with a row of 40 balls cut out, composed, Normal",
        &field,
        [half, 10.0, 3.0],
        &tol,
        reduce,
    );

    let cage = Cage::cube_of(100.0);
    let detail = if large { MeshDetail::Normal } else { MeshDetail::Coarse };
    let tol = detail.tolerance(100.0);
    let levels = fieldform_field::levels_for_tolerance(100.0, tol.chord_mm);
    let field = CageField::from_cage(&cage, levels).expect("a cube is a cage");
    mesh_stages(
        &format!("cube cage, {} triangles at level {levels}, {detail:?}", field.triangle_count()),
        &field,
        [50.0; 3],
        &tol,
        false,
    );
}

/// The points a leaf is timed over: a grid through the box, so near and far are both in it.
fn grid(half: f64, n: usize) -> Vec<Point3<f64>> {
    let mut out = Vec::with_capacity(n * n * n);
    for k in 0..n {
        for j in 0..n {
            for i in 0..n {
                let at = |v: usize| -half + (v as f64 + 0.37) * (2.0 * half) / n as f64;
                out.push(Point3::new(at(i), at(j), at(k)));
            }
        }
    }
    out
}

/// Nanoseconds a reading, the least of nine passes over `points`, and the sum so the work is used.
fn per_reading(points: &[Point3<f64>], mut read: impl FnMut(Point3<f64>) -> f64) -> (f64, f64) {
    let mut best = f64::INFINITY;
    let mut sum = 0.0;
    for _ in 0..9 {
        let started = Instant::now();
        sum = 0.0;
        for p in points {
            sum += read(*p);
        }
        // Looked at, so the loop is not something a compiler may leave out.
        sum = std::hint::black_box(sum);
        best = best.min(started.elapsed().as_secs_f64() * 1e9 / points.len() as f64);
    }
    (best, sum)
}

fn leaf_tables() {
    println!("\n== One reading of a leaf, on one thread ==");
    println!("The last column is every reading and every normal over the grid as one number, so that");
    println!("two builds of this crate can be seen to read the same field or not.");
    println!("  {:<46} {:>12} {:>14}  the readings", "leaf", "ns a reading", "and its normal");

    let points = grid(60.0, 40);
    let report = |label: &str, field: &dyn ScalarField| {
        let (distance, sum) = per_reading(&points, |p| field.distance(p));
        let (both, with_normals) = per_reading(&points, |p| {
            let (d, n) = field.distance_and_normal(p);
            d + n.map_or(0.0, |n| n.x + 2.0 * n.y + 3.0 * n.z)
        });
        println!(
            "  {label:<46} {distance:>12.1} {both:>14.1}  {:016x} {:016x}",
            sum.to_bits(),
            with_normals.to_bits()
        );
    };

    for levels in [3usize, 5, 6] {
        let field = CageField::from_cage(&Cage::cube_of(100.0), levels).expect("a cube is a cage");
        report(&format!("cube cage, level {levels}, {} triangles", field.triangle_count()), &field);
    }
    report("gyroid wall in a ball, closed form", &Infill);

    let (doc, graph, _) = capped_gyroid();
    let field = GraphField::compile_graph(&doc, &graph, 0.01).expect("compiles");
    report("gyroid cut by a cube, composed", &field);

    for count in [8u32, 40, 400] {
        let (doc, graph, _) = drilled_plate(count);
        let field = GraphField::compile_graph(&doc, &graph, 0.01).expect("compiles");
        report(&format!("plate less a row of {count} balls, composed"), &field);
    }
    let (doc, graph) = ball_grid(9, 6);
    let field = GraphField::compile_graph(&doc, &graph, 0.01).expect("compiles");
    report("a grid of 9 by 6 balls, two left out", &field);
    // And a row whose joins are rounded: the sum over the copies in reach, whose order is part
    // of the number.
    let (doc, graph) = ball_row(40, 1.5);
    let field = GraphField::compile_graph(&doc, &graph, 0.01).expect("compiles");
    report("a row of 40 balls, joins rounded", &field);
    // A revolved outline, at the tolerances a compile is asked for: a coarse one reads a grid
    // baked from the outline, a fine one walks the outline itself, every segment a reading.
    for (points, tolerance) in [(500usize, 0.1), (500, 0.01), (500, 1e-4), (2000, 1e-4)] {
        let (doc, graph) = revolved_ring(points);
        let field = GraphField::compile_graph(&doc, &graph, tolerance).expect("compiles");
        report(&format!("ring revolved from {points} points, at {tolerance} mm"), &field);
    }
    // The pattern alone, so its own normal is what is asked for: the copies are read to find the
    // nearest, and how many are read is the row.
    for count in [8u32, 40, 400] {
        let (doc, graph) = ball_row(count, 0.0);
        let field = GraphField::compile_graph(&doc, &graph, 0.01).expect("compiles");
        report(&format!("a row of {count} balls, composed"), &field);
    }
}

/// Where a straight line from `v_lo` to `v_hi` crosses nought, as the mesher's own crossing search
/// has it.
fn secant(v_lo: f64, v_hi: f64) -> f64 {
    if (v_hi - v_lo).abs() < f64::EPSILON {
        0.5
    } else {
        (-v_lo / (v_hi - v_lo)).clamp(0.0, 1.0)
    }
}

/// How many of the crossing search's twelve readings an edge needs before its answer stops moving.
///
/// The mesher finds where the surface crosses a cell's edge by regula falsi, and until it was ruled
/// otherwise took twelve readings every time. This walks that search, all twelve, over the edges of
/// a grid of `cell` millimetres and records, for each crossing, the first reading after which the
/// estimate is within a millionth and within a thousand-millionth of the edge's length of where the
/// twelfth leaves it -- and what the rule the mesher stops by now reads, and how far from the
/// twelfth it stops. The search is written out again here, rather than called, so that the twelve
/// are still there to hold the rule against.
fn crossing_readings(label: &str, field: &(dyn ScalarField + Sync), half: [f64; 3], cell: f64) {
    const READINGS: usize = 12;
    let counts = [
        ((2.0 * half[0]) / cell).ceil() as usize,
        ((2.0 * half[1]) / cell).ceil() as usize,
        ((2.0 * half[2]) / cell).ceil() as usize,
    ];
    let at = |i: usize, j: usize, k: usize| {
        Point3::new(-half[0] + i as f64 * cell, -half[1] + j as f64 * cell, -half[2] + k as f64 * cell)
    };
    let mut settled = [[0u64; READINGS + 1]; 2];
    let mut crossings = 0u64;
    let mut early = 0u64;
    // The rule the mesher's search stops by, which knows nothing of where the twelfth reading
    // lands: stop once two estimates in a row agree to `STOP` of the edge. What it reads, and the
    // furthest its answer sits from the one the twelve readings give.
    const STOP: f64 = 1e-9;
    let mut rule_readings = 0u64;
    let mut rule_worst = 0.0f64;
    for k in 0..counts[2] {
        for j in 0..counts[1] {
            for i in 0..counts[0] {
                let a = at(i, j, k);
                let va = field.distance(a);
                for b in [at(i + 1, j, k), at(i, j + 1, k), at(i, j, k + 1)] {
                    let vb = field.distance(b);
                    if (va <= 0.0) == (vb <= 0.0) {
                        continue;
                    }
                    crossings += 1;
                    let (mut lo, mut hi) = (0.0f64, 1.0f64);
                    let (mut v_lo, mut v_hi) = (va, vb);
                    let mut estimate = [0.0f64; READINGS + 1];
                    let mut stopped = None;
                    for (n, slot) in estimate.iter_mut().enumerate().take(READINGS) {
                        let t = lo + (hi - lo) * secant(v_lo, v_hi);
                        *slot = t;
                        let v = field.distance(a + (b - a) * t);
                        if v == 0.0 {
                            stopped = Some(n);
                            break;
                        }
                        if (v <= 0.0) == (v_lo <= 0.0) {
                            lo = t;
                            v_lo = v;
                        } else {
                            hi = t;
                            v_hi = v;
                        }
                    }
                    let last = match stopped {
                        Some(n) => {
                            early += 1;
                            let t = estimate[n];
                            estimate[n..].fill(t);
                            t
                        }
                        None => {
                            estimate[READINGS] = lo + (hi - lo) * secant(v_lo, v_hi);
                            estimate[READINGS]
                        }
                    };
                    let stops_at = (1..=READINGS)
                        .find(|n| (estimate[*n] - estimate[*n - 1]).abs() <= STOP)
                        .unwrap_or(READINGS);
                    // Reading `n` is what turns estimate `n - 1` into estimate `n`, so stopping
                    // on estimate `n` has cost `n` readings -- or fewer, where an exact nought
                    // ended the search first.
                    rule_readings += stops_at.min(stopped.map_or(READINGS, |n| n + 1)) as u64;
                    rule_worst = rule_worst.max((estimate[stops_at] - last).abs());
                    for (which, within) in [1e-6, 1e-9].into_iter().enumerate() {
                        // The first estimate from which every later one stays within the bound.
                        let needed = (0..=READINGS)
                            .rev()
                            .take_while(|n| (estimate[*n] - last).abs() <= within)
                            .last()
                            .unwrap_or(READINGS);
                        settled[which][needed] += 1;
                    }
                }
            }
        }
    }
    println!("\n{label}: {crossings} crossings on a {cell} mm grid, {early} ended on an exact nought");
    for (which, within) in ["1e-6", "1e-9"].into_iter().enumerate() {
        let mean = settled[which]
            .iter()
            .enumerate()
            .map(|(n, c)| n as f64 * *c as f64)
            .sum::<f64>()
            / crossings.max(1) as f64;
        let mut running = 0u64;
        let cumulative: Vec<String> = settled[which]
            .iter()
            .map(|c| {
                running += c;
                format!("{:>5.1}", 100.0 * running as f64 / crossings.max(1) as f64)
            })
            .collect();
        println!("  settled to {within} of the edge after n readings, mean {mean:.2} of 12");
        println!("    n      {}", (0..=READINGS).map(|n| format!("{n:>5}")).collect::<Vec<_>>().join(" "));
        println!("    % by n {}", cumulative.join(" "));
    }
    println!(
        "  stopping when two estimates agree to {STOP:e} of the edge: {:.2} readings a crossing,          at worst {:.1e} of the edge from the twelfth",
        rule_readings as f64 / crossings.max(1) as f64,
        rule_worst
    );
}

fn crossing_tables() {
    println!("\n== The crossing search: readings an edge needs, of the twelve it may take ==");
    crossing_readings("gyroid wall in a ball, closed form", &Infill, [21.0; 3], 0.33);
    let (doc, graph, half) = capped_gyroid();
    let field = GraphField::compile_graph(&doc, &graph, 0.01).expect("compiles");
    crossing_readings("gyroid cut by a cube, composed", &field, [half + 1.0; 3], 0.7);
    let (doc, graph, half) = drilled_plate(40);
    let field = GraphField::compile_graph(&doc, &graph, 0.01).expect("compiles");
    crossing_readings("plate less a row of 40 balls, composed", &field, [half + 1.0, 11.0, 4.0], 0.37);
    let field = CageField::from_cage(&Cage::cube_of(100.0), 5).expect("a cube is a cage");
    crossing_readings("cube cage, level 5", &field, [55.0; 3], 0.9);
}

/// What placing one vertex costs apart from the field: the solve that fits a point to a cell's
/// crossing planes, which the mesher makes with a singular value decomposition of a symmetric
/// three by three matrix, beside the same matrix's eigenvalues taken as a symmetric matrix's are.
fn solve_tables() {
    use nalgebra::Matrix3;
    println!("\n== Placing a vertex: the solve, without the field ==");
    println!("  {:<34} {:>12} {:>16}", "the crossings' planes", "ns, by SVD", "ns, symmetric");
    let families: [(&str, Vec<Vector3<f64>>); 3] = [
        (
            "a smooth patch, four planes",
            vec![
                Vector3::new(0.05, 0.02, 1.0),
                Vector3::new(-0.04, 0.03, 1.0),
                Vector3::new(0.01, -0.05, 1.0),
                Vector3::new(-0.02, -0.01, 1.0),
            ],
        ),
        (
            "a crease, two families",
            vec![
                Vector3::new(0.0, 0.01, 1.0),
                Vector3::new(0.01, 0.0, 1.0),
                Vector3::new(1.0, 0.01, 0.0),
                Vector3::new(1.0, 0.0, 0.02),
            ],
        ),
        (
            "a corner, three families",
            vec![Vector3::new(1.0, 0.0, 0.0), Vector3::new(0.0, 1.0, 0.0), Vector3::new(0.0, 0.0, 1.0)],
        ),
    ];
    for (label, normals) in families {
        let mut a = Matrix3::zeros();
        for n in &normals {
            let n = n.normalize();
            a += n * n.transpose();
        }
        let time = |mut solve: Box<dyn FnMut(Matrix3<f64>) -> f64>| {
            let mut best = f64::INFINITY;
            for _ in 0..7 {
                let started = Instant::now();
                let mut sum = 0.0;
                for i in 0..200_000 {
                    // A different matrix each time, so nothing is answered from the last.
                    let mut m = a;
                    m[(0, 0)] += i as f64 * 1e-9;
                    sum += solve(std::hint::black_box(m));
                }
                std::hint::black_box(sum);
                best = best.min(started.elapsed().as_secs_f64() * 1e9 / 200_000.0);
            }
            best
        };
        let by_svd = time(Box::new(|m| m.svd(true, true).singular_values.max()));
        let symmetric = time(Box::new(|m| m.symmetric_eigen().eigenvalues.max()));
        println!("  {label:<34} {by_svd:>12.0} {symmetric:>16.0}");
    }
}

/// Nine balls and a bar through them, as bodies of one part: a union wide enough that the
/// uniform mesher's blocks each shorten it to a different few.
fn ball_cluster() -> (Document, Graph) {
    let doc = Document::new();
    let mut graph = Graph::empty();
    for n in 0..9 {
        let (x, y) = (f64::from(n % 3) * 11.0 - 11.0, f64::from(n / 3) * 9.0 - 9.0);
        graph.add(Node::Sphere {
            centre: Place::At([lit(x), lit(y), lit(f64::from(n) - 4.0)]),
            radius: lit(4.0 + f64::from(n) * 0.3),
        });
    }
    graph.add(Node::Cuboid {
        edge: Default::default(),
        centre: Place::At([lit(0.5), lit(-0.25), lit(0.0)]),
        size: [lit(30.0), lit(3.0), lit(12.0)],
        turn: fieldform_scene::no_turn(),
    });
    (doc, graph)
}

/// What the uniform mesher asks of the field for each crossing of its grid: the mesher a
/// measurement of volume and area is made with.
///
/// An edge of a grid has four cells round it, and each places its vertex by where the surface
/// crosses that edge and which way it faces there. 'A quad' is how many times a crossing is
/// worked out for every crossing the mesh ends up with: four, while every cell worked its own
/// out, and one once they are shared.
fn uniform_tables() {
    println!("\n== The uniform mesher: crossings worked out, against crossings there are ==");
    println!(
        "  {:<36} {:>5} {:>9} {:>10} {:>8} {:>11} {:>10} {:>6}  the mesh",
        "body", "cells", "triangles", "one thread", "all", "distance", "crossings", "a quad"
    );
    let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().expect("a pool of one");
    let report = |label: &str, field: &(dyn ScalarField + Sync), half: f64, cells: usize| {
        let bounds = (Point3::new(-half, -half, -half), Point3::new(half, half, half));
        let started = Instant::now();
        let alone = one.install(|| fieldform_field::mesh_field(field, bounds, cells));
        let alone_ms = ms(started);
        let started = Instant::now();
        let mesh = fieldform_field::mesh_field(field, bounds, cells);
        let shared_ms = ms(started);

        // Counted on a run of its own, as the tessellation's stages are.
        let counted = Counted::new(field);
        let again = fieldform_field::mesh_field(&counted, bounds, cells);
        let counts = counted.take();
        // One normal is asked at every crossing that is worked out, and one more at each vertex.
        let worked_out = counts[1].saturating_sub(again.positions.len() as u64);
        let quads = (mesh.triangles.len() / 2).max(1);
        println!(
            "  {label:<36} {cells:>5} {:>9} {alone_ms:>8.0}ms {shared_ms:>6.0}ms {:>11} {worked_out:>10} {:>6.2}  {:016x} {}",
            mesh.triangles.len(),
            counts[0],
            worked_out as f64 / quads as f64,
            fingerprint(&mesh),
            if fingerprint(&mesh) == fingerprint(&alone) { "the same on one thread" } else { "DIFFERENT on one thread" },
        );
    };
    report("gyroid wall in a ball, closed form", &Infill, 21.0, 128);
    let field = CageField::from_cage(&Cage::cube_of(100.0), 4).expect("a cube is a cage");
    report("cube cage, level 4", &field, 60.0, 128);
    let (doc, graph, half) = capped_gyroid();
    let field = GraphField::compile_graph(&doc, &graph, 0.01).expect("compiles");
    report("gyroid cut by a cube, composed", &field, half + 2.0, 160);
    let (doc, graph) = ball_cluster();
    let field = GraphField::compile_graph(&doc, &graph, 0.01).expect("compiles");
    report("nine balls and a bar, composed", &field, 21.0, 160);
    let (doc, graph) = ball_row(40, 0.0);
    let field = GraphField::compile_graph(&doc, &graph, 0.01).expect("compiles");
    report("a row of 40 balls, composed", &field, 201.0, 256);
}

/// What a pattern costs by how many copies it has, at each of the four things a mesher asks of
/// it.
///
/// The value folds to the copies in reach of the point -- three of them in a row whose copies
/// stand clear -- so it costs the same at eight copies and at four hundred. The other three are
/// asked of every copy: which way the surface faces, what the field can do over a box, and how
/// small a round thing a box may hold. A mesher asks the last two of every cell it looks at.
fn pattern_tables() {
    println!("\n== A pattern by its count: one answer of each kind, in nanoseconds, and its mesh ==");
    println!(
        "  {:<32} {:>9} {:>9} {:>10} {:>9} {:>11} {:>8} {:>10}  the mesh",
        "body", "a reading", "a normal", "over a box", "detail", "one thread", "all", "triangles"
    );
    let points = grid(60.0, 24);
    let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().expect("a pool of one");
    let row = |label: String,
               field: &GraphField,
               near: &[Point3<f64>],
               bounds: (Point3<f64>, Point3<f64>),
               tol: &MeshTolerance| {
        let (reading, _) = per_reading(near, |p| field.distance(p));
        let (normal, _) = per_reading(near, |p| field.normal(p).map_or(0.0, |n| n.x));
        let reach = Vector3::new(0.4, 0.4, 0.4);
        let (over_a_box, _) = per_reading(near, |p| field.interval(p - reach, p + reach).0);
        let (detail, _) =
            per_reading(near, |p| field.detail_within(p - reach, p + reach).unwrap_or(0.0));
        let started = Instant::now();
        let alone = one.install(|| mesh_field_adaptive(field, bounds, tol));
        let alone_ms = ms(started);
        let started = Instant::now();
        let mesh = mesh_field_adaptive(field, bounds, tol);
        let meshed = ms(started);
        println!(
            "  {label:<32} {reading:>9.0} {normal:>9.0} {over_a_box:>10.0} {detail:>9.0} {alone_ms:>9.0}ms {meshed:>6.0}ms {:>10}  {:016x} {}",
            mesh.triangles.len(),
            fingerprint(&mesh),
            if fingerprint(&mesh) == fingerprint(&alone) { "the same on one thread" } else { "DIFFERENT on one thread" },
        );
    };
    for count in [8u32, 40, 400] {
        let (doc, graph, half) = drilled_plate(count);
        let field = GraphField::compile_graph(&doc, &graph, 0.01).expect("compiles");
        // Asked near the row, where the plate and the balls both have something to say.
        let near: Vec<Point3<f64>> =
            points.iter().map(|p| Point3::new(p.x * half / 60.0, p.y / 6.0, p.z / 20.0)).collect();
        let tol = MeshDetail::Normal.tolerance(200.0);
        let bounds = (Point3::new(-half - 1.0, -11.0, -4.0), Point3::new(half + 1.0, 11.0, 4.0));
        row(format!("plate less a row of {count} balls"), &field, &near, bounds, &tol);
    }
    // A ring, whose copies are each the body turned: the fold a row does not take.
    for count in [36u32, 360] {
        let radius = f64::from(count) * 0.557;
        let doc = Document::new();
        let mut graph = Graph::empty();
        let ball = graph.add(Node::Sphere {
            centre: Place::At([lit(radius), lit(0.0), lit(0.0)]),
            radius: lit(2.0),
        });
        graph.add(Node::Pattern {
            options: Default::default(),
            input: ball.into(),
            count: lit(f64::from(count)),
            kind: PatternKind::Radial {
                frame: fieldform_scene::Frame::at_along(fieldform_scene::Axis::Z, [lit(0.0); 3]),
            },
            join: true,
            fillet: Fillet::hard(),
        });
        let field = GraphField::compile_graph(&doc, &graph, 0.01).expect("compiles");
        let near: Vec<Point3<f64>> = points
            .iter()
            .map(|p| {
                let (angle, r) = (p.x / 60.0 * std::f64::consts::PI, radius + p.y / 15.0);
                Point3::new(r * angle.cos(), r * angle.sin(), p.z / 20.0)
            })
            .collect();
        let tol = MeshDetail::Normal.tolerance(200.0);
        let half = radius + 3.0;
        let bounds = (Point3::new(-half, -half, -3.0), Point3::new(half, half, 3.0));
        row(format!("a ring of {count} balls"), &field, &near, bounds, &tol);
    }
}

/// What saving and opening a document costs when it holds a large imported mesh, which is
/// written as text like everything else in the container.
fn io_tables() {
    println!("\n== A document holding an imported mesh: saved and opened ==");
    println!(
        "  {:>10} {:>12} {:>12} {:>14} {:>12} {:>10}  the two files",
        "triangles", "as text", "written", "written again", "opened", "the file"
    );
    println!("  'written again' is the same document saved once more with what the first save compressed kept,");
    println!("  as the application saves it; the first save through that way costs what 'written' does.");
    let ball = |rings: usize| {
        let around = rings * 2;
        let mut positions = vec![[0.0, 0.0, 50.0]];
        for r in 1..rings {
            let phi = std::f64::consts::PI * r as f64 / rings as f64;
            for s in 0..around {
                let theta = std::f64::consts::TAU * s as f64 / around as f64;
                positions.push([50.0 * phi.sin() * theta.cos(), 50.0 * phi.sin() * theta.sin(), 50.0 * phi.cos()]);
            }
        }
        positions.push([0.0, 0.0, -50.0]);
        let at = |r: usize, s: usize| (1 + (r - 1) * around + s % around) as u32;
        let last = positions.len() as u32 - 1;
        let mut triangles = Vec::new();
        for s in 0..around {
            triangles.push([0, at(1, s), at(1, s + 1)]);
            triangles.push([last, at(rings - 1, s + 1), at(rings - 1, s)]);
        }
        for r in 1..rings - 1 {
            for s in 0..around {
                triangles.push([at(r, s), at(r + 1, s), at(r + 1, s + 1)]);
                triangles.push([at(r, s), at(r + 1, s + 1), at(r, s + 1)]);
            }
        }
        fieldform_scene::MeshData {
            name: "ball".into(),
            positions,
            triangles,
            tolerance_mm: None,
            open_edges: 0,
            source: None,
            edges: Vec::new(),
        }
    };
    for rings in [160usize, 500] {
        let mut doc = Document::new();
        let mesh = ball(rings);
        let triangles = mesh.triangles.len();
        doc.add_mesh(mesh);
        let path = std::env::temp_dir().join(format!("kernel-audit-{rings}.fform"));

        let started = Instant::now();
        let archive = fieldform_io::to_archive(&doc).expect("a document becomes an archive");
        let as_text = ms(started);
        let started = Instant::now();
        archive.write(&path).expect("the archive is written");
        let written = ms(started);
        let plain = std::fs::read(&path).expect("the file is there");

        // The same document again, as an autosave a minute later finds it: made into an archive
        // afresh, and written with the large entries it has not changed copied in.
        let mut kept = fieldform_io::Compressed::default();
        archive.write_keeping(&path, &mut kept).expect("the archive is written, and kept");
        let started = Instant::now();
        let again = fieldform_io::to_archive(&doc).expect("a document becomes an archive");
        again.write_keeping(&path, &mut kept).expect("the archive is written from what was kept");
        let written_again = ms(started);
        let same = std::fs::read(&path).expect("the file is there") == plain;

        let started = Instant::now();
        let opened = fieldform_io::open(&path).map(|_| ms(started));
        let size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        let _ = std::fs::remove_file(&path);
        println!(
            "  {triangles:>10} {as_text:>10.0}ms {written:>10.0}ms {written_again:>12.0}ms {:>10.0}ms {:>8.1}MB  {}",
            opened.expect("the document opens again"),
            size as f64 / 1e6,
            if same { "the same to the byte" } else { "DIFFERENT" },
        );
    }
}

/// A mesh as one number, so two runs can be told apart: every position's bits and every triangle.
fn fingerprint(mesh: &fieldform_field::FieldMesh) -> u64 {
    // FNV-1a, which is enough to say "the same" or "not" and needs nothing brought in.
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut eat = |v: u64| {
        for byte in v.to_le_bytes() {
            h ^= u64::from(byte);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for p in &mesh.positions {
        eat(p.x.to_bits());
        eat(p.y.to_bits());
        eat(p.z.to_bits());
    }
    for t in &mesh.triangles {
        eat(u64::from(t[0]) | u64::from(t[1]) << 32);
        eat(u64::from(t[2]));
    }
    h
}

/// Whether the same body meshes to the same mesh twice, stage by stage.
fn repeat_tables() {
    println!("\n== The same tessellation twice: is each stage's mesh the same mesh? ==");
    let (doc, graph, half) = capped_gyroid();
    let tol = MeshDetail::Coarse.tolerance(half * 2.0);
    let field =
        GraphField::compile_graph(&doc, &graph, (tol.min_cell_mm * 0.5).max(1e-4)).expect("compiles");
    let pad = tol.min_cell_mm;
    let bounds = (
        Point3::new(-half - pad, -half - pad, -half - pad),
        Point3::new(half + pad, half + pad, half + pad),
    );
    let run = || {
        let mut prints = Vec::new();
        let mut mesh = mesh_field_adaptive(&field, bounds, &tol);
        prints.push(("tree + contour", fingerprint(&mesh), mesh.triangles.len()));
        weld(&mut mesh, tol.min_cell_mm * 1e-6);
        prints.push(("weld", fingerprint(&mesh), mesh.triangles.len()));
        relax(&mut mesh, &field, tol.chord_mm);
        prints.push(("relax", fingerprint(&mesh), mesh.triangles.len()));
        improve_shape(&mut mesh, &field, tol.chord_mm);
        prints.push(("flip", fingerprint(&mesh), mesh.triangles.len()));
        simplify(&mut mesh, &field, tol.chord_mm);
        prints.push(("reduce", fingerprint(&mesh), mesh.triangles.len()));
        prints
    };
    let (first, second) = (run(), run());
    println!("  {:<16} {:>18} {:>18} {:>10}", "stage", "first run", "second run", "");
    for (a, b) in first.iter().zip(&second) {
        println!(
            "  {:<16} {:>18x} {:>18x} {:>10}",
            a.0,
            a.1,
            b.1,
            if a.1 == b.1 { "the same" } else { "DIFFERENT" }
        );
    }
}

fn main() {
    let what = std::env::args().nth(1).unwrap_or_else(|| "all".to_string());
    println!(
        "Machine: {} logical cores.",
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(0)
    );
    // `mesh` is the run short enough to repeat; `mesh-large` is the size a Full export is, and
    // `mesh-reduce` adds the reduce pass, which is minutes.
    if what.starts_with("mesh") || what == "all" {
        mesh_tables(what == "mesh-large", what == "mesh-reduce");
    }
    if what == "reduce" || what == "all" {
        reduce_tables();
    }
    if what == "floor" || what == "all" {
        floor_tables();
    }
    if what == "leaves" || what == "all" {
        leaf_tables();
    }
    if what == "crossings" || what == "all" {
        crossing_tables();
    }
    if what == "repeat" || what == "all" {
        repeat_tables();
    }
    if what == "solve" || what == "all" {
        solve_tables();
    }
    if what == "uniform" || what == "all" {
        uniform_tables();
    }
    if what == "pattern" || what == "all" {
        pattern_tables();
    }
    if what == "io" || what == "all" {
        io_tables();
    }
    if what == "export" || what == "all" {
        export_tables();
    }
}

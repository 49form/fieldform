// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! What building a cage's field costs, on one thread and on all of them.
//!
//! **Written because the build was on one thread and nobody had looked.** A bake fans out over
//! every core and a tessellation does; the field they both read is made first, by the thread
//! that asked, and for a document of five sculpted cages of up to a million triangles each that
//! was two and a half seconds on the interface's own thread before anything was drawn -- the same
//! on a machine of sixteen threads as on one of one. It is four things in turn: the limit
//! surface sampled, the samples that fall on one point welded, each vertex's and edge's normal
//! for the sign summed, and the search tree built.
//!
//! Each stage here is run in a pool of one thread and in the whole pool, turn about, the least
//! of the rounds; `x` is the first over the second. Read a row against the rows of its own run.
//!
//! **And five cages' fields, one after another and side by side**, both in the whole pool: a
//! part of several bodies builds a field a body, and the viewport's rebuild built them in turn.
//! Side by side, what each still does on one thread is done on five.
//!
//! Run with: `cargo run --release -p fieldform-field --example field_build_cost [divisions] [levels]`

use std::time::Instant;

use fieldform_cage::Cage;
use fieldform_field::MeshField;
use fieldform_subd::LimitSurface;
use rayon::prelude::*;

const ROUNDS: usize = 3;

/// Two ways of doing one thing, turn about: the least of each in milliseconds.
fn turn_about(first: impl Fn(), second: impl Fn()) -> (f64, f64) {
    let timed = |work: &dyn Fn()| {
        let started = Instant::now();
        work();
        started.elapsed().as_secs_f64() * 1e3
    };
    let mut least = (f64::INFINITY, f64::INFINITY);
    for round in 0..ROUNDS {
        let (a, b) = if round % 2 == 0 {
            let a = timed(&first);
            (a, timed(&second))
        } else {
            let b = timed(&second);
            (timed(&first), b)
        };
        least = (least.0.min(a), least.1.min(b));
    }
    least
}

/// `work` in a pool of one thread and in the whole pool, turn about: the least of each in
/// milliseconds.
fn both_ways<T: Send>(alone: &rayon::ThreadPool, work: impl Fn() -> T + Sync) -> (f64, f64) {
    turn_about(|| drop(alone.install(&work)), || drop(work()))
}

fn main() {
    let mut numbers = std::env::args().skip(1).filter_map(|a| a.parse::<usize>().ok());
    let divisions = numbers.next().unwrap_or(3);
    let levels = numbers.next().unwrap_or(5);
    let alone = rayon::ThreadPoolBuilder::new().num_threads(1).build().expect("a pool of one thread");
    let cage = fieldform_subd::subdivide_n(&Cage::cube_of(1000.0), divisions).expect("a cube divides");
    let tessellation = LimitSurface::new(&cage).tessellate(levels);
    println!(
        "Machine: {} threads. A cube divided {divisions} times, {} faces, sampled at level {levels}: {} triangles.",
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(0),
        cage.face_count(),
        tessellation.triangles.len(),
    );
    println!("  {:<44} {:>10} {:>10} {:>6}", "stage", "one thread", "all", "x");
    let row = |name: &str, (one, all): (f64, f64)| {
        println!("  {name:<44} {one:>8.0}ms {all:>8.0}ms {:>6.1}", one / all);
    };

    row("the limit surface sampled and welded", both_ways(&alone, || LimitSurface::new(&cage).tessellate(levels)));
    // A cage's field whole: the sampling again, since nothing holds the last one, then the
    // weld of coincident samples, the normals and the tree.
    row("a cage's field, all of it", both_ways(&alone, || MeshField::from_cage(&cage, levels).expect("a cube bakes")));
    // An imported mesh's field: the closed check, the normals and the tree, with no sampling.
    let (positions, triangles) = (tessellation.positions.clone(), tessellation.triangles.clone());
    row(
        "the same triangles as an imported mesh's field",
        both_ways(&alone, || MeshField::from_mesh(positions.clone(), triangles.clone()).expect("a closed mesh")),
    );

    // Five cages no two alike, so that none is handed another's tessellation.
    let cages: Vec<Cage> = (0..5)
        .map(|k| fieldform_subd::subdivide_n(&Cage::cube_of(1000.0 + 10.0 * k as f64), divisions).expect("a cube divides"))
        .collect();
    let field = |cage: &Cage| MeshField::from_cage(cage, levels).expect("a cube bakes");
    let (in_turn, together) = turn_about(
        || drop(cages.iter().map(field).collect::<Vec<_>>()),
        || drop(cages.par_iter().map(field).collect::<Vec<_>>()),
    );
    println!("  {:<44} {:>10} {:>10} {:>6}", "", "in turn", "together", "x");
    println!("  {:<44} {in_turn:>8.0}ms {together:>8.0}ms {:>6.1}", "five such cages' fields, on every thread", in_turn / together);
}

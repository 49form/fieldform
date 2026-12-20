// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! What a document's units cost the driver to compile, beside what its one shader costs.
//!
//! The generator cuts a part into units, each a program of its own (`generate_units`). This
//! opens a document, makes both, and times three things, turn about, the least of the rounds:
//! the part's one shader with its entries side by side, as the application compiles it; each
//! unit alone on one thread, which is what the estimate that cut them is an estimate of; and
//! every unit's every pipeline as a job on one list on every thread. Every compile is salted,
//! so the driver's cache answers none.
//!
//! The table of units is the one to read for the estimate: a kind of body whose weight is wrong
//! shows as a row whose two columns disagree.
//!
//! `--dump <folder>` writes the texts as `side_by_side_compile` reads them -- `whole.wgsl` and a
//! `unit-NN.wgsl` each -- so that its thread counts, its controls and its split processes can be
//! run on real units.
//!
//! `--cut` prints how each document named is cut and compiles nothing, for a survey of many.
//!
//! Run with: `cargo run --release -p fieldform-gpu --example unit_compile_cost -- <document.fform>`

use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

use fieldform_gpu::{generate, generate_units, UnitProgram, PROGRAM_S};

const ROUNDS: usize = 3;
const ENTRIES: [&str; 3] = ["march", "hit_normals", "occlude"];

/// A number no compile of this run has used.
static NEXT_SALT: AtomicU32 = AtomicU32::new(0);

/// `text` as the renderer hands it to the driver where every section has its bake, with `salt`
/// in the march's one reading and at the head of every entry point, as `document_cost` salts.
fn salted_with(text: &str, salt: u32) -> String {
    let text = text.replacen(
        "    return profile_distance(index, q); // unbaked-section-walk",
        "    return 1e30; // every section has its bake; see the renderer",
        1,
    );
    assert_eq!(text.matches("    let d = field(p);").count(), 1, "the march reads the field once");
    let text = text.replace("    let d = field(p);", &format!("    let d = field(p) + {:.1}e-30;", salt as f64));
    let guard = format!("\n    if params[0] == {:.6e} {{ return; }}", -(1.0e30 + salt as f64 * 1.0e24));
    let mut guarded = String::with_capacity(text.len() + 1024);
    let mut rest = text.as_str();
    while let Some(at) = rest.find("@compute") {
        let open = at + rest[at..].find('{').expect("an entry point has a body");
        guarded.push_str(&rest[..=open]);
        guarded.push_str(&guard);
        rest = &rest[open + 1..];
    }
    guarded.push_str(rest);
    guarded
}

fn salted(text: &str) -> String {
    salted_with(text, 8 + NEXT_SALT.fetch_add(1, Ordering::Relaxed) % 999_000)
}

fn module(device: &wgpu::Device, text: &str) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("a shader"),
        source: wgpu::ShaderSource::Wgsl(salted(text).into()),
    })
}

fn pipeline(device: &wgpu::Device, module: &wgpu::ShaderModule, entry: &str) {
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let _pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: None,
        module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    });
    if let Some(error) = pollster::block_on(scope.pop()) {
        panic!("{entry} was refused: {error}");
    }
}

/// One shader, its entries side by side on a thread each: the wall time in milliseconds.
fn side_by_side(device: &wgpu::Device, text: &str) -> f64 {
    let started = Instant::now();
    let module = module(device, text);
    std::thread::scope(|threads| {
        for entry in ENTRIES {
            let module = &module;
            threads.spawn(move || pipeline(device, module, entry));
        }
    });
    started.elapsed().as_secs_f64() * 1e3
}

/// One shader, its entries one after another on this thread: milliseconds.
fn alone(device: &wgpu::Device, text: &str) -> f64 {
    let started = Instant::now();
    let module = module(device, text);
    for entry in ENTRIES {
        pipeline(device, &module, entry);
    }
    started.elapsed().as_secs_f64() * 1e3
}

/// Every pipeline of every text a job of its own, off one list, on `threads` threads.
fn listed(device: &wgpu::Device, texts: &[&str], threads: usize) -> f64 {
    let modules: Vec<OnceLock<wgpu::ShaderModule>> = texts.iter().map(|_| OnceLock::new()).collect();
    let next = AtomicUsize::new(0);
    let started = Instant::now();
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| loop {
                let job = next.fetch_add(1, Ordering::Relaxed);
                let Some(text) = texts.get(job / ENTRIES.len()) else { break };
                let made = modules[job / ENTRIES.len()].get_or_init(|| module(device, text));
                pipeline(device, made, ENTRIES[job % ENTRIES.len()]);
            });
        }
    });
    started.elapsed().as_secs_f64() * 1e3
}

/// The kinds of a unit's bodies, counted: "3 Loft, 1 Sphere".
fn kinds(graph: &fieldform_scene::Graph, unit: &UnitProgram) -> String {
    let mut counts: Vec<(String, usize)> = Vec::new();
    for body in &unit.unit.bodies {
        let name = graph
            .node(*body)
            .map(|node| format!("{node:?}").split(|c: char| !c.is_alphanumeric()).next().unwrap_or("?").to_string())
            .unwrap_or_default();
        match counts.iter_mut().find(|(kind, _)| *kind == name) {
            Some((_, n)) => *n += 1,
            None => counts.push((name, 1)),
        }
    }
    counts.iter().map(|(kind, n)| format!("{n} {kind}")).collect::<Vec<_>>().join(", ")
}

/// How each document named is cut, a line a part, and nothing compiled.
fn survey(paths: &[String]) {
    let (mut parts, mut cut) = (0, 0);
    for path in paths {
        let Ok((doc, _)) = fieldform_io::open(std::path::Path::new(path)) else {
            println!("{path}: does not open");
            continue;
        };
        for part in doc.parts.values() {
            let units = fieldform_gpu::units_of(&doc, &part.graph);
            let bodies = doc.folded_bodies(&part.graph).len();
            if bodies == 0 {
                continue;
            }
            parts += 1;
            cut += usize::from(units.len() > 1);
            let heaviest = units.iter().map(|unit| unit.estimate_s).fold(0.0, f64::max);
            let all: f64 = units.iter().map(|unit| unit.estimate_s).sum();
            println!(
                "{:>3} bodies {:>3} units  heaviest {heaviest:>5.2} s  all {all:>6.2} s  {}",
                bodies,
                units.len(),
                std::path::Path::new(path).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default(),
            );
        }
    }
    println!("{cut} of {parts} parts with a body are cut into more than one unit");
}

fn main() {
    let named: Vec<String> = std::env::args().skip(1).collect();
    if named.first().map(String::as_str) == Some("--cut") {
        survey(&named[1..]);
        return;
    }
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("usage: unit_compile_cost <document.fform> [--dump <folder>]");
    let dump = (args.next().as_deref() == Some("--dump")).then(|| args.next().expect("a folder to write to"));
    let (doc, _) = fieldform_io::open(std::path::Path::new(&path)).expect("the document opens");
    NEXT_SALT.store(
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.subsec_nanos() % 900_000).unwrap_or(1),
        Ordering::Relaxed,
    );

    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .expect("an adapter");
    let (device, _queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: fieldform_gpu::required_limits(&adapter),
        ..Default::default()
    }))
    .expect("a device");
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    println!("{} on {:?}; {threads} threads on this machine", adapter.get_info().name, adapter.get_info().backend);

    for part in doc.parts.values() {
        let graph = &part.graph;
        let whole = match generate(&doc, graph) {
            Ok(program) => program,
            Err(e) => {
                println!("part \"{}\" does not generate: {e}", part.name);
                continue;
            }
        };
        let units = generate_units(&doc, graph, &[]).expect("a part that generates has units that do");
        println!(
            "\n=== part \"{}\": {} bodies in {} units; the one shader {} lines ===",
            part.name,
            doc.folded_bodies(graph).len(),
            units.len(),
            whole.source.lines().count(),
        );
        if let Some(folder) = &dump {
            let folder = std::path::Path::new(folder);
            std::fs::create_dir_all(folder).expect("the folder can be made");
            std::fs::write(folder.join("whole.wgsl"), salted_with(&whole.source, 7)).expect("written");
            for (k, unit) in units.iter().enumerate() {
                std::fs::write(folder.join(format!("unit-{k:02}.wgsl")), salted_with(&unit.program.source, 7))
                    .expect("written");
            }
            println!("wrote whole.wgsl and {} unit texts to {}", units.len(), folder.display());
        }

        if units.len() == 1 {
            // Nothing to compare: the unit is the part's own shader.
            let took = (0..ROUNDS).map(|_| side_by_side(&device, &whole.source)).fold(f64::INFINITY, f64::min);
            println!(
                "  one unit, the part's own shader: {:.2} s estimated on one thread, {:.2} s with its entries side by side",
                units[0].unit.estimate_s,
                took / 1e3,
            );
            continue;
        }
        // The first pipeline a process asks for pays for the driver's own start.
        alone(&device, &units[0].program.source);
        let texts: Vec<&str> = units.iter().map(|unit| unit.program.source.as_str()).collect();
        let mut least_whole = f64::INFINITY;
        let mut least_listed = f64::INFINITY;
        let mut least_alone = vec![f64::INFINITY; units.len()];
        for round in 0..ROUNDS {
            let mut whole_now = || least_whole = least_whole.min(side_by_side(&device, &whole.source));
            if round % 2 == 0 {
                whole_now();
            }
            for (slot, text) in least_alone.iter_mut().zip(&texts) {
                *slot = slot.min(alone(&device, text));
            }
            least_listed = least_listed.min(listed(&device, &texts, threads));
            if round % 2 == 1 {
                whole_now();
            }
        }

        println!("  {:<5} {:<34} {:>10} {:>12}", "unit", "bodies", "estimate", "alone, one");
        for (k, (unit, took)) in units.iter().zip(&least_alone).enumerate() {
            println!("  {k:<5} {:<34} {:>8.2} s {:>10.2} s", kinds(graph, unit), unit.unit.estimate_s, took / 1e3);
        }
        let summed: f64 = least_alone.iter().sum();
        println!("  every program carries {PROGRAM_S:.2} s of that whatever it draws");
        println!(
            "  the one shader, its entries side by side {:>8.2} s\n  the units, one thread                     {:>8.2} s\n  the units, a list on {threads:>2} threads           {:>8.2} s  ({:.1} times sooner than the one shader)",
            least_whole / 1e3,
            summed / 1e3,
            least_listed / 1e3,
            least_whole / least_listed,
        );
    }
}

// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! Whether a driver compiles many shaders side by side in the time of the longest.
//!
//! **Written because a proposal rested on a number nobody had taken.** A part's bodies compiled
//! each as a shader of its own cost, added up, less than the one shader of them all where the
//! bodies are heavy -- and "compiled side by side they would show in the time one takes" was
//! then read off the longest of them, as though sixteen compiles on sixteen threads were one.
//! The application compiles a shader's entry points side by side already, three or four at once;
//! this asks the same of sixteen shaders with three entries each, on one device, which is what
//! a shader a body would do on opening a document.
//!
//! It is handed shader texts and nothing else, so it knows no document: `document_cost` writes
//! the text it compiles when `FIELDFORM_DUMP_WGSL` names a file, and `FIELDFORM_SALT=7` makes
//! the salt in it the one this example looks for and replaces, new for every compile, so that
//! the driver's cache answers none of them.
//!
//! Three arms, turn about, the least of the rounds:
//!
//! - **whole**: the first text, which is every body in one shader.
//! - **apart, in turn**: each of the others, one after another -- its entries side by side, as
//!   the application makes them.
//! - **apart, side by side**: all of the others at once, on `FIELDFORM_WORKERS` threads' worth
//!   of shaders at a time (every one, when unset).
//!
//! **And how the wait falls as threads are added**, which is the question a machine of more
//! cores asks: `FIELDFORM_THREADS=1,2,4,8,16` leaves the three arms out and makes every pipeline
//! of every body a job of its own on one list, taken by that many threads -- a shader's module
//! made by whichever of its jobs comes first. Each count in turn, the order turned round every
//! round, since a processor that has been busy on every core reads slower for a while after.
//!
//! **With a control, because a curve that flattens has two explanations.** Eight threads on
//! eight cores are not eight times one thread on a machine that runs one core faster than it
//! runs all of them, and that is the machine's doing and no driver's. `FIELDFORM_CONTROL=spin`
//! puts arithmetic that touches no memory in each job's place and `sort` a sort of a few
//! megabytes: work with no lock in it and nothing shared, on the same list and the same threads.
//! Where the pipelines' curve lies on the control's, the processor is the limit; where it lies
//! under, something is being waited for.
//!
//! **And what starting a still's pipelines early would do to the first picture.** The
//! application makes the draft's pipelines, draws, and makes the still's when a still first asks:
//! `FIELDFORM_PHASES="march,hit_normals,skip_build;occlude,reflect_march,reflect_normals"` times
//! the first text that way, the second group begun when the first has landed, and with every
//! entry begun at once, and says in each when the draft's landed and when everything had. An
//! entry the text does not declare is left out. `FIELDFORM_LOAD=14,sort` keeps that many threads
//! on a control's work for as long as the compiles run, and `FIELDFORM_LOAD=14,bake` keeps a pool
//! of that many on the thing itself: a cage of 786 thousand triangles baked at 128 cells, over
//! and over, which is what the application's settle bake is to a shader compiling beside it.
//! `FIELDFORM_LOAD_YIELDS=1` has that bake begin no slab while the first group is being made,
//! which is how the application's now waits.
//!
//! Run with: `cargo run --release -p fieldform-gpu --example side_by_side_compile -- \
//!     <whole.wgsl> <body.wgsl>...`

use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

/// The salt `document_cost` was told to write, as it stands in the text.
const SALT_WRITTEN: u32 = 7;
const ROUNDS: usize = 3;

/// A number no compile of this run has used.
static NEXT_SALT: AtomicU32 = AtomicU32::new(0);

fn reading(salt: u32) -> String {
    format!("    let d = field(p) + {:.1}e-30;", salt as f64)
}

fn guard(salt: u32) -> String {
    format!("if params[0] == {:.6e} {{ return; }}", -(1.0e30 + salt as f64 * 1.0e24))
}

/// `text` with a salt of its own in the march's reading and at the head of every entry.
fn salted(text: &str) -> String {
    // Under a million, as the guard's six places can tell apart.
    let salt = 8 + NEXT_SALT.fetch_add(1, Ordering::Relaxed) % 999_000;
    assert_eq!(text.matches(&reading(SALT_WRITTEN)).count(), 1, "the text was written with FIELDFORM_SALT={SALT_WRITTEN}");
    assert!(text.contains(&guard(SALT_WRITTEN)), "every entry carries the guard");
    text.replace(&reading(SALT_WRITTEN), &reading(salt)).replace(&guard(SALT_WRITTEN), &guard(salt))
}

/// One shader made: its module, then its entries side by side. The wall time of each entry, in
/// milliseconds. A text the validator refuses stops the run, since a row without it is no row.
fn compile(device: &wgpu::Device, text: &str, entries: &[String]) -> Vec<f64> {
    let source = salted(text);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("a shader"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    std::thread::scope(|threads| {
        let made: Vec<_> = entries
            .iter()
            .map(|entry| {
                let module = &module;
                threads.spawn(move || {
                    let started = Instant::now();
                    // An error scope's stack is its thread's.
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
                    started.elapsed().as_secs_f64() * 1000.0
                })
            })
            .collect();
        made.into_iter().map(|thread| thread.join().expect("a compile")).collect()
    })
}

/// What stands in a pipeline's place in a control run: work of a fixed size that waits for
/// nothing and shares nothing.
#[derive(Clone, Copy, PartialEq)]
enum Control {
    /// Arithmetic in registers.
    Spin,
    /// A sort of four megabytes, three times: memory's share of the answer.
    Sort,
}

impl Control {
    fn work(self, job: usize) {
        let mut x = 0x9E37_79B9_7F4A_7C15_u64 ^ job as u64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        match self {
            Control::Spin => {
                let mut sum = 0.0_f64;
                for _ in 0..60_000_000_u32 {
                    sum += ((next() >> 11) as f64).sqrt();
                }
                std::hint::black_box(sum);
            }
            Control::Sort => {
                for _ in 0..3 {
                    let mut values: Vec<u64> = (0..500_000).map(|_| next()).collect();
                    values.sort_unstable();
                    std::hint::black_box(&values);
                }
            }
        }
    }
}

/// [`flat`]'s list and threads with `control`'s work in every job's place.
fn flat_control(jobs: usize, threads: usize, control: Control) -> f64 {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let started = Instant::now();
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| loop {
                let job = next.fetch_add(1, Ordering::Relaxed);
                if job >= jobs {
                    break;
                }
                control.work(job);
            });
        }
    });
    started.elapsed().as_secs_f64() * 1000.0
}

/// One shader's entries in two groups, a thread an entry: the second group begun when the
/// first has landed, or `together` with it. When the first group had landed and when both had,
/// in milliseconds from the module's being asked for.
fn staged(
    device: &wgpu::Device,
    text: &str,
    first: &[String],
    second: &[String],
    together: bool,
    drafting: &std::sync::atomic::AtomicBool,
) -> (f64, f64) {
    drafting.store(true, Ordering::Release);
    let started = Instant::now();
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("a shader"),
        source: wgpu::ShaderSource::Wgsl(salted(text).into()),
    });
    let make = |entry: &String| {
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let _pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: None,
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        });
        if let Some(error) = pollster::block_on(scope.pop()) {
            panic!("{entry} was refused: {error}");
        }
        started.elapsed().as_secs_f64() * 1000.0
    };
    let landed = |made: Vec<std::thread::ScopedJoinHandle<'_, f64>>| {
        made.into_iter().map(|thread| thread.join().expect("a compile")).fold(0.0, f64::max)
    };
    let make = &make;
    std::thread::scope(|threads| {
        let firsts: Vec<_> = first.iter().map(|entry| threads.spawn(move || make(entry))).collect();
        if together {
            let seconds: Vec<_> = second.iter().map(|entry| threads.spawn(move || make(entry))).collect();
            let first_landed = landed(firsts);
            drafting.store(false, Ordering::Release);
            (first_landed, first_landed.max(landed(seconds)))
        } else {
            let first_landed = landed(firsts);
            drafting.store(false, Ordering::Release);
            let seconds: Vec<_> = second.iter().map(|entry| threads.spawn(move || make(entry))).collect();
            (first_landed, first_landed.max(landed(seconds)))
        }
    })
}

/// Every pipeline of every body a job of its own, off one list, on `threads` threads. The wall
/// time of the lot in milliseconds, modules and all.
fn flat(device: &wgpu::Device, bodies: &[String], entries: &[String], threads: usize) -> f64 {
    let modules: Vec<std::sync::OnceLock<wgpu::ShaderModule>> = bodies.iter().map(|_| std::sync::OnceLock::new()).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let started = Instant::now();
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| loop {
                let job = next.fetch_add(1, Ordering::Relaxed);
                let (body, entry) = (job / entries.len(), &entries[job % entries.len()]);
                let Some(text) = bodies.get(body) else { break };
                let module = modules[body].get_or_init(|| {
                    device.create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("a shader"),
                        source: wgpu::ShaderSource::Wgsl(salted(text).into()),
                    })
                });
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
            });
        }
    });
    started.elapsed().as_secs_f64() * 1000.0
}

/// Every body a job, on `workers` threads, each making its shader's entries side by side on
/// threads of its own, as the application makes one shader's today. The wall time of the lot,
/// and the longest any entry took.
fn nested(device: &wgpu::Device, bodies: &[String], entries: &[String], workers: usize) -> (f64, f64) {
    let started = Instant::now();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let slowest: Vec<f64> = std::thread::scope(|threads| {
        let made: Vec<_> = (0..workers)
            .map(|_| {
                threads.spawn(|| {
                    let mut slowest: f64 = 0.0;
                    loop {
                        let k = next.fetch_add(1, Ordering::Relaxed);
                        let Some(text) = bodies.get(k) else { break slowest };
                        slowest = compile(device, text, entries).into_iter().fold(slowest, f64::max);
                    }
                })
            })
            .collect();
        made.into_iter().map(|thread| thread.join().expect("a worker")).collect()
    });
    (started.elapsed().as_secs_f64() * 1000.0, slowest.into_iter().fold(0.0, f64::max))
}

fn main() {
    let paths: Vec<String> = std::env::args().skip(1).collect();
    assert!(!paths.is_empty(), "usage: side_by_side_compile <whole.wgsl> [<body.wgsl>...]");
    // **As the renderer compiles it, not as it was generated.** Where every section has its bake
    // the renderer takes the outline's walk out of the normal pass before the driver sees it,
    // and `document_cost` writes the text before that. These documents' sections all bake;
    // `FIELDFORM_WALKS=1` leaves the walk in for one whose do not.
    let walks = std::env::var_os("FIELDFORM_WALKS").is_some();
    let texts: Vec<String> = paths
        .iter()
        .map(|path| {
            let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
            if walks {
                text
            } else {
                text.replacen(
                    "    return profile_distance(index, q); // unbaked-section-walk",
                    "    return 1e30; // every section has its bake; see the renderer",
                    1,
                )
            }
        })
        .collect();
    let entries: Vec<String> = std::env::var("FIELDFORM_ENTRIES")
        .unwrap_or_else(|_| "march,hit_normals,occlude".to_string())
        .split(',')
        .map(str::to_string)
        .collect();
    let (whole, bodies) = texts.split_first().expect("a whole and its bodies");
    let workers = std::env::var("FIELDFORM_WORKERS").ok().and_then(|n| n.parse::<usize>().ok()).unwrap_or(bodies.len()).max(1);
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
    let info = adapter.get_info();
    println!(
        "{} on {:?}; {} bodies, entries {}, {} at a time, {} threads on this machine",
        info.name,
        info.backend,
        bodies.len(),
        entries.join(" "),
        workers,
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(0),
    );
    // The first pipeline a process asks for pays for the driver's own start.
    compile(&device, bodies.first().unwrap_or(whole), &entries[..1]);

    if let Ok(phases) = std::env::var("FIELDFORM_PHASES") {
        let (first, second) = phases.split_once(';').expect("two groups of entries, a semicolon between");
        let declared = |group: &str| -> Vec<String> {
            group.split(',').map(str::trim).filter(|e| whole.contains(&format!("fn {e}("))).map(str::to_string).collect()
        };
        let (first, second) = (declared(first), declared(second));
        // Threads kept busy beside the compiles, for as long as the rounds run.
        let load = std::env::var("FIELDFORM_LOAD").ok().map(|load| {
            let (threads, kind) = load.split_once(',').expect("a count of threads, a comma, and spin, sort or bake");
            let control = match kind {
                "spin" => Some(Control::Spin),
                "sort" => Some(Control::Sort),
                "bake" => None,
                other => panic!("no load named {other}"),
            };
            (threads.parse::<usize>().expect("a count of threads"), control)
        });
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        // Whether the first group is being made, and whether the bake waits while it is.
        let drafting = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let yields = std::env::var_os("FIELDFORM_LOAD_YIELDS").is_some();
        let mut loaded: Vec<std::thread::JoinHandle<()>> = load
            .iter()
            .filter_map(|&(threads, control)| control.map(|control| (threads, control)))
            .flat_map(|(threads, control)| (0..threads).map(move |k| (k, control)))
            .map(|(k, control)| {
                let stop = stop.clone();
                std::thread::spawn(move || {
                    let mut job = k;
                    while !stop.load(Ordering::Relaxed) {
                        control.work(job);
                        job += 1;
                    }
                })
            })
            .collect();
        if let Some((threads, None)) = load {
            // The bake itself, in a pool of its own as the application's is: a cube divided
            // three times and sampled at level 5, baked at 128 cells with the band the viewport
            // gives a leaf, begun again as often as it ends.
            let cage = fieldform_subd::subdivide_n(&fieldform_cage::Cage::cube_of(1000.0), 3).expect("a cube divides");
            let field = fieldform_field::CageField::from_cage(&cage, 5).expect("a cube bakes");
            let reach = 800.0;
            let bounds = (nalgebra::Point3::new(-reach, -reach, -reach), nalgebra::Point3::new(reach, reach, reach));
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().expect("a pool for the bake");
            let (stop, drafting) = (stop.clone(), drafting.clone());
            loaded.push(std::thread::spawn(move || {
                let stopped = || {
                    while yields && drafting.load(Ordering::Acquire) && !stop.load(Ordering::Relaxed) {
                        std::thread::sleep(std::time::Duration::from_millis(2));
                    }
                    stop.load(Ordering::Relaxed)
                };
                pool.install(|| {
                    while !stopped() {
                        let _ = fieldform_gpu::BakedField::new_cancellable(&field, bounds, 128, reach * 2.0 * 3f64.sqrt() * 0.15, &stopped);
                    }
                });
            }));
        }
        if let Some((threads, _)) = load {
            println!("{threads} threads kept busy beside every compile");
        }
        let mut least = [f64::INFINITY; 4];
        for round in 0..ROUNDS {
            let in_turn = |least: &mut [f64; 4]| {
                let (landed, all) = staged(&device, whole, &first, &second, false, &drafting);
                println!("round {round}: the second group after the first: the first landed at {landed:.0} ms, both at {all:.0}");
                (least[0], least[1]) = (least[0].min(landed), least[1].min(all));
            };
            let at_once = |least: &mut [f64; 4]| {
                let (landed, all) = staged(&device, whole, &first, &second, true, &drafting);
                println!("round {round}: both groups at once:                 the first landed at {landed:.0} ms, both at {all:.0}");
                (least[2], least[3]) = (least[2].min(landed), least[3].min(all));
            };
            if round % 2 == 0 {
                in_turn(&mut least);
                at_once(&mut least);
            } else {
                at_once(&mut least);
                in_turn(&mut least);
            }
        }
        stop.store(true, Ordering::Relaxed);
        for thread in loaded {
            let _ = thread.join();
        }
        println!("{} then {}, the least of {ROUNDS} rounds:", first.join(" "), second.join(" "));
        println!("  the second group after the first  first landed {:>7.0} ms  both {:>7.0} ms", least[0], least[1]);
        println!("  both groups at once               first landed {:>7.0} ms  both {:>7.0} ms", least[2], least[3]);
        return;
    }

    if let Ok(list) = std::env::var("FIELDFORM_THREADS") {
        let counts: Vec<usize> = list.split(',').filter_map(|n| n.trim().parse().ok()).filter(|n| *n > 0).collect();
        let control = match std::env::var("FIELDFORM_CONTROL").as_deref() {
            Ok("spin") => Some(Control::Spin),
            Ok("sort") => Some(Control::Sort),
            Ok(other) => panic!("no control named {other}"),
            Err(_) => None,
        };
        // `FIELDFORM_NESTED=5,16`: beside each count, that many bodies at a time with a thread an
        // entry under each, in the same rotation, so the two ways of sharing the work out are
        // read off one sitting.
        let nests: Vec<usize> = std::env::var("FIELDFORM_NESTED")
            .map(|list| list.split(',').filter_map(|n| n.trim().parse().ok()).filter(|n| *n > 0).collect())
            .unwrap_or_default();
        let mut least = vec![f64::INFINITY; counts.len()];
        let mut least_nested = vec![f64::INFINITY; nests.len()];
        for round in 0..ROUNDS {
            let mut order: Vec<usize> = (0..counts.len() + nests.len()).collect();
            if round % 2 == 1 {
                order.reverse();
            }
            for k in order {
                if let Some(&workers) = k.checked_sub(counts.len()).and_then(|k| nests.get(k)) {
                    let (took, _) = nested(&device, bodies, &entries, workers);
                    println!("round {round}: {workers} bodies at a time, a thread an entry, {took:.0} ms");
                    least_nested[k - counts.len()] = least_nested[k - counts.len()].min(took);
                    continue;
                }
                let took = match control {
                    Some(control) => flat_control(bodies.len() * entries.len(), counts[k], control),
                    None => flat(&device, bodies, &entries, counts[k]),
                };
                println!("round {round}: {} threads {took:.0} ms", counts[k]);
                least[k] = least[k].min(took);
            }
        }
        for (workers, took) in nests.iter().zip(&least_nested) {
            println!("  {workers:>3} bodies at a time, a thread an entry  {took:>7.0} ms");
        }
        println!(
            "{} {}, the least of {ROUNDS} rounds:",
            bodies.len() * entries.len(),
            if control.is_some() { "jobs of the control" } else { "pipelines" }
        );
        for (count, took) in counts.iter().zip(&least) {
            println!("  {count:>3} threads  {took:>7.0} ms  {:.2} times one thread's", least[0] / took);
        }
        return;
    }

    let ms = |since: Instant| since.elapsed().as_secs_f64() * 1000.0;
    let mut least = [f64::INFINITY; 5];
    for round in 0..ROUNDS {
        let started = Instant::now();
        let parts = compile(&device, whole, &entries);
        let whole_ms = ms(started);

        let started = Instant::now();
        let alone: Vec<Vec<f64>> = bodies.iter().map(|text| compile(&device, text, &entries)).collect();
        let turn_ms = ms(started);
        let longest = alone.iter().map(|body| body.iter().cloned().fold(0.0, f64::max)).fold(0.0, f64::max);

        let (side_ms, slowest) = nested(&device, bodies, &entries, workers);

        println!(
            "round {round}: whole {whole_ms:.0} ms ({}); apart in turn {turn_ms:.0} ms, the longest entry {longest:.0}; \
             apart side by side {side_ms:.0} ms, the longest entry {slowest:.0}",
            parts.iter().map(|p| format!("{p:.0}")).collect::<Vec<_>>().join(" / "),
        );
        for (slot, value) in least.iter_mut().zip([whole_ms, turn_ms, longest, side_ms, slowest]) {
            *slot = slot.min(value);
        }
    }
    println!(
        "least of {ROUNDS}: whole {:.0} ms; apart in turn {:.0} ms (longest entry {:.0}); apart side by side {:.0} ms \
         (longest entry {:.0})",
        least[0], least[1], least[2], least[3], least[4],
    );
}

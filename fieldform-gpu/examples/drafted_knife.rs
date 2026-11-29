// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! Where a drafted extrude's thin edge is drawn, against where it is.
//!
//! Reported from a model on screen: an aerofoil extruded with an inward draft, whose trailing
//! edge came out ragged and in the wrong place whenever the view was not at rest. An inward draft
//! reads the section's *inner* contours, and on a thin wedge those end on the section's medial
//! axis: a ridge in the distance, which a grid of samples rounds off and then lowers by its
//! margin. Two things multiply whatever the grid is out by. A wedge of half angle `a` moves its
//! tip `1 / sin(a)` along the chord for every millimetre of depth -- nine times, on the six
//! degrees of this one -- and a draft of angle `b` moves it `1 / tan(b)` along the span, which at
//! one degree is fifty-seven.
//!
//! So this prints, for each extrude of a document and each display rung:
//!
//! - the box the viewport sizes its tolerance from, block by block;
//! - the grid the section is answered from while an edit is in flight and once it settles: its
//!   cell, its margin, how many of its blocks carry a crease, the grid its segment lists lie
//!   on, and how many of the outline's segments an exact read walks;
//! - where the far end's section ends along its chord, read from the outline and from the grid.
//!
//! `cargo run --release -p fieldform-gpu --example drafted_knife -- <doc.fform>`
//!
//! **Measured 2026-11-27** on the reported model: a section 250 mm in chord and 2.7 mm thick at
//! its trailing edge, extruded 460 mm at one degree inward, so its far end is the 8.03 mm contour
//! and its trailing edge has drawn back 62.4 mm.
//!
//! | rung | bake | cell | margin | tip, grid | grid is proud by | and wanders |
//! |---|---|---|---|---|---|---|
//! | Fast | in flight | 13.72 mm | 9.70 mm | 4.6 mm | 25.5 mm | 57.8 mm |
//! | Fast | settled | 3.49 | 2.47 | 50.3 | 11.8 | 22.9 |
//! | Balanced | in flight | 6.94 | 4.91 | 25.9 | 18.4 | 36.5 |
//! | Balanced | settled | 1.75 | 1.24 | 50.8 | 6.0 | 11.8 |
//! | Full | in flight | 4.65 | 3.29 | 46.1 | 12.0 | 27.5 |
//! | Full | settled | 1.17 | 0.83 | 55.8 | 3.9 | 7.8 |
//! | Enchilada | in flight | 4.65 | 3.29 | 46.1 | 12.0 | 27.5 |
//! | Enchilada | settled | 0.59 | 0.41 | 59.8 | 2.1 | 3.8 |
//!
//! Which is the report: the field is right, a still that finishes on the outline draws the edge
//! where it is, and every frame drawn from the grid -- each one while the view turns or an edit is
//! in flight -- draws it millimetres proud and wandering by as much again.
//!
//! **And why the right picture came late.** The still's exact read walks the segments its cell
//! lists, and a block listed every segment within the bake's reach, which followed the 25 mm
//! fillet above this extrude and the display's occlusion to 96 mm: 161 of the outline's 278
//! where the walls are. Listed by what can be nearest to a point of the block, it is 12. The
//! application's own still of this model, 1340 by 990 on the top rung, on a laptop's card, the
//! arms turn about in one binary and the pictures compared byte for byte:
//!
//! | lists | on the card | to the file |
//! |---|---|---|
//! | every segment within the reach | 3.6 to 3.9 s | 5.5 to 6.1 s |
//! | what can be nearest | 1.0 to 1.2 s | 1.6 to 2.0 s |
//! | the grid alone, for scale | 0.2 to 0.3 s | 0.7 s |
//!
//! The first two rows are one picture: no pixel of 5.3 million differs at 2680 by 1980. With the
//! reach held to where a ray lands, 33 mm, the second row was 0.7 s and the picture again the
//! same.
//!
//! **And the lists lie on a grid of their own**, because a list is as long as the segments within
//! a cell of its cell and the bake a picture in flight is drawn from has blocks 37 mm wide: 102
//! segments a list there, where the settled bake's block lists 12. On cells sized to keep a list
//! on the outline to sixteen:
//!
//! | rung | bake | cell | a list's cell | a list on a wall |
//! |---|---|---|---|---|
//! | Fast | in flight | 13.72 mm | 13.7 mm | 26 of 221 segments |
//! | Fast | settled | 3.49 | 7.0 | 14 |
//! | Balanced | in flight | 6.94 | 6.9 | 16 of 278 |
//! | Balanced | settled | 1.75 | 3.5 | 9 |
//! | Full, Enchilada | in flight | 4.65 | 4.6 | 11 |
//! | Full | settled | 1.17 | 4.7 | 11 |
//! | Enchilada | settled | 0.59 | 4.7 | 12 |
//!
//! Which is what lets a moving frame finish on the outline as well. A frame of this model at
//! 720 pixels, the view narrowed to 16 degrees so the part fills it (`document_cost` with
//! `FIELDFORM_FOV=16 FIELDFORM_DISPLAY_READS=1`, the least of three rounds, the arms turn about
//! because another process had the card):
//!
//! | bake | from the grid | on the outline, a block to a list | on the outline, as it is |
//! |---|---|---|---|
//! | settled, 1.66 mm | 12.4 ms | 20.3 ms | 15.5 ms |
//! | in flight, 13.26 mm | 12.3 ms | 45.1 ms | 19.9 ms |
//!
//! and the application's still, with all of it, is 0.3 to 0.4 s on the card beside the grid's
//! 0.2 -- on a later tree than the table above, so not a row of it.
//!
//! **A ray on the outline wants its normal from there too.** `document_cost`'s `FIELDFORM_HITS`
//! judges each hit of a view against the CPU field; at this wing's tip, 205 000 hits, every one
//! on the surface, how many normals stand more than 20 degrees from the field's gradient:
//!
//! | bake | as it was | the samples read without their margin | and the outline near a crease |
//! |---|---|---|---|
//! | settled | 2 309 | 1 820 | 8 |
//! | in flight | 16 907 | 4 466 | 7 |
//!
//! The first step is a boolean's: read a margin down at a hit that stands on the true surface,
//! every baked body is a margin deep in itself, and the hollow fuselage behind this wing -- a
//! body less its own inward offset, 5 mm of wall on a bake 3.3 mm short -- gave its outer face's
//! normal to the cutter. The second is the knife's: the grid's gradient beside the ridge its two
//! walls meet on is a mixture of theirs.
//!
//! **Every table above was taken with the part's box a third too large**, which is the last
//! thing this prints and was the last thing found. The wing is wound 6.5 degrees over its length
//! by a twist, and a twist's box was a ball about its frame's origin out to the untwisted body's
//! furthest corner -- a bound for any winding, so loose for nearly all of them:
//!
//! | | the twist's box | the part's | settled tolerance, top rung | its margin |
//! |---|---|---|---|---|
//! | a ball for any turn | 1153 x 1153 x 1153 mm | 1273 x 1185 x 1185 | 1.66 mm | 0.41 mm |
//! | the turn it makes | 579 x 327 x 97 | 945 x 677 x 160 | 1.23 | 0.31 |
//!
//! and with the box the turn it makes, the grid's edge, for the frames that still fall back to it:
//!
//! | rung | bake | cell | margin | grid is proud by | and wanders |
//! |---|---|---|---|---|---|
//! | Fast | in flight | 10.42 mm | 7.37 mm | 25.7 mm | 56.1 mm |
//! | Fast | settled | 2.60 | 1.84 | 8.3 | 17.0 |
//! | Balanced | in flight | 5.21 | 3.68 | 12.3 | 24.6 |
//! | Balanced | settled | 1.31 | 0.92 | 4.7 | 8.7 |
//! | Full, Enchilada | in flight | 3.47 | 2.46 | 10.3 | 21.1 |
//! | Full | settled | 0.87 | 0.61 | 3.0 | 5.6 |
//! | Enchilada | settled | 0.44 | 0.31 | 1.6 | 2.9 |
//!
//! A finer bake is not free: a frame at 720 pixels finishing on the outline, the part filling it,
//! one binary with the old box and the new turn about, is 15.3 ms against 16.5 settled and 19.5
//! against 21.7 in flight, and the 1600 by 900 frame 32.8 against 33.2.

use fieldform_field::{bake_cells, graph_extent, part_extent, Profile};
use fieldform_scene::Node;
use nalgebra::{Point2, Point3};

/// How finely the section is scanned along its chord and across it, in millimetres.
const SCAN_MM: f64 = 0.05;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (doc, _archive) = fieldform_io::open(std::path::Path::new(&args[1])).expect("the document opens");
    let (_, part) = doc.parts.iter().next().expect("a part");
    let graph = &part.graph;

    let (lo, hi) = part_extent(&doc, graph).as_box().expect("a bounded part");
    let extent = hi - lo;
    println!(
        "The part's box, as the viewport takes it: {:.0} x {:.0} x {:.0} mm, from ({:.0}, {:.0}, {:.0}).",
        extent.x, extent.y, extent.z, lo.x, lo.y, lo.z
    );
    println!("\nEach block's own box, which is where a loose one comes from:\n");
    for (id, node) in graph.nodes() {
        let kind: String = format!("{node:?}").chars().take_while(|c| c.is_alphanumeric()).collect();
        match graph_extent(&doc, graph, id).as_box() {
            Some((l, h)) => {
                let e = h - l;
                println!("  {kind:>10}  {:>7.0} x {:>7.0} x {:>7.0}", e.x, e.y, e.z);
            }
            None => println!("  {kind:>10}  no box"),
        }
    }

    let longest = extent.x.max(extent.y).max(extent.z);
    for (id, node) in graph.nodes() {
        let Node::Extrude { outline, sweep, height, draft, .. } = node else {
            continue;
        };
        let Some(curve) = outline.curve() else {
            continue;
        };
        let height = doc.resolve(height).unwrap_or(0.0);
        let degrees = doc.resolve(draft).unwrap_or(0.0);
        let far = (height * degrees.to_radians().tan()).abs();
        println!(
            "\nAn extrude {height:.0} mm deep, drafted {degrees}\u{b0}: its far end is the section's {far:.2} mm contour."
        );
        let field_reads = fieldform_field::profile_reads_out_to(&doc, graph, id);
        let reads = fieldform_field::reads_widened(field_reads, fieldform_gpu::Occlusion::reach(extent.norm() * 0.5));
        println!(
            "The field reads it from {:.1} to {:.1} mm off its outline, and the display from {:.1} to {:.1}.\n",
            field_reads.0, field_reads.1, reads.0, reads.1
        );
        println!(
            "| rung | bake | tolerance | cell | margin | blocks kept | a list's cell | exact read walks, on a wall | anywhere | tip, outline | tip, grid | grid is proud by | and wanders |"
        );
        println!("|---|---|---|---|---|---|---|---|---|---|---|---|---|");
        let mut reads_agree = true;
        for (rung, cells_across, turn, finer) in
            [("Fast", 64.0, 4.0, 1.0), ("Balanced", 128.0, 2.0, 1.0), ("Full", 192.0, 1.0, 1.0), ("Enchilada", 192.0, 0.5, 2.0)]
        {
            let world = fieldform_field::profile_loop_turning(&doc, curve, turn, sweep.source())
                .expect("a closed profile")
                .points;
            let (origin, normal) = fieldform_field::plane_of(&world).expect("a plane");
            let rotation = fieldform_field::rotation_from_z(normal);
            let into = move |p: Point3<f64>| Point3::from(rotation.inverse_transform_vector(&(p.coords - origin.coords)));
            let scene_tolerance = (longest / cells_across * 0.5).max(1e-4);
            for (bake, tolerance) in [("in flight", scene_tolerance * 4.0), ("settled", scene_tolerance / finer)] {
                let flat = Profile::in_plane(&world, into, tolerance.max(1e-4)).expect("planar");
                let (plo, phi) = flat.bounds();
                let span = (phi - plo).max();
                let Some(cells) = bake_cells(span, tolerance, reads).or_else(|| bake_cells(span, tolerance * 2.0, reads))
                else {
                    println!("| {rung} | {bake} | {tolerance:.2} | walked | | | | | | | | | |");
                    continue;
                };
                // As the application bakes it: the band to what the display reads, the lists to
                // where a ray can land.
                let baked = flat.clone().baked_landing(cells, reads, field_reads);
                let grid = baked.bake().expect("baked");
                let (wide, tall, side, glo) = grid.lists();
                let (kept, all) = grid.stored_blocks();
                let (creased, _) = grid.creased_blocks();
                // A list's length where the walls are, which is where a ray lands and so where
                // the exact read is asked, and over every cell that has one.
                let (mut listed, mut lists, mut on_wall, mut walls) = (0usize, 0usize, 0usize, 0usize);
                for bj in 0..tall {
                    for bi in 0..wide {
                        let n = grid.listed_in(bi, bj).len();
                        if n == 0 {
                            continue;
                        }
                        listed += n;
                        lists += 1;
                        let centre = Point2::new(glo.x + (bi as f64 + 0.5) * side, glo.y + (bj as f64 + 0.5) * side);
                        let reading = flat.walk(centre);
                        if reading <= side && reading >= -far - side {
                            on_wall += n;
                            walls += 1;
                        }
                    }
                }
                reads_agree &= exact_reads_agree(&flat, grid);
                let knife = knife(&flat, grid, far);
                println!(
                    "| {rung} | {bake} | {tolerance:.2} mm | {:.2} mm | {:.2} mm | {kept} of {all}, {creased} creased | {:.1} mm | {:.0} of {} segments | {:.0} | {:.1} mm | {:.1} mm | {:.1} mm | {:.1} mm |",
                    grid.for_shader().cell,
                    grid.margin(),
                    side,
                    on_wall as f64 / walls.max(1) as f64,
                    flat.points().len(),
                    listed as f64 / lists.max(1) as f64,
                    knife.outline,
                    knife.grid,
                    knife.proud,
                    knife.wanders,
                );
            }
        }
        println!(
            "\n`tip` is how far the far end's section has drawn back from the thin end of the profile, along its\n\
             chord. `proud` is the grid's tip less the outline's, the mean over the contours between the start\n\
             plane and the far end, and `wanders` is how far that difference ranges about its mean: the edge\n\
             drawn in the wrong place, and then ragged.\n\n\
             Over a lattice of points in every cell that lists a segment, the exact read {} the number a\n\
             walk of the whole outline gives, wherever it answers, and answers everywhere within its reach.",
            if reads_agree { "is" } else { "IS NOT" }
        );
    }
}

/// Whether the exact read answers what a walk of the whole outline does, over a lattice of
/// points in every cell that lists a segment, and answers wherever the outline is within reach.
fn exact_reads_agree(profile: &Profile, grid: &fieldform_field::BakedProfile) -> bool {
    let points = profile.points();
    let (wide, tall, side, lo) = grid.lists();
    let reach = grid.for_shader().list_reach;
    for bj in 0..tall {
        for bi in 0..wide {
            if grid.listed_in(bi, bj).is_empty() {
                continue;
            }
            for s in 0..9 {
                for t in 0..9 {
                    let q = Point2::new(
                        lo.x + (bi as f64 + (s as f64 + 0.5) / 9.0) * side,
                        lo.y + (bj as f64 + (t as f64 + 0.5) / 9.0) * side,
                    );
                    let walked = profile.walk(q);
                    match grid.outline_distance_local(q, points) {
                        Some(read) if (read - walked).abs() > 1e-9 => return false,
                        None if walked.abs() <= reach => return false,
                        _ => {}
                    }
                }
            }
        }
    }
    true
}

struct Knife {
    outline: f64,
    grid: f64,
    proud: f64,
    wanders: f64,
}

/// Where the section's inner contours end at the profile's thin end, by the outline and by the
/// grid, over the contours from nought to `far`.
fn knife(profile: &Profile, grid: &fieldform_field::BakedProfile, far: f64) -> Knife {
    let (lo, hi) = profile.bounds();
    let along_x = hi.x - lo.x >= hi.y - lo.y;
    let at = |u: f64, v: f64| if along_x { Point2::new(u, v) } else { Point2::new(v, u) };
    let (u0, u1, v0, v1) = if along_x { (lo.x, hi.x, lo.y, hi.y) } else { (lo.y, hi.y, lo.x, hi.x) };
    let steps_u = ((u1 - u0) / SCAN_MM).ceil() as usize;
    let steps_v = ((v1 - v0) / SCAN_MM).ceil() as usize;
    // The deepest reading on each line across the chord: the medial axis's depth there.
    let depth = |read: &(dyn Fn(Point2<f64>) -> f64 + Sync)| -> Vec<f64> {
        use rayon::prelude::*;
        (0..=steps_u)
            .into_par_iter()
            .map(|i| {
                let u = u0 + (u1 - u0) * i as f64 / steps_u as f64;
                (0..=steps_v)
                    .map(|j| -read(at(u, v0 + (v1 - v0) * j as f64 / steps_v as f64)))
                    .fold(f64::NEG_INFINITY, f64::max)
            })
            .collect()
    };
    let exact = depth(&|q| profile.walk(q));
    let baked = depth(&|q| grid.distance(q));
    // How far in from an end of the chord the contour of `level` begins.
    let tip = |depths: &[f64], level: f64, from_low: bool| -> f64 {
        let found = if from_low {
            depths.iter().position(|d| *d >= level)
        } else {
            depths.iter().rposition(|d| *d >= level).map(|i| steps_u - i)
        };
        found.map_or(f64::NAN, |i| i as f64 * (u1 - u0) / steps_u as f64)
    };
    // The thin end is the one whose contour of `far` stands furthest in.
    let from_low = tip(&exact, far, true) >= tip(&exact, far, false);
    let levels = 200;
    let apart: Vec<f64> = (1..=levels)
        .map(|k| {
            let level = far * k as f64 / levels as f64;
            tip(&exact, level, from_low) - tip(&baked, level, from_low)
        })
        .filter(|d| d.is_finite())
        .collect();
    let mean = apart.iter().sum::<f64>() / apart.len().max(1) as f64;
    let (least, most) = apart.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), d| (a.min(*d), b.max(*d)));
    Knife { outline: tip(&exact, far, from_low), grid: tip(&baked, far, from_low), proud: mean, wanders: most - least }
}

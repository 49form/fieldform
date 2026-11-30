// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! How far the viewport's bake puts a creased edge from where the field has it.
//!
//! Reported against a table leg's cage with its end cap creased: the crease draws ragged at the
//! finest display setting, and Cage detail does not change it. The field is a distance to the
//! creased limit surface and is exact to its tessellation; the viewport reads a grid of that
//! field trilinearly. This bakes the cage as the application does -- the control hull padded by a
//! twentieth of its diagonal, the cells counted along the box's longest side -- and measures, at
//! stations along the true crease:
//!
//! - **the setback**: how far inside the true edge the baked surface starts, along the bisector
//!   of the two faces. A constant setback is a blunt edge; one that changes along the edge is a
//!   ragged one.
//! - **the cap's normal**: the cap is flat, so its normal is one direction everywhere and any
//!   tilt in the baked normal at a ray's hit is error.
//!
//! Two sweeps separate the causes. Over the bake's cells at one tessellation level: an error that
//! is the grid's stays the same number of cells and halves in millimetres. Over the tessellation
//! level at one cell count, which is what Cage detail moves: an error that is the grid's does not
//! change.
//!
//! Measured 2026-11-23, dev profile, 200 stations round the cap's 58 m crease, where the two
//! faces' normals are 109.5 degrees apart:
//!
//! | bake cells | cell | setback, min / mean / max | mean, in cells | cap normal's tilt half a cell in |
//! |---|---|---|---|---|
//! | 64 | 2670 mm | 993 / 1728 / 2226 mm | 0.65 | 58 degrees |
//! | 128 | 1335 mm | 483 / 788 / 1001 mm | 0.59 | 77 degrees |
//! | 192 | 890 mm | 258 / 444 / 570 mm | 0.50 | 64 degrees |
//! | 384 | 445 mm | 36 / 254 / 356 mm | 0.57 | 14 degrees |
//! | 768 | 223 mm | 34 / 131 / 182 mm | 0.59 | 13 degrees |
//!
//! The setback is half a cell or a little more at every count, so it is the grid's; and at 192
//! cells it changes by 312 mm along the edge, which is the raggedness. Every Cage detail preset
//! asks this cage for the same four levels, so that sweep's four rows are one row: the field's
//! own error at the crease is 12 mm, against the bake's 444.
//!
//! **Not measured:** the 1.8 m either side of each of the cap's four irregular vertices. The
//! evaluator's descent snaps every sample there to the vertex's limit point, so the tessellation
//! has no station on those stretches.
//!
//!     cargo run -p fieldform-gpu --example crease_bake_probe

use fieldform_cage::{Cage, VertexId};
use fieldform_field::{levels_for_tolerance, CageField};
use fieldform_gpu::BakedField;
use fieldform_subd::LimitSurface;
use nalgebra::{Point3, Vector3};

/// The owner's table-leg cage, in millimetres, as saved after the crease.
fn table_leg() -> (Vec<Point3<f64>>, Vec<Vec<u32>>, Vec<(u32, u32)>) {
    let p = [
        [54000.0, 0.0, 7000.0], [18350.412368774418, 8947.632789611816, -6523.301124572754],
        [16629.104614257812, 8729.155540466309, -8779.63924407959], [54000.0, 0.0, -13000.0],
        [16629.104614257812, 11270.844459533691, -8779.63924407959], [54000.0, 20000.0, -13000.0],
        [18350.412368774418, 11052.367210388184, -6523.301124572754], [54000.0, 20000.0, 7000.0],
        [-74591.23992919922, 8682.605743408203, -16185.945510864258],
        [-73779.57153320312, 8677.207946777344, -22533.397674560547],
        [-73779.57153320312, 11322.792053222656, -22533.397674560547],
        [-74591.23992919922, 11317.394256591797, -16185.945510864258],
        [-89691.64276123047, 4225.790977478027, -6887.783050537109],
        [-85457.6416015625, 8463.43994140625, -21038.28811645508],
        [-85457.6416015625, 11536.56005859375, -21038.28811645508],
        [-89691.64276123047, 15774.209022521973, -6887.783050537109],
        [-92280.60150146484, 6844.611167907715, -42753.787994384766],
        [-92280.60150146484, 13155.389785766602, -42753.787994384766],
        [-91224.38049316406, 11000.0, -36988.948822021484], [-91224.38049316406, 9000.0, -36988.948822021484],
        [-100000.0, 0.0, 0.0], [-100000.0, 0.0, -20000.0], [-100000.0, 20000.0, -20000.0],
        [-100000.0, 20000.0, 0.0], [-100000.0, 0.0, -40000.0], [-100000.0, 0.0, -60000.0],
        [-100000.0, 20000.0, -60000.0], [-100000.0, 20000.0, -40000.0],
    ];
    let f: [[u32; 4]; 26] = [
        [0, 1, 2, 3], [3, 2, 4, 5], [5, 4, 6, 7], [7, 6, 1, 0], [1, 8, 9, 2], [2, 9, 10, 4],
        [4, 10, 11, 6], [6, 11, 8, 1], [8, 12, 13, 9], [10, 14, 15, 11], [11, 15, 12, 8],
        [9, 16, 17, 10], [10, 17, 18, 14], [14, 18, 19, 13], [13, 19, 16, 9], [12, 20, 21, 13],
        [13, 21, 22, 14], [14, 22, 23, 15], [15, 23, 20, 12], [19, 24, 25, 16], [16, 25, 26, 17],
        [17, 26, 27, 18], [18, 27, 24, 19], [7, 0, 3, 5], [20, 23, 22, 21], [24, 27, 26, 25],
    ];
    let creases = vec![(20, 21), (20, 23), (21, 22), (22, 23)];
    (p.iter().map(|q| Point3::new(q[0], q[1], q[2])).collect(), f.iter().map(|q| q.to_vec()).collect(), creases)
}

/// The plane the creased cap lies in: every one of its four cage vertices is on it, so the
/// crease is too.
const CAP_X: f64 = -100000.0;

/// A point on the true crease, the outward bisector of its two faces there, and the angle the
/// faces' normals make.
struct Station {
    at: Point3<f64>,
    bisector: Vector3<f64>,
    turn_degrees: f64,
    /// Distance along the crease from the first station.
    along: f64,
}

/// The crease as the tessellation has it: the vertices in the cap's plane that a triangle off
/// the plane also uses. They are samples of the limit surface itself, so each is on the true
/// crease whatever the level.
fn stations(cage: &Cage, levels: usize) -> Vec<Station> {
    let t = LimitSurface::new(cage).tessellate(levels);
    // A micron, on a part 154 m long: the evaluator's descent near the cap's four irregular
    // vertices lands within rounding of the plane rather than on it, and a tighter test left
    // those stretches of the crease out.
    let on_cap = |p: &Point3<f64>| (p.x - CAP_X).abs() < 1e-3;
    let mut side: std::collections::HashMap<[u64; 3], Vector3<f64>> = std::collections::HashMap::new();
    let mut outward = 0.0;
    for tri in &t.triangles {
        let [a, b, c] = tri.map(|i| t.positions[i as usize]);
        // Area-weighted, so a sliver beside the crease does not speak as loudly as its neighbours.
        let normal = (b - a).cross(&(c - a));
        let flat = on_cap(&a) && on_cap(&b) && on_cap(&c);
        if flat {
            // The cap faces -x; whichever way its triangles wind says which way all of them do.
            outward += -normal.x;
            continue;
        }
        for p in [a, b, c] {
            if on_cap(&p) {
                *side.entry([p.x.to_bits(), p.y.to_bits(), p.z.to_bits()]).or_insert_with(Vector3::zeros) += normal;
            }
        }
    }
    let sign = if outward >= 0.0 { 1.0 } else { -1.0 };
    let cap = Vector3::new(-1.0, 0.0, 0.0);
    let mut found: Vec<Station> = side
        .into_iter()
        .filter_map(|(bits, normal)| {
            let at = Point3::new(f64::from_bits(bits[0]), f64::from_bits(bits[1]), f64::from_bits(bits[2]));
            let wall = (normal * sign).try_normalize(1e-12)?;
            let bisector = (cap + wall).try_normalize(1e-12)?;
            Some(Station { at, bisector, turn_degrees: cap.dot(&wall).clamp(-1.0, 1.0).acos().to_degrees(), along: 0.0 })
        })
        .collect();
    // Round the loop, by angle about its middle: it is convex, so that is its own order.
    let n = found.len() as f64;
    let middle = found.iter().fold(Vector3::zeros(), |sum, s| sum + s.at.coords) / n;
    found.sort_by(|a, b| {
        let angle = |s: &Station| (s.at.z - middle.z).atan2(s.at.y - middle.y);
        angle(a).total_cmp(&angle(b))
    });
    for i in 1..found.len() {
        found[i].along = found[i - 1].along + (found[i].at - found[i - 1].at).norm();
    }
    found
}

/// Where the baked surface starts along `direction` from `from`, by a walk fine enough not to
/// step over a cell and a bisection of the bracket it finds. `None` if it never changes sign.
fn first_crossing(baked: &BakedField, from: Point3<f64>, direction: Vector3<f64>, reach: f64) -> Option<f64> {
    let step = baked.cell.x / 200.0;
    let start = baked.sample(from);
    let mut t = 0.0;
    while t < reach {
        let next = t + step;
        if (baked.sample(from + direction * next) > 0.0) != (start > 0.0) {
            let (mut lo, mut hi) = (t, next);
            for _ in 0..40 {
                let mid = 0.5 * (lo + hi);
                if (baked.sample(from + direction * mid) > 0.0) == (start > 0.0) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            return Some(0.5 * (lo + hi));
        }
        t = next;
    }
    None
}

struct Reading {
    /// Positive inside the true edge, per station, in millimetres.
    setbacks: Vec<f64>,
    /// The field's own distance at the stations: what the tessellation level costs there.
    field_worst: f64,
    /// Tilt of the baked normal off the cap's, where a ray straight at the cap hits, at each of
    /// [`CAP_OFFSETS`] cells in from the crease: mean and worst over the stations, in degrees.
    tilts: Vec<(f64, f64)>,
}

/// How far in from the crease, in cells, the cap's baked normal is read.
const CAP_OFFSETS: [f64; 4] = [0.25, 0.5, 1.0, 2.0];

fn read(field: &CageField, baked: &BakedField, crease: &[Station]) -> Reading {
    let cell = baked.cell.x;
    let middle = crease.iter().fold(Vector3::zeros(), |sum, s| sum + s.at.coords) / crease.len() as f64;
    let mut setbacks = Vec::new();
    let mut field_worst: f64 = 0.0;
    let mut tilts = vec![(0.0f64, 0.0f64, 0usize); CAP_OFFSETS.len()];
    for s in crease {
        field_worst = field_worst.max(field.distance(s.at).abs());
        // The grid reads the true edge as outside wherever it has blunted it, and the surface
        // then starts some way in; it reads inside where it has swollen, and the surface starts
        // some way out.
        let inside = baked.sample(s.at) <= 0.0;
        let direction = if inside { s.bisector } else { -s.bisector };
        // One per station, found or not, so the list stays in step with the crease.
        setbacks.push(match first_crossing(baked, s.at, direction, 4.0 * cell) {
            Some(t) if inside => -t,
            Some(t) => t,
            None => f64::NAN,
        });
        // Towards the middle of the cap, in its plane.
        let inward = {
            let v = Point3::from(middle) - s.at;
            Vector3::new(0.0, v.y, v.z).normalize()
        };
        for (slot, cells) in CAP_OFFSETS.iter().enumerate() {
            let on_cap = s.at + inward * (cells * cell);
            let from = on_cap - Vector3::x() * (3.0 * cell);
            if let Some(t) = first_crossing(baked, from, Vector3::x(), 6.0 * cell) {
                let n = baked.sample_normal(from + Vector3::x() * t);
                let tilt = (-n.x).clamp(-1.0, 1.0).acos().to_degrees();
                tilts[slot].0 += tilt;
                tilts[slot].1 = tilts[slot].1.max(tilt);
                tilts[slot].2 += 1;
            }
        }
    }
    Reading {
        setbacks,
        field_worst,
        tilts: tilts.into_iter().map(|(sum, worst, n)| (sum / n.max(1) as f64, worst)).collect(),
    }
}

fn row(label: &str, cell: f64, levels: usize, reading: &Reading) {
    let s: Vec<f64> = reading.setbacks.iter().copied().filter(|v| v.is_finite()).collect();
    let (lo, hi) = s.iter().fold((f64::MAX, f64::MIN), |(lo, hi), v| (lo.min(*v), hi.max(*v)));
    let mean = s.iter().sum::<f64>() / s.len().max(1) as f64;
    let tilts: Vec<String> = reading.tilts.iter().map(|(mean, worst)| format!("{mean:>4.1}/{worst:>4.1}")).collect();
    println!(
        "{label:>10} | {cell:>7.1} | {levels:>6} | {:>10.2} | {lo:>7.0} {mean:>7.0} {hi:>7.0} | {:>5.2} {:>5.2} {:>5.2} | {:>7.0} | {}",
        reading.field_worst,
        lo / cell,
        mean / cell,
        hi / cell,
        hi - lo,
        tilts.join("  "),
    );
}

fn main() {
    let (positions, faces, creases) = table_leg();
    let smooth = Cage::from_faces(positions.clone(), &faces).expect("the table leg is a cage");
    let mut mesh = smooth.mesh().clone();
    let pairs: Vec<(VertexId, VertexId)> =
        creases.iter().map(|&(a, b)| (VertexId::from_index(a as usize), VertexId::from_index(b as usize))).collect();
    mesh.apply_creases(&pairs).expect("every crease is an edge");
    let cage = Cage::try_from_mesh(mesh).map_err(|(_, e)| e).expect("still a cage");

    let (lo, hi) = positions.iter().fold(
        (Point3::from([f64::INFINITY; 3]), Point3::from([f64::NEG_INFINITY; 3])),
        |(lo, hi), p| (lo.inf(p), hi.sup(p)),
    );
    let hull = hi - lo;
    // The application's box for a cage's bake and its band, from the same two rules.
    let margin = hull.norm() * 0.05;
    let bounds = (lo - Vector3::repeat(margin), hi + Vector3::repeat(margin));
    let boxed = bounds.1 - bounds.0;
    let band = boxed.norm() * 0.15;
    let longest = boxed.x.max(boxed.y).max(boxed.z);

    let crease = stations(&cage, 6);
    let length = crease.last().map_or(0.0, |s| s.along);
    let turn = crease.iter().map(|s| s.turn_degrees).sum::<f64>() / crease.len() as f64;
    println!(
        "cage: {} faces, hull {:.0} x {:.0} x {:.0} mm; bake box {:.0} x {:.0} x {:.0} mm, band {:.0} mm",
        faces.len(), hull.x, hull.y, hull.z, boxed.x, boxed.y, boxed.z, band
    );
    println!(
        "crease: {} stations round a loop of {:.0} mm, the faces' normals {:.1} degrees apart on average\n",
        crease.len(), length, turn
    );

    let header = "           | cell mm | levels | field at   | setback, mm             | setback, cells    | wobble  | cap normal's tilt at 0.25, 0.5, 1, 2 cells in";
    let under = "           |         |        | crease, mm |     min    mean     max |   min  mean   max | mm      | mean/worst, degrees";

    // What Cage detail asks at its default of 64 cells, as the application reads it.
    let level_at = |detail: usize| levels_for_tolerance(hull.norm(), (hull.x.max(hull.y).max(hull.z) / detail as f64 * 0.5).max(1e-4));
    let default_levels = level_at(64);

    println!("Over the bake's cells, at the level Cage detail 64 asks for:");
    println!("{header}\n{under}");
    let field = CageField::from_cage(&cage, default_levels).expect("a cage subdivides");
    let mut shown = None;
    for cells in [64usize, 128, 192, 384, 768] {
        let baked = BakedField::new(&field, bounds, cells, band);
        let reading = read(&field, &baked, &crease);
        row(&format!("{cells} cells"), longest / cells as f64, default_levels, &reading);
        if cells == 192 {
            shown = Some((baked.cell.x, reading.setbacks.clone()));
        }
    }

    println!("\nOver Cage detail, at 192 cells:");
    println!("{header}\n{under}");
    for detail in [32usize, 64, 128, 256] {
        let levels = level_at(detail);
        let field = CageField::from_cage(&cage, levels).expect("a cage subdivides");
        let baked = BakedField::new(&field, bounds, 192, band);
        let reading = read(&field, &baked, &crease);
        row(&format!("detail {detail}"), longest / 192.0, levels, &reading);
    }

    // Where the worst of it is: a station a tenth of a cell out, with how far it is from the
    // nearest of the cap's four corners, which is where the descent snaps.
    if let Some((cell, setbacks)) = &shown {
        let corners = [20usize, 21, 22, 23].map(|v| positions[v]);
        let mut worst: Vec<(f64, f64, f64)> = crease
            .iter()
            .zip(setbacks)
            .filter(|(_, s)| s.abs() > 0.1 * cell)
            .map(|(s, setback)| {
                let near = corners.iter().map(|c| (s.at - c).norm()).fold(f64::INFINITY, f64::min);
                (s.along / cell, *setback, near)
            })
            .collect();
        worst.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
        println!("\nAt 192 cells, the {} stations more than a tenth of a cell out:", worst.len());
        println!("   along, cells | setback, mm | from the nearest cap corner, mm");
        for (along, setback, near) in worst.iter().take(12) {
            println!("   {along:>12.2} | {setback:>11.0} | {near:>9.0}");
        }
    }

    // The same edge, station by station, so the period of the wobble can be read against the cell.
    if let Some((cell, setbacks)) = shown {
        println!("\nAlong the crease at 192 cells, the first twelve cells of it (cell {cell:.0} mm):");
        println!("   along, cells | setback, mm | setback, cells");
        for (s, setback) in crease.iter().zip(&setbacks) {
            if s.along > 12.0 * cell {
                break;
            }
            let bar = "#".repeat(((setback / cell).max(0.0) * 60.0) as usize);
            println!("   {:>12.2} | {:>11.0} | {:>6.2}  {bar}", s.along / cell, setback, setback / cell);
        }
    }
}

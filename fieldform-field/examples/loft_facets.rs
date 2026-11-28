// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! Whether a loft's wall is one curved surface round its section, or a strip between each pair
//! of the vertices its sections were resampled to.
//!
//! A loft carries each section as a polygon of a few dozen vertices that run, vertex to vertex,
//! to the next section's. Read as that polygon the wall is flat between two neighbouring
//! vertices' paths and turns a corner at each one: on a 100 mm section resampled to sixty-four,
//! a strip some 4 mm wide every five degrees, which is what a person lofting a drawn curve sees
//! first. Read from a curve through the vertices it is one surface, and a corner is left only
//! where the section was drawn with one.
//!
//! This measures that on the field alone. At stations along each loft it walks round the
//! section on rays from the centerline, finds the surface on each by bisection, and reads which
//! way the wall faces there from the field's own gradient. It prints the largest turn between
//! two neighbouring rays' facings that is not a drawn corner, how many such turns stand over
//! half a degree, and the typical turn between two rays, which is what a smooth wall shows
//! everywhere. For the cone, whose surface is known in closed form, it also prints how far the
//! wall stands from it and how far its facing is off.
//!
//! **Measured 2026-11-27**, each loft half way along, before the section was read as a curve
//! and after:
//!
//! | loft | vertices | largest turn, degrees | turns over half a degree | against the cone |
//! |---|---|---|---|---|
//! | a circle of 40 to one of 20, as the polygon | 64 | 5.52 | 64 | 0.047 mm off, facing 2.75 degrees off |
//! | the same, as the curve | 64 | 0.049, a ray's own | none | 0.0004 mm, 0.004 degrees |
//! | an ellipse of 50 by 25 to 20 by 30 | 64 | 6.72, then 0.074 | 68, then none | |
//! | a rounded rectangle to a smaller | 32 | 12.9, then 0.53 | 32, then 36: its fillets, turning as fast | |
//! | a rounded square, a circle, an ellipse at G1 | 64 | 6.59, then 0.082 | 64, then none | |
//!
//! And the same cone with fewer vertices, as the curve: forty-eight stand 0.0004 mm off it,
//! thirty-two 0.0003 and twenty-four 0.0014, against the polygon's 0.047 at sixty-four.
//!
//! **What is left is a corner the correspondence makes**, and the last loft shows it nearer its
//! first section: 5.1 degrees a fiftieth of the way along and 12.2 a quarter, at the eight
//! vertices where the square's straight sides meet its fillets. The circle has no corner there,
//! so the section between the two has a real one that fades along the loft. Set `FF_WHERE` and
//! each row is followed by where its largest turn is and which vertices of the first two
//! sections are corners.
//!
//! Run with: `cargo run -p fieldform-field --example loft_facets`, and with `-- <file.fform>`
//! after it to measure every loft of a document as well.

use fieldform_field::{GraphField, ScalarField};
use fieldform_scene::{Curve, CurveId, Document, Graph, LoftSmooth, Node, Outline};
use nalgebra::{Point3, Vector3};

/// Rays round the section. A smooth wall turns `360 / RAYS` degrees between two of them where
/// it is round, so a strip's corner of several degrees stands far out of that.
const RAYS: usize = 7200;

/// A turn between two neighbouring rays over this is a corner the section was drawn with, and
/// is counted apart.
const DRAWN_CORNER_DEGREES: f64 = 15.0;

/// A turn over this is counted as a strip's edge.
const STEP_DEGREES: f64 = 0.5;

fn closed(doc: &mut Document, name: &str, points: Vec<Point3<f64>>) -> CurveId {
    let id = CurveId::new();
    doc.curves.insert(id, Curve::polyline(id, name, points, true).expect("a closed polyline"));
    id
}

/// A circle of `radius` in the plane `x = at`, drawn with enough points that it is round to
/// the walk that reads it.
fn circle(doc: &mut Document, at: f64, radius: f64) -> CurveId {
    let points = (0..720)
        .map(|i| {
            let a = std::f64::consts::TAU * f64::from(i) / 720.0;
            Point3::new(at, radius * a.cos(), radius * a.sin())
        })
        .collect();
    closed(doc, "Circle", points)
}

/// An ellipse of half-axes `a` and `b` in the plane `x = at`.
fn ellipse(doc: &mut Document, at: f64, a: f64, b: f64) -> CurveId {
    let points = (0..1440)
        .map(|i| {
            let t = std::f64::consts::TAU * f64::from(i) / 1440.0;
            Point3::new(at, a * t.cos(), b * t.sin())
        })
        .collect();
    closed(doc, "Ellipse", points)
}

/// A rectangle of half-sides `hx` and `hy` with its corners rounded to `radius`, in the plane
/// `x = at`.
fn rounded(doc: &mut Document, at: f64, hx: f64, hy: f64, radius: f64) -> CurveId {
    let mut points = Vec::new();
    for (k, (cx, cy)) in [(hx - radius, hy - radius), (-hx + radius, hy - radius), (-hx + radius, -hy + radius), (hx - radius, -hy + radius)]
        .into_iter()
        .enumerate()
    {
        for i in 0..=90 {
            let a = (k as f64 * 90.0 + f64::from(i)).to_radians();
            points.push(Point3::new(at, cx + radius * a.cos(), cy + radius * a.sin()));
        }
    }
    closed(doc, "Rounded", points)
}

/// What one walk round a section found.
struct Walk {
    /// The largest turn between two neighbouring rays' facings that is not a drawn corner, in
    /// degrees.
    largest: f64,
    /// How many such turns stand over [`STEP_DEGREES`].
    steps: usize,
    /// The median turn between two neighbouring rays, in degrees.
    typical: f64,
    /// How many turns were taken for drawn corners.
    corners: usize,
    /// Where the largest turn that is not a drawn corner is.
    worst_at: Point3<f64>,
    /// Each ray's surface point and the facing read there.
    hits: Vec<(Point3<f64>, Vector3<f64>)>,
}

/// The field's gradient at `p`, by central differences a ten-thousandth of a millimetre apart.
fn facing(field: &dyn ScalarField, p: Point3<f64>) -> Vector3<f64> {
    let h = 1e-4;
    let d = |v: Vector3<f64>| field.distance(p + v) - field.distance(p - v);
    Vector3::new(d(Vector3::x() * h), d(Vector3::y() * h), d(Vector3::z() * h)).normalize()
}

/// Walks round the section in the plane through `centre` square to `along`.
fn walk(field: &dyn ScalarField, centre: Point3<f64>, along: Vector3<f64>, reach: f64) -> Option<Walk> {
    let along = along.normalize();
    let seed = if along.x.abs() < 0.9 { Vector3::x() } else { Vector3::y() };
    let u = (seed - along * seed.dot(&along)).normalize();
    let v = along.cross(&u);
    if field.distance(centre) >= 0.0 {
        return None;
    }
    let mut hits = Vec::with_capacity(RAYS);
    for i in 0..RAYS {
        let a = std::f64::consts::TAU * i as f64 / RAYS as f64;
        let dir = u * a.cos() + v * a.sin();
        // The first place along the ray that reads outside, then bisected. Inside, a reading
        // is no more than the depth, so the ray may go that far and still be inside.
        let mut inside = 0.0;
        let mut outside = None;
        let mut r = 0.0;
        while r < reach {
            let d = field.distance(centre + dir * r);
            if d > 0.0 {
                outside = Some(r);
                break;
            }
            inside = r;
            r += (-d).max(reach / 4000.0);
        }
        let mut outside = outside?;
        for _ in 0..60 {
            let mid = 0.5 * (inside + outside);
            if field.distance(centre + dir * mid) > 0.0 {
                outside = mid;
            } else {
                inside = mid;
            }
        }
        let p = centre + dir * (0.5 * (inside + outside));
        hits.push((p, facing(field, p)));
    }
    let mut turns: Vec<f64> = (0..RAYS)
        .map(|i| hits[i].1.dot(&hits[(i + 1) % RAYS].1).clamp(-1.0, 1.0).acos().to_degrees())
        .collect();
    let corners = turns.iter().filter(|t| **t > DRAWN_CORNER_DEGREES).count();
    let kept: Vec<f64> = turns.iter().copied().filter(|t| *t <= DRAWN_CORNER_DEGREES).collect();
    let largest = kept.iter().copied().fold(0.0, f64::max);
    let worst_at = (0..RAYS)
        .filter(|i| turns[*i] <= DRAWN_CORNER_DEGREES)
        .max_by(|a, b| turns[*a].total_cmp(&turns[*b]))
        .map_or(centre, |i| hits[i].0);
    let steps = kept.iter().filter(|t| **t > STEP_DEGREES).count();
    turns.sort_by(|a, b| a.total_cmp(b));
    Some(Walk { largest, steps, typical: turns[RAYS / 2], corners, worst_at, hits })
}

/// A place on a polyline a share of the way along it, and the direction it runs there.
fn along_path(points: &[Point3<f64>], share: f64) -> (Point3<f64>, Vector3<f64>) {
    let lengths: Vec<f64> = points.windows(2).map(|w| (w[1] - w[0]).norm()).collect();
    let mut left = lengths.iter().sum::<f64>() * share;
    for (i, l) in lengths.iter().enumerate() {
        if left <= *l || i + 1 == lengths.len() {
            let d = points[i + 1] - points[i];
            return (points[i] + d * (left / l.max(1e-12)).clamp(0.0, 1.0), d);
        }
        left -= l;
    }
    (points[0], Vector3::x())
}

fn report(name: &str, doc: &Document, graph: &Graph, node: &Node) -> Option<Vec<Walk>> {
    let Node::Loft { sections, spine, smooth, .. } = node else { return None };
    let mut only = Graph::empty();
    only.add(node.clone());
    let field = match GraphField::compile_graph(doc, &only, 0.01) {
        Ok(field) => field,
        Err(e) => {
            println!("{name:<44} does not compile: {e}");
            return None;
        }
    };
    let _ = graph;
    let built = fieldform_field::loft_built(doc, sections, *spine, *smooth)?;
    let path = built.spine.points().to_vec();
    let total: f64 = path.windows(2).map(|w| (w[1] - w[0]).norm()).sum();
    let (first, last) = (built.station(0), built.station(built.section_count() - 1));
    let reach = (0..built.section_count())
        .flat_map(|k| built.section_points(k).iter().map(|q| q.coords.norm()).collect::<Vec<_>>())
        .fold(0.0, f64::max)
        * 1.5
        + 1.0;
    let mut walks = Vec::new();
    for share in [0.02, 0.25, 0.5, 0.75, 0.98] {
        let arc = first + (last - first) * share;
        let (centre, along) = along_path(&path, arc / total);
        match walk(&field, centre, along, reach) {
            Some(w) => {
                println!(
                    "{name:<44} {:>4.0} % {:>9} {:>11.3} {:>8} {:>10.4} {:>8}",
                    share * 100.0,
                    built.section_points(0).len(),
                    w.largest,
                    w.steps,
                    w.typical,
                    w.corners,
                );
                if std::env::var("FF_WHERE").is_ok() {
                    let (tangent_free, _) = (w.worst_at - centre, 0);
                    println!("        largest at {:?}, {:.3} mm from the centerline", w.worst_at, tangent_free.norm());
                    if share < 0.3 {
                        for k in 0..built.section_count().min(2) {
                            let marked: Vec<String> = built
                                .section_corners(k)
                                .iter()
                                .enumerate()
                                .filter(|(_, c)| **c)
                                .map(|(j, _)| format!("{j}:({:.2},{:.2})", built.section_points(k)[j].x, built.section_points(k)[j].y))
                                .collect();
                            println!("        section {k} corners {}", marked.join(" "));
                        }
                    }
                }
                walks.push(w);
            }
            None => println!("{name:<44} {:>4.0} %  the centerline is not inside the section there", share * 100.0),
        }
    }
    Some(walks)
}

fn main() {
    println!("Round each section on {RAYS} rays from the centerline: the turn between two neighbouring rays' facings.");
    println!("A turn over {DRAWN_CORNER_DEGREES} degrees is taken for a corner the section was drawn with and counted apart.\n");
    println!(
        "{:<44} {:>6} {:>9} {:>11} {:>8} {:>10} {:>8}",
        "loft", "along", "vertices", "largest deg", "over 0.5", "typical", "corners"
    );

    let loft = |doc: &Document, sections: Vec<CurveId>, smooth: LoftSmooth| -> (Graph, Node) {
        let node = Node::Loft {
            rims: Default::default(),
            sections: sections.into_iter().map(Outline::closed).collect(),
            spine: None,
            smooth,
        };
        let _ = doc;
        let mut graph = Graph::empty();
        graph.add(node.clone());
        (graph, node)
    };

    // A cone: the one loft whose surface is known in closed form.
    let mut doc = Document::new();
    let a = circle(&mut doc, 0.0, 40.0);
    let b = circle(&mut doc, 100.0, 20.0);
    let (graph, node) = loft(&doc, vec![a, b], LoftSmooth::G0);
    if let Some(walks) = report("a circle of 40 lofted to one of 20", &doc, &graph, &node) {
        // The cone's own surface and facing: radius 40 - 0.2 x, the wall leaning 0.2 along it.
        let (mut off, mut turned) = (0.0f64, 0.0f64);
        for w in &walks {
            for (p, n) in &w.hits {
                let r = (p.y * p.y + p.z * p.z).sqrt();
                off = off.max((r - (40.0 - 0.2 * p.x)).abs() / (1.0f64 + 0.04).sqrt());
                let exact = Vector3::new(0.2, p.y / r, p.z / r).normalize();
                turned = turned.max(exact.dot(n).clamp(-1.0, 1.0).acos().to_degrees());
            }
        }
        println!("    against the cone itself: the wall stands {off:.5} mm off it at worst, and faces {turned:.4} degrees off");
    }

    let mut doc = Document::new();
    let a = ellipse(&mut doc, 0.0, 50.0, 25.0);
    let b = ellipse(&mut doc, 120.0, 20.0, 30.0);
    let (graph, node) = loft(&doc, vec![a, b], LoftSmooth::G0);
    report("an ellipse of 50 by 25 lofted to 20 by 30", &doc, &graph, &node);

    let mut doc = Document::new();
    let a = rounded(&mut doc, 0.0, 50.0, 30.0, 8.0);
    let b = rounded(&mut doc, 120.0, 30.0, 20.0, 5.0);
    let (graph, node) = loft(&doc, vec![a, b], LoftSmooth::G0);
    report("a rounded rectangle lofted to a smaller", &doc, &graph, &node);

    let mut doc = Document::new();
    let a = rounded(&mut doc, 0.0, 40.0, 40.0, 6.0);
    let b = circle(&mut doc, 120.0, 25.0);
    let c = ellipse(&mut doc, 260.0, 12.0, 8.0);
    let (graph, node) = loft(&doc, vec![a, b, c], LoftSmooth::G1);
    report("a rounded square, a circle, an ellipse, G1", &doc, &graph, &node);

    if let Some(path) = std::env::args().nth(1) {
        let (doc, _) = fieldform_io::open(std::path::Path::new(&path)).expect("the document opens");
        for part in doc.parts_ordered() {
            let graph = part.graph.clone();
            for (id, node) in graph.nodes() {
                if matches!(node, Node::Loft { .. }) {
                    let file = path.rsplit(['/', '\\']).next().unwrap_or(&path);
                    let name = format!("{id:?} in {file}");
                    report(&name, &doc, &graph, node);
                }
            }
        }
    }
}

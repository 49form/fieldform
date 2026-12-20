// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! Writes documents of many bodies, a kind a document, for `document_cost` to read: the bodies
//! a run of the part's fold does not take, each a function of its own in the shader.
//!
//! `crowded_scene_cost` builds its scenes in memory and hands the renderer their bindings
//! itself, which it can do for a sphere, a pipe, a plain extrude and a mesh. A thin extrude, a
//! revolve, a sweep and a loft each want bindings only the application's own path makes, and
//! `document_cost` is that path for a saved document. So these are saved, and measured there.
//!
//! For each kind and each count, `<kind>-<count>.fform`: the bodies on a grid, no two alike
//! in their numbers. `mixed` is bodies of more than one block -- a blend, a cut, a lattice
//! clipped to a ball, a second blend -- which is what most bodies a person models are.
//!
//! **And every body of the largest of each kind as a document of its own**,
//! `<kind>-<count>-body-<k>.fform`, so that what one shader a body would cost to compile can be
//! read beside what the one shader of them all costs: the sum of them is the bodies compiled one
//! after another, and the longest of them is the bodies compiled side by side.
//!
//! Run with: `cargo run --release -p fieldform-io --example crowd_documents -- <folder>`

use fieldform_scene::{
    AngleSides, BooleanOp, CellMap, Continuity, Curve, CurveId, Document, Ends, Fillet, Frame, Graph,
    LatticeCell, LatticePhase, LoftSmooth, Node, NodeId, Outline, ParamRef, Part, PartId, Place, Section,
    Sides, Sweep, SweepLaw, WallEnds, WallSide,
};
use nalgebra::Point3;

const PITCH_MM: f64 = 30.0;
const COUNTS: [usize; 5] = [1, 2, 4, 8, 16];
const KINDS: [&str; 5] = ["walls", "revolves", "sweeps", "lofts", "mixed"];

fn lit(v: f64) -> ParamRef {
    ParamRef::Literal(v)
}

/// The `k`-th place of a cubic grid `PITCH_MM` apart, as `crowded_scene_cost` lays its own.
fn place(k: usize, count: usize) -> Point3<f64> {
    let side = (count as f64).cbrt().ceil() as usize;
    let (x, y, z) = (k % side, (k / side) % side, k / (side * side));
    Point3::new(x as f64 * PITCH_MM, y as f64 * PITCH_MM, z as f64 * PITCH_MM)
}

/// A polyline in the document, about `at`.
fn curve(doc: &mut Document, at: Point3<f64>, name: &str, offsets: &[[f64; 3]], closed: bool) -> CurveId {
    let id = CurveId::new();
    let points = offsets.iter().map(|o| Point3::new(at.x + o[0], at.y + o[1], at.z + o[2])).collect();
    doc.curves.insert(id, Curve::polyline(id, name, points, closed).expect("a polyline"));
    id
}

/// One body of `kind` about `at`, the `k`-th of its document, each a little unlike the last.
fn body(doc: &mut Document, graph: &mut Graph, kind: &str, k: usize, at: Point3<f64>) -> NodeId {
    let f = k as f64;
    let here = |x: f64, y: f64, z: f64| Place::At([lit(at.x + x), lit(at.y + y), lit(at.z + z)]);
    match kind {
        // A bent line given a thickness and a height.
        "walls" => {
            let line = curve(doc, at, "wall", &[[-7.0, -3.0, -4.0], [0.0, 3.0, -4.0], [7.0, -2.0, -4.0]], false);
            graph.add(Node::Extrude {
                rims: Default::default(),
                outline: Outline::Wall {
                    curve: line.into(),
                    thickness: lit(1.5 + 0.1 * f),
                    side: WallSide::Centre,
                    ends: WallEnds::Round,
                },
                sweep: Sweep::Normal,
                height: lit(6.0 + 0.2 * f),
                start: lit(0.0),
                sides: Sides::One,
                draft: lit(0.0),
                corners: Default::default(),
            })
        }
        // A rectangle standing off an upright axis, turned the whole way round it.
        "revolves" => {
            let profile = curve(
                doc,
                at,
                "profile",
                &[[3.0, 0.0, -3.0], [7.0, 0.0, -3.0], [7.0, 0.0, 3.0 + 0.1 * f], [3.0, 0.0, 3.0 + 0.1 * f]],
                true,
            );
            graph.add(Node::Revolve {
                rims: Default::default(),
                outline: Outline::closed(profile),
                frame: Frame::At { origin: [lit(at.x), lit(at.y), lit(at.z)], axis: [lit(0.0), lit(0.0), lit(1.0)] },
                angle: lit(360.0),
                sides: AngleSides::One,
            })
        }
        // A square carried along a bent path, held square to it.
        "sweeps" => {
            let half = 1.5 + 0.05 * f;
            let section = curve(
                doc,
                at,
                "section",
                &[[-7.0, -half, -half], [-7.0, half, -half], [-7.0, half, half], [-7.0, -half, half]],
                true,
            );
            let path = curve(doc, at, "path", &[[-7.0, 0.0, 0.0], [0.0, 0.0, 0.0], [6.0, 4.0, 0.0]], false);
            graph.add(Node::Sweep {
                rims: Default::default(),
                outline: Outline::closed(section),
                spine: path.into(),
                section: Section::Square,
                law: SweepLaw::default(),
            })
        }
        // A square below and a smaller one above, joined.
        "lofts" => {
            let (low, high) = (4.0, 2.0 + 0.05 * f);
            let below = curve(doc, at, "below", &[[-low, -low, -5.0], [low, -low, -5.0], [low, low, -5.0], [-low, low, -5.0]], true);
            let above = curve(doc, at, "above", &[[-high, -high, 5.0], [high, -high, 5.0], [high, high, 5.0], [-high, high, 5.0]], true);
            graph.add(Node::Loft {
                rims: Default::default(),
                sections: vec![Outline::closed(below), Outline::closed(above)],
                spine: None,
                smooth: LoftSmooth::G1,
            })
        }
        // Bodies of more than one block, four ways round.
        "mixed" => {
            let fillet = |radius: f64, continuity: Continuity| Fillet { radius: lit(radius), continuity, second: None };
            match k % 4 {
                0 => {
                    let ball = graph.add(Node::Sphere { centre: here(-2.0, 0.0, 0.0), radius: lit(5.0 + 0.1 * f) });
                    let bar = graph.add(Node::Capsule {
                        ends: Ends::between(here(0.0, 0.0, -6.0), here(5.0, 2.0, 6.0)),
                        start_radius: lit(2.0),
                        end_radius: lit(1.5),
                    });
                    graph.add(Node::Blend { op: BooleanOp::Union, inputs: vec![ball.into(), bar.into()], fillet: fillet(2.0, Continuity::G1) })
                }
                1 => {
                    let block = graph.add(Node::Cuboid {
                        edge: Default::default(),
                        centre: here(0.0, 0.0, 0.0),
                        size: [lit(14.0), lit(10.0), lit(8.0 + 0.1 * f)],
                        turn: fieldform_scene::no_turn(),
                    });
                    let hole = graph.add(Node::Cylinder {
                        edge: Default::default(),
                        ends: Ends::between(here(1.0, 0.0, -6.0), here(1.0, 0.0, 6.0)),
                        radius: lit(2.5),
                    });
                    graph.add(Node::Boolean { op: BooleanOp::Difference, inputs: vec![block.into(), hole.into()] })
                }
                2 => {
                    let ball = graph.add(Node::Sphere { centre: here(0.0, 0.0, 0.0), radius: lit(8.0) });
                    let gyroid = graph.add(Node::Lattice {
                        cell: LatticeCell::Gyroid,
                        frame: Frame::At { origin: [lit(at.x), lit(at.y), lit(at.z)], axis: [lit(0.0), lit(0.0), lit(1.0)] },
                        map: CellMap::Rectangular { cell: lit(5.0 + 0.1 * f) },
                        phase: LatticePhase::Sheet { thickness: lit(0.8), offset: lit(0.0) },
                    });
                    graph.add(Node::Boolean { op: BooleanOp::Intersection, inputs: vec![ball.into(), gyroid.into()] })
                }
                _ => {
                    let block = graph.add(Node::Cuboid {
                        edge: Default::default(),
                        centre: here(0.0, 0.0, -2.0),
                        size: [lit(12.0), lit(12.0), lit(4.0)],
                        turn: fieldform_scene::no_turn(),
                    });
                    let ring = graph.add(Node::Torus {
                        centre: here(0.0, 0.0, 2.0),
                        major_radius: lit(4.0 + 0.05 * f),
                        minor_radius: lit(1.5),
                        turn: fieldform_scene::no_turn(),
                    });
                    graph.add(Node::Blend { op: BooleanOp::Union, inputs: vec![block.into(), ring.into()], fillet: fillet(1.5, Continuity::G2) })
                }
            }
        }
        other => panic!("no kind named {other}"),
    }
}

/// A document of one part holding the bodies `which` of a `kind`'s `count`, each stamped in the
/// order it is made so the fold's order is the order here.
fn document(kind: &str, count: usize, which: &[usize]) -> Document {
    let mut doc = Document::new();
    let mut graph = Graph::empty();
    for (made, &k) in which.iter().enumerate() {
        let id = body(&mut doc, &mut graph, kind, k, place(k, count));
        doc.created.insert(id, 1_700_000_000_000_000 + made as u64 + 1);
    }
    let part = PartId::new();
    doc.parts.insert(part, Part { id: part, name: format!("{count} {kind}"), material: None, graph, inputs: Vec::new() });
    doc
}

fn main() {
    let folder = std::path::PathBuf::from(std::env::args().nth(1).unwrap_or_else(|| ".".to_string()));
    std::fs::create_dir_all(&folder).expect("the folder can be made");
    let write = |name: String, doc: &Document| {
        let path = folder.join(name);
        fieldform_io::document::save_new(doc, &path).unwrap_or_else(|e| panic!("could not write {}: {e}", path.display()));
        println!("wrote {}", path.display());
    };
    for kind in KINDS {
        for count in COUNTS {
            let all: Vec<usize> = (0..count).collect();
            write(format!("{kind}-{count}.fform"), &document(kind, count, &all));
        }
        let most = COUNTS[COUNTS.len() - 1];
        for k in 0..most {
            write(format!("{kind}-{most}-body-{k:02}.fform"), &document(kind, most, &[k]));
        }
    }
}

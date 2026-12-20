// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! A part cut into units: pieces whose surface along a ray can be found without the rest, each
//! generated as a program of its own.
//!
//! **Why.** A part is one shader, and the driver compiles one shader on a thread an entry point
//! and no more, its work growing faster than the text. Sixteen lofts are 25 s as one shader and
//! 3.5 s as sixteen on every thread of an eight-core machine, a quarter of the work and five
//! times the cores doing it (`examples/side_by_side_compile.rs`, `examples/unit_compile_cost.rs`).
//!
//! **What makes a unit.** A part's field is the least of its bodies', and the first surface a
//! ray meets in a union is the nearest of the first surfaces it meets in each, so a body can be
//! marched alone and the union taken by keeping the nearer hit. Nothing is assumed of the bodies
//! but what the union's `min` assumes already. A unit is a stretch of the part's bodies in the
//! order they fold: one heavy body, or as many light ones as come to a second's work, a run of
//! alike bodies among them counting as the one program it already is. A part with nothing to do
//! side by side is one unit, its one shader, and most are.
//!
//! **A unit's text is the unit's.** Its program is the generator's own, run over the graph of
//! its bodies and what they are built from and nothing else, so every slot, curve and bake in it
//! is numbered from the unit's own start. A body added to the part goes last in the fold, and
//! changes the text of the unit it joins or begins and of no other.
//!
//! **Nothing is drawn from these yet.** This is the generator's half: the cut, the programs, and
//! the property that the least of the units' fields is the part's. The renderer still draws the
//! part's one program.

use fieldform_scene::{Document, Graph, Node, NodeId};
use rayon::prelude::*;

use super::{body_floor_wanted, body_runs, generate_with, CodegenError, ShaderProgram};

/// What every program costs the driver whatever it draws, in seconds of one core over the
/// march's, the normals' and the occlusion's pipelines: the march and the prelude, which a body
/// is added to. A body of two plain blocks alone, on one thread, is 0.22 to 0.24 s
/// (`unit_compile_cost`), and nearly all of it is this.
pub const PROGRAM_S: f64 = 0.2;

/// A part estimated at less than this, all told, is one unit whatever is in it.
///
/// **A cut has to promise more than it costs.** Every program more is a fifth of a second of a
/// core more, and on documents whose one shader takes about a second the units were no sooner
/// on sixteen threads and three times the work, which a machine of four cores would wait for:
/// three bodies 0.61 s whole and 0.54 cut, two 0.59 and 0.58. Where the estimate passes two
/// seconds the same table reads 1.7 s and 0.74, and 11.0 s and 1.9 (`unit_compile_cost`).
const WHOLE_BELOW_S: f64 = 2.0;

/// A body estimated at this or more is heavy, and a unit of its own.
///
/// **Heavy is where one shader costs more than its parts.** Sixteen lofts in one shader are
/// thirty times one loft and sixteen sweeps a dozen times one sweep, so each is cut out. Sixteen
/// revolves in one shader are four times one revolve, and sixteen bodies of two plain blocks
/// twice one: lighter than their sum, so cutting those apart buys nothing and pays for a
/// program each (`unit_compile_cost`: sixteen bodies of two blocks as four programs were 1.9 s
/// of a core where the one shader's whole wait was 0.46).
const ALONE_FROM_S: f64 = 0.25;

/// Light bodies side by side are gathered until they come to this, so that a part of a great
/// many of them is a few programs and an edit to one compiles a second's worth and not the part.
const GATHERED_TO_S: f64 = 1.0;

/// A stretch of a part's bodies that is drawn by a program of its own.
#[derive(Clone, Debug, PartialEq)]
pub struct Unit {
    /// Its bodies, in the order the part folds them.
    pub bodies: Vec<NodeId>,
    /// What its program is expected to cost the driver, in seconds of one core over the march's,
    /// the normals' and the occlusion's pipelines. An estimate, good enough to decide which
    /// bodies share a program and no better; `unit_compile_cost` prints it beside the cost.
    pub estimate_s: f64,
}

/// A unit and the program generated for it alone.
#[derive(Clone, Debug)]
pub struct UnitProgram {
    /// Which bodies it draws.
    pub unit: Unit,
    /// Their program: the part's own generator over these bodies' graph, so its slots, curves
    /// and bakes are numbered from this unit's start and its bodies from nought.
    pub program: ShaderProgram,
}

/// What one block adds to its program's compile, in seconds of one core over the three
/// pipelines, beside what every program costs ([`PROGRAM_S`]).
///
/// **Measured for a loft, a sweep, a revolve, a thin extrude and bodies of two plain blocks, a
/// body of each alone on one thread** (`unit_compile_cost`: 1.7 to 2.0 s, 0.91, 0.30, 0.50 and
/// 0.22 to 0.24, on a machine in use; a quiet one read the loft 1.1 and the sweep 0.67), **and a
/// small figure for the rest**, which nothing has measured. A block's cost is taken as its own
/// and its inputs' added up, which is wrong for a block that writes what it reads more than
/// once and right enough to say which bodies are heavy: that is all it is asked. Every kind is
/// named, so a new one is weighed before it compiles.
fn block_s(node: &Node) -> f64 {
    match node {
        Node::Loft { .. } => 1.3,
        Node::Sweep { .. } => 0.6,
        Node::Extrude { .. } => 0.25,
        Node::Revolve { .. } => 0.1,
        Node::Coil { .. } | Node::Thread { .. } => 0.1,
        Node::Lattice { .. } | Node::Infill { .. } => 0.03,
        Node::Pipe { .. } | Node::Hole { .. } => 0.1,
        Node::Cage(_) | Node::Mesh(_) => 0.1,
        Node::Blend { .. } | Node::Morph { .. } | Node::Pattern { .. } | Node::Shell { .. } => 0.05,
        Node::Expression { .. } => 0.05,
        Node::Sphere { .. }
        | Node::Cuboid { .. }
        | Node::SkewedBox { .. }
        | Node::Cylinder { .. }
        | Node::Cone { .. }
        | Node::Torus { .. }
        | Node::Oloid { .. }
        | Node::Capsule { .. }
        | Node::Plane { .. } => 0.01,
        Node::Boolean { .. }
        | Node::Twist { .. }
        | Node::Attract { .. }
        | Node::Mirror { .. }
        | Node::Scale { .. }
        | Node::Offset { .. }
        | Node::Transform { .. } => 0.02,
        Node::Empty | Node::Point { .. } | Node::Ramp { .. } | Node::Unknown(_) => 0.0,
    }
}

/// What `body` and everything it is built from add to a program's compile: [`block_s`] over
/// its subtree, each block once.
pub fn body_estimate_s(graph: &Graph, body: NodeId) -> f64 {
    graph.subtree_of(body).into_iter().filter_map(|id| graph.node(id)).map(block_s).sum()
}

/// The part's bodies cut into units, in the order they fold.
///
/// - **A run is one item** (`body_runs`): alike bodies side by side are one walk whatever their
///   number, and are weighed as one of them.
/// - **A heavy item is a unit of its own**, and light ones side by side are gathered while they
///   come to a second. A heavy one ends the gathering before it, so a unit is always a stretch
///   of the fold and the units in order are the fold in order: which of two bodies keeps a
///   surface they share is then the units' order, as it is the bodies'.
/// - **One unit**, which is the part's one shader as it has always been, for a part of one body;
///   for one estimated under two seconds all told, where a cut would cost more programs than it
///   saved waiting; for one with no more than one heavy item and no more light work than a
///   gathering holds, where there is nothing to do side by side; and for one with a surface
///   marked critical, since a fillet anywhere in such a part tapers toward that surface and no
///   body of it is drawn without the rest. Most documents are one unit: 222 of the 226 parts
///   saved on the machine this was written on.
pub fn units_of(document: &Document, graph: &Graph) -> Vec<Unit> {
    let bodies = document.folded_bodies(graph);
    // The fold as items: a run's members together, every other body alone.
    let runs = body_runs(document, graph, &bodies, body_floor_wanted());
    let mut items: Vec<(Vec<NodeId>, f64)> = Vec::new();
    let mut at = 0;
    while at < bodies.len() {
        match runs.iter().find(|run| run.at == at) {
            Some(run) => {
                // One walk, weighed as one member: the rest are rows of its table.
                items.push((run.members.clone(), body_estimate_s(graph, run.members[0])));
                at += run.members.len();
            }
            None => {
                items.push((vec![bodies[at]], body_estimate_s(graph, bodies[at])));
                at += 1;
            }
        }
    }
    let heavy = items.iter().filter(|(_, weight)| *weight >= ALONE_FROM_S).count();
    let light: f64 = items.iter().map(|(_, weight)| *weight).filter(|weight| *weight < ALONE_FROM_S).sum();
    let all = PROGRAM_S + items.iter().map(|(_, weight)| weight).sum::<f64>();
    if bodies.len() <= 1
        || !graph.critical().is_empty()
        || all < WHOLE_BELOW_S
        || (heavy <= 1 && light <= GATHERED_TO_S)
    {
        return vec![Unit { bodies, estimate_s: all }];
    }

    let mut units = Vec::new();
    let mut gathered: (Vec<NodeId>, f64) = (Vec::new(), 0.0);
    let close = |gathered: &mut (Vec<NodeId>, f64), units: &mut Vec<Unit>| {
        if !gathered.0.is_empty() {
            let (bodies, weight) = std::mem::take(gathered);
            units.push(Unit { bodies, estimate_s: PROGRAM_S + weight });
        }
    };
    for (members, weight) in items {
        if weight >= ALONE_FROM_S {
            close(&mut gathered, &mut units);
            units.push(Unit { bodies: members, estimate_s: PROGRAM_S + weight });
            continue;
        }
        if gathered.1 + weight > GATHERED_TO_S {
            close(&mut gathered, &mut units);
        }
        gathered.0.extend(members);
        gathered.1 += weight;
    }
    close(&mut gathered, &mut units);
    units
}

/// The graph a unit's program is generated from: its bodies and everything they are built from,
/// so they are its only bodies and they fold in the order the part folds them.
pub fn unit_graph(graph: &Graph, unit: &Unit) -> Graph {
    graph.subtrees(&unit.bodies)
}

/// The part as its units' programs, in the order they fold: [`units_of`], and the part's own
/// generator over each unit's graph.
///
/// A part that is one unit comes back as the one program [`generate_with`] gives the part,
/// which is every part with a critical surface and most others. The programs are generated side
/// by side, a unit a task: a program is checked whole as it is made, and that is a tenth of a
/// second each.
pub fn generate_units(
    document: &Document,
    graph: &Graph,
    morph_divisors: &[(NodeId, f64)],
) -> Result<Vec<UnitProgram>, CodegenError> {
    let units = units_of(document, graph);
    if let [unit] = units.as_slice() {
        let program = generate_with(document, graph, morph_divisors)?;
        return Ok(vec![UnitProgram { unit: unit.clone(), program }]);
    }
    units
        .into_par_iter()
        .map(|unit| {
            let program = generate_with(document, &unit_graph(graph, &unit), morph_divisors)?;
            Ok(UnitProgram { unit, program })
        })
        .collect()
}

// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026 49form
//! The text form of a document: console lines that rebuild it (the MCP server spec §5.6).
//!
//! **Written by the echo**, which writes every block as the line that makes it and is held to
//! reading back to the same block over a sample of every kind (`every_block_written_reads_back_to_itself`).
//! So a kind the console can make reaches the text form without a writer of its own here: this
//! file used to keep one, for five kinds, and named every other block as omitted.
//!
//! **Nothing here guesses.** A block no line can make -- an imported mesh, a cage whose points
//! are edited by hand rather than typed -- is left out and *named* in an `# omitted:` line, and
//! so is everything that reads it, and so is a relation between curves, so the script never
//! claims to be the document when it is not.
//! The test that holds it is a round trip: run the script on an empty document and compare.
//!
//! A line names what it reads, and the echo writes a block under its name, so an unnamed block
//! is given `b1`, `b2`, … in the script. That is the one thing the rebuilt document has that the
//! original did not, and it is said in the header.

use super::*;
use fieldform_scene::{BooleanOp, Graph, Node, NodeId, Ownership};
use std::collections::{HashMap, HashSet};

/// The script, and the blocks and curves it could not say.
pub(crate) struct Script {
    pub(crate) text: String,
    pub(crate) omitted: Vec<String>,
}

/// Why no line can make `node` as it is, for a kind the echo writes a line for that would not
/// be this block: `None` for every other.
fn not_typed(node: &Node) -> Option<&'static str> {
    match node {
        Node::Cage(_) => Some("a cage's points are edited by hand, not typed, so its line would make the default cube"),
        _ => None,
    }
}

impl App {
    /// The active part, its parameters and the curves, as console lines.
    pub(crate) fn agent_script(&self) -> Script {
        // A copy whose unnamed blocks carry made-up names, in the order the echo makes them, so
        // the same document names the same blocks the same way every time.
        let mut doc = self.doc.clone();
        let graph = self.part_graph().clone();
        let order = crate::echo::new_blocks(&Graph::empty(), &doc, &graph);
        let mut taken: HashSet<String> = crate::names::in_use(&doc).into_iter().map(|(_, n)| n).collect();
        taken.extend(doc.parameters.values().map(|p| p.name.clone()));
        taken.extend(doc.curves.values().map(|c| c.name.clone()));
        let mut spent = 0;
        for id in &order {
            if doc.node_meta.get(id).and_then(|m| m.name.as_ref()).is_none() {
                let name = loop {
                    spent += 1;
                    let n = format!("b{spent}");
                    if !taken.contains(&n) {
                        break n;
                    }
                };
                taken.insert(name.clone());
                doc.node_meta.entry(*id).or_default().name = Some(name);
            }
        }

        // Parameters, each after those it reads, then the curves: the echo's own order, from a
        // document that held nothing.
        let empty = crate::echo::Snapshot::empty();
        let mut lines = crate::echo::lines(&empty, &doc, &Graph::empty(), &[]);
        let mut omitted = Vec::new();
        // **An airfoil is written here, with its curves' names.** Its line is taken back out of
        // the ones above: one that lies on a block is held until the block's own line is
        // written, below, and each is followed by the renames that give its curves the names
        // they have, where those are not the ones its line will make (they are called after the
        // row as it was when they were made, and a replay calls them after the row as it is).
        let airfoil_lines = crate::echo::airfoil_lines(&empty, &doc);
        lines.retain(|line| !airfoil_lines.iter().any(|a| &a.line == line));
        let curve_renames = |id: fieldform_scene::AirfoilId| -> Vec<String> {
            let (Some(airfoil), Some(label)) = (doc.airfoils.get(&id), doc.airfoil_label(id)) else { return Vec::new() };
            airfoil
                .curves()
                .iter()
                .zip(["upper", "lower", "tail"])
                .filter_map(|(curve, part)| Some((format!("{label} {part}"), doc.curve(*curve)?.name.clone())))
                .filter(|(made, has)| made != has)
                .map(|(made, has)| format!("rename {} {}", crate::echo::quoted(&made), crate::echo::word("to", &has)))
                .collect()
        };
        // An airfoil no line can write — one placed along a line, which has no console spelling
        // yet — is named, and so is every block built on its curves.
        let mut unwritten: HashSet<fieldform_scene::CurveId> = HashSet::new();
        for (id, airfoil) in doc.airfoils.iter().filter(|(_, a)| a.stands_in(&doc)) {
            if !airfoil_lines.iter().any(|a| a.id == *id) {
                unwritten.extend(airfoil.curves());
                let why = if crate::echo::airfoil_shape_said(&airfoil.shape) {
                    "it is placed by a line or by two blocks, or reads a block no line names"
                } else {
                    "it is drawn from a file's coordinates, which the document keeps and no line names"
                };
                omitted.push(format!("airfoil {:?}: {why}", doc.airfoil_label(*id).unwrap_or_default()));
            }
        }
        let (early, mut airfoils_waiting): (Vec<crate::echo::AirfoilLine>, Vec<crate::echo::AirfoilLine>) =
            airfoil_lines.into_iter().partition(|a| a.reads.is_empty());
        for airfoil in early {
            lines.push(airfoil.line);
            lines.extend(curve_renames(airfoil.id));
        }
        // **A block built on an airfoil's curves is written after the blocks that airfoil lies
        // on.** The order above knows what a block takes as an input and not what its curves
        // read, so an extrude of an airfoil could come before the plane the airfoil stands on.
        let lies_on: HashMap<fieldform_scene::CurveId, Vec<NodeId>> = doc
            .airfoils
            .values()
            .filter(|a| a.stands_in(&doc))
            .flat_map(|a| a.curves().into_iter().map(|curve| (curve, a.nodes().collect::<Vec<NodeId>>())))
            .collect();
        let order = {
            let mut placed: Vec<NodeId> = Vec::new();
            for &id in &order {
                let mut stack = vec![id];
                while let Some(&top) = stack.last() {
                    if placed.contains(&top) {
                        stack.pop();
                        continue;
                    }
                    let wants: Vec<NodeId> = graph
                        .node(top)
                        .map(|node| {
                            let on = node.curves().into_iter().flat_map(|c| lies_on.get(&c).cloned().unwrap_or_default());
                            on.chain(node.inputs()).collect::<Vec<NodeId>>()
                        })
                        .unwrap_or_default()
                        .into_iter()
                        .filter(|want| order.contains(want) && !placed.contains(want) && !stack.contains(want))
                        .collect();
                    if wants.is_empty() {
                        placed.push(top);
                        stack.pop();
                    } else {
                        stack.extend(wants);
                    }
                }
            }
            placed
        };
        let said_curves: HashSet<String> = lines.iter().filter(|l| l.starts_with("curve ")).cloned().collect();
        let mut curves: Vec<&fieldform_scene::Curve> = doc.curves.values().filter(|c| doc.airfoil_of(c.id).is_none()).collect();
        curves.sort_by(|a, b| a.name.cmp(&b.name));
        for c in curves {
            let quoted = crate::echo::quoted(&c.name);
            if !said_curves.iter().any(|l| l.ends_with(&quoted)) {
                omitted.push(format!("curve {:?}: a curve of more than one span, which no line makes yet", c.name));
            }
        }
        // A relation between curves -- a join held at G1 or G2, an alignment -- is no block and no
        // curve, and the echo writes the line that made it only as it is made.
        if !doc.relations.is_empty() {
            omitted.push(format!(
                "{} relation(s) between curves, such as a join held at G1 or G2: no line writes one back yet",
                doc.relations.len()
            ));
        }

        // **A hole is written as the line that cuts it.** `hole` always cuts a body -- the one
        // named, else the one selected -- so a hole's own line, replayed, cut whatever was on
        // screen. A difference of a body and holes alone is written as its holes, the first naming
        // the body and, by `into=`, the difference, the rest the difference, each its own hole by
        // the line's name, as the hole tool makes them (`echo::hole_cut_lines`).
        let mut cuts: HashMap<NodeId, (NodeId, Vec<NodeId>)> = HashMap::new();
        for (id, node) in graph.nodes() {
            let Node::Boolean { op: BooleanOp::Difference, inputs } = node else { continue };
            let sources: Vec<NodeId> = inputs.iter().filter_map(|o| o.source()).collect();
            let readers = |h: NodeId| graph.nodes().filter(|(_, n)| n.inputs().contains(&h)).count();
            if sources.len() == inputs.len()
                && sources.len() > 1
                && !matches!(graph.node(sources[0]), Some(Node::Hole { .. }))
                && sources[1..].iter().all(|h| matches!(graph.node(*h), Some(Node::Hole { .. })) && readers(*h) == 1)
            {
                cuts.insert(id, (sources[0], sources[1..].to_vec()));
            }
        }
        let cut_by: HashSet<NodeId> = cuts.values().flat_map(|(_, holes)| holes.iter().copied()).collect();

        // Then every block, after what it reads; one that cannot be said is omitted, and so is
        // anything that reads it.
        let mut failed: HashSet<NodeId> = HashSet::new();
        let name_of = |id: NodeId| doc.node_meta.get(&id).and_then(|m| m.name.clone()).unwrap_or_default();
        let names = crate::echo::Names { doc: &doc };
        // The airfoils whose blocks have all had their turn: written, or named as left out when
        // one of those blocks was.
        let mut seen: HashSet<NodeId> = HashSet::new();
        let mut flush = |seen: &HashSet<NodeId>,
                         failed: &HashSet<NodeId>,
                         lines: &mut Vec<String>,
                         omitted: &mut Vec<String>,
                         unwritten: &mut HashSet<fieldform_scene::CurveId>| {
            let (ready, wait): (Vec<_>, Vec<_>) =
                std::mem::take(&mut airfoils_waiting).into_iter().partition(|a| a.reads.iter().all(|r| seen.contains(r)));
            airfoils_waiting = wait;
            for airfoil in ready {
                if airfoil.reads.iter().any(|r| failed.contains(r)) {
                    unwritten.extend(doc.airfoils.get(&airfoil.id).map(|a| a.curves()).unwrap_or_default());
                    omitted.push(format!(
                        "airfoil {:?}: it lies on a block that could not be written",
                        doc.airfoil_label(airfoil.id).unwrap_or_default()
                    ));
                } else {
                    lines.push(airfoil.line);
                    lines.extend(curve_renames(airfoil.id));
                }
            }
        };
        for &id in &order {
            flush(&seen, &failed, &mut lines, &mut omitted, &mut unwritten);
            seen.insert(id);
            let Some(node) = graph.node(id) else { continue };
            let kind = crate::names::operation_word(node);
            if cut_by.contains(&id) {
                continue;
            }
            let why = if node.inputs().iter().any(|i| failed.contains(i)) {
                Some("it reads a block that could not be written".to_string())
            } else if node.curves().iter().any(|c| unwritten.contains(c)) {
                Some("it is built on an airfoil that could not be written".to_string())
            } else if let Some(why) = not_typed(node) {
                Some(why.to_string())
            } else if matches!(node, Node::Hole { .. }) {
                Some("a hole is written only as the line that cuts it from a body, and this one is not a body's alone".to_string())
            } else if let Some((body, holes)) = cuts.get(&id) {
                let mut made = Vec::new();
                let mut said = Ok(());
                for (k, hole) in holes.iter().enumerate() {
                    let (target, into) = if k == 0 { (name_of(*body), Some(name_of(id))) } else { (name_of(id), None) };
                    let own = Some(name_of(*hole)).filter(|n| !n.is_empty());
                    match graph.node(*hole) {
                        Some(node) => match crate::echo::hole_cut_lines(node, own.as_deref(), &target, into.as_deref(), &names) {
                            Some(lines) => made.extend(lines),
                            None => said = Err(crate::echo::keys_of(node, &names).err().unwrap_or_else(|| "a hole no line can write".to_string())),
                        },
                        None => said = Err("a hole that is gone".to_string()),
                    }
                }
                match said {
                    Ok(()) => {
                        lines.extend(made);
                        None
                    }
                    Err(why) => Some(why),
                }
            } else {
                match crate::echo::create_lines(&doc, &graph, id) {
                    Ok(made) => {
                        lines.extend(made);
                        None
                    }
                    Err(why) => Some(why),
                }
            };
            if let Some(why) = why {
                failed.insert(id);
                omitted.push(format!("{kind} {:?}: {why}", name_of(id)));
            }
        }
        flush(&seen, &failed, &mut lines, &mut omitted, &mut unwritten);
        // What was declared a variable, which a line made by its verb is not.
        let mut declared: Vec<String> = order
            .iter()
            .filter(|id| !failed.contains(id) && doc.ownership_nodes.get(id) == Some(&Ownership::Variable))
            .map(|id| format!("variable {}", crate::echo::quoted(&name_of(*id))))
            .collect();
        declared.sort();
        lines.extend(declared);

        let mut text = String::from(
            "# Rebuilds the active part on an empty document. A block nothing names is called b1, b2, ...\n",
        );
        for l in &lines {
            text.push_str(l);
            text.push('\n');
        }
        for o in &omitted {
            text.push_str(&format!("# omitted: {o}\n"));
        }
        Script { text, omitted }
    }
}

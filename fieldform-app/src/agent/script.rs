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
        let empty = crate::echo::Snapshot {
            graph: Graph::empty(),
            parameters: Default::default(),
            curves: Default::default(),
            variables: Default::default(),
            names: Default::default(),
            labels: Default::default(),
            profiles: Default::default(),
            profile_labels: Default::default(),
            cages: Default::default(),
        };
        let mut lines = crate::echo::lines(&empty, &doc, &Graph::empty(), &[]);
        let mut omitted = Vec::new();
        let said_curves: HashSet<String> = lines.iter().filter(|l| l.starts_with("curve ")).cloned().collect();
        let mut curves: Vec<&fieldform_scene::Curve> = doc.curves.values().collect();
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
        for &id in &order {
            let Some(node) = graph.node(id) else { continue };
            let kind = crate::names::operation_word(node);
            if cut_by.contains(&id) {
                continue;
            }
            let why = if node.inputs().iter().any(|i| failed.contains(i)) {
                Some("it reads a block that could not be written".to_string())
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

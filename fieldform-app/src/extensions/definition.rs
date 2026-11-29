// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026 49form
//! What the application reads out of a document when it is read as an extension: its graph, its
//! inputs and its output.
//!
//! **The same reader as opening a document**, and nothing else. A file is read with
//! `fieldform_io::open`, so an extension can hold exactly what a document can, and no code of any
//! kind: there is no path from a file in a folder to anything that runs.

use fieldform_scene::{BlockKey, Document, Node, NodeId, Ownership, ParamValue, PartId};

/// One declared input: a variable of the file that a host fills in.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Input {
    /// The variable's name in the file.
    pub(crate) name: String,
    pub(crate) kind: InputKind,
}

/// What an input takes. Numbers and bodies only in this version; every other kind of variable
/// is carried as part of the definition and is not an input.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum InputKind {
    /// A number, defaulting to the value it has in the file.
    Number { default: f64 },
    /// A body. **No default**: whatever the author left in the variable is a placeholder for
    /// their own view of the file, and a host fills it.
    Body,
}

impl InputKind {
    /// The word a listing prints for the type.
    pub(crate) fn word(&self) -> &'static str {
        match self {
            InputKind::Number { .. } => "number",
            InputKind::Body => "body",
        }
    }
}

/// A document read as a definition.
#[derive(Clone, Debug)]
pub(crate) struct Definition {
    /// The document as the file holds it.
    pub(crate) doc: Document,
    /// Its one part, whose graph is the definition's.
    pub(crate) part: PartId,
    /// The inputs, in the order they are offered.
    pub(crate) inputs: Vec<Input>,
    /// The body that stands for the definition, when there is exactly one (§4.5). `None` is a
    /// definition with no single output, which inserts as rows and nothing else.
    pub(crate) output: Option<NodeId>,
}

/// Why a file cannot be inserted. Both are listed, greyed, with the reason, never skipped.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Unreadable {
    /// The file holds a block this build does not know, by the kind's own name (D3).
    NeedsNewerBuild(String),
    /// The file is not a document this build can read as a definition, with the reason.
    DoesNotOpen(String),
}

impl Definition {
    /// Reads `doc` as a definition.
    ///
    /// **One part.** A part is what a definition's graph is, and parts and assemblies are out of
    /// scope; a file of several is refused by name rather than read for its first part, which
    /// would be a part chosen by hash order.
    pub(crate) fn of(doc: Document) -> Result<Definition, Unreadable> {
        let part = match doc.parts.len() {
            1 => *doc.parts.keys().next().expect("one part"),
            0 => return Err(Unreadable::DoesNotOpen("it holds no part".to_string())),
            n => {
                return Err(Unreadable::DoesNotOpen(format!(
                    "it holds {n} parts, and an extension is one part"
                )));
            }
        };
        let graph = &doc.parts[&part].graph;
        let mut unknown: Vec<String> = graph
            .nodes()
            .filter_map(|(_, node)| match node {
                Node::Unknown(u) => Some(u.kind().unwrap_or("a block with no kind").to_string()),
                _ => None,
            })
            .collect();
        unknown.sort();
        unknown.dedup();
        if let Some(kind) = unknown.into_iter().next() {
            return Err(Unreadable::NeedsNewerBuild(kind));
        }
        let inputs = inputs_of(&doc, part);
        let output = output_of(&doc, part);
        Ok(Definition { doc, part, inputs, output })
    }

    /// The output's name in the file, for a listing.
    pub(crate) fn output_name(&self) -> Option<String> {
        let id = self.output?;
        Some(
            self.doc
                .node_meta
                .get(&id)
                .and_then(|m| m.name.clone())
                .unwrap_or_else(|| {
                    let graph = &self.doc.parts[&self.part].graph;
                    graph.node(id).map(crate::names::operation_word).unwrap_or("Block").to_string()
                }),
        )
    }

    /// What saving a document as this definition says it will be: *"inputs: radius (number),
    /// Target (body); output: Shell_0"*, or *"no inputs — a fixed shape"*, and *"no single output
    /// — inserts as rows"* where §4.5 finds none.
    pub(crate) fn summary(&self) -> String {
        let inputs = if self.inputs.is_empty() {
            "no inputs — a fixed shape".to_string()
        } else {
            let listed: Vec<String> =
                self.inputs.iter().map(|i| format!("{} ({})", i.name, i.kind.word())).collect();
            format!("inputs: {}", listed.join(", "))
        };
        let output = match self.output_name() {
            Some(name) => format!("output: {name}"),
            None => "no single output — inserts as rows".to_string(),
        };
        format!("{inputs}; {output}")
    }
}

/// The file's variables in the order its list shows them (I1), the ones a host can fill.
///
/// The list puts the named numbers first, by name, and then the blocks in the order they were
/// made, so that is the order here. A number that is an expression is derived and never an input
/// (I3). A block variable is an input only when it is a body (I4): a plane, a point, a ramp or a
/// curve held as a variable is carried inside the definition as it is.
///
/// The Inputs region that would narrow this (I2) is not built, so every variable is offered.
fn inputs_of(doc: &Document, part: PartId) -> Vec<Input> {
    let mut numbers: Vec<(&str, f64)> = doc
        .parameters
        .values()
        .filter_map(|p| match p.value {
            ParamValue::Literal(v) => Some((p.name.as_str(), v)),
            ParamValue::Expression(_) => None,
        })
        .collect();
    numbers.sort_by(|a, b| a.0.cmp(b.0));
    let mut inputs: Vec<Input> = numbers
        .into_iter()
        .map(|(name, v)| Input { name: name.to_string(), kind: InputKind::Number { default: v } })
        .collect();
    let graph = &doc.parts[&part].graph;
    for id in doc.listed_blocks(graph) {
        let Some(node) = graph.node(id) else { continue };
        if doc.ownership(BlockKey::Node(id)) != Ownership::Variable || !is_body_input(node) {
            continue;
        }
        let Some(name) = doc.node_meta.get(&id).and_then(|m| m.name.clone()) else { continue };
        inputs.push(Input { name, kind: InputKind::Body });
    }
    inputs
}

/// Whether a block held as a variable is a body a host can bind: a solid or a surface, not a
/// plane, a point or a number.
fn is_body_input(node: &Node) -> bool {
    node.is_body() && !matches!(node, Node::Plane { .. })
}

/// The one top-level body (O2), or none (O3). The Output region that would name one (O1) is not
/// built.
///
/// **Never a union made on the author's behalf**: several bodies is no single output, and the
/// definition inserts as rows.
fn output_of(doc: &Document, part: PartId) -> Option<NodeId> {
    let graph = &doc.parts[&part].graph;
    let bodies: Vec<NodeId> = graph
        .roots()
        .into_iter()
        .filter(|id| graph.node(*id).is_some_and(Node::is_body))
        .collect();
    match bodies.as_slice() {
        [one] => Some(*one),
        _ => None,
    }
}

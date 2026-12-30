// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026 49form
//! Insert expanded: a definition's blocks copied into a host as ordinary blocks (§6).
//!
//! **Everything is worked out before anything is written.** [`prepare`] reads the host and the
//! definition and answers the commands that make the insert one entry on the history, or the
//! reason it cannot be made; a refusal leaves the host exactly as it was.

use super::definition::Definition;
use fieldform_ops::{
    Command, Named, SetCurve, SetName, SetOwnership, SetParameter, SetPartGraph, SetRelation,
    SetSketch, SetSurfaceAxis, SetSurfacePoint,
};
use fieldform_scene::{
    BlockKey, CageId, CellMap, CurveId, Document, Expression, Guide, GuideFrame, MeshData, MeshId,
    Node, NodeId, Ownership, ParamId, ParamRef, ParamValue, Parameter, PartId, QuadMeshId,
    RelationId, RelationRecord,
};
use std::collections::{HashMap, HashSet};

/// An insert worked out and not yet made.
pub(crate) struct Prepared {
    /// One entry's worth: the parameters, the curves, the graph edit, and what is keyed by them.
    pub(crate) commands: Vec<Box<dyn Command>>,
    /// Geometry the graph names by document id, which no command adds (as a paste writes its
    /// cages): written straight into the document before the commands run, and taken out again
    /// if they refuse.
    pub(crate) cages: Vec<(CageId, fieldform_cage::CageBody)>,
    pub(crate) meshes: Vec<(MeshId, MeshData)>,
    pub(crate) surfaces: Vec<(QuadMeshId, fieldform_cage::QuadMesh, Option<String>)>,
    /// The new blocks in the order the file lists them, for their stamps.
    pub(crate) nodes: Vec<NodeId>,
    /// The new curves in the order the file made them.
    pub(crate) curves: Vec<CurveId>,
    /// The new named numbers.
    pub(crate) numbers: Vec<ParamId>,
    /// The copy of the definition's output, when it has one.
    pub(crate) output: Option<NodeId>,
    /// Every name that was taken in the host and arrives with a suffix, as (file, host).
    pub(crate) renamed: Vec<(String, String)>,
}

impl Prepared {
    /// Everything it brings that a section of the notebook can hold.
    pub(crate) fn rows(&self) -> Vec<fieldform_scene::SectionRow> {
        use fieldform_scene::SectionRow as Row;
        (self.nodes.iter().map(|id| Row::Node(*id)))
            .chain(self.curves.iter().map(|id| Row::Curve(*id)))
            .chain(self.numbers.iter().map(|id| Row::Parameter(*id)))
            .chain(self.surfaces.iter().map(|(id, ..)| Row::Surface(*id)))
            .collect()
    }

    /// Writes the geometry the commands name, ahead of running them.
    pub(crate) fn write_geometry(&self, doc: &mut Document) {
        for (id, cage) in &self.cages {
            doc.cages.insert(*id, cage.clone());
        }
        for (id, mesh) in &self.meshes {
            doc.meshes.insert(*id, mesh.clone());
        }
        for (id, surface, name) in &self.surfaces {
            doc.quad_meshes.insert(*id, surface.clone());
            if let Some(name) = name {
                doc.surface_names.insert(*id, name.clone());
            }
        }
    }

    /// Takes the geometry out again, after the commands refused.
    pub(crate) fn unwrite_geometry(&self, doc: &mut Document) {
        for (id, _) in &self.cages {
            doc.cages.remove(id);
        }
        for (id, _) in &self.meshes {
            doc.meshes.remove(id);
        }
        for (id, _, _) in &self.surfaces {
            doc.quad_meshes.remove(id);
            doc.surface_names.remove(id);
        }
    }
}

/// The names a host already answers to, and the ones this insert has handed out.
///
/// **Against blocks, parameters and curves alike, ignoring case**, for the reason
/// `names::instance_name` gives: a console line looks a word up as all three.
struct Names {
    taken: HashSet<String>,
}

impl Names {
    fn of(host: &Document) -> Self {
        let taken = crate::names::in_use(host)
            .into_iter()
            .map(|(_, n)| n)
            .chain(host.parameters.values().map(|p| p.name.clone()))
            .chain(host.curves.values().map(|c| c.name.clone()))
            .map(|n| n.to_lowercase())
            .collect();
        Self { taken }
    }

    /// `base` if nothing answers to it, else the lowest free `base_<n>` (the notebook spec §5),
    /// and from now on taken.
    fn claim(&mut self, base: &str) -> String {
        let free = |name: &str, taken: &HashSet<String>| !taken.contains(&name.to_lowercase());
        let name = if free(base, &self.taken) {
            base.to_string()
        } else {
            (1..)
                .map(|n| format!("{base}_{n}"))
                .find(|candidate| free(candidate, &self.taken))
                .expect("the integers do not run out")
        };
        self.taken.insert(name.to_lowercase());
        name
    }
}

/// The old-to-new maps a copy is written through.
#[derive(Default)]
struct Maps {
    params: HashMap<ParamId, ParamId>,
    nodes: HashMap<NodeId, NodeId>,
}

impl Maps {
    /// Points one number at the copies: a named parameter at its copy, a ramp at its copy, a
    /// literal left as it is.
    fn number(&self, r: &mut ParamRef) -> Result<(), String> {
        match r {
            ParamRef::Literal(_) => Ok(()),
            ParamRef::Named(p) => {
                *p = *self.params.get(p).ok_or("a number reads a parameter the file does not hold")?;
                Ok(())
            }
            ParamRef::Field(n) => {
                *n = *self.nodes.get(n).ok_or("a number is driven by a block the file does not hold")?;
                Ok(())
            }
        }
    }

    fn node(&self, id: NodeId) -> Result<NodeId, String> {
        self.nodes.get(&id).copied().ok_or_else(|| "something names a block the file does not hold".to_string())
    }
}

/// Works out inserting `def` into `part` of `host`, as ordinary blocks (§6).
///
/// **Fresh ids for everything**, as paste assigns them, so nothing the host holds is shared with
/// the file or with another insert of it. **Names the host already uses get the lowest free
/// suffix**, and every expression that names a renamed number is written again with its new name
/// (§6.3): the text is rendered from the file's tree with the names the copies will have, and
/// parsed again among the copies alone. Never among the host's names as well, which is the
/// capture §1 warns of: a host `radius` is not reachable from a text that said the file's.
///
/// What is copied is every block of the part, every curve and the relations, sketches and
/// surface axes keyed by them, every named number, and the cages, meshes and surfaces the blocks
/// name. Imported source files are not (a mesh body brings its mesh), and presentation is not:
/// the eyes, the drag order, the graph view's layout.
pub(crate) fn prepare(host: &Document, part: PartId, def: &Definition) -> Result<Prepared, String> {
    let file = &def.doc;
    let graph = &file.parts[&def.part].graph;
    let before = host.parts.get(&part).ok_or("the part to insert into is gone")?.graph.clone();
    let mut names = Names::of(host);
    let mut renamed: Vec<(String, String)> = Vec::new();
    let mut claim = |names: &mut Names, base: &str| {
        let got = names.claim(base);
        if got != base {
            renamed.push((base.to_string(), got.clone()));
        }
        got
    };
    let mut maps = Maps::default();

    // The numbers, read before what reads them so each is put in among the ones it names.
    let order = file
        .parameter_order()
        .map_err(|_| "its named numbers read each other in a loop".to_string())?;
    let mut sorted: Vec<ParamId> = order.clone();
    sorted.sort_by(|a, b| file.parameters[a].name.cmp(&file.parameters[b].name));
    let mut new_name: HashMap<ParamId, String> = HashMap::new();
    for old in &sorted {
        new_name.insert(*old, claim(&mut names, &file.parameters[old].name));
        maps.params.insert(*old, ParamId::new());
    }
    let by_name: HashMap<String, ParamId> =
        new_name.iter().map(|(old, name)| (name.clone(), maps.params[old])).collect();
    let among_copies = |name: &str| by_name.get(name).copied();
    let renamed_text = |old: ParamId| new_name.get(&old).cloned().unwrap_or_else(|| old.to_string());
    let mut commands: Vec<Box<dyn Command>> = Vec::new();
    for old in &order {
        let p = &file.parameters[old];
        let value = match &p.value {
            ParamValue::Literal(v) => ParamValue::Literal(*v),
            ParamValue::Expression(e) => {
                let text = e.rendered(&renamed_text);
                ParamValue::Expression(Expression::parse(&text, &among_copies).map_err(|err| {
                    format!("{}'s expression did not carry across: {err}", p.name)
                })?)
            }
        };
        let id = maps.params[old];
        commands.push(Box::new(SetParameter::insert(Parameter { id, name: new_name[old].clone(), value })));
    }

    // The geometry the blocks name by document id.
    let mut cages: HashMap<CageId, CageId> = HashMap::new();
    let mut cage_copies = Vec::new();
    let mut meshes: HashMap<MeshId, MeshId> = HashMap::new();
    let mut mesh_copies = Vec::new();
    let mut surfaces: HashMap<QuadMeshId, QuadMeshId> = HashMap::new();
    let mut surface_copies = Vec::new();
    let mut ids: Vec<NodeId> = graph.nodes().map(|(id, _)| id).collect();
    ids.sort();
    for id in &ids {
        match graph.node(*id) {
            Some(Node::Cage(c)) if !cages.contains_key(c) => {
                let body = file.cage_body(*c).ok_or("a cage block names a cage the file does not hold")?;
                let fresh = CageId::new();
                cages.insert(*c, fresh);
                cage_copies.push((fresh, body.clone()));
            }
            Some(Node::Mesh(m)) if !meshes.contains_key(m) => {
                let mut mesh = file.meshes.get(m).ok_or("a mesh block names a mesh the file does not hold")?.clone();
                // The source file is not carried, so the copy names none.
                mesh.source = None;
                let fresh = MeshId::new();
                meshes.insert(*m, fresh);
                mesh_copies.push((fresh, mesh));
            }
            Some(Node::Lattice { map: CellMap::Conformal { surface, .. }, .. }) if !surfaces.contains_key(surface) => {
                let mesh = file.quad_meshes.get(surface).ok_or("a lattice follows a surface the file does not hold")?;
                let fresh = QuadMeshId::new();
                surfaces.insert(*surface, fresh);
                surface_copies.push((fresh, mesh.clone(), file.surface_names.get(surface).cloned()));
            }
            _ => {}
        }
    }

    // The curves' ids first, since a block names them; the curves themselves after the blocks,
    // since a curve's ends sit on points.
    let mut curve_order: Vec<CurveId> = file.curves.keys().copied().collect();
    curve_order.sort_by_key(|id| (file.curves_created.get(id).copied().unwrap_or(0), id.raw()));
    let curve_map: HashMap<CurveId, CurveId> = curve_order.iter().map(|id| (*id, CurveId::new())).collect();

    // The blocks, each after what it reads.
    let order = graph.evaluation_order().ok_or("its blocks read each other in a loop")?;
    let mut after = before.clone();
    for old in order {
        let Some(node) = graph.node(old) else { continue };
        let mut node = node.remapped(&maps.nodes, &cages, &curve_map);
        for r in node.param_refs_mut() {
            maps.number(r)?;
        }
        match &mut node {
            Node::Mesh(m) => *m = meshes[&*m],
            Node::Lattice { map: CellMap::Conformal { surface, .. }, .. } => *surface = surfaces[&*surface],
            Node::Expression { text, .. } => {
                text.rerender(&renamed_text);
                text.resolve(&among_copies)
                    .map_err(|err| format!("an Expression block's text did not carry across: {err}"))?;
            }
            _ => {}
        }
        let fresh = after.add(node);
        maps.nodes.insert(old, fresh);
    }

    // Names: the variables' first, so an input keeps its own name wherever one can.
    let listed = file.listed_blocks(graph);
    let mut variables = Vec::new();
    let mut named = Vec::new();
    for old in &listed {
        let Some(name) = file.node_meta.get(old).and_then(|m| m.name.as_deref()) else { continue };
        if file.ownership(BlockKey::Node(*old)) == Ownership::Variable {
            variables.push((*old, name));
        } else {
            named.push((*old, name));
        }
    }
    let mut block_names: Vec<(NodeId, String, bool)> = Vec::new();
    for (old, name) in variables {
        block_names.push((maps.node(old)?, claim(&mut names, name), true));
    }
    for (old, name) in named {
        block_names.push((maps.node(old)?, claim(&mut names, name), false));
    }

    let mut curve_ownership = Vec::new();
    for old in &curve_order {
        let curve = &file.curves[old];
        let mut copy = curve.clone();
        copy.id = curve_map[old];
        copy.name = claim(&mut names, &curve.name);
        for index in 0..curve.control_points().len() {
            if let Some(point) = curve.placed_on(index) {
                copy.place_on(index, Some(maps.node(point)?));
            }
        }
        if file.ownership(BlockKey::Curve(*old)) == Ownership::Variable {
            curve_ownership.push((copy.id, copy.name.clone()));
        }
        commands.push(Box::new(SetCurve::insert(copy)));
    }

    commands.push(Box::new(SetPartGraph::new(part, before, after)));

    // What is keyed by a curve or a block, each pointed at the copies.
    let mut relations: Vec<&RelationRecord> = file.relations.values().collect();
    relations.sort_by_key(|r| format!("{:?}", r.relation));
    for record in relations {
        let relation = crate::curve_edits::remapped(&record.relation, &curve_map)
            .ok_or("a relation names a curve the file does not hold")?;
        commands.push(Box::new(SetRelation::insert(
            RelationId::new(),
            RelationRecord { relation, broken: record.broken.clone() },
        )));
    }
    for (curve, sketch) in &file.sketches {
        let mut sketch = sketch.clone();
        sketch.plane = maps.node(sketch.plane)?;
        commands.push(Box::new(SetSketch::insert(curve_map[curve], sketch)));
    }
    // **An airfoil goes across with its curves and stays one** (the airfoil block spec §6):
    // without its record an extension holding an airfoil would insert dead curves. Everything it
    // names is in the file, so everything is redirected; the line across a closed tail is not in
    // the file, and its id is drawn fresh.
    let mut airfoils: Vec<&fieldform_scene::Airfoil> = file.airfoils.values().filter(|a| a.stands_in(file)).collect();
    airfoils.sort_by_key(|a| (file.curves_created.get(&a.upper).copied().unwrap_or(0), a.upper.raw()));
    for airfoil in airfoils {
        let fresh_tail = CurveId::new();
        let copy = airfoil
            .redirected(
                &|curve| curve_map.get(&curve).copied().or_else(|| (curve == airfoil.tail).then_some(fresh_tail)),
                &|node| maps.nodes.get(&node).copied(),
                &|param| maps.params.get(&param).copied(),
            )
            .ok_or("an airfoil names something the file does not hold")?;
        commands.push(Box::new(fieldform_ops::SetAirfoil::insert(fieldform_scene::AirfoilId::new(), copy)));
    }
    for (curve, axis) in &file.surface_axes {
        let mut axis = *axis;
        axis.body = maps.node(axis.body)?;
        maps.number(&mut axis.u)?;
        maps.number(&mut axis.v)?;
        maps.number(&mut axis.length)?;
        if let Some(seed) = &mut axis.seed {
            for r in seed.iter_mut() {
                maps.number(r)?;
            }
        }
        commands.push(Box::new(SetSurfaceAxis::insert(curve_map[curve], axis)));
    }
    for (point, record) in &file.surface_points {
        let mut record = *record;
        record.body = maps.node(record.body)?;
        if let GuideFrame::Plane { node } = &mut record.frame {
            *node = maps.node(*node)?;
        }
        match &mut record.guide {
            Guide::Spot { at, .. } | Guide::Nearest { at } => {
                for r in at.iter_mut() {
                    maps.number(r)?;
                }
            }
            Guide::Ray { u, v, .. } => {
                maps.number(u)?;
                maps.number(v)?;
            }
        }
        commands.push(Box::new(SetSurfacePoint::insert(maps.node(*point)?, record)));
    }

    for (id, name, variable) in &block_names {
        if *variable {
            commands.push(Box::new(SetOwnership::new(BlockKey::Node(*id), Ownership::Variable, Some(name))));
        } else {
            commands.push(Box::new(SetName::new(Named::Block(*id), name)));
        }
    }
    for (id, name) in &curve_ownership {
        commands.push(Box::new(SetOwnership::new(BlockKey::Curve(*id), Ownership::Variable, Some(name))));
    }
    let mut rows: Vec<(&CurveId, &String)> = file.profile_names.iter().collect();
    rows.sort();
    for (key, name) in rows {
        if let Some(copy) = curve_map.get(key) {
            commands.push(Box::new(SetName::new(Named::Profile(*copy), name)));
        }
    }

    let output = def.output.map(|o| maps.node(o)).transpose()?;
    Ok(Prepared {
        commands,
        cages: cage_copies,
        meshes: mesh_copies,
        surfaces: surface_copies,
        nodes: listed.iter().filter_map(|id| maps.nodes.get(id).copied()).collect(),
        curves: curve_order.iter().map(|id| curve_map[id]).collect(),
        numbers: maps.params.values().copied().collect(),
        output,
        renamed,
    })
}

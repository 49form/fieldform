// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026 49form
//! The GUI types the command language (the interaction spec §6).
//!
//! **Every block can be written as the line that makes it, and every edit as the keys that
//! changed.** [`keys_of`] is the inverse of the readers in `console_keys` and `block_edit`: what it
//! writes, they read back to the same block, and `every_block_written_reads_back_to_itself` holds
//! the pair to that over a sample of every kind with every field set. The echo is built on that
//! and on nothing else, so a line the GUI prints is a line the console would run to the same
//! effect -- the contract §6.3 states and T1 tests end to end.
//!
//! **Floats print as Rust's shortest round-trip form** (§6.3), so `0.1` is written `0.1` and reads
//! back to the same bits. **A parameter is written by its name**, so a field driven by an
//! expression echoes the expression's name and the expression its own source text, never the
//! value it happens to evaluate to.
//!
//! Free of the `App`: it reads a `Document` and nothing else.

use fieldform_scene::{
    AngleSides, Attractor, BooleanOp, CellMap, Continuity, Corners, CurveId, Document, Ends, Fillet,
    Frame, Graph, LatticePhase, LoftSmooth, Node, NodeId, Operand, Outline, ParamId, ParamRef,
    PatternKind, Place, Section, Sides, Spacing, Taper, Turn, WallEnds, WallSide,
};

/// What a block, a curve and a parameter are called, for a line that names them.
pub struct Names<'a> {
    pub doc: &'a Document,
}

impl Names<'_> {
    pub fn block(&self, id: NodeId) -> Result<String, String> {
        self.doc
            .node_meta
            .get(&id)
            .and_then(|m| m.name.clone())
            .ok_or_else(|| "it reads a block with no name, which no line can name".to_string())
    }

    /// A surface to follow, by the name its row shows.
    pub fn surface(&self, id: fieldform_scene::QuadMeshId) -> Result<String, String> {
        self.doc.surface_names.get(&id).cloned().ok_or_else(|| "it follows a surface with no name, which no line can name".to_string())
    }

    pub fn curve(&self, id: CurveId) -> Result<String, String> {
        self.doc.curve(id).map(|c| c.name.clone()).ok_or_else(|| "it names a curve that is gone".to_string())
    }

    /// A profile by the name a line finds it under: the curve's own, or the row of the airfoil
    /// that draws it. **The row, because the row is what the airfoil's line names**: its curves
    /// are called after the row as it was when they were made, and a replay calls them after the
    /// row as it is, so only the row's name is the same on both sides.
    pub fn profile(&self, id: CurveId) -> Result<String, String> {
        match self.doc.airfoil_of(id).and_then(|(airfoil, _)| self.doc.airfoil_label(airfoil)) {
            Some(label) => Ok(label),
            None => self.curve(id),
        }
    }

    /// The profile a slot names ([`Self::profile`]), or the word that empties one.
    pub fn profile_slot(&self, slot: &fieldform_scene::CurveSlot) -> Result<String, String> {
        match slot.source() {
            Some(id) => self.profile(id),
            None => Ok(crate::console_keys::NOTHING.to_string()),
        }
    }

    /// The curve a slot names, or the word that empties one -- so a block waiting for its curve
    /// echoes as the line that makes it waiting (`pipe curve=none`).
    pub fn curve_slot(&self, slot: &fieldform_scene::CurveSlot) -> Result<String, String> {
        match slot.source() {
            Some(id) => self.curve(id),
            None => Ok(crate::console_keys::NOTHING.to_string()),
        }
    }

    pub fn param(&self, id: ParamId) -> Result<String, String> {
        self.doc
            .parameters
            .get(&id)
            .map(|p| p.name.clone())
            .ok_or_else(|| "it reads a parameter that is gone".to_string())
    }
}

/// A number as the console reads it back exactly: the shortest form that round-trips.
pub fn number(v: f64) -> String {
    // `-0` reads as the integer nought, which is the same number; written plainly.
    if v == 0.0 { "0".to_string() } else { format!("{v}") }
}

fn value(r: &ParamRef, n: &Names) -> Result<String, String> {
    match r {
        ParamRef::Literal(v) => Ok(number(*v)),
        ParamRef::Named(id) => n.param(*id),
        ParamRef::Field(id) => n.block(*id),
    }
}

fn triple(t: &[ParamRef; 3], n: &Names) -> Result<String, String> {
    Ok(format!("{},{},{}", value(&t[0], n)?, value(&t[1], n)?, value(&t[2], n)?))
}

fn place(p: &Place, n: &Names) -> Result<String, String> {
    match p {
        Place::At(t) => triple(t, n),
        _ => Err("a place taken from another block has no console spelling yet".to_string()),
    }
}

fn turn(t: &Turn, n: &Names) -> Result<String, String> {
    match t {
        Turn::By(t) => triple(t, n),
        _ => Err("a turn taken from another block has no console spelling yet".to_string()),
    }
}

fn ends(e: &Ends, n: &Names) -> Result<(String, String), String> {
    match e {
        Ends::At { from, to } => Ok((place(from, n)?, place(to, n)?)),
        _ => Err("ends taken from a curve have no console spelling yet".to_string()),
    }
}

fn frame(f: &Frame, n: &Names) -> Result<(String, String), String> {
    match f {
        Frame::At { origin, axis } => Ok((triple(origin, n)?, triple(axis, n)?)),
        _ => Err("a frame taken from another block has no console spelling yet".to_string()),
    }
}

fn operand(o: &Operand, n: &Names) -> Result<String, String> {
    match o.source() {
        Some(id) => n.block(id),
        None => Ok(crate::console_keys::NOTHING.to_string()),
    }
}

fn op_word(op: BooleanOp) -> &'static str {
    match op {
        BooleanOp::Union => "union",
        BooleanOp::Difference => "subtract",
        BooleanOp::Intersection => "intersect",
    }
}

fn g_word(c: Continuity) -> &'static str {
    match c {
        Continuity::G1 => "1",
        Continuity::G2 => "2",
        Continuity::Chamfer => "chamfer",
    }
}

/// A profile solid's rims: the reach always, so an edit back to hard is a key that changed rather
/// than one that went quiet, and the shape only where there is a rim to shape -- `rims_continuity=`
/// on a hard rim is refused.
fn rims_keys(rims: &fieldform_scene::Rims, n: &Names, keys: &mut Vec<(&'static str, String)>) -> Result<(), String> {
    keys.push(("rims", value(&rims.radius, n)?));
    if !rims.is_plainly_hard() {
        keys.push(("rims_continuity", g_word(rims.continuity).to_string()));
        // Which ends, by the word `rims_at=` reads, so a rim on one end echoes back as one.
        keys.push((
            "rims_at",
            match rims.at {
                fieldform_scene::RimEnds::Both => "both",
                fieldform_scene::RimEnds::Start => "start",
                fieldform_scene::RimEnds::End => "end",
            }
            .to_string(),
        ));
        // A chamfer's second leg, only where there is one.
        if let Some(second) = &rims.second {
            keys.push(("rims_second", value(second, n)?));
        }
    }
    Ok(())
}

/// A box's or a cylinder's edge as `edge=` and `edge_continuity=`, and nothing for a sharp one --
/// which is what a line that never named them builds.
fn edge_keys(edge: &Fillet, n: &Names, keys: &mut Vec<(&'static str, String)>) -> Result<(), String> {
    if !edge.is_plainly_hard() {
        keys.push(("edge", value(&edge.radius, n)?));
        keys.push(("edge_continuity", g_word(edge.continuity).to_string()));
    }
    Ok(())
}

fn corners_word(c: Corners) -> &'static str {
    match c {
        Corners::Round => "round",
        Corners::Sharp => "sharp",
    }
}

/// A block written as keys: the verb that makes its kind, the keys that make it, and the keys
/// `set` gives it after, for a placement whose verb can say only one of its three amounts.
#[derive(Clone, Debug, PartialEq)]
pub struct Written {
    pub verb: &'static str,
    pub keys: Vec<(&'static str, String)>,
    pub after: Vec<(&'static str, String)>,
}

/// What a curve-built block is built on, as keys.
fn outline(o: &Outline, n: &Names, keys: &mut Vec<(&'static str, String)>) -> Result<(), String> {
    match o {
        Outline::Closed { profile } => keys.push(("profile", n.profile_slot(profile)?)),
        Outline::Wall { curve, thickness, side, ends } => {
            keys.push(("curve", n.curve_slot(curve)?));
            keys.push(("thickness", value(thickness, n)?));
            keys.push((
                "side",
                match side {
                    WallSide::Centre => "centre",
                    WallSide::Left => "left",
                    WallSide::Right => "right",
                }
                .to_string(),
            ));
            keys.push((
                "ends",
                match ends {
                    WallEnds::Square => "square",
                    WallEnds::Round => "round",
                }
                .to_string(),
            ));
        }
    }
    Ok(())
}

/// The keys that make `node`, as its create verb reads them, or why it cannot be written.
///
/// Every key is written whether or not it is the default, so a line says the whole block and does
/// not lean on a default that may change.
pub fn keys_of(node: &Node, n: &Names) -> Result<Written, String> {
    let mut keys: Vec<(&'static str, String)> = Vec::new();
    let mut after: Vec<(&'static str, String)> = Vec::new();
    let verb = crate::block_edit::verb_of(node).map(|(w, _)| w).ok_or("no line makes a block of this kind")?;
    match node {
        Node::Point { at } => keys.push(("at", triple(at, n)?)),
        // A plane standing partway along a curve is said the way it is typed: the curve and how far
        // along (backlog item 85).
        Node::Plane {
            origin: Place::OnCurve { curve, at },
            flipped,
            turn: Turn::OnCurve { curve: facing, at: facing_at },
        } if curve == facing && at == facing_at => {
            keys.push(("on", n.curve(*curve)?));
            keys.push(("at", value(at, n)?));
            keys.push(("flipped", flipped.to_string()));
        }
        Node::Plane { origin, flipped, turn: t } => {
            keys.push(("origin", place(origin, n)?));
            keys.push(("turn", turn(t, n)?));
            keys.push(("flipped", flipped.to_string()));
        }
        Node::Sphere { centre, radius } => {
            keys.push(("radius", value(radius, n)?));
            keys.push(("centre", place(centre, n)?));
        }
        // The text as it stands -- `word` quotes the pair, since it has spaces in it -- then
        // what bounds and divides it, and the frame it is read in.
        Node::Expression { text, frame: f, size, divisor, claim } => {
            let (origin, axis) = frame(f, n)?;
            // On one line: a console line ends at a line break, and a formula laid out over
            // several (backlog item 170) means the same with its breaks as spaces.
            keys.push(("text", text.source().lines().map(str::trim).filter(|l| !l.is_empty()).collect::<Vec<_>>().join(" ")));
            keys.push(("size", triple(size, n)?));
            keys.push(("divisor", match divisor {
                fieldform_scene::WrittenDivisor::Measured => fieldform_scene::WrittenDivisor::MEASURED.to_string(),
                fieldform_scene::WrittenDivisor::Typed(r) => value(r, n)?,
            }));
            keys.push(("claim", claim.word().to_string()));
            keys.push(("origin", origin));
            keys.push(("axis", axis));
        }
        Node::Cuboid { centre, size, turn: t, edge } => {
            keys.push(("size", triple(size, n)?));
            keys.push(("centre", place(centre, n)?));
            keys.push(("turn", turn(t, n)?));
            edge_keys(edge, n, &mut keys)?;
        }
        Node::SkewedBox { centre, edges } => {
            keys.push(("centre", place(centre, n)?));
            let rows: Result<Vec<String>, String> = edges.iter().map(|e| triple(e, n)).collect();
            keys.push(("edges", rows?.join(";")));
        }
        Node::Cylinder { ends: e, radius, edge } => {
            let (from, to) = ends(e, n)?;
            keys.push(("radius", value(radius, n)?));
            keys.push(("from", from));
            keys.push(("to", to));
            edge_keys(edge, n, &mut keys)?;
        }
        Node::Cone { ends: e, base_radius, top_radius, edge } => {
            let (from, to) = ends(e, n)?;
            keys.push(("base_radius", value(base_radius, n)?));
            keys.push(("top_radius", value(top_radius, n)?));
            keys.push(("from", from));
            keys.push(("to", to));
            edge_keys(edge, n, &mut keys)?;
        }
        Node::Torus { centre, major_radius, minor_radius, turn: t } => {
            keys.push(("major_radius", value(major_radius, n)?));
            keys.push(("minor_radius", value(minor_radius, n)?));
            keys.push(("centre", place(centre, n)?));
            keys.push(("turn", turn(t, n)?));
        }
        Node::Oloid { centre, radius, spread, turn: t } => {
            keys.push(("radius", value(radius, n)?));
            keys.push(("spread", value(spread, n)?));
            keys.push(("centre", place(centre, n)?));
            keys.push(("turn", turn(t, n)?));
        }
        Node::Capsule { ends: e, start_radius, end_radius } => {
            let (from, to) = ends(e, n)?;
            keys.push(("start_radius", value(start_radius, n)?));
            keys.push(("end_radius", value(end_radius, n)?));
            keys.push(("from", from));
            keys.push(("to", to));
        }
        Node::Lattice { cell, frame: f, map, phase } => {
            keys.push(("cell", cell.name().to_string()));
            if let Some(jitter) = cell.jitter() {
                keys.push(("jitter", value(jitter, n)?));
            }
            if let Some(seed) = cell.seed() {
                keys.push(("seed", seed.to_string()));
            }
            match map {
                CellMap::Rectangular { cell } => {
                    keys.push(("map", "rectangular".to_string()));
                    keys.push(("cell_size", value(cell, n)?));
                }
                CellMap::Cylindrical { cell_radius, cell_height, arc_count } => {
                    keys.push(("map", "cylindrical".to_string()));
                    keys.push(("cell_radius", value(cell_radius, n)?));
                    keys.push(("cell_height", value(cell_height, n)?));
                    keys.push(("arc", arc_count.to_string()));
                }
                CellMap::Spherical { cell_radius, azimuth_count, polar_count } => {
                    keys.push(("map", "spherical".to_string()));
                    keys.push(("cell_radius", value(cell_radius, n)?));
                    keys.push(("azimuth", azimuth_count.to_string()));
                    keys.push(("polar", polar_count.to_string()));
                }
                CellMap::Conformal { surface, cells_per_face, depth, thickness } => {
                    keys.push(("map", "conformal".to_string()));
                    keys.push(("surface", n.surface(*surface)?));
                    keys.push(("cells_per_face", cells_per_face.to_string()));
                    keys.push(("cell_depth", value(depth, n)?));
                    keys.push(("shell", match thickness {
                        Some(t) => value(t, n)?,
                        None => "none".to_string(),
                    }));
                }
            }
            match phase {
                LatticePhase::Sheet { thickness, offset } => {
                    keys.push(("phase", "sheet".to_string()));
                    keys.push(("thickness", value(thickness, n)?));
                    keys.push(("offset", value(offset, n)?));
                }
                LatticePhase::Solid { density } => {
                    keys.push(("phase", "solid".to_string()));
                    keys.push(("density", value(density, n)?));
                }
                LatticePhase::Strut { radius } => {
                    keys.push(("phase", "strut".to_string()));
                    keys.push(("radius", value(radius, n)?));
                }
            }
            let (origin, axis) = frame(f, n)?;
            keys.push(("origin", origin));
            keys.push(("axis", axis));
        }
        Node::Ramp { input, in_min, in_max, out_min, out_max, shape } => {
            keys.push(("input", operand(input, n)?));
            keys.push(("in", format!("{},{}", value(in_min, n)?, value(in_max, n)?)));
            keys.push(("out", format!("{},{}", value(out_min, n)?, value(out_max, n)?)));
            keys.push(("shape", shape.label().to_string()));
        }
        Node::Boolean { op, inputs } => {
            keys.push(("op", op_word(*op).to_string()));
            let named: Result<Vec<String>, String> = inputs.iter().map(|o| operand(o, n)).collect();
            keys.push(("in", named?.join(",")));
        }
        Node::Blend { op, inputs, fillet: Fillet { radius, continuity, second } } => {
            keys.push(("op", op_word(*op).to_string()));
            let named: Result<Vec<String>, String> = inputs.iter().map(|o| operand(o, n)).collect();
            keys.push(("in", named?.join(",")));
            keys.push(("radius", value(radius, n)?));
            keys.push(("g", g_word(*continuity).to_string()));
            // A chamfer's second leg, only where there is one.
            if let Some(second) = second {
                keys.push(("second", value(second, n)?));
            }
        }
        Node::Morph { a, b, t } => {
            keys.push(("a", operand(a, n)?));
            keys.push(("b", operand(b, n)?));
            keys.push(("t", value(t, n)?));
        }
        Node::Offset { input, distance } => {
            keys.push(("target", operand(input, n)?));
            keys.push(("distance", value(distance, n)?));
        }
        Node::Shell { input, thickness } => {
            keys.push(("target", operand(input, n)?));
            keys.push(("thickness", value(thickness, n)?));
        }
        // Always by `fill=`: the lattice has its own line ahead of this one, with its own name,
        // which is what a reader needs to find it by. `cell=` on the verb is a shorthand for
        // typing, and there is nothing it says that the two lines do not.
        Node::Infill { input, wall, fill, join } => {
            keys.push(("target", operand(input, n)?));
            keys.push(("wall", value(wall, n)?));
            keys.push(("fill", operand(fill, n)?));
            if *join != Fillet::hard() {
                keys.push(("join", value(&join.radius, n)?));
                keys.push(("g", g_word(join.continuity).to_string()));
                if let Some(second) = &join.second {
                    keys.push(("second", value(second, n)?));
                }
            }
        }
        // The two numbers of the size pair under their own names, which is what says the pair.
        Node::Coil { frame: f, diameter, size, section, hand } => {
            let (origin, axis) = frame(f, n)?;
            keys.push(("diameter", value(diameter, n)?));
            let (a, b) = size.pair();
            let (wa, wb) = match size {
                fieldform_scene::CoilSize::TurnsPitch { .. } => ("turns", "pitch"),
                fieldform_scene::CoilSize::HeightPitch { .. } => ("height", "pitch"),
                fieldform_scene::CoilSize::TurnsHeight { .. } => ("turns", "height"),
            };
            keys.push((wa, value(a, n)?));
            keys.push((wb, value(b, n)?));
            keys.push(("section", section.name().to_string()));
            keys.push(("wire", value(section.wire(), n)?));
            keys.push(("hand", hand.name().to_string()));
            keys.push(("origin", origin));
            keys.push(("axis", axis));
        }
        // Its two points as `from=` and `to=`, which say a parameter where one is; the type, its own
        // sizes, the depth -- `through` or a number -- and the tip. `target=` is the tool's and is
        // not the block's: the hole's difference is written as the block it is.
        Node::Hole { ends: e, kind, depth, tip } => {
            use fieldform_scene::{HoleDepth, HoleKind, HoleTip};
            let (from, to) = ends(e, n)?;
            keys.push(("from", from));
            keys.push(("to", to));
            keys.push(("hole", kind.name().to_string()));
            match kind {
                HoleKind::Simple { diameter } => keys.push(("diameter", value(diameter, n)?)),
                HoleKind::Counterbore { diameter, bore_diameter, bore_depth } => {
                    keys.push(("diameter", value(diameter, n)?));
                    keys.push(("bore_diameter", value(bore_diameter, n)?));
                    keys.push(("bore_depth", value(bore_depth, n)?));
                }
                HoleKind::Countersink { diameter, sink_diameter, sink_angle } => {
                    keys.push(("diameter", value(diameter, n)?));
                    keys.push(("sink_diameter", value(sink_diameter, n)?));
                    keys.push(("sink_angle", value(sink_angle, n)?));
                }
                HoleKind::Tapped { designation, thread_depth, clearance } => {
                    keys.push(("designation", designation.clone()));
                    keys.push(("thread_depth", value(thread_depth, n)?));
                    keys.push(("clearance", value(clearance, n)?));
                }
            }
            keys.push(("depth", match depth {
                HoleDepth::Blind(d) => value(d, n)?,
                HoleDepth::Through => "through".to_string(),
            }));
            match tip {
                HoleTip::Flat => keys.push(("tip", "flat".to_string())),
                HoleTip::Drill(angle) => keys.push(("tip_angle", value(angle, n)?)),
            }
        }
        // A named thread is its name: the major and pitch typed beside it would make it custom.
        Node::Thread { frame: f, major, pitch, length, hand, clearance, designation } => {
            let (origin, axis) = frame(f, n)?;
            match designation {
                Some(name) => keys.push(("designation", name.clone())),
                None => {
                    keys.push(("designation", "none".to_string()));
                    keys.push(("major", value(major, n)?));
                    keys.push(("pitch", value(pitch, n)?));
                }
            }
            keys.push(("length", value(length, n)?));
            keys.push(("clearance", value(clearance, n)?));
            keys.push(("hand", hand.name().to_string()));
            keys.push(("origin", origin));
            keys.push(("axis", axis));
        }
        Node::Twist { input, degrees_per_mm, frame: f } => {
            let (origin, axis) = frame(f, n)?;
            keys.push(("target", operand(input, n)?));
            keys.push(("degrees_per_mm", value(degrees_per_mm, n)?));
            keys.push(("axis", axis));
            keys.push(("origin", origin));
        }
        // Three factors always, even when they agree: one would fold into a placement on replay
        // and this is a block of its own. `about=`, as the placement verbs call a centre.
        Node::Scale { input, factors, frame: f } => {
            let (origin, axis) = frame(f, n)?;
            keys.push(("target", operand(input, n)?));
            keys.push(("by", triple(factors, n)?));
            keys.push(("axis", axis));
            keys.push(("about", origin));
        }
        Node::Mirror { input, frame: f, join } => {
            let (origin, axis) = frame(f, n)?;
            keys.push(("target", operand(input, n)?));
            keys.push(("axis", axis));
            keys.push(("origin", origin));
            keys.push(("join", join.to_string()));
        }
        Node::Attract { input, toward, strength, falloff } => {
            keys.push(("target", operand(input, n)?));
            keys.push((
                "toward",
                match toward {
                    Attractor::Curve(c) => n.curve(*c)?,
                    Attractor::Point(p) => n.block(*p)?,
                },
            ));
            keys.push(("strength", value(strength, n)?));
            keys.push(("falloff", value(falloff, n)?));
        }
        Node::Pattern { input, count, kind, join, fillet, options } => {
            keys.push(("target", operand(input, n)?));
            keys.push(("count", value(count, n)?));
            match kind {
                PatternKind::Linear { step } => {
                    keys.push(("kind", "linear".to_string()));
                    keys.push(("step", triple(step, n)?));
                    // Said either way, so an edit back to a step is written as one.
                    keys.push(("spacing", if options.spacing == Spacing::Extent { "extent" } else { "step" }.to_string()));
                    if let Some(second) = &options.second {
                        keys.push(("count2", value(&second.count, n)?));
                        keys.push(("step2", triple(&second.step, n)?));
                    }
                }
                PatternKind::Radial { frame: f } => {
                    let (origin, axis) = frame(f, n)?;
                    keys.push(("kind", "radial".to_string()));
                    keys.push(("axis", axis));
                    keys.push(("origin", origin));
                    keys.push(("angle", value(&options.angle, n)?));
                }
            }
            // The radius before the join: a radius joins, and the join after it says whether. All
            // of these are written whatever they hold, nought and an empty skip included, so an edit
            // back to the default is a key that changed rather than one that went quiet.
            keys.push(("radius", value(&fillet.radius, n)?));
            keys.push(("g", g_word(fillet.continuity).to_string()));
            keys.push(("join", join.to_string()));
            keys.push(("symmetric", options.symmetric.to_string()));
            keys.push(("skip", options.skip.iter().map(u32::to_string).collect::<Vec<_>>().join(",")));
        }
        // A placement: `move` makes it with its translation, and `set` gives it the rest, since
        // `turn` and `scale` fold into an existing placement only where the two commute.
        Node::Transform { input, translation, rotation, scale, about } => {
            keys.push(("target", operand(input, n)?));
            keys.push(("by", triple(translation, n)?));
            // A placement of its own, never folded into the one it may wrap.
            keys.push(("wrap", "true".to_string()));
            let zero = |r: &ParamRef| matches!(r, ParamRef::Literal(v) if *v == 0.0);
            if !rotation.iter().all(zero) {
                after.push(("rotation", triple(rotation, n)?));
            }
            if !matches!(scale, ParamRef::Literal(s) if *s == 1.0) {
                after.push(("scale", value(scale, n)?));
            }
            if *about != Place::origin() {
                after.push(("about", place(about, n)?));
            }
        }
        Node::Cage(_) => {}
        Node::Extrude { outline: o, sweep, start, height, sides, draft, corners, rims } => {
            outline(o, n, &mut keys)?;
            match sweep {
                fieldform_scene::Sweep::Normal => {}
                fieldform_scene::Sweep::Along { curve } => keys.push(("sweep", n.curve(*curve)?)),
                fieldform_scene::Sweep::Toward { xyz } => keys.push(("sweep", triple(xyz, n)?)),
            }
            keys.push(("height", value(height, n)?));
            keys.push(("start", value(start, n)?));
            keys.push(("draft", value(draft, n)?));
            match sides {
                Sides::One => keys.push(("symmetric", "false".to_string())),
                Sides::Symmetric => keys.push(("symmetric", "true".to_string())),
                Sides::Two { height, draft } => {
                    keys.push(("height_2", value(height, n)?));
                    keys.push(("draft_2", value(draft, n)?));
                }
            }
            keys.push(("corners", corners_word(*corners).to_string()));
            rims_keys(rims, n, &mut keys)?;
        }
        Node::Revolve { outline: o, frame: f, angle, sides, rims } => {
            outline(o, n, &mut keys)?;
            match f {
                Frame::Along { curve } => keys.push(("axis", n.curve(*curve)?)),
                other => {
                    let (origin, axis) = frame(other, n)?;
                    keys.push(("axis", axis));
                    keys.push(("origin", origin));
                }
            }
            keys.push(("angle", value(angle, n)?));
            match sides {
                AngleSides::One => keys.push(("symmetric", "false".to_string())),
                AngleSides::Symmetric => keys.push(("symmetric", "true".to_string())),
                AngleSides::Two { angle } => keys.push(("angle_2", value(angle, n)?)),
            }
            rims_keys(rims, n, &mut keys)?;
        }
        Node::Sweep { outline: o, spine, section, law, rims } => {
            outline(o, n, &mut keys)?;
            keys.push(("spine", n.curve_slot(spine)?));
            keys.push((
                "section",
                match section {
                    Section::Square => "square",
                    Section::Skewed => "skewed",
                    Section::Parallel => "parallel",
                }
                .to_string(),
            ));
            match &law.taper {
                Taper::None => {}
                Taper::Scale(s) => keys.push(("taper_scale", value(s, n)?)),
                Taper::Draft(d) => keys.push(("taper_draft", value(d, n)?)),
            }
            keys.push(("twist", value(&law.twist, n)?));
            keys.push(("law", law.shape.label().to_string()));
            keys.push(("extent", format!("{},{}", value(&law.extent[0], n)?, value(&law.extent[1], n)?)));
            keys.push(("corners", corners_word(law.corners).to_string()));
            rims_keys(rims, n, &mut keys)?;
        }
        Node::Loft { sections, spine, smooth, rims } => {
            let named: Result<Vec<String>, String> = sections
                .iter()
                .map(|s| match s {
                    // A list names curves, so a row naming none has no word in it: `none` is
                    // the whole list, below, and never one entry of it.
                    Outline::Closed { profile } => match profile.source() {
                        Some(id) => n.profile(id),
                        None => Err("a loft with a section naming no curve has no console spelling".to_string()),
                    },
                    Outline::Wall { .. } => Err("a loft through a wall has no console spelling".to_string()),
                })
                .collect();
            let named = named?;
            // No sections yet is the loft waiting, written as the word that makes it so.
            keys.push(("sections", match named.is_empty() {
                true => crate::console_keys::NOTHING.to_string(),
                false => named.join(","),
            }));
            keys.push(("spine", match spine {
                Some(c) => n.curve(*c)?,
                None => crate::console_keys::NOTHING.to_string(),
            }));
            keys.push((
                "smooth",
                match smooth {
                    LoftSmooth::G0 => "g0",
                    LoftSmooth::G1 => "g1",
                }
                .to_string(),
            ));
            rims_keys(rims, n, &mut keys)?;
        }
        Node::Pipe { curve, radius } => {
            keys.push(("curve", n.curve_slot(curve)?));
            keys.push(("radius", value(radius, n)?));
        }
        Node::Mesh(_) | Node::Unknown(_) | Node::Empty => unreachable!("verb_of has no verb for these"),
    }
    Ok(Written { verb, keys, after })
}

/// One `key=value` word, quoted whole when it holds a space, so the console reads it as one.
pub(crate) fn word(key: &str, value: &str) -> String {
    let pair = format!("{key}={value}");
    if pair.contains(char::is_whitespace) {
        let mark = if pair.contains('"') { '\'' } else { '"' };
        format!("{mark}{pair}{mark}")
    } else {
        pair
    }
}

/// A name as the console reads it: always quoted, in whichever mark it does not hold.
pub fn quoted(name: &str) -> String {
    let mark = if name.contains('\'') { '"' } else { '\'' };
    format!("{mark}{name}{mark}")
}

/// The keys a line needs to make a point on a surface. A spot and a seed are held in their frame and
/// typed in world, so a spot is said in world, and a seed as where the point stands, which is the
/// same question from there.
fn surface_point_keys(
    doc: &Document,
    graph: &Graph,
    record: &fieldform_scene::SurfacePoint,
    at: &[(&'static str, String)],
    n: &Names,
) -> Result<Vec<(&'static str, String)>, String> {
    use fieldform_scene::{Facing, Guide, GuideFrame};
    let mut keys = vec![("on", n.block(record.body)?)];
    if let GuideFrame::Plane { node } = record.frame {
        keys.push(("from", n.block(node)?));
    }
    match &record.guide {
        Guide::Spot { at, facing } => {
            let frame = crate::surface_point::guide_frame(doc, graph, record)?;
            let resolve = |r: &fieldform_scene::ParamRef| doc.resolve(r).ok_or("a number of the spot has no value");
            let spot = frame * nalgebra::Point3::new(resolve(&at[0])?, resolve(&at[1])?, resolve(&at[2])?);
            let way = frame.isometry.rotation * nalgebra::Vector3::from(*facing);
            keys.push(("at", format!("{},{},{}", number(spot.x), number(spot.y), number(spot.z))));
            keys.push(("facing", format!("{},{},{}", number(way.x), number(way.y), number(way.z))));
        }
        Guide::Ray { along, flipped, u, v, facing } => {
            keys.push(("u", value(u, n)?));
            keys.push(("v", value(v, n)?));
            keys.push(("dir", format!("{along:?}").to_ascii_lowercase()));
            if *flipped {
                keys.push(("flip", "true".to_string()));
            }
            if *facing == Facing::Back {
                keys.push(("back", "true".to_string()));
            }
        }
        Guide::Nearest { .. } => {
            if let Some((_, place)) = at.iter().find(|(k, _)| *k == "at") {
                keys.push(("near", place.clone()));
            }
        }
    }
    if !record.live {
        keys.push(("fixed", "true".to_string()));
    }
    Ok(keys)
}

/// The lines that make block `id` as it now is: its verb, every key, its name; then a `set` for
/// what the verb could not say.
pub fn create_lines(doc: &Document, graph: &Graph, id: NodeId) -> Result<Vec<String>, String> {
    let n = Names { doc };
    let node = graph.node(id).ok_or("the block is gone")?;
    let name = n.block(id)?;
    let mut written = keys_of(node, &n)?;
    // A point on a surface says what it asks, not where the answer happened to be.
    if let Some(record) = doc.surface_points.get(&id) {
        written.keys = surface_point_keys(doc, graph, record, &written.keys, &n)?;
    }
    let mut line = written.verb.to_string();
    for (k, v) in &written.keys {
        line.push(' ');
        line.push_str(&word(k, v));
    }
    line.push(' ');
    line.push_str(&quoted(&name));
    let mut lines = vec![line];
    if let Some(set) = set_line(&name, &written.after) {
        lines.push(set);
    }
    Ok(lines)
}

/// `set Name.key=value …` for every key given, or `None` for none.
pub fn set_line(name: &str, keys: &[(&'static str, String)]) -> Option<String> {
    if keys.is_empty() {
        return None;
    }
    let mut line = "set".to_string();
    for (k, v) in keys {
        line.push(' ');
        line.push_str(&word(&format!("{name}.{k}"), v));
    }
    Some(line)
}

/// The keys of block `id` that differ between two states of it, as a `set` line -- `None` when
/// none does, or when either state cannot be written.
///
/// A placement compares its own fields, which is what `set` takes for one (`block_edit`).
pub fn edit_line(doc: &Document, before: &Node, after: &Node, id: NodeId) -> Option<String> {
    let n = Names { doc };
    let name = n.block(id).ok()?;
    let (was, now) = (keys_of(before, &n).ok()?, keys_of(after, &n).ok()?);
    if std::mem::discriminant(before) != std::mem::discriminant(after)
        && !matches!((before, after), (Node::Boolean { .. } | Node::Blend { .. }, Node::Boolean { .. } | Node::Blend { .. }))
    {
        return None;
    }
    let all = |w: &Written| -> Vec<(&'static str, String)> {
        match after {
            // `by` is the translation's word only on the line that makes a placement.
            Node::Transform { .. } => {
                let mut keys: Vec<(&'static str, String)> = w
                    .keys
                    .iter()
                    .filter(|(k, _)| *k != "wrap")
                    .map(|(k, v)| (if *k == "by" { "translation" } else { *k }, v.clone()))
                    .collect();
                keys.extend(w.after.iter().cloned());
                keys
            }
            _ => w.keys.clone(),
        }
    };
    let (was, now) = (all(&was), all(&now));
    let changed: Vec<(&'static str, String)> = now
        .iter()
        .filter(|(k, v)| was.iter().find(|(wk, _)| wk == k).is_none_or(|(_, wv)| wv != v))
        .cloned()
        .collect();
    // A placement that went back to the identity on one amount drops that key from what it writes;
    // say the identity out loud so the replay moves it back too.
    let mut changed = changed;
    if matches!(after, Node::Transform { .. }) {
        for (k, identity) in [("rotation", "0,0,0"), ("scale", "1"), ("about", "0,0,0")] {
            if was.iter().any(|(wk, _)| *wk == k) && !now.iter().any(|(nk, _)| *nk == k) {
                changed.push((k, identity.to_string()));
            }
        }
    }
    set_line(&name, &changed)
}

/// A parameter as the line that makes or sets it: its expression's source text where it is
/// computed, its number where it is not.
pub fn param_line(doc: &Document, id: ParamId) -> Option<String> {
    let p = doc.parameters.get(&id)?;
    Some(match p.value.expression() {
        Some(e) => format!("param {} {}", word("name", &p.name), word("expr", e.source())),
        None => format!("param {} {}", word("name", &p.name), word("value", &number(p.value.as_literal()?))),
    })
}

// -------------------------------------------------------------------------------- the diff

/// What the echo compares between two moments: the part's graph and everything a line names
/// beside it.
#[derive(Clone, Debug)]
pub struct Snapshot {
    pub graph: Graph,
    pub parameters: std::collections::HashMap<ParamId, fieldform_scene::Parameter>,
    pub curves: std::collections::HashMap<CurveId, fieldform_scene::Curve>,
    /// The blocks declared variables, which `variable` and `inline` move between.
    pub variables: std::collections::HashSet<NodeId>,
    /// What each block was called, for the line that deletes one.
    pub names: std::collections::HashMap<NodeId, String>,
    /// What each block with no name showed instead -- "Sphere" -- which is what a line calls it
    /// by until it is named. The application's to fill, since a label is the list's.
    pub labels: std::collections::HashMap<NodeId, String>,
    /// Each profile's name, and what each loop there was answered to: its name or "Profile N".
    /// The second is the application's to fill, as the labels are.
    pub profiles: std::collections::HashMap<CurveId, String>,
    pub profile_labels: std::collections::HashMap<CurveId, String>,
    /// Each airfoil that stood, and what its row answered to: an airfoil's curves are not
    /// written as curves, and a line that changes or deletes one names it by that.
    pub airfoils: std::collections::BTreeMap<fieldform_scene::AirfoilId, fieldform_scene::Airfoil>,
    pub airfoil_labels: std::collections::HashMap<fieldform_scene::AirfoilId, String>,
    /// Each cage's positions, by their bits, and its face count -- so a vertex moved by hand is
    /// written as the line that moves it (R11). A cage whose face count changed was edited by a
    /// topology verb, which is a typed line and its own record, or by a tool that writes its own.
    pub cages: std::collections::HashMap<fieldform_scene::CageId, CageState>,
}

/// A cage as the echo remembers it: enough to say which vertices moved, and whether the mesh is
/// still the same mesh.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CageState {
    pub positions: Vec<[u64; 3]>,
    pub face_count: usize,
}

impl CageState {
    pub fn of(mesh: &fieldform_cage::QuadMesh) -> Self {
        CageState {
            positions: mesh
                .vertex_ids()
                .map(|v| mesh.vertex_position(v).coords.map(f64::to_bits).into())
                .collect(),
            face_count: mesh.face_count(),
        }
    }
}

impl Snapshot {
    pub fn of(doc: &Document, graph: &Graph) -> Self {
        Snapshot {
            graph: graph.clone(),
            parameters: doc.parameters.clone(),
            curves: doc.curves.clone(),
            cages: doc.cages.iter().map(|(id, body)| (*id, CageState::of(body.mesh()))).collect(),
            variables: graph
                .nodes()
                .map(|(id, _)| id)
                .filter(|id| doc.ownership_nodes.get(id) == Some(&fieldform_scene::Ownership::Variable))
                .collect(),
            names: graph
                .nodes()
                .filter_map(|(id, _)| doc.node_meta.get(&id).and_then(|m| m.name.clone()).map(|n| (id, n)))
                .collect(),
            labels: Default::default(),
            profiles: doc.profile_names.clone().into_iter().collect(),
            profile_labels: Default::default(),
            airfoils: doc.airfoils.iter().filter(|(_, a)| a.stands_in(doc)).map(|(id, a)| (*id, a.clone())).collect(),
            airfoil_labels: doc
                .airfoils
                .iter()
                .filter(|(_, a)| a.stands_in(doc))
                .filter_map(|(id, _)| doc.airfoil_label(*id).map(|label| (*id, label)))
                .collect(),
        }
    }

    /// A document that holds nothing: what a script that rebuilds one is written against.
    pub fn empty() -> Self {
        Snapshot {
            graph: Graph::empty(),
            parameters: Default::default(),
            curves: Default::default(),
            variables: Default::default(),
            names: Default::default(),
            labels: Default::default(),
            profiles: Default::default(),
            profile_labels: Default::default(),
            cages: Default::default(),
            airfoils: Default::default(),
            airfoil_labels: Default::default(),
        }
    }
}

/// An airfoil's keys as `airfoil` reads them, in the order a person would type them.
///
/// **Its shape is written as four digits where it is four digits**, since that is how it was
/// typed and how it reads; three numbers otherwise. The frame is always written: a line that left
/// it out would lie on whatever was selected when it was replayed. An `Err` is a frame the console
/// has no spelling for — along a line, between two blocks — and no line is written for it.
///
/// **A section read from a file has no key that says which it is.** The document keeps its points
/// and not where they came from (the airfoil block spec §6), so only a section the application
/// carries is named, by `library=`; for any other the shape's key is left out and
/// [`airfoil_shape_said`] says so. The row's own controls write `file=` themselves at the moment
/// the path is known.
fn airfoil_keys(doc: &Document, airfoil: &fieldform_scene::Airfoil, n: &Names) -> Result<Vec<(&'static str, String)>, String> {
    use fieldform_scene::AirfoilShape;
    let mut keys: Vec<(&'static str, String)> = Vec::new();
    match &airfoil.shape {
        AirfoilShape::Naca4 { camber, camber_at, thickness } => {
            let literal = [camber, camber_at, thickness].iter().all(|r| matches!(r, ParamRef::Literal(_)));
            let name = airfoil.shape.name(&|r| doc.resolve(r));
            match name.strip_prefix("NACA ").filter(|d| literal && d.len() == 4 && d.bytes().all(|b| b.is_ascii_digit())) {
                Some(digits) => keys.push(("naca", digits.to_string())),
                None => {
                    keys.push(("camber", value(camber, n)?));
                    keys.push(("camber_at", value(camber_at, n)?));
                    keys.push(("thickness", value(thickness, n)?));
                }
            }
        }
        AirfoilShape::Points { name, thickness, .. } => {
            if airfoil_shape_said(&airfoil.shape) {
                keys.push(("library", name.clone()));
            }
            keys.push(("thickness", value(thickness, n)?));
        }
    }
    keys.push(("chord", value(&airfoil.chord, n)?));
    keys.push(("trailing", match &airfoil.trailing {
        Some(gap) => value(gap, n)?,
        None => "published".to_string(),
    }));
    keys.push(("origin", value(&airfoil.origin, n)?));
    keys.push(("pitch", value(&airfoil.pitch, n)?));
    keys.push(("reverse", airfoil.reverse.to_string()));
    match &airfoil.frame {
        Frame::At { origin, axis } => {
            keys.push(("at", triple(origin, n)?));
            keys.push(("axis", triple(axis, n)?));
        }
        Frame::From { node } => keys.push(("plane", n.block(*node)?)),
        _ => return Err("an airfoil placed by a line or by two blocks has no console spelling yet".to_string()),
    }
    Ok(keys)
}

/// Whether a line can say which section a shape is: a four-digit one always, by its numbers, and
/// one from coordinates only while the application carries a section of that name with those
/// points, which `airfoil library=` then draws on any machine.
pub fn airfoil_shape_said(shape: &fieldform_scene::AirfoilShape) -> bool {
    match shape {
        fieldform_scene::AirfoilShape::Naca4 { .. } => true,
        fieldform_scene::AirfoilShape::Points { .. } => crate::airfoil_library::is_built_in(shape),
    }
}

/// A line about an airfoil, and the blocks its frame reads: a line that names a block has to come
/// after the line that makes the block.
pub struct AirfoilLine {
    pub id: fieldform_scene::AirfoilId,
    pub line: String,
    pub reads: Vec<NodeId>,
}

/// The lines that take the airfoils from `before` to how `doc` has them: one made, as the line
/// that makes it; one changed, as `airfoil block=<row>` and the keys that differ; one whose
/// record went and whose curves stayed, as `-editable`; and one mended, as `-rebuild`. One that
/// went whole is [`airfoils_deleted`]'s, since it goes after the blocks that read it.
///
/// **An airfoil's curves are never written as curves** ([`lines`] leaves them out): they are of
/// many spans, which no `curve` line can make, and they are the block's to draw. A row is named by
/// what it answers to when its line is read, a rename in the same step having been written first
/// ([`rename_lines`]).
pub fn airfoil_lines(before: &Snapshot, doc: &Document) -> Vec<AirfoilLine> {
    let n = Names { doc };
    let mut out = Vec::new();
    let said = |keys: &[(&'static str, String)]| keys.iter().map(|(k, v)| word(k, v)).collect::<Vec<_>>().join(" ");
    let mut standing: Vec<(&fieldform_scene::AirfoilId, &fieldform_scene::Airfoil)> =
        doc.airfoils.iter().filter(|(_, a)| a.stands_in(doc)).collect();
    standing.sort_by_key(|(_, a)| (doc.curves_created.get(&a.upper).copied().unwrap_or(0), a.upper.raw()));
    for (id, airfoil) in standing {
        let reads: Vec<NodeId> = airfoil.nodes().collect();
        let Ok(keys) = airfoil_keys(doc, airfoil, &n) else { continue };
        let said_shape = airfoil_shape_said(&airfoil.shape);
        match before.airfoils.get(id) {
            // One drawn from a file's coordinates has no line that makes it.
            None if !said_shape => {}
            None => {
                // A blank tail is the default, so a new airfoil's line need not say it.
                let keys: Vec<(&'static str, String)> =
                    keys.into_iter().filter(|(k, v)| !(*k == "trailing" && v == "published") && !(*k == "reverse" && v == "false")).collect();
                let mut line = format!("airfoil {}", said(&keys));
                if let Some(name) = doc.airfoil_given_name(airfoil) {
                    line.push(' ');
                    line.push_str(&quoted(name));
                }
                out.push(AirfoilLine { id: *id, line, reads });
            }
            Some(was) => {
                // What the row answers to when this line is read: the name it has, a rename in
                // the same step having been written first; or, with no name, what its shape
                // read as before this change, since the change is what gives it the new one.
                let given = doc.airfoil_given_name(airfoil).map(str::to_string);
                let Some(label) = given.or_else(|| before.airfoil_labels.get(id).cloned()) else { continue };
                let row = word("block", &label);
                if was.broken.is_some() && airfoil.broken.is_none() {
                    out.push(AirfoilLine { id: *id, line: format!("airfoil {row} -rebuild"), reads: Vec::new() });
                }
                // Written against the document as it is: a name a key reads is the same name.
                let Ok(old) = airfoil_keys(doc, was, &n) else { continue };
                // Four digits and three numbers are two spellings of one shape, so a shape that
                // changed is written whole, in whichever way it now reads.
                let shape_keys = ["naca", "camber", "camber_at", "library"];
                let shape_changed = was.shape != airfoil.shape;
                // It became a section no key names: what its other keys say would be read as a
                // change to the section it was. The control that did it has written its own line.
                if !said_shape && !was.shape.same_section(&airfoil.shape) {
                    continue;
                }
                let changed: Vec<(&'static str, String)> = keys
                    .into_iter()
                    .filter(|(k, v)| {
                        if shape_keys.contains(k) || (*k == "thickness" && shape_changed) {
                            shape_changed
                        } else {
                            old.iter().find(|(key, _)| key == k).is_none_or(|(_, was)| was != v)
                        }
                    })
                    .collect();
                if !changed.is_empty() {
                    out.push(AirfoilLine { id: *id, line: format!("airfoil {row} {}", said(&changed)), reads });
                }
            }
        }
    }
    // The ones whose record went and whose curves stayed, as plain ones. The row is still
    // there, and answers to the name it has now if it was given one.
    for (id, was, kept) in airfoils_gone(before, doc) {
        if !kept {
            continue;
        }
        let now = was.curves().iter().find_map(|curve| doc.profile_names.get(curve));
        let Some(label) = now.or_else(|| before.airfoil_labels.get(id)) else { continue };
        out.push(AirfoilLine { id: *id, line: format!("airfoil {} -editable", word("block", label)), reads: Vec::new() });
    }
    out
}

/// The airfoils `before` held that no longer stand, in the order of what they answered to, each
/// with whether its curves are still there.
fn airfoils_gone<'a>(
    before: &'a Snapshot,
    doc: &Document,
) -> Vec<(&'a fieldform_scene::AirfoilId, &'a fieldform_scene::Airfoil, bool)> {
    let mut gone: Vec<(&fieldform_scene::AirfoilId, &fieldform_scene::Airfoil)> =
        before.airfoils.iter().filter(|(id, _)| !doc.airfoils.get(id).is_some_and(|a| a.stands_in(doc))).collect();
    gone.sort_by_key(|(id, _)| before.airfoil_labels.get(id).cloned());
    gone.into_iter()
        .map(|(id, was)| (id, was, doc.curves.contains_key(&was.upper) || doc.curves.contains_key(&was.lower)))
        .collect()
}

/// The airfoils that went with their curves, each as the `delete` of the row it answered to.
pub fn airfoils_deleted(before: &Snapshot, doc: &Document) -> Vec<String> {
    airfoils_gone(before, doc)
        .into_iter()
        .filter(|(_, _, kept)| !kept)
        .filter_map(|(id, _, _)| before.airfoil_labels.get(id))
        .map(|label| format!("delete {}", word("target", label)))
        .collect()
}

/// The renames between two moments, as `rename 'was' to=now` lines.
///
/// **Written before anything else**, because every other line calls a row by the name it has
/// *now*: an edit to a renamed block is `set ball.radius=…`, which the replay can only follow once
/// it has been told the sphere is `ball`. Each row is called by what it answered to before -- its
/// name, or the label an unnamed block or profile showed -- and a row that answered to nothing a
/// line can say is left out rather than guessed at. A row made or deleted in between is not
/// renamed: its making already carries its name and its delete the one it had.
pub fn rename_lines(before: &Snapshot, now: &Snapshot) -> Vec<String> {
    let line = |was: &str, to: &str| {
        // An empty name clears one; `to=` with nothing after it would read as a key with no value.
        let to = if to.is_empty() { "to=\"\"".to_string() } else { word("to", to) };
        format!("rename {} {to}", quoted(was))
    };
    let mut out: Vec<String> = Vec::new();
    let mut params: Vec<(String, String)> = now
        .parameters
        .iter()
        .filter_map(|(id, p)| before.parameters.get(id).filter(|was| was.name != p.name).map(|was| (was.name.clone(), p.name.clone())))
        .collect();
    params.sort();
    out.extend(params.iter().map(|(was, to)| line(was, to)));
    let mut curves: Vec<(String, String)> = now
        .curves
        .iter()
        .filter_map(|(id, c)| before.curves.get(id).filter(|was| was.name != c.name).map(|was| (was.name.clone(), c.name.clone())))
        .collect();
    curves.sort();
    out.extend(curves.iter().map(|(was, to)| line(was, to)));
    let mut profiles: Vec<(String, String)> = now
        .profile_labels
        .keys()
        .filter(|key| before.profiles.get(key) != now.profiles.get(key))
        .filter_map(|key| Some((before.profile_labels.get(key)?.clone(), now.profiles.get(key).cloned().unwrap_or_default())))
        // A row given the name it already answered to — an airfoil's, when its curves are made
        // plain ones — reads the same before and after, and no line is needed to say so.
        .filter(|(was, to)| was != to)
        .collect();
    profiles.sort();
    out.extend(profiles.iter().map(|(was, to)| line(was, to)));
    let mut blocks: Vec<(String, String)> = now
        .graph
        .nodes()
        .filter(|(id, _)| before.graph.node(*id).is_some() && before.names.get(id) != now.names.get(id))
        .filter_map(|(id, _)| {
            let was = before.names.get(&id).or_else(|| before.labels.get(&id))?;
            Some((was.clone(), now.names.get(&id).cloned().unwrap_or_default()))
        })
        .collect();
    blocks.sort();
    out.extend(blocks.iter().map(|(was, to)| line(was, to)));
    out
}

/// How deep a block sits: nought for one that reads no block, else one more than the deepest it
/// reads. Inputs always come shallower, so creating by depth creates what is read first.
pub fn depths(graph: &Graph) -> std::collections::HashMap<NodeId, usize> {
    fn depth(graph: &Graph, id: NodeId, memo: &mut std::collections::HashMap<NodeId, usize>, on: &mut Vec<NodeId>) -> usize {
        if let Some(d) = memo.get(&id) {
            return *d;
        }
        if on.contains(&id) {
            return 0;
        }
        on.push(id);
        let d = graph
            .node(id)
            .map(|n| n.inputs().into_iter().filter(|i| graph.node(*i).is_some()).map(|i| depth(graph, i, memo, on) + 1).max().unwrap_or(0))
            .unwrap_or(0);
        on.pop();
        memo.insert(id, d);
        d
    }
    let mut memo = std::collections::HashMap::new();
    for (id, _) in graph.nodes() {
        depth(graph, id, &mut memo, &mut Vec::new());
    }
    memo
}

/// Whether `id` is a loop's joint: a point a curve's end sits on. Closing a loop makes those
/// itself (the profile group spec §4), so the lines that draw the loop make them again on replay,
/// and a line of their own would make each twice -- which is how T1 first found them.
pub fn is_joint(doc: &Document, graph: &Graph, id: NodeId) -> bool {
    matches!(graph.node(id), Some(Node::Point { .. }))
        && doc
            .curves
            .values()
            .any(|c| (0..c.control_points().len()).any(|i| c.placed_on(i) == Some(id)))
}

/// The blocks in `graph` that `before` did not hold, in the order they are made and named:
/// shallowest first, then by kind, then by what they say -- never by id, which is random, so the
/// same edits name the same blocks the same way every run.
pub fn new_blocks(before: &Graph, doc: &Document, graph: &Graph) -> Vec<NodeId> {
    let d = depths(graph);
    let n = Names { doc };
    let mut fresh: Vec<(usize, &'static str, String, NodeId)> = graph
        .nodes()
        .filter(|(id, _)| before.node(*id).is_none() && !is_joint(doc, graph, *id))
        .map(|(id, node)| {
            let said = keys_of(node, &n)
                .map(|w| format!("{w:?}"))
                .unwrap_or_else(|_| serde_json::to_string(node).unwrap_or_default());
            (d.get(&id).copied().unwrap_or(0), crate::names::operation_word(node), said, id)
        })
        .collect();
    fresh.sort_by(|a, b| (a.0, a.1, &a.2, a.3.raw()).cmp(&(b.0, b.1, &b.2, b.3.raw())));
    fresh.into_iter().map(|(_, _, _, id)| id).collect()
}

/// A curve as the line that makes it: its points, its degree and its weights, then its name.
/// `None` for a curve of more than one span, which no line can make yet. A sketch says the plane
/// it lies on and its points across that plane, which is the question rather than the answer.
fn curve_line(doc: &Document, curve: &fieldform_scene::Curve) -> Option<String> {
    if !curve.is_single_span() {
        return None;
    }
    let sketch = doc.sketches.get(&curve.id).filter(|s| s.live && s.local.len() == curve.control_points().len());
    let on = sketch.and_then(|s| Names { doc }.block(s.plane).ok()).map(|name| format!("on={name} ")).unwrap_or_default();
    let points: Vec<String> = match sketch.filter(|_| !on.is_empty()) {
        Some(s) => s.local.iter().map(|l| format!("{},{}", number(l[0]), number(l[1]))).collect(),
        None => curve
            .control_points()
            .iter()
            .map(|p| format!("{},{},{}", number(p.x), number(p.y), number(p.z)))
            .collect(),
    };
    let mut line = format!("curve {on}p={} degree={}", points.join(";"), curve.degree());
    if curve.weights().iter().any(|w| *w != 1.0) {
        let w: Vec<String> = curve.weights().iter().map(|w| number(*w)).collect();
        line.push_str(&format!(" w={}", w.join(",")));
    }
    line.push(' ');
    line.push_str(&quoted(&curve.name));
    Some(line)
}

/// The lines that take the document from `before` to how `doc` and `graph` are now.
///
/// `fresh` is [`new_blocks`]' order, named already. Parameters first, since blocks read them;
/// then curves, which blocks are built on; then each new block, shallowest first; then the keys
/// that changed on blocks that were there; then what was declared or put back; then what went,
/// deepest first, so nothing is deleted while something still reads it.
pub fn lines(before: &Snapshot, doc: &Document, graph: &Graph, fresh: &[NodeId]) -> Vec<String> {
    let mut out = Vec::new();
    // Parameters new or changed, each after those it reads. One that changed only its name is
    // [`rename_lines`]' to write: a `param` line would make a second parameter on replay.
    let mut pending: Vec<ParamId> = doc
        .parameters
        .iter()
        .filter(|(id, p)| match before.parameters.get(id) {
            None => true,
            Some(was) => {
                let mut was = was.clone();
                was.name = p.name.clone();
                was != **p
            }
        })
        .map(|(id, _)| *id)
        .collect();
    pending.sort_by_key(|id| doc.parameters.get(id).map(|p| p.name.clone()));
    let mut known: Vec<String> = doc
        .parameters
        .values()
        .filter(|p| !pending.contains(&p.id))
        .map(|p| p.name.clone())
        .collect();
    while !pending.is_empty() {
        let ready = pending.iter().position(|id| {
            doc.parameters.get(id).is_some_and(|p| match p.value.expression() {
                None => true,
                Some(e) => fieldform_scene::Expression::parse(e.source(), &|name| {
                    known.iter().any(|k| k == name).then(fieldform_scene::ParamId::new)
                })
                .is_ok(),
            })
        });
        let id = pending.remove(ready.unwrap_or(0));
        if let Some(line) = param_line(doc, id) {
            out.push(line);
        }
        if let Some(p) = doc.parameters.get(&id) {
            known.push(p.name.clone());
        }
    }
    // Curves new, then curves moved. An airfoil's are its block's to draw, then and now, and are
    // written as the line about the airfoil ([`airfoil_lines`]).
    let drawn = |id: CurveId| doc.airfoil_of(id).is_some() || before.airfoils.values().any(|a| a.owns(id));
    let mut new_curves: Vec<&fieldform_scene::Curve> =
        doc.curves.values().filter(|c| !before.curves.contains_key(&c.id) && !drawn(c.id)).collect();
    new_curves.sort_by_key(|c| (doc.curves_created.get(&c.id).copied().unwrap_or(0), c.id.raw()));
    out.extend(new_curves.into_iter().filter_map(|c| curve_line(doc, c)));
    let mut moved: Vec<&fieldform_scene::Curve> = doc
        .curves
        .values()
        .filter(|c| before.curves.get(&c.id).is_some_and(|was| was.control_points() != c.control_points()))
        .filter(|c| !drawn(c.id))
        .collect();
    moved.sort_by(|a, b| a.name.cmp(&b.name));
    for c in moved {
        let was = &before.curves[&c.id];
        if was.control_points().len() != c.control_points().len() {
            continue;
        }
        let keys: Vec<(String, String)> = c
            .control_points()
            .iter()
            .zip(was.control_points())
            .enumerate()
            .filter(|(_, (now, then))| now != then)
            .map(|(i, (p, _))| (format!("{}.p{i}", c.name), format!("{},{},{}", number(p.x), number(p.y), number(p.z))))
            .collect();
        if !keys.is_empty() {
            out.push(format!("set {}", keys.iter().map(|(k, v)| word(k, v)).collect::<Vec<_>>().join(" ")));
        }
    }
    // Airfoils, after the numbers they may read and before the blocks built on them. One that
    // lies on a block made in this same step waits for that block's line.
    let (early, late): (Vec<AirfoilLine>, Vec<AirfoilLine>) =
        airfoil_lines(before, doc).into_iter().partition(|a| !a.reads.iter().any(|read| fresh.contains(read)));
    out.extend(early.into_iter().map(|a| a.line));
    // New blocks, then edited ones; a hole as the line that cuts it (`hole_cuts`).
    let cuts = hole_cuts(before, doc, graph, fresh);
    for id in fresh {
        if let Some(lines) = cuts.at.get(id) {
            out.extend(lines.iter().cloned());
            continue;
        }
        if cuts.said.contains(id) {
            continue;
        }
        if let Ok(made) = create_lines(doc, graph, *id) {
            out.extend(made);
        }
    }
    out.extend(late.into_iter().map(|a| a.line));
    let mut edited: Vec<(String, String)> = graph
        .nodes()
        .filter_map(|(id, node)| {
            if cuts.edited.contains(&id) {
                return None;
            }
            let was = before.graph.node(id)?;
            if was == node {
                return None;
            }
            let line = edit_line(doc, was, node, id)?;
            Some((Names { doc }.block(id).ok()?, line))
        })
        .collect();
    edited.sort();
    out.extend(edited.into_iter().map(|(_, line)| line));
    // What was declared a variable, or put back.
    let now: std::collections::HashSet<NodeId> = graph
        .nodes()
        .map(|(id, _)| id)
        .filter(|id| doc.ownership_nodes.get(id) == Some(&fieldform_scene::Ownership::Variable))
        .collect();
    let mut declared: Vec<String> = now
        .difference(&before.variables)
        .filter(|id| before.graph.node(**id).is_some())
        .filter_map(|id| Names { doc }.block(*id).ok())
        .map(|name| format!("variable {}", quoted(&name)))
        .collect();
    declared.sort();
    out.extend(declared);
    let mut put_back: Vec<String> = before
        .variables
        .difference(&now)
        .filter(|id| graph.node(**id).is_some())
        .filter_map(|id| Names { doc }.block(*id).ok())
        .map(|name| format!("inline {}", quoted(&name)))
        .collect();
    put_back.sort();
    out.extend(put_back);
    // What went: deepest first, then curves.
    let d = depths(&before.graph);
    let mut gone: Vec<(usize, String)> = before
        .graph
        .nodes()
        .filter(|(id, _)| graph.node(*id).is_none())
        .filter_map(|(id, _)| before.names.get(&id).map(|n| (d.get(&id).copied().unwrap_or(0), n.clone())))
        .collect();
    gone.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    out.extend(gone.into_iter().map(|(_, name)| format!("delete {}", word("target", &name))));
    out.extend(airfoils_deleted(before, doc));
    let mut curves_gone: Vec<String> = before
        .curves
        .values()
        .filter(|c| !doc.curves.contains_key(&c.id) && !drawn(c.id))
        .map(|c| c.name.clone())
        .collect();
    curves_gone.sort();
    out.extend(curves_gone.into_iter().map(|name| format!("delete {}", word("target", &name))));
    out.extend(cage_lines(before, doc));
    out
}

/// The holes made since `before`, as the lines that cut them, where the hole tool made them.
#[derive(Default)]
struct HoleCuts {
    /// What to write at a fresh block's turn in [`new_blocks`]' order, in place of its own line.
    at: std::collections::HashMap<NodeId, Vec<String>>,
    /// Fresh blocks those lines make, which write nothing at their own turn.
    said: std::collections::HashSet<NodeId>,
    /// Blocks that were there and whose only change is the holes those lines append to them.
    edited: std::collections::HashSet<NodeId>,
}

/// **A hole is written as the line that cuts it.** `hole` always cuts a body -- the one `target=`
/// names, else the one selected -- and no line makes a hole alone, so a hole's own line, replayed,
/// cut whatever was selected, and the difference's line after it found its operand already taken.
/// What the hole tool makes is written as the tool's line instead, which names both blocks it
/// can make: the first hole of a new difference names the body it cuts, the difference by
/// `into=`, and the hole by the line's own name; a hole added to a difference that was there names
/// that difference and the hole. The agent's text form writes holes the same way.
///
/// Anything else -- a hole some other way into a difference, read by a second block too, or a
/// difference that is not a body and its holes -- keeps the lines it had.
fn hole_cuts(before: &Snapshot, doc: &Document, graph: &Graph, fresh: &[NodeId]) -> HoleCuts {
    let n = Names { doc };
    let new: std::collections::HashSet<NodeId> = fresh.iter().copied().collect();
    let readers = |h: NodeId| graph.nodes().filter(|(_, node)| node.inputs().contains(&h)).count();
    let lone_hole = |h: NodeId| new.contains(&h) && matches!(graph.node(h), Some(Node::Hole { .. })) && readers(h) == 1;
    let hole_lines = |hole: NodeId, target: &str, into: Option<&str>| -> Option<Vec<String>> {
        hole_cut_lines(graph.node(hole)?, n.block(hole).ok().as_deref(), target, into, &n)
    };
    let mut cuts = HoleCuts::default();
    for (id, node) in graph.nodes() {
        let (Node::Boolean { op: BooleanOp::Difference, inputs } | Node::Blend { op: BooleanOp::Difference, inputs, .. }) = node
        else {
            continue;
        };
        let sources: Vec<NodeId> = inputs.iter().filter_map(|o| o.source()).collect();
        if sources.len() != inputs.len() || sources.len() < 2 {
            continue;
        }
        if new.contains(&id) {
            // Made by the cut: the tool wraps a body in a plain difference of it and the hole.
            let (body, holes) = (sources[0], &sources[1..]);
            if !matches!(node, Node::Boolean { .. })
                || matches!(graph.node(body), Some(Node::Hole { .. }))
                || !holes.iter().all(|h| lone_hole(*h))
            {
                continue;
            }
            let (Ok(body_name), Ok(name)) = (n.block(body), n.block(id)) else { continue };
            let lines: Option<Vec<Vec<String>>> = holes
                .iter()
                .enumerate()
                .map(|(k, h)| if k == 0 { hole_lines(*h, &body_name, Some(&name)) } else { hole_lines(*h, &name, None) })
                .collect();
            let Some(lines) = lines else { continue };
            cuts.said.extend(holes.iter().copied());
            // At the difference's turn, which comes after its body's.
            cuts.at.insert(id, lines.concat());
        } else if let Some(was) = before.graph.node(id) {
            // There before: the holes appended to its list since, and nothing else changed.
            let (Node::Boolean { inputs: old, .. } | Node::Blend { inputs: old, .. }) = was else { continue };
            if old.len() >= inputs.len() || inputs[..old.len()] != old[..] {
                continue;
            }
            let mut trimmed = node.clone();
            if let Node::Boolean { inputs, .. } | Node::Blend { inputs, .. } = &mut trimmed {
                inputs.truncate(old.len());
            }
            let added = &sources[old.len()..];
            if trimmed != *was || !added.iter().all(|h| lone_hole(*h)) {
                continue;
            }
            let Ok(name) = n.block(id) else { continue };
            let lines: Option<Vec<(NodeId, Vec<String>)>> =
                added.iter().map(|h| hole_lines(*h, &name, None).map(|l| (*h, l))).collect();
            let Some(lines) = lines else { continue };
            // At each hole's own turn: what it cuts was there already.
            cuts.at.extend(lines);
            cuts.edited.insert(id);
        }
    }
    cuts
}

/// The line that cuts `hole` from `target`, and a `set` after it for what the verb could not say:
/// `hole target=… <keys> [into=<difference>] ["<hole>"]`. `into` only where the line makes the
/// difference. `None` for a block that is not a hole, or one that cannot be written.
pub(crate) fn hole_cut_lines(
    hole: &Node,
    name: Option<&str>,
    target: &str,
    into: Option<&str>,
    n: &Names,
) -> Option<Vec<String>> {
    if !matches!(hole, Node::Hole { .. }) {
        return None;
    }
    let written = keys_of(hole, n).ok()?;
    let mut line = format!("hole {}", word("target", target));
    for (k, v) in &written.keys {
        line.push(' ');
        line.push_str(&word(k, v));
    }
    if let Some(into) = into {
        line.push(' ');
        line.push_str(&word("into", into));
    }
    if let Some(name) = name {
        line.push(' ');
        line.push_str(&quoted(name));
    }
    let mut lines = vec![line];
    match name {
        Some(name) => lines.extend(set_line(name, &written.after)),
        None if !written.after.is_empty() => return None,
        None => {}
    }
    Some(lines)
}

/// What a line calls a cage: the name of the block that holds it, as every other verb names a
/// block, or the id the document keeps for it where that block has no name -- which a cage
/// verb reads too, so the line still runs.
pub(crate) fn cage_word(doc: &Document, id: fieldform_scene::CageId) -> String {
    let mut named: Vec<(NodeId, &str)> = doc
        .parts
        .values()
        .flat_map(|part| part.graph.nodes())
        .filter(|(_, node)| matches!(node, Node::Cage(c) if *c == id))
        .filter_map(|(node, _)| doc.node_meta.get(&node).and_then(|m| m.name.as_deref()).map(|n| (node, n)))
        .collect();
    named.sort_by_key(|(node, _)| node.raw());
    named.first().map_or_else(|| id.to_string(), |(_, name)| name.to_string())
}

/// The cage vertices moved by hand since `before`, as `setpositions` lines -- one per cage, in a
/// fixed order, naming the cage only where the document holds more than one. A cage whose vertex
/// or face count changed is left out: that was a topology edit, which writes its own line.
fn cage_lines(before: &Snapshot, doc: &Document) -> Vec<String> {
    let mut ids: Vec<_> = doc.cages.keys().copied().collect();
    ids.sort_by_key(|id| id.raw());
    let several = ids.len() > 1;
    ids.into_iter()
        .filter_map(|id| {
            let now = doc.cages.get(&id)?.mesh();
            let was = before.cages.get(&id)?;
            if was.face_count != now.face_count() || was.positions.len() != now.vertex_count() {
                return None;
            }
            let moved: Vec<_> = now
                .vertex_ids()
                .filter(|&v| {
                    let bits: [u64; 3] = now.vertex_position(v).coords.map(f64::to_bits).into();
                    was.positions[v.index()] != bits
                })
                .collect();
            if moved.is_empty() {
                return None;
            }
            let vertices: Vec<String> = moved.iter().map(|v| v.index().to_string()).collect();
            let to: Vec<String> = moved
                .iter()
                .map(|&v| {
                    let p = now.vertex_position(v);
                    format!("{},{},{}", number(p.x), number(p.y), number(p.z))
                })
                .collect();
            let mut line = String::from("setpositions ");
            if several {
                line.push_str(&format!("{} ", word("cage", &cage_word(doc, id))));
            }
            line.push_str(&format!("vertices={} to={}", vertices.join(","), to.join(";")));
            Some(line)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block_edit::{node_with_keys, Context};
    use crate::console_keys::Lookup;
    use fieldform_ops::Args;
    use fieldform_scene::{Banding, LatticeCell};

    /// A document whose every block, curve and parameter a sample can name has a name: the
    /// samples' two blocks, their one curve, and a parameter for the test that writes one.
    fn named(samples: &[Node]) -> (Document, std::collections::HashMap<String, Lookup>, CurveId) {
        let mut doc = Document::new();
        let mut words = std::collections::HashMap::new();
        let mut curve = None;
        for node in samples {
            for id in node.inputs() {
                let k = format!("B{}", words.len());
                doc.node_meta.entry(id).or_default().name.get_or_insert_with(|| {
                    words.insert(k.clone(), Lookup::Block(id));
                    k
                });
            }
            if let Node::Attract { toward: Attractor::Point(id), .. } = node {
                let k = format!("B{}", words.len());
                doc.node_meta.entry(*id).or_default().name.get_or_insert_with(|| {
                    words.insert(k.clone(), Lookup::Block(*id));
                    k
                });
            }
            for c in node.curves() {
                curve.get_or_insert(c);
            }
        }
        let curve = curve.expect("the samples name a curve");
        let mut line = crate::curve_edits::single_span_bezier(curve, 1, 10.0).expect("a line");
        line.name = "C".to_string();
        doc.curves.insert(curve, line);
        (doc, words, curve)
    }

    /// A block of the same kind with every field somewhere else, which the keys must put back:
    /// what a create verb starts from, near enough, and nothing the sample holds.
    fn blank(node: &Node, curve: CurveId) -> Node {
        use fieldform_scene::{LatticeCell, PatternOptions, RampShape, SweepLaw};
        let one = ParamRef::Literal(1.0);
        let zero = ParamRef::Literal(0.0);
        let z3 = [zero; 3];
        let ends = Ends::between(Place::origin(), Place::at(0.0, 0.0, 1.0));
        let empty = Operand::empty();
        match node {
            Node::Point { .. } => Node::Point { at: z3 },
            Node::Plane { .. } => Node::Plane { origin: Place::origin(), flipped: false, turn: fieldform_scene::no_turn() },
            Node::Sphere { .. } => Node::Sphere { centre: Place::origin(), radius: one },
            Node::Expression { .. } => Node::Expression {
                text: fieldform_scene::Written::unparsed("x"),
                frame: Frame::default(),
                size: [one; 3],
                divisor: fieldform_scene::WrittenDivisor::Typed(one),
                claim: fieldform_scene::WrittenClaim::LowerBound,
            },
            Node::Cuboid { .. } => Node::Cuboid { edge: Default::default(), centre: Place::origin(), size: [one; 3], turn: fieldform_scene::no_turn() },
            Node::SkewedBox { .. } => Node::SkewedBox { centre: Place::origin(), edges: [z3; 3] },
            Node::Cylinder { .. } => Node::Cylinder { edge: Default::default(), ends, radius: one },
            Node::Cone { .. } => Node::Cone { ends, base_radius: one, top_radius: one, edge: Default::default() },
            Node::Torus { .. } => Node::Torus { centre: Place::origin(), major_radius: one, minor_radius: one, turn: fieldform_scene::no_turn() },
            Node::Oloid { .. } => Node::Oloid { centre: Place::origin(), radius: one, spread: one, turn: fieldform_scene::no_turn() },
            Node::Capsule { .. } => Node::Capsule { ends, start_radius: one, end_radius: one },
            Node::Coil { .. } => Node::Coil {
                frame: Frame::default(),
                diameter: one,
                size: fieldform_scene::CoilSize::TurnsPitch { turns: one, pitch: one },
                section: fieldform_scene::CoilSection::Square { wire: zero },
                hand: fieldform_scene::Hand::Right,
            },
            Node::Hole { .. } => Node::Hole {
                ends,
                kind: fieldform_scene::HoleKind::Simple { diameter: one },
                depth: fieldform_scene::HoleDepth::Blind(one),
                tip: fieldform_scene::HoleTip::Flat,
            },
            Node::Thread { .. } => Node::Thread {
                frame: Frame::default(),
                major: one,
                pitch: one,
                length: one,
                hand: fieldform_scene::Hand::Right,
                clearance: one,
                designation: None,
            },
            Node::Lattice { .. } => Node::Lattice {
                cell: LatticeCell::Gyroid,
                frame: Frame::default(),
                map: CellMap::Rectangular { cell: ParamRef::Literal(20.0) },
                phase: LatticePhase::Sheet { thickness: one, offset: zero },
            },
            Node::Ramp { .. } => Node::Ramp {
                input: empty,
                in_min: zero,
                in_max: ParamRef::Literal(10.0),
                out_min: zero,
                out_max: one,
                shape: RampShape::Linear,
            },
            Node::Boolean { .. } | Node::Blend { .. } => Node::Boolean { op: BooleanOp::Intersection, inputs: vec![empty, empty] },
            Node::Morph { .. } => Node::Morph { a: empty, b: empty, t: zero },
            Node::Offset { .. } => Node::Offset { input: empty, distance: zero },
            Node::Shell { .. } => Node::Shell { input: empty, thickness: ParamRef::Literal(0.1) },
            Node::Infill { .. } => Node::Infill {
                input: empty,
                wall: ParamRef::Literal(0.1),
                fill: empty,
                join: Fillet::hard(),
            },
            Node::Twist { .. } => Node::Twist { input: empty, degrees_per_mm: zero, frame: Frame::default() },
            Node::Mirror { .. } => Node::Mirror { input: empty, frame: Frame::default(), join: false },
            Node::Scale { .. } => Node::Scale { input: empty, factors: [one; 3], frame: Frame::default() },
            Node::Attract { .. } => Node::Attract { input: empty, toward: Attractor::Curve(curve), strength: zero, falloff: one },
            Node::Pattern { .. } => Node::Pattern {
                input: empty,
                count: ParamRef::Literal(2.0),
                kind: PatternKind::Linear { step: [ParamRef::Literal(50.0), zero, zero] },
                join: false,
                fillet: Fillet::hard(),
                options: PatternOptions::default(),
            },
            Node::Transform { .. } => Node::Transform { input: empty, translation: z3, rotation: z3, scale: one, about: Place::origin() },
            Node::Extrude { .. } => Node::Extrude {
                outline: Outline::closed(curve),
                sweep: fieldform_scene::Sweep::Normal,
                start: zero,
                height: one,
                sides: Sides::One,
                draft: zero,
                corners: Corners::Round,
                rims: fieldform_scene::Rims::hard(),
            },
            Node::Revolve { .. } => Node::Revolve { outline: Outline::closed(curve), frame: Frame::default(), angle: ParamRef::Literal(360.0), sides: AngleSides::One, rims: fieldform_scene::Rims::hard() },
            Node::Sweep { .. } => Node::Sweep { outline: Outline::closed(curve), spine: curve.into(), section: Section::Square, law: SweepLaw::default(), rims: fieldform_scene::Rims::hard() },
            Node::Loft { .. } => Node::Loft { sections: vec![Outline::closed(curve); 2], spine: None, smooth: LoftSmooth::G0, rims: fieldform_scene::Rims::hard() },
            Node::Pipe { .. } => Node::Pipe { curve: curve.into(), radius: one },
            other => other.clone(),
        }
    }

    /// **Every block written reads back to itself** (§6.3): for a sample of every kind with every
    /// field set, the keys `keys_of` writes, read by the console's own readers onto a block of that
    /// kind, give the sample back -- so the echo of any block is a line that makes it.
    #[test]
    fn every_block_written_reads_back_to_itself() {
        let samples = crate::console_keys::tests::samples();
        let (doc, words, curve) = named(&samples);
        let lookup = |t: &str| words.get(t).copied().unwrap_or(Lookup::Nothing);
        let curves = |t: &str| (t == "C").then_some(curve);
        let inside = |_: &Node, _: CurveId| Some(WallSide::Left);
        let offered = |c: &LatticeCell| fieldform_field::CellKind::from(*c).supported_bandings();
        let seed = |b: Banding| match b {
            Banding::Sheet => LatticePhase::Sheet { thickness: ParamRef::Literal(9.0), offset: ParamRef::Literal(0.0) },
            Banding::Solid => LatticePhase::Solid { density: ParamRef::Literal(0.9) },
            Banding::Strut => LatticePhase::Strut { radius: ParamRef::Literal(9.0) },
        };
        // The conformal sample's surface, by the name a line calls it.
        let mut doc = doc;
        let followed = samples.iter().find_map(|s| match s {
            Node::Lattice { map: CellMap::Conformal { surface, .. }, .. } => Some(*surface),
            _ => None,
        });
        if let Some(id) = followed {
            doc.surface_names.insert(id, "S".to_string());
        }
        let n = Names { doc: &doc };
        let surface = |t: &str| (t == "S").then_some(followed).flatten();
        let cx = Context { lookup: &lookup, curve: &curves, profile: &curves, inside: &inside, offered: &offered, seed: &seed, surface: &surface };
        let mut written = 0;
        for sample in &samples {
            let w = match keys_of(sample, &n) {
                Ok(w) => w,
                Err(why) => {
                    // The recorded gaps: what `console_keys`' first paragraph says has no spelling.
                    assert!(
                        why.contains("no console spelling") || why.contains("panel") || why.contains("no line"),
                        "{sample:?} cannot be written: {why}"
                    );
                    continue;
                }
            };
            let args = w.keys.iter().chain(&w.after).filter(|(k, _)| *k != "wrap").fold(Args::new(), |a, (k, v)| {
                let k = if matches!(sample, Node::Transform { .. }) && *k == "by" { "translation" } else { k };
                a.with(k, crate::console::parse_value(v))
            });
            let back = node_with_keys(blank(sample, curve), &args, &cx).unwrap_or_else(|why| panic!("{sample:?} read back refused: {why}\n{args:?}"));
            assert_eq!(&back, sample, "written as {:?}", w);
            written += 1;
        }
        assert!(written >= 30, "only {written} samples were written");
    }

    /// **A cage vertex moved by hand is written as the line that moves it, and the line puts the
    /// cage back bit for bit** (R11). A topology edit writes nothing here: it is a typed line, or
    /// a tool's own.
    #[test]
    fn a_moved_cage_vertex_echoes_as_setpositions_and_the_line_replays_to_the_same_cage() {
        let mut doc = Document::with_cage(fieldform_cage::Cage::cube_of(10.0));
        let id = *doc.cages.keys().next().unwrap();
        let graph = doc.parts.values().next().unwrap().graph.clone();
        let before = Snapshot::of(&doc, &graph);
        assert!(cage_lines(&before, &doc).is_empty(), "nothing moved, nothing written");

        let v = fieldform_cage::VertexId::from_index(3);
        doc.cage_mesh_mut(id).unwrap().set_vertex_position(v, nalgebra::Point3::new(1.25, -2.0, 0.1));
        let lines = cage_lines(&before, &doc);
        assert_eq!(lines, vec!["setpositions vertices=3 to=1.25,-2,0.1".to_string()], "one cage, so unnamed");

        // Replayed on the cage as it was: the same positions, to the bit.
        let moved = doc.cage_body(id).unwrap().geometry_fingerprint();
        doc.cage_mesh_mut(id).unwrap().set_vertex_position(v, before_position(&before, id, v));
        let (verb, rest) = lines[0].split_once(' ').unwrap();
        assert_eq!(verb, "setpositions");
        let args = rest.split(' ').fold(Args::new(), |a, kv| {
            let (k, val) = kv.split_once('=').unwrap();
            a.with(k, crate::console::parse_value(val))
        });
        let cmd = fieldform_ops::OpRegistry::default().build("cage.set_positions", &args, &doc).unwrap();
        fieldform_ops::CommandStack::default().execute(&mut doc, cmd).unwrap();
        assert_eq!(doc.cage_body(id).unwrap().geometry_fingerprint(), moved);

        // A face taken off is a topology edit, and not this line's to write.
        let after_move = Snapshot::of(&doc, &graph);
        let open = fieldform_cage::edit::delete_faces(doc.cage_body(id).unwrap().mesh(), &[fieldform_cage::FaceId::from_index(0)]).unwrap();
        doc.cage_body_mut(id).unwrap().set_mesh(open.mesh);
        assert!(cage_lines(&after_move, &doc).is_empty());
    }

    fn before_position(s: &Snapshot, id: fieldform_scene::CageId, v: fieldform_cage::VertexId) -> nalgebra::Point3<f64> {
        let b = s.cages[&id].positions[v.index()];
        nalgebra::Point3::new(f64::from_bits(b[0]), f64::from_bits(b[1]), f64::from_bits(b[2]))
    }

    /// A number is written as the shortest text that reads back to the same bits.
    #[test]
    fn a_number_is_written_so_it_reads_back_exactly() {
        for v in [0.1, 1.0 / 3.0, 100.0, -2.5, 1e-9, 123_456.789, f64::MIN_POSITIVE] {
            let text = number(v);
            assert_eq!(text.parse::<f64>().unwrap().to_bits(), v.to_bits(), "{v} as {text}");
        }
        assert_eq!(number(100.0), "100");
        assert_eq!(number(-0.0), "0");
    }

    /// A value with a space in it is one word to the console, quoted whole.
    #[test]
    fn a_value_with_a_space_is_one_word() {
        assert_eq!(word("profile", "Line 2"), "\"profile=Line 2\"");
        let words = crate::console::console_words(&format!("extrude {}", word("profile", "Line 2")));
        assert_eq!(words[1].0, "profile=Line 2");
        assert_eq!(quoted("Sphere_0"), "'Sphere_0'");
        assert_eq!(quoted("Bob's"), "\"Bob's\"");
    }
}

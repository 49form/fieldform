// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026 49form
//! The bundled extensions, each verified as it ships: inserted into a new document, then measured
//! by the Expression block's own Verify at its defaults and at each input's extremes.

use super::definition::Definition;
use super::insert::prepare;
use super::library::{Library, Origin, State};
use crate::app::written_panel::measure_written;
use fieldform_field::{GraphField, ScalarField};
use fieldform_ops::{Batch, CommandStack};
use fieldform_scene::{Document, Graph, Node, NodeId, Part, PartId};
use rayon::prelude::*;

/// Every bundled entry, by `Group/Name`, with the extremes each input is offered over: verified
/// one input at a time with the others at their defaults (§10's sweep along each axis, not every
/// combination). Ranges are not declared in the files yet, so they are written down here.
const BUNDLED: &[(&str, &[(&str, f64, f64)])] = &[
    // BEGIN GENERATED
    ("Rollers/Oloid", &[("radius", 5.0, 80.0), ("spread", 0.6, 1.6)]),
    ("Polyhedra/Octahedron", &[("radius", 2.0, 150.0)]),
    ("Polyhedra/Box frame", &[("half", -3.0, 80.0), ("half", 4.0, 80.0), ("edge", 0.5, 60.0)]),
    ("Knots and links/Chain link", &[("straight", 0.0, 60.0), ("ring", 5.0, 40.0), ("wire", 0.5, 4.9)]),
    ("Algebraic surfaces/Superellipsoid", &[("exponent", 0.5, 100.0), ("exponent", 2.0, 12.0), ("radius_x", -5.0, 80.0), ("radius_y", 5.0, 80.0), ("radius_z", 5.0, 80.0)]),
    ("Rollers/Sphericon", &[("radius", 2.0, 150.0)]),
    ("Rollers/Reuleaux tetrahedron", &[("width", 3.0, 200.0)]),
    ("Rollers/Bicylinder", &[("radius", 2.0, 150.0)]),
    ("Rollers/Tricylinder", &[("radius", 2.0, 150.0)]),
    ("Polyhedra/Dodecahedron", &[("inradius", 2.0, 150.0)]),
    ("Polyhedra/Icosahedron", &[("inradius", 2.0, 150.0)]),
    ("Polyhedra/Rhombic dodecahedron", &[("inradius", 2.0, 150.0)]),
    ("Polyhedra/Truncated octahedron", &[("width", 4.0, 300.0)]),
    ("Organic and fractal/Nautilus shell", &[("size", 10.0, 200.0), ("growth", 1.5, 6.0), ("tube", 0.1, 0.95), ("turns", 1.0, 8.0)]),
    ("Organic and fractal/Menger sponge 1", &[("size", 5.0, 300.0)]),
    ("Organic and fractal/Menger sponge 2", &[("size", 5.0, 300.0)]),
    ("Organic and fractal/Menger sponge 3", &[("size", 5.0, 300.0)]),
    ("Organic and fractal/Supershape", &[("size", 3.0, 150.0), ("lobes", 1.0, 8.0), ("n1", 2.0, 12.0), ("n2", 1.0, 4.0), ("n3", 1.0, 4.0)]),
    ("Organic and fractal/Spherical harmonic blob", &[("size", 3.0, 150.0), ("lobes", 1.0, 8.0), ("amplitude", 0.0, 0.6)]),
    ("Twisted surfaces/Mobius band", &[("radius", 12.0, 80.0), ("width", 4.0, 30.0), ("thickness", 0.5, 6.0), ("half_twists", 1.0, 5.0), ("radius", -10.0, 300.0), ("width", 0.0, 200.0), ("thickness", 0.0, 40.0), ("half_twists", -3.0, 20.0)]),
    ("Twisted surfaces/Twisted torus", &[("radius", 16.0, 80.0), ("size", 3.0, 15.0), ("sides", 3.0, 8.0), ("twists", 0.3333, 3.0), ("radius", -10.0, 300.0), ("size", -5.0, 100.0), ("sides", 0.0, 100.0), ("twists", -20.0, 20.0)]),
    ("Twisted surfaces/Klein bottle", &[("radius", 16.0, 80.0), ("size", 4.0, 16.0), ("thickness", 0.4, 4.0), ("radius", -10.0, 300.0), ("size", 0.0, 100.0), ("thickness", 0.0, 50.0)]),
    ("Knots and links/Trefoil knot", &[("radius", 20.0, 80.0), ("wire", 0.5, 5.0), ("radius", -10.0, 300.0), ("wire", 0.0, 50.0)]),
    ("Knots and links/Linked rings", &[("straight", 0.0, 60.0), ("ring", 9.0, 40.0), ("wire", 0.5, 5.5), ("straight", -20.0, 300.0), ("ring", 0.0, 100.0), ("wire", 0.0, 50.0)]),
    ("Knots and links/Borromean rings", &[("straight", 7.0, 40.0), ("ring", 7.0, 40.0), ("wire", 0.5, 5.5), ("straight", 0.0, 150.0), ("ring", 0.0, 100.0), ("wire", 0.0, 50.0)]),
    ("Minimal surfaces/Catenoid", &[("waist", 10.0, 40.0), ("height", 10.0, 48.0), ("thickness", 0.6, 8.0)]),
    ("Minimal surfaces/Saddle", &[("size", 20.0, 120.0), ("rise", 0.5, 24.0), ("thickness", 0.6, 8.0)]),
    ("Minimal surfaces/Cooling tower", &[("waist", 5.0, 24.0), ("top", 16.0, 50.0), ("height", 25.0, 120.0), ("thickness", 0.6, 8.0)]),
    ("Minimal surfaces/Helicoid", &[("radius", 10.0, 60.0), ("pitch", 6.0, 60.0), ("height", 10.0, 100.0), ("thickness", 0.6, 6.0), ("core", 0.0, 9.0)]),
    ("Algebraic surfaces/Tanglecube", &[("size", 10.0, 200.0)]),
    ("Algebraic surfaces/Dupin cyclide", &[("ring", 12.0, 60.0), ("tube", 5.0, 18.0), ("swell", 0.0, 7.5)]),
    ("Algebraic surfaces/Bretzel", &[("size", 40.0, 160.0), ("tube", 1.5, 6.0)]),
    ("Algebraic surfaces/Taubin heart", &[("size", 10.0, 200.0)]),
    ("Algebraic surfaces/Kummer surface", &[("size", 30.0, 200.0), ("mu", 1.05, 1.5), ("thickness", 0.6, 4.8)]),
    // END GENERATED
];

/// A new document with `def` inserted into its one part, as the application inserts it.
fn inserted(def: &Definition) -> (Document, PartId) {
    let mut doc = Document::new();
    let part = doc.add_part(Part { id: PartId::new(), name: "Part".into(), material: None, graph: Graph::empty(), inputs: Vec::new() });
    let mut prepared = prepare(&doc, part, def).expect("the insert is worked out");
    prepared.write_geometry(&mut doc);
    let commands = std::mem::take(&mut prepared.commands);
    CommandStack::default().execute(&mut doc, Box::new(Batch::new("extension.insert", commands))).expect("the insert runs");
    (doc, part)
}

/// One case: the readouts of every written field, or for a form built from other blocks, that it
/// compiles and holds the origin.
fn measured(key: &str, def: &Definition, values: &[(&str, f64)]) -> Vec<(f64, f64, usize, Option<f64>)> {
    let (mut doc, part) = inserted(def);
    for (name, value) in values {
        let id = doc.parameter_named(name).unwrap_or_else(|| panic!("{key} has no number {name}"));
        assert!(doc.set_parameter_literal(id, *value));
    }
    let graph = doc.parts[&part].graph.clone();
    let mut written: Vec<NodeId> =
        graph.nodes().filter(|(_, n)| matches!(n, Node::Expression { .. })).map(|(id, _)| id).collect();
    written.sort();
    if written.is_empty() {
        let field = GraphField::compile_graph(&doc, &graph, 1e-3).unwrap_or_else(|e| panic!("{key} compiles: {e}"));
        assert!(field.distance(nalgebra::Point3::origin()) < 0.0, "{key} holds the origin");
        return Vec::new();
    }
    written
        .into_iter()
        .map(|id| {
            let v = measure_written(&doc, &graph, id).expect("measures").expect("a written field");
            (v.overstatement, v.deviation, v.missing, v.flat_share())
        })
        .collect()
}

/// **A bundled extension ships only if it verifies at its defaults and across its ranges**
/// (§10). Every file in the bundled folder is listed here and nothing listed is missing; each is
/// one output, ready to insert; and the Expression block's own Verify finds no overstatement and
/// no point without a value at the defaults or at either extreme of any input. The readouts are
/// printed, so the as-built note's table can be read off a run.
#[test]
fn every_bundled_extension_verifies_at_its_defaults_and_at_each_input_s_extremes() {
    let folder = super::library::bundled_folder().expect("the bundled folder is in the source tree");
    let library = Library::scan(&[(Origin::Bundled, folder)]);
    let mut shipped: Vec<String> = library.entries.iter().map(|e| e.key()).collect();
    let mut listed: Vec<String> = BUNDLED.iter().map(|(k, _)| k.to_string()).collect();
    shipped.sort();
    listed.sort();
    assert_eq!(shipped, listed, "every bundled file is verified here, and every one verified ships");
    let mut cases: Vec<(&str, &Definition, String, Vec<(&str, f64)>)> = Vec::new();
    for (key, extremes) in BUNDLED {
        let entry = library.find(key).unwrap();
        assert_eq!(entry.state, State::Ready, "{key} has one output");
        let def = entry.definition.as_ref().unwrap();
        for (input, _, _) in *extremes {
            assert!(def.inputs.iter().any(|i| i.name == *input), "{key} has an input {input}");
        }
        cases.push((key, def, "defaults".to_string(), Vec::new()));
        for (input, lo, hi) in *extremes {
            cases.push((key, def, format!("{input}={lo}"), vec![(*input, *lo)]));
            cases.push((key, def, format!("{input}={hi}"), vec![(*input, *hi)]));
        }
    }
    let results: Vec<(String, Vec<(f64, f64, usize, Option<f64>)>)> = cases
        .par_iter()
        .map(|(key, def, case, values)| (format!("{key} at {case}"), measured(key, def, values)))
        .collect();
    let mut faults = Vec::new();
    for (case, readings) in results {
        for (overstatement, deviation, missing, flat) in readings {
            let flat = flat.map(|s| format!(", reads flat at {s:.0}% outside")).unwrap_or_default();
            println!("verify {case}: overstates {overstatement:.2e} mm, gradient off unit by {deviation:.3}, {missing} missing{flat}");
            if overstatement > 1e-9 || missing > 0 {
                faults.push(format!("{case}: overstates {overstatement} mm, {missing} points without a value"));
            }
        }
    }
    assert!(faults.is_empty(), "{}", faults.join("\n"));
}

/// **Every bundled text keeps its claim when its block measures its own divisor** (backlog item
/// 195). The files ship with divisors somebody typed, each worked out for its formula; this takes
/// each written field at its defaults, has the block measure its divisor instead, and runs the
/// same Verify: no overstatement, on thirty-three texts nobody wrote with the measurement in
/// mind. The typed and the measured divisor and what each reads of the distance at the surface
/// are printed, which is the table in the backlog item.
#[test]
fn every_bundled_text_keeps_its_claim_when_its_block_measures_its_divisor() {
    let folder = super::library::bundled_folder().expect("the bundled folder is in the source tree");
    let library = Library::scan(&[(Origin::Bundled, folder)]);
    let rows: Vec<(String, Vec<String>, Vec<String>)> = BUNDLED
        .par_iter()
        .map(|(key, _)| {
            let def = library.find(key).unwrap().definition.as_ref().unwrap();
            let (doc, part) = inserted(def);
            let graph = doc.parts[&part].graph.clone();
            let mut written: Vec<NodeId> =
                graph.nodes().filter(|(_, n)| matches!(n, Node::Expression { .. })).map(|(id, _)| id).collect();
            written.sort();
            let (mut lines, mut faults) = (Vec::new(), Vec::new());
            for id in written {
                let typed = measure_written(&doc, &graph, id).expect("measures").expect("a written field");
                let mut measuring = graph.clone();
                if let Some(Node::Expression { divisor, .. }) = measuring.node_mut(id) {
                    *divisor = fieldform_scene::WrittenDivisor::Measured;
                }
                let v = measure_written(&doc, &measuring, id).expect("measures").expect("a written field");
                let rate = |r: Option<(f64, f64)>| r.map_or("-".to_string(), |(middle, _)| format!("{middle:.2}"));
                lines.push(format!(
                    "{key}: typed {:.3} reads {}, measured {:.3} reads {}, overstates {:.1e} mm",
                    typed.divisor,
                    rate(typed.surface_rate),
                    v.divisor,
                    rate(v.surface_rate),
                    v.overstatement
                ));
                if v.overstatement > 1e-9 {
                    faults.push(format!("{key}: measured, a divisor of {:.3} overstates by {} mm", v.divisor, v.overstatement));
                }
            }
            (key.to_string(), lines, faults)
        })
        .collect();
    let mut faults = Vec::new();
    for (_, lines, found) in rows {
        lines.iter().for_each(|l| println!("{l}"));
        faults.extend(found);
    }
    assert!(faults.is_empty(), "{}", faults.join("
"));
}

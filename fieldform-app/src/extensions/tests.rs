// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026 49form
//! The rules an insert and a scan have to keep, held without the application.

use super::definition::{Definition, InputKind};
use super::insert::prepare;
use super::library::{Library, Origin, State};
use fieldform_field::{GraphField, ScalarField};
use fieldform_ops::{Batch, CommandStack};
use fieldform_scene::{
    BlockKey, Document, Frame, Graph, Node, NodeId, NodeMeta, Ownership, ParamRef, Part, PartId,
    Place, Written, WrittenClaim,
};
use nalgebra::Point3;

/// A document of one part holding `graph`.
fn document_with(graph: Graph) -> (Document, PartId) {
    let mut doc = Document::new();
    let part = doc.add_part(Part { id: PartId::new(), name: "Part".into(), material: None, graph, inputs: Vec::new() });
    (doc, part)
}

fn name(doc: &mut Document, id: NodeId, name: &str) {
    doc.node_meta.insert(id, NodeMeta { name: Some(name.to_string()), ..Default::default() });
}

/// A written ball whose radius is a number named `radius` less one named `wall`, through a
/// derived number `inner`: three names a host can already have.
fn written_ball() -> Document {
    let (mut doc, part) = document_with(Graph::empty());
    let radius = doc.add_parameter("radius", 20.0);
    doc.add_parameter("wall", 3.0);
    doc.add_parameter("inner", 0.0);
    let inner = doc.parameter_named("inner").unwrap();
    doc.set_parameter_expression(inner, "radius - wall").expect("an expression over the two");
    let names = |n: &str| doc.parameter_named(n);
    let text = Written::parse("sqrt(x*x + y*y + z*z) - inner", &names).expect("parses");
    let side = ParamRef::Literal(60.0);
    let ball = Node::Expression {
        text,
        frame: Frame::default(),
        size: [side, side, side],
        divisor: fieldform_scene::WrittenDivisor::Typed(ParamRef::Literal(1.0)),
        claim: WrittenClaim::Distance,
    };
    let mut graph = doc.parts[&part].graph.clone();
    let ball = graph.add(ball);
    let peg = graph.add(Node::Sphere { centre: Place::At([ParamRef::Literal(0.0); 3]), radius: ParamRef::Named(radius) });
    let joined = graph.add(Node::Boolean { op: fieldform_scene::BooleanOp::Union, inputs: vec![ball.into(), peg.into()] });
    doc.parts.get_mut(&part).unwrap().graph = graph;
    name(&mut doc, ball, "Ball");
    name(&mut doc, joined, "Joined");
    doc
}

/// Runs a prepared insert as one entry, as the application does.
fn insert(host: &mut Document, part: PartId, def: &Definition, stack: &mut CommandStack) -> super::insert::Prepared {
    let mut prepared = prepare(host, part, def).expect("the insert is worked out");
    prepared.write_geometry(host);
    let batch = Batch::new("extension.insert", std::mem::take(&mut prepared.commands));
    stack.execute(host, Box::new(batch)).expect("the insert runs");
    prepared
}

fn distance(doc: &Document, part: PartId, root: NodeId, at: [f64; 3]) -> f64 {
    let graph = doc.parts[&part].graph.subtree(root).expect("the root is in the graph");
    let field = GraphField::compile_graph(doc, &graph, 0.01).expect("compiles");
    field.distance(Point3::new(at[0], at[1], at[2]))
}

const PROBES: [[f64; 3]; 5] = [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [17.0, 1.0, 0.0], [0.0, 25.0, 3.0], [-8.0, -9.0, 12.0]];

/// **Spec §6.3, test 1: a host that already has every name the extension uses measures the
/// file's geometry.** The host's `radius`, `wall`, `inner` and `Ball` are all different numbers
/// and a different block, so a text re-read under the host's names would follow them.
#[test]
fn an_insert_into_a_host_holding_every_name_it_uses_measures_what_the_file_does() {
    let file = written_ball();
    let def = Definition::of(file.clone()).expect("reads as a definition");
    let file_part = def.part;
    let file_root = def.output.expect("one top-level body");

    let (mut host, part) = document_with(Graph::empty());
    let radius = host.add_parameter("radius", 5.0);
    host.add_parameter("wall", 1.0);
    host.add_parameter("Inner", 2.0);
    let mut graph = Graph::empty();
    let theirs = graph.add(Node::Sphere { centre: Place::At([ParamRef::Literal(40.0); 3]), radius: ParamRef::Named(radius) });
    host.parts.get_mut(&part).unwrap().graph = graph;
    name(&mut host, theirs, "Ball");

    let mut stack = CommandStack::default();
    let made = insert(&mut host, part, &def, &mut stack);
    let root = made.output.expect("the copy of the output");
    for at in PROBES {
        let want = distance(&file, file_part, file_root, at);
        let got = distance(&host, part, root, at);
        assert!((want - got).abs() < 1e-9, "at {at:?} the file reads {want} and the insert {got}");
    }
    // The host's own are untouched, and each copy took the lowest free suffix.
    assert_eq!(host.parameter_value(radius), Some(5.0));
    for (was, now) in [("radius", "radius_1"), ("wall", "wall_1"), ("inner", "inner_1"), ("Ball", "Ball_1")] {
        assert!(made.renamed.contains(&(was.to_string(), now.to_string())), "{was} arrives as {now}: {:?}", made.renamed);
    }
    let inner = host.parameter_named("inner_1").expect("the derived number came across");
    assert_eq!(host.parameters[&inner].value.expression().unwrap().source(), "radius_1 - wall_1");
    assert_eq!(host.parameter_value(inner), Some(17.0));
}

/// **One undo takes the whole insert back** (§6.4): every block, every number and every name.
#[test]
fn one_undo_takes_back_everything_an_insert_made() {
    let def = Definition::of(written_ball()).unwrap();
    let (mut host, part) = document_with(Graph::empty());
    let params_before = host.parameters.clone();
    let graph_before = host.parts[&part].graph.clone();
    let mut stack = CommandStack::default();
    insert(&mut host, part, &def, &mut stack);
    assert_eq!(host.parts[&part].graph.nodes().count(), 3);
    assert_eq!(host.parameters.len(), 3);
    stack.undo(&mut host).expect("undoes");
    assert_eq!(host.parts[&part].graph, graph_before);
    assert_eq!(host.parameters, params_before);
}

/// **Nothing in the host names the file**, and two inserts share nothing (§6.1).
#[test]
fn two_inserts_of_one_file_share_no_id_with_it_or_with_each_other() {
    let file = written_ball();
    let def = Definition::of(file.clone()).unwrap();
    let (mut host, part) = document_with(Graph::empty());
    let mut stack = CommandStack::default();
    let first = insert(&mut host, part, &def, &mut stack);
    let second = insert(&mut host, part, &def, &mut stack);
    let file_nodes: Vec<NodeId> = file.parts.values().flat_map(|p| p.graph.nodes().map(|(id, _)| id)).collect();
    for id in first.nodes.iter().chain(&second.nodes) {
        assert!(!file_nodes.contains(id), "a copy kept a file id");
    }
    assert!(first.nodes.iter().all(|id| !second.nodes.contains(id)));
    for p in host.parameters.keys() {
        assert!(!file.parameters.contains_key(p), "a number kept the file's id");
    }
    // The second insert's names step past the first's.
    assert!(second.renamed.contains(&("radius".to_string(), "radius_1".to_string())));
    assert_eq!(host.parameters.len(), 6);
}

/// **A variable arrives a variable** (§6.2), under its own name when the host leaves it free.
#[test]
fn a_body_variable_is_an_input_and_arrives_a_variable() {
    let (mut file, part) = document_with(Graph::empty());
    let mut graph = Graph::empty();
    let target = graph.add(Node::Sphere { centre: Place::At([ParamRef::Literal(0.0); 3]), radius: ParamRef::Literal(10.0) });
    let shell = graph.add(Node::Shell { input: target.into(), thickness: ParamRef::Literal(1.0) });
    file.parts.get_mut(&part).unwrap().graph = graph;
    file.ownership_nodes.insert(target, Ownership::Variable);
    name(&mut file, target, "Target");
    name(&mut file, shell, "Skin");
    file.add_parameter("depth", 4.0);
    let def = Definition::of(file).unwrap();
    assert_eq!(def.inputs.len(), 2);
    assert_eq!(def.inputs[0].name, "depth");
    assert_eq!(def.inputs[0].kind, InputKind::Number { default: 4.0 });
    assert_eq!(def.inputs[1].name, "Target");
    assert_eq!(def.inputs[1].kind, InputKind::Body);
    assert_eq!(def.summary(), "inputs: depth (number), Target (body); output: Skin");

    let (mut host, hpart) = document_with(Graph::empty());
    let mut stack = CommandStack::default();
    insert(&mut host, hpart, &def, &mut stack);
    let target = crate::names::in_use(&host).into_iter().find(|(_, n)| n == "Target").expect("named").0;
    assert_eq!(host.ownership(BlockKey::Node(target)), Ownership::Variable);
}

/// **Several bodies and no output insert as rows and say so** (O3), and a derived number is
/// never an input (I3).
#[test]
fn several_bodies_are_no_single_output_and_a_derived_number_is_no_input() {
    let (mut file, part) = document_with(Graph::empty());
    let mut graph = Graph::empty();
    graph.add(Node::Sphere { centre: Place::At([ParamRef::Literal(0.0); 3]), radius: ParamRef::Literal(10.0) });
    graph.add(Node::Sphere { centre: Place::At([ParamRef::Literal(30.0); 3]), radius: ParamRef::Literal(10.0) });
    file.parts.get_mut(&part).unwrap().graph = graph;
    file.add_parameter("a", 1.0);
    let b = file.add_parameter("b", 0.0);
    file.set_parameter_expression(b, "a * 2").unwrap();
    let def = Definition::of(file).unwrap();
    assert_eq!(def.output, None);
    assert_eq!(def.summary(), "inputs: a (number); no single output — inserts as rows");
}

/// A temporary folder of its own, removed when the test ends.
struct Folder(std::path::PathBuf);

impl Folder {
    fn new(tag: &str) -> Self {
        let path = std::env::temp_dir().join(format!("fieldform-extensions-{tag}-{}", fieldform_scene::NodeId::new().raw()));
        std::fs::create_dir_all(&path).unwrap();
        Folder(path)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn save(doc: &Document, path: &std::path::Path) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    fieldform_io::save_new(doc, path).expect("saves");
}

/// **A scan lists every document it can see, in every state, and reads nothing else** (§5).
#[test]
fn a_scan_lists_each_state_and_reads_only_documents_one_folder_deep() {
    let bundled = Folder::new("bundled");
    let user = Folder::new("user");
    let ball = written_ball();
    save(&ball, &bundled.0.join("Mathematical forms").join("Ball.fform"));
    save(&ball, &bundled.0.join("Mathematical forms").join("Older name.fieldform"));
    save(&ball, &bundled.0.join("Loose.fform"));
    save(&ball, &bundled.0.join("Mathematical forms").join("deeper").join("Ignored.fform"));
    save(&ball, &bundled.0.join(".Hidden.fform"));
    std::fs::write(bundled.0.join("notes.txt"), "not a document").unwrap();
    std::fs::write(bundled.0.join("Broken.fform"), "not a zip").unwrap();
    let (mut newer, part) = document_with(Graph::empty());
    let mut graph = Graph::empty();
    let unknown: Node = serde_json::from_value(serde_json::json!({"kind": "acme.widget"})).unwrap();
    graph.add(unknown);
    newer.parts.get_mut(&part).unwrap().graph = graph;
    save(&newer, &user.0.join("Mine").join("Widget.fform"));
    // The person's own Ball hides the bundled one.
    save(&ball, &user.0.join("Mathematical forms").join("Ball.fform"));

    let library = Library::scan(&[(Origin::Bundled, bundled.0.clone()), (Origin::User, user.0.clone())]);
    let listed: Vec<(String, Origin)> = library.entries.iter().map(|e| (e.key(), e.origin)).collect();
    assert_eq!(
        listed,
        vec![
            ("Broken".to_string(), Origin::Bundled),
            ("Loose".to_string(), Origin::Bundled),
            ("Mathematical forms/Ball".to_string(), Origin::User),
            ("Mathematical forms/Older name".to_string(), Origin::Bundled),
            ("Mine/Widget".to_string(), Origin::User),
        ],
        "ungrouped first, then bundled groups, then the person's; deeper, hidden and other files unread"
    );
    let state = |key: &str| library.find(key).unwrap().state.clone();
    assert_eq!(state("Loose"), State::Ready);
    assert!(matches!(state("Broken"), State::DoesNotOpen(_)));
    assert_eq!(state("Mine/Widget"), State::NeedsNewerBuild("it uses a block this one does not know (`acme.widget`)".into()));
    assert!(library.find("Mathematical forms/Ball").unwrap().hides_bundled);
    assert_eq!(
        library.find("widget").unwrap().insertable(),
        Err("Widget needs a newer build: it uses a block this one does not know (`acme.widget`).".to_string())
    );
    assert!(library.find("Nothing").is_err());
}

/// **A scan never writes**: the folders hold the same bytes after one as before.
#[test]
fn a_scan_leaves_every_file_as_it_was() {
    let folder = Folder::new("untouched");
    let path = folder.0.join("Ball.fform");
    save(&written_ball(), &path);
    let before = std::fs::read(&path).unwrap();
    let names_before: Vec<_> = std::fs::read_dir(&folder.0).unwrap().map(|e| e.unwrap().file_name()).collect();
    Library::scan(&[(Origin::User, folder.0.clone())]);
    assert_eq!(std::fs::read(&path).unwrap(), before);
    let names_after: Vec<_> = std::fs::read_dir(&folder.0).unwrap().map(|e| e.unwrap().file_name()).collect();
    assert_eq!(names_after, names_before);
}

/// **The Extensions menu's own rows, apart from the registry's** (the instructions §3): the
/// registry's tests hold every one of *its* rows to a command, and these are not commands, so
/// they are held here instead. Before a scan the menu says it is scanning; with nothing installed
/// it says so; otherwise ungrouped entries, then a submenu per group, every row's dim text the
/// line that inserts it, which parses back to `extension` naming that entry, and a row that
/// cannot be inserted greyed with its reason.
#[test]
fn the_extensions_menu_lists_the_library_by_group_and_each_row_is_its_console_line() {
    use super::rows::{menu_rows, palette_entries, Row};
    assert_eq!(menu_rows(None), vec![Row::Note("Scanning\u{2026}")]);
    assert_eq!(menu_rows(Some(&Library::default())), vec![Row::Note("No extensions installed")]);

    let folder = Folder::new("menu");
    save(&written_ball(), &folder.0.join("Loose.fform"));
    save(&written_ball(), &folder.0.join("Shapes").join("Ball.fform"));
    std::fs::write(folder.0.join("Shapes").join("Broken.fform"), "not a zip").unwrap();
    let library = Library::scan(&[(Origin::User, folder.0.clone())]);
    let rows = menu_rows(Some(&library));
    assert_eq!(rows.len(), 2, "one ungrouped row and one group: {rows:?}");
    let Row::Entry { label, line, available, .. } = &rows[0] else { panic!("an entry first: {rows:?}") };
    assert_eq!((label.as_str(), line.as_str()), ("Loose", "extension name=\"Loose\""));
    assert!(available.is_ok());
    let Row::Group(group, inner) = &rows[1] else { panic!("then the group: {rows:?}") };
    assert_eq!(group, "Shapes");
    let labels: Vec<&str> = inner
        .iter()
        .map(|r| match r {
            Row::Entry { label, .. } => label.as_str(),
            other => panic!("only entries inside a group: {other:?}"),
        })
        .collect();
    assert_eq!(labels, vec!["Ball", "Broken"]);
    let Row::Entry { available: broken, .. } = &inner[1] else { unreachable!() };
    assert!(broken.as_ref().is_err_and(|why| why.starts_with("Broken does not open")), "{broken:?}");

    for e in &library.entries {
        let words = crate::console::console_words(&e.console_line());
        let (args, naming) = crate::console::console_arguments(words.iter().skip(1).cloned()).expect("the line parses");
        let verb = &words[0].0;
        let op = crate::console::console_commands().into_iter().find(|(w, _)| w == verb).map(|(_, op)| op);
        assert_eq!(op, Some("extensions.insert"), "{verb} runs the insert");
        assert_eq!(args.get("name").and_then(|v| v.as_str()), Some(e.key().as_str()));
        assert_eq!(naming, None);
    }
    // The palette offers what can be inserted, as Group › Name, and not what cannot.
    let offered: Vec<String> = palette_entries(Some(&library)).into_iter().map(|(label, _)| label).collect();
    assert_eq!(offered, vec!["Loose".to_string(), "Shapes \u{203a} Ball".to_string()]);

    // And the menu's static half is the registry's, between Sub-D and Help.
    let menus = crate::commands::MENUS;
    let at = |m: &str| menus.iter().position(|t| *t == m).unwrap();
    assert_eq!((at("Sub-D") + 1, at("Extensions") + 1), (at("Extensions"), at("Help")));
    let bar = crate::commands::menu_bar();
    let items = &bar.iter().find(|(t, _)| *t == "Extensions").expect("the menu").1;
    let ids: Vec<&str> = crate::commands::menu_commands(items).iter().map(|c| c.id).collect();
    assert_eq!(ids, vec!["create.airfoil", "extensions.save", "extensions.rescan", "extensions.folder"]);
    // The blocks built into the application are a group of their own at the head, above the
    // installed extensions, which the menu draws after the first separator (the airfoil block
    // spec §7).
    let built_in: Vec<&str> = items
        .iter()
        .take_while(|item| !matches!(item, crate::commands::MenuItem::Separator))
        .filter_map(|item| match item {
            crate::commands::MenuItem::Command(c) => Some(c.id),
            _ => None,
        })
        .collect();
    assert_eq!(built_in, vec!["create.airfoil"]);
}

/// **`extension name=… 'egg'` keeps both names**: the entry it reads and the one it gives its
/// output, where every other verb makes one of the two the other.
#[test]
fn an_extension_line_names_the_entry_and_its_output_separately() {
    let Some(mut app) = crate::app_tests::headless_app() else { return };
    let out = app.run_line("extension name=\"Polyhedra/Octahedron\" 'gem'");
    assert!(out.ok, "{:?}", out.warnings);
    let named = crate::names::in_use(&app.doc).into_iter().map(|(_, n)| n).collect::<Vec<_>>();
    assert!(named.contains(&"gem".to_string()), "the output is called gem: {named:?}");
    assert!(app.doc.parameter_named("radius").is_some(), "its number came across under its own name");
    // A second insert steps past the first's names, and a refusal changes nothing.
    let out = app.run_line("extension name=\"Polyhedra/Octahedron\"");
    assert!(out.ok);
    assert!(app.doc.parameter_named("radius_1").is_some());
    let before = app.doc.parameters.len();
    let out = app.run_line("extension name=\"Nothing here\"");
    assert!(!out.ok);
    assert_eq!(app.doc.parameters.len(), before);
}

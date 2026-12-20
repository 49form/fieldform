// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026 49form
//! The Expression block through a real `App` without a window (backlog item 40,
//! the expression field spec §12): the sphere case end to end, the one property most likely
//! to regress silently -- a parameter's drag writes four bytes and recompiles nothing, while an
//! edit to the text recompiles -- and what the verb refuses.

use super::*;
use crate::app_tests::{frame, headless_app};

/// Types `line` and runs a frame, answering what the console said after it.
fn run(app: &mut App, line: &str) -> Vec<(bool, String)> {
    let before = app.console.log.len();
    app.run_command(line);
    frame(app, Vec::new());
    app.console.log.iter().skip(before).map(|l| (l.ok, l.text.clone())).collect()
}

/// Frames until the traced view has nothing stale and nothing compiling, or a bounded wait
/// runs out, and answers whether a shader was seen compiling on the way. The compile is what
/// a change to the shader's structure costs, and it is observed rather than counted: the
/// application drains the rebuild costs itself each frame for its perf line.
fn settle(app: &mut App) -> bool {
    let started = std::time::Instant::now();
    let mut compiled = false;
    loop {
        frame(app, Vec::new());
        compiled |= app.traced.is_compiling().is_some();
        if !app.traced.is_stale() && app.traced.is_compiling().is_none() {
            frame(app, Vec::new());
            return compiled;
        }
        assert!(started.elapsed() < std::time::Duration::from_secs(120), "the view never settled");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

/// Whether the last `expect` passed, and what it said.
fn last_expect(app: &App) -> (bool, String) {
    let record = app.scripting.expect_results.last().expect("an expect ran");
    (record.verdict == expect::Verdict::Pass, record.said.clone())
}

#[test]
fn a_written_sphere_measures_its_volume_and_is_remade_by_its_parameter_without_a_recompile() {
    let Some(mut app) = headless_app() else { return };
    frame(&mut app, Vec::new());
    let said = run(&mut app, "param name=r value=5");
    assert!(said.iter().all(|(ok, _)| *ok), "{said:?}");
    let said = run(&mut app, "expression text=\"sqrt(x*x + y*y + z*z) - r\" size=30,30,30 claim=distance 'ball'");
    assert!(said.iter().all(|(ok, _)| *ok), "{said:?}");
    let ball = app.part_graph().nodes().find_map(|(id, n)| matches!(n, Node::Expression { .. }).then_some(id)).expect("the block is in the graph");
    assert!(app.part_graph().roots().contains(&ball), "a written field is a body");
    run(&mut app, "expect target=ball volume=523.60 tol=0.5%");
    let (pass, said) = last_expect(&app);
    assert!(pass, "{said}");

    // The §7 property: a parameter it reads is a slot. Settle, change the number, settle
    // again, and no shader was compiled -- while the volume follows.
    settle(&mut app);
    let said = run(&mut app, "param name=r value=6");
    assert!(said.iter().all(|(ok, _)| *ok), "{said:?}");
    assert!(!settle(&mut app), "a parameter's new value recompiled the shader");
    run(&mut app, "expect target=ball volume=904.78 tol=0.5%");
    let (pass, said) = last_expect(&app);
    assert!(pass, "{said}");

    // And the text is structure: editing it recompiles, and the new picture is the new formula.
    let said = run(&mut app, "set ball.text=\"max(abs(x) - 4, max(abs(y) - 4, abs(z) - 4))\"");
    assert!(said.iter().all(|(ok, _)| *ok), "{said:?}");
    assert!(settle(&mut app), "the text changed and nothing recompiled");
    run(&mut app, "expect target=ball volume=512.0 tol=0.5%");
    let (pass, said) = last_expect(&app);
    assert!(pass, "{said}");
}

#[test]
fn a_text_that_does_not_parse_is_refused_at_its_column_and_the_document_is_unchanged() {
    let Some(mut app) = headless_app() else { return };
    frame(&mut app, Vec::new());
    let before = app.part_graph().nodes().count();
    let said = run(&mut app, "expression text=\"2 * pi * x\" 'bad'");
    assert!(said.iter().any(|(ok, t)| !ok && t.contains("degrees") && t.contains("column 5")), "{said:?}");
    assert_eq!(app.part_graph().nodes().count(), before, "nothing was made");
    let said = run(&mut app, "expression text=\"x - wall\" 'bad'");
    assert!(said.iter().any(|(ok, t)| !ok && t.contains("`wall` is not a parameter")), "{said:?}");
    let said = run(&mut app, "expression claim=maybe 'bad'");
    assert!(said.iter().any(|(ok, t)| !ok && t.contains("claim=")), "{said:?}");
    assert_eq!(app.part_graph().nodes().count(), before);
    // The bare verb makes a written sphere, selected, with the keys its own fields.
    let said = run(&mut app, "expression");
    assert!(said.iter().any(|(ok, t)| *ok && t.contains("Added a written field")), "{said:?}");
    assert_eq!(app.part_graph().nodes().count(), before + 1);
}

#[test]
fn verify_measures_a_written_sphere_as_exact_and_a_raw_gyroid_as_overstating() {
    let Some(mut app) = headless_app() else { return };
    frame(&mut app, Vec::new());
    run(&mut app, "expression text=\"sqrt(x*x + y*y + z*z) - 10\" size=30,30,30 claim=distance 'ball'");
    let ball = app.part_graph().nodes().find_map(|(id, n)| matches!(n, Node::Expression { .. }).then_some(id)).unwrap();
    app.verify_written(ball);
    let v = app.written.verdicts.get(&ball).cloned().expect("verified");
    assert!(v.overstatement < 1e-6, "a written sphere never overstates: {v:?}");
    assert!(v.deviation < 1e-3, "a written sphere is a distance: {v:?}");
    assert_eq!(v.missing, 0);
    assert!(v.suggested.is_none());
    assert!(v.flat_share().is_none() && v.flat == 0, "a distance never reads flat: {v:?}");

    run(&mut app, "expression text=\"sin(x * 36) * cos(y * 36) + sin(y * 36) * cos(z * 36) + sin(z * 36) * cos(x * 36) + 0.3\" size=30,30,30 divisor=1 'raw'");
    let raw = app.part_graph().nodes().filter_map(|(id, n)| matches!(n, Node::Expression { .. }).then_some(id)).find(|id| *id != ball).unwrap();
    app.verify_written(raw);
    let v = app.written.verdicts.get(&raw).cloned().expect("verified");
    assert!(v.overstatement > 1e-3, "a raw gyroid at k = 1 overstates: {v:?}");
    assert!(v.suggested.is_some_and(|k| k > 1.0), "and a divisor is suggested: {v:?}");
}

/// **A bound that stops growing is reported, though it never overstates** (backlog item 171).
/// A sphere's distance capped at a millimetre is a lower bound everywhere and reads flat past
/// it, which the occlusion and the soft shadow draw dark; the same sphere's distance does not.
#[test]
fn verify_reports_a_bound_that_reads_flat_off_its_surface() {
    let Some(mut app) = headless_app() else { return };
    frame(&mut app, Vec::new());
    run(&mut app, "expression text=\"min(sqrt(x*x + y*y + z*z) - 10, 1)\" size=30,30,30 claim=bound 'capped'");
    let capped = app.part_graph().nodes().find_map(|(id, n)| matches!(n, Node::Expression { .. }).then_some(id)).unwrap();
    app.verify_written(capped);
    let v = app.written.verdicts.get(&capped).cloned().expect("verified");
    assert!(v.overstatement < 1e-6, "a capped distance is still a bound: {v:?}");
    let share = v.flat_share().unwrap_or_else(|| panic!("past a millimetre it reads flat: {v:?}"));
    assert!(share > 50.0, "most of the box is over a millimetre from the ball: {v:?}");
}

/// The block called `name`'s id: the one Expression block a test made.
fn expression_block(app: &App) -> NodeId {
    app.part_graph().nodes().find_map(|(id, n)| matches!(n, Node::Expression { .. }).then_some(id)).expect("the block is in the graph")
}

/// Gives Expression block `id` the text `typed`, as the editor's Apply does.
fn set_text(app: &mut App, id: NodeId, typed: &str) {
    let Some(Node::Expression { frame, size, divisor, claim, .. }) = app.part_graph().node(id).cloned() else { panic!("not an Expression block") };
    let text = fieldform_scene::Written::parse(typed, &|n| app.doc.parameter_named(n)).expect("the test's text parses");
    app.replace_node(id, Node::Expression { text, frame, size, divisor, claim });
}

/// **A rename reaches the formula.** Renaming a parameter an Expression block reads writes the
/// new name into its text, keeping the lines it was laid out on (backlog item 170), and undo
/// puts the old name back -- before this, the text kept the old name, so the next Apply of the
/// block's own draft, or opening the saved file, refused it as "not a parameter". And the echo
/// says a laid-out formula on one line, since a console line ends at a line break.
#[test]
fn renaming_a_parameter_a_formula_reads_writes_the_new_name_into_its_lines() {
    let Some(mut app) = headless_app() else { return };
    frame(&mut app, Vec::new());
    run(&mut app, "param name=r value=5");
    run(&mut app, "expression text=\"x - r\" size=30,30,30 'ball'");
    let ball = expression_block(&app);
    set_text(&mut app, ball, "sqrt(x*x + y*y + z*z)\n    - r");
    let r = app.doc.parameter_named("r").expect("r");
    app.rename_parameter(r, "radius").expect("renamed");
    frame(&mut app, Vec::new());
    let text = |app: &App| match app.part_graph().node(ball) {
        Some(Node::Expression { text, .. }) => text.source().to_string(),
        _ => panic!("the block went"),
    };
    assert_eq!(text(&app), "sqrt(x*x + y*y + z*z)\n    - radius", "the new name, the lines kept");
    let lines = echo::create_lines(&app.doc, app.part_graph(), ball).expect("echoed");
    let made = lines.iter().find(|l| l.starts_with("expression")).expect("an expression line");
    assert!(made.contains("text=sqrt(x*x + y*y + z*z) - radius"), "on one line: {made}");
    assert!(!made.contains('\n'));
    app.run_command("undo");
    frame(&mut app, Vec::new());
    assert_eq!(app.doc.parameter_named("r"), Some(r));
    assert_eq!(text(&app), "sqrt(x*x + y*y + z*z)\n    - r", "undo puts the old name back in the text");
}

/// **Verify from the console** (backlog item 40): `verify target=` an Expression block runs the
/// panel's Verify and leaves the same verdict on the block; a target that is not one is refused by
/// name, and bare `verify` still checks the part.
#[test]
fn verify_target_runs_an_expression_blocks_verify_from_the_console() {
    let Some(mut app) = headless_app() else { return };
    frame(&mut app, Vec::new());
    run(&mut app, "expression text=\"sqrt(x*x + y*y + z*z) - 10\" size=30,30,30 claim=distance 'ball'");
    run(&mut app, "cube size=10 centre=40,0,0 'box'");
    let ball = expression_block(&app);
    assert!(!app.written.verdicts.contains_key(&ball), "unverified to start with");
    let said = run(&mut app, "verify target=ball");
    let verdict = app.written.verdicts.get(&ball).cloned().expect("verified from the console");
    assert!(verdict.overstatement < 1e-9, "a sphere written as its distance never overstates: {verdict:?}");
    assert!(said.iter().any(|(ok, t)| *ok && t.contains("never overstates")), "{said:?}");
    let said = run(&mut app, "verify target=box");
    assert!(said.iter().any(|(ok, t)| !ok && t.contains("is not one")), "{said:?}");
    let said = run(&mut app, "verify");
    assert!(said.iter().all(|(_, t)| !t.contains("is not one")), "bare verify checks the part: {said:?}");
}

/// The editor in the panel and in its own window draws a laid-out formula, a draft nobody has
/// typed into follows the block's text when it changes from elsewhere, and a window closes with
/// its block (backlog item 170).
#[test]
fn the_formula_editor_follows_its_block_and_its_window_goes_with_the_block() {
    let Some(mut app) = headless_app() else { return };
    frame(&mut app, Vec::new());
    run(&mut app, "param name=r value=5");
    run(&mut app, "expression text=\"x - r\" size=30,30,30 'slab'");
    let slab = expression_block(&app);
    app.select_body(Some(slab));
    app.written.windows.insert(slab);
    frame(&mut app, Vec::new());
    frame(&mut app, Vec::new());
    assert_eq!(app.written.drafts.get(&slab).map(|d| d.text.as_str()), Some("x - r"), "the panel made a draft of the text");
    set_text(&mut app, slab, "x\n  - 2 * r");
    frame(&mut app, Vec::new());
    assert_eq!(app.written.drafts.get(&slab).map(|d| d.text.as_str()), Some("x\n  - 2 * r"), "an untouched draft follows");
    app.written.drafts.get_mut(&slab).expect("draft").text = "x - 3 * r".to_string();
    set_text(&mut app, slab, "x - 4 * r");
    frame(&mut app, Vec::new());
    let draft = app.written.drafts.get(&slab).cloned().expect("draft");
    assert_eq!(draft.text, "x - 3 * r", "a draft somebody typed into is kept");
    assert!(draft.edited(), "and it says it is not applied");
    run(&mut app, "delete 'slab'");
    frame(&mut app, Vec::new());
    assert!(app.written.windows.is_empty(), "the window closed with its block");
}

/// **The editor as it is drawn**, in both themes, written where `FIELDFORM_FORMULA_IMAGE` names
/// a folder: a formula laid out over lines, a draft with a mistake in it, and the same draft in
/// its own window. The hand check's picture for backlog item 170. Skipped when the variable is
/// unset, so an ordinary run writes nothing.
#[test]
fn the_formula_editor_drawn_to_an_image_when_asked() {
    let Some(out) = std::env::var_os("FIELDFORM_FORMULA_IMAGE").map(std::path::PathBuf::from) else { return };
    let Some(mut app) = headless_app() else { return };
    const SIZE: (u32, u32) = (1400, 900);
    // Every frame hands its textures to the renderer, so the picture finds the font atlas.
    let tick = |app: &mut App| {
        let _ = crate::family_tests::run_frame(app, SIZE);
    };
    tick(&mut app);
    for line in ["param name=radius value=12", "param name=tube value=4", "expression text=\"x - radius\" size=50,50,50 'torus'"] {
        app.run_command(line);
        tick(&mut app);
    }
    let torus = expression_block(&app);
    let laid = "min(
    sqrt((sqrt(x*x + y*y) - radius)^2 + z*z) - tube,
    max(abs(x) - radius * 1.5, abs(z) - tube * 0.5)
)";
    set_text(&mut app, torus, laid);
    app.select_body(Some(torus));
    // Its row open, so the panel's editor is drawn.
    app.notebook.reveal = Some(crate::blocks::list::Reveal {
        target: RowKey::Node(torus),
        open: [RowKey::Node(torus)].into_iter().collect(),
        left: 30,
        reached: false,
    });
    app.written.drafts.insert(
        torus,
        crate::app::written_panel::FormulaDraft { text: format!("{laid}
  + wall_thickness"), base: laid.to_string() },
    );
    std::fs::create_dir_all(&out).expect("the output folder");
    for (theme, name) in [(egui::Theme::Dark, "dark"), (egui::Theme::Light, "light")] {
        app.egui_ctx.set_theme(theme);
        for window in [false, true] {
            if window {
                app.written.windows.insert(torus);
            } else {
                app.written.windows.clear();
            }
            for _ in 0..4 {
                tick(&mut app);
            }
            let file = format!("formula-{}-{name}.png", if window { "window" } else { "panel" });
            crate::family_tests::interface_image(&mut app, SIZE).save(out.join(file)).expect("the picture is written");
        }
    }
}

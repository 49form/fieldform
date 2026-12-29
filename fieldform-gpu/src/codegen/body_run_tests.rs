// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! Tests of the part's own bodies walked as a loop: which bodies are a run, what the fold then
//! says, and what a body more does to the text.

    use super::*;
    use fieldform_scene::{Document, Place};

    fn lit(v: f64) -> ParamRef {
        ParamRef::Literal(v)
    }

    fn sphere(graph: &mut Graph, x: f64) -> NodeId {
        graph.add(Node::Sphere { centre: Place::At([lit(x), lit(0.0), lit(0.0)]), radius: lit(10.0) })
    }

    fn cuboid(graph: &mut Graph, x: f64) -> NodeId {
        graph.add(Node::Cuboid {
            edge: Default::default(),
            centre: Place::At([lit(x), lit(40.0), lit(0.0)]),
            size: [lit(8.0); 3],
            turn: fieldform_scene::no_turn(),
        })
    }

    fn spheres(count: usize) -> Graph {
        let mut graph = Graph::empty();
        for i in 0..count {
            sphere(&mut graph, i as f64 * 30.0);
        }
        graph
    }

    /// The generated part of a program with naga's word that it is a shader.
    fn generated(graph: &Graph, floor: usize) -> ShaderProgram {
        let program = generate_with_body_floor(&Document::new(), graph, floor).expect("generates");
        validated(&program.source).expect("a shader naga accepts");
        program
    }

    /// Five spheres are one statement in each fold and no function each -- and written out,
    /// with the floor out of reach, they are the five functions they always were. The second
    /// half is the control: without it the first could pass on a generator that had stopped
    /// naming bodies at all.
    #[test]
    fn bodies_of_one_shape_side_by_side_are_one_walk_and_no_function_each() {
        let graph = spheres(5);
        let walked = generated(&graph, BODY_RUN_FLOOR);
        let source = walked.field_function();
        assert!(source.contains("best = sphere_body_run(0u, u32(params["), "{source}");
        assert!(source.contains("= sphere_body_run_nearest(0u, u32(params["), "{source}");
        for i in 0..5 {
            assert!(!source.contains(&format!("fn body_{i}(")), "body {i} has a function: {source}");
            assert!(!source.contains(&format!("fn body_normal_{i}(")), "{source}");
        }

        let written = generated(&graph, usize::MAX);
        let source = written.field_function();
        assert!(!source.contains("sphere_body_run"), "{source}");
        for i in 0..5 {
            assert!(source.contains(&format!("fn body_{i}(")), "body {i} has no function: {source}");
        }
    }

    /// Below the floor nothing changes: three spheres are three functions.
    #[test]
    fn fewer_bodies_than_the_floor_are_written_out() {
        let program = generated(&spheres(BODY_RUN_FLOOR - 1), BODY_RUN_FLOOR);
        let source = program.field_function();
        assert!(!source.contains("_body_run"), "{source}");
        assert!(source.contains("fn body_0("), "{source}");
    }

    /// **A body keeps the number the document gives it, run or no run.** The owner a pixel
    /// reports is that number, and picking, hiding and the tile's mask all read it, so a body
    /// after a run has to be the body it would have been with every member written out.
    ///
    /// Unstamped bodies fold in the order of their ids, which are random, so where the box
    /// falls among the spheres is read from the document and the expectation worked out from
    /// that: the box has a function by its own number, a stretch of spheres as long as the
    /// floor is a walk counting from its first member's number, and a shorter one is functions.
    #[test]
    fn a_body_beside_a_run_keeps_the_function_and_the_number_it_had() {
        for _ in 0..20 {
            let mut graph = Graph::empty();
            let mut ids = Vec::new();
            for i in 0..9 {
                ids.push(sphere(&mut graph, i as f64 * 30.0));
            }
            let the_box = cuboid(&mut graph, 0.0);
            let document = Document::new();
            let bodies = document.folded_bodies(&graph);
            let at = bodies.iter().position(|id| *id == the_box).expect("the box is a body");

            let program = generated(&graph, BODY_RUN_FLOOR);
            let source = program.field_function();
            assert!(source.contains(&format!("fn body_{at}(")), "the box at {at}: {source}");
            // The stretch before the box and the stretch after it, each a run or written out.
            for (first, len) in [(0, at), (at + 1, 9 - at)] {
                let walk = format!(", {first}u, p, best);");
                if len >= BODY_RUN_FLOOR {
                    assert!(source.contains(&walk), "a run from {first}: {source}");
                    assert!(!source.contains(&format!("fn body_{first}(")), "{source}");
                } else {
                    assert!(!source.contains(&walk), "no run from {first}: {source}");
                    for i in first..first + len {
                        assert!(source.contains(&format!("fn body_{i}(")), "body {i}: {source}");
                    }
                }
            }
        }
    }

    /// **A body more in a run is numbers in the buffer and not a line of the text**, on a part
    /// too large to be culled: the shader the application is drawing with is the shader it
    /// would compile. Where the part is culled, the one thing that moves is the cull's own
    /// count of bodies -- held here by comparing everything but those two constants.
    #[test]
    fn a_body_more_in_a_run_changes_the_buffer_and_not_the_text() {
        let (many, more) = (generated(&spheres(300), 4), generated(&spheres(301), 4));
        assert_eq!(many.source, more.source, "past the cull's cap a member more is only numbers");
        assert_eq!(more.params.len() - many.params.len(), 4, "a sphere is four slots");

        let but_the_count = |program: &ShaderProgram| -> String {
            program
                .source
                .lines()
                .filter(|line| {
                    !line.starts_with("const CULL_BODIES") && !line.starts_with("const MASK_WORDS")
                })
                .collect::<Vec<_>>()
                .join("\n")
        };
        let (few, one_more) = (generated(&spheres(5), 4), generated(&spheres(6), 4));
        assert_ne!(few.source, one_more.source, "the control: the cull's count does move");
        assert_eq!(but_the_count(&few), but_the_count(&one_more));
    }

    /// An octahedron brought in as a mesh, about `x`, as an importer leaves one.
    fn mesh(document: &mut Document, x: f64) -> fieldform_scene::MeshId {
        let v = |a: f64, b: f64, c: f64| [x + a * 8.0, b * 8.0, c * 8.0];
        document.add_mesh(fieldform_scene::MeshData {
            name: "octahedron".into(),
            positions: vec![v(1.0, 0.0, 0.0), v(-1.0, 0.0, 0.0), v(0.0, 1.0, 0.0), v(0.0, -1.0, 0.0), v(0.0, 0.0, 1.0), v(0.0, 0.0, -1.0)],
            triangles: vec![[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]],
            tolerance_mm: None,
            open_edges: 0,
            source: None,
            edges: Vec::new(),
        })
    }

    /// **An assembly read from a file is one walk.** Five meshes, each a body: no function for
    /// any of them, one statement in each fold, and the walk reading the bindings from nought in
    /// the order the bodies fold -- which is the order the program lists its bakes in, since the
    /// renderer lays the atlas out from that list and the walk reads binding `first + k`.
    #[test]
    fn imported_meshes_side_by_side_are_one_walk_over_their_bindings() {
        let mut document = Document::new();
        let mut graph = Graph::empty();
        for i in 0..5 {
            let id = mesh(&mut document, i as f64 * 30.0);
            graph.add(Node::Mesh(id));
        }
        let program = generate_with_body_floor(&document, &graph, BODY_RUN_FLOOR).expect("generates");
        validated(&program.source).expect("a shader naga accepts");
        let source = program.field_function();
        assert!(source.contains("best = baked_body_run(0u, 0u, u32(params["), "{source}");
        assert!(source.contains("= baked_body_run_nearest(0u, 0u, u32(params["), "{source}");
        assert!(!source.contains("fn body_0("), "{source}");
        // One reading of the bake in each walk and nowhere else in what was generated: the
        // value's, and the normal's, which takes the normal and the value from one read.
        assert_eq!(source.matches("sample_baked_within(b, p, best)").count(), 1, "the value's walk: {source}");
        assert_eq!(
            source.matches("sample_baked_value_normal_within(b, p, best.w)").count(),
            1,
            "the normal's walk: {source}"
        );
        assert!(!source.contains("sample_baked("), "no body calls its bake by itself: {source}");
        assert!(!source.contains("sample_baked_normal("), "nor asks its normal by a read of its own: {source}");
        let folded: Vec<BakedLeaf> = document
            .folded_bodies(&graph)
            .iter()
            .map(|id| baked_leaf_of(&graph, *id).expect("a mesh"))
            .collect();
        assert_eq!(program.baked, folded, "binding k is the run's k-th body");
        // A count and the cull's six a body: a baked leaf has no numbers of its own.
        assert_eq!(program.params.len(), 1 + 5 * 6);

        let written = generate_with_body_floor(&document, &graph, usize::MAX).expect("generates");
        assert!(written.field_function().contains("fn body_4("), "the control: a function a body");
    }

    /// **A bake two bodies share is in a run once.** The walk reads binding `first + k`, and a
    /// mesh brought in once and placed twice has one binding, so the second body of it keeps
    /// its function and reads that binding by its own call.
    #[test]
    fn a_mesh_two_bodies_share_is_walked_once_and_called_once() {
        let mut document = Document::new();
        let mut graph = Graph::empty();
        let mut made = 0u64;
        let mut body = |document: &mut Document, graph: &mut Graph, id: fieldform_scene::MeshId| {
            let node = graph.add(Node::Mesh(id));
            made += 1;
            document.created.insert(node, 1_700_000_000_000_000 + made);
        };
        let ids: Vec<_> = (0..4).map(|i| mesh(&mut document, i as f64 * 30.0)).collect();
        for id in &ids {
            body(&mut document, &mut graph, *id);
        }
        // The first mesh again, as a fifth body.
        body(&mut document, &mut graph, ids[0]);
        let program = generate_with_body_floor(&document, &graph, 4).expect("generates");
        validated(&program.source).expect("a shader naga accepts");
        let source = program.field_function();
        assert!(source.contains("best = baked_body_run(0u, 0u, u32(params["), "{source}");
        assert!(source.contains("fn body_4("), "the second body of the first mesh: {source}");
        assert!(source.contains("= sample_baked(0u, p0);"), "it reads the run's first binding: {source}");
        assert_eq!(program.baked.len(), 4, "four bakes for five bodies");
    }

    /// `input` under a placement that moves it to `x`, turns it and scales it, each by numbers
    /// of its own.
    fn placed(graph: &mut Graph, input: NodeId, x: f64) -> NodeId {
        graph.add(Node::Transform {
            input: input.into(),
            translation: [lit(x), lit(x + 0.25), lit(x + 0.5)],
            rotation: [lit(10.0), lit(20.0), lit(30.0)],
            scale: lit(1.5),
            about: Place::origin(),
        })
    }

    /// Stamps `body` with the order it was made in, so the fold's order is the order written.
    fn made(document: &mut Document, body: NodeId, order: u64) {
        document.created.insert(body, 1_700_000_000_000_000 + order);
    }

    /// **An assembly some of whose parts were moved is one walk, the parts left alone too.**
    /// Five bodies -- a mesh moved, one left where it was read, one moved, the first's bake
    /// placed again, one left -- are one run of placed leaves: no function for any of them, and
    /// a table that says of each where its placement's slots are, or that it has none, and
    /// which bake it reads.
    #[test]
    fn moved_meshes_and_the_plain_ones_among_them_are_one_walk() {
        let mut document = Document::new();
        let mut graph = Graph::empty();
        let ids: Vec<_> = (0..4).map(|i| mesh(&mut document, i as f64 * 30.0)).collect();
        // Each body's bake, and where it was moved to if it was.
        let bodies: [(usize, Option<f64>); 5] = [(0, Some(100.0)), (1, None), (2, Some(200.0)), (0, Some(300.0)), (3, None)];
        for (order, (which, moved)) in bodies.iter().enumerate() {
            let leaf = graph.add(Node::Mesh(ids[*which]));
            let body = match moved {
                Some(x) => placed(&mut graph, leaf, *x),
                None => leaf,
            };
            made(&mut document, body, order as u64 + 1);
        }
        let program = generate_with_body_floor(&document, &graph, BODY_RUN_FLOOR).expect("generates");
        validated(&program.source).expect("a shader naga accepts");
        let source = program.field_function();
        assert!(source.contains("best = placed_baked_body_run(0u, u32(params["), "{source}");
        assert!(source.contains("= placed_baked_body_run_nearest(0u, u32(params["), "{source}");
        for i in 0..5 {
            assert!(!source.contains(&format!("fn body_{i}(")), "body {i} has a function: {source}");
            assert!(!source.contains(&format!("fn body_normal_{i}(")), "{source}");
        }
        // One reading of the bake in each walk and nowhere else in what was generated.
        assert_eq!(source.matches("sample_baked_within(b, q, ").count(), 1, "the value's walk: {source}");
        assert_eq!(source.matches("sample_baked_value_normal_within(b, q, ").count(), 1, "the normal's walk: {source}");
        assert!(!source.contains("sample_baked("), "no body calls its bake by itself: {source}");
        assert_eq!(program.baked.len(), 4, "four bakes for five bodies");

        // The header: where the table starts, then the count. The table: two slots a member.
        let header = {
            let call = "placed_baked_body_run(0u, u32(params[";
            let at = source.find(call).expect("the walk's call") + call.len();
            source[at..at + source[at..].find(']').expect("a slot")].parse::<usize>().expect("a slot's number")
        };
        let number = |slot: usize| match program.params[slot] {
            ParamRef::Literal(v) => v,
            ref other => panic!("slot {slot} holds {other:?}"),
        };
        let table = number(header) as usize;
        assert_eq!(number(header + 1), 5.0, "the run's count");
        assert_eq!(program.params.len(), table + 5 * 2, "the table is the buffer's end");
        for (k, (which, moved)) in bodies.iter().enumerate() {
            let (start, binding) = (number(table + 2 * k), number(table + 2 * k + 1));
            assert_eq!(
                program.baked[binding as usize],
                BakedLeaf::Mesh(ids[*which]),
                "member {k} reads its own bake"
            );
            match moved {
                None => assert_eq!(start, -1.0, "member {k} has no placement"),
                Some(x) => {
                    // The placement's ten slots as its point's line reads them: the move, the
                    // turn, the scale, the pivot.
                    let s = start as usize;
                    let read: Vec<f64> = (s..s + 10).map(number).collect();
                    assert_eq!(read, [*x, x + 0.25, x + 0.5, 10.0, 20.0, 30.0, 1.5, 0.0, 0.0, 0.0], "member {k}");
                }
            }
        }

        // The control, a function a body: each placed body's is its placement's two lines, which
        // the walk's member is held to above by reading the same slots.
        let written = generate_with_body_floor(&document, &graph, usize::MAX).expect("generates");
        let source = written.field_function();
        assert!(source.contains("fn body_4("), "the control: a function a body");
        assert!(!source.contains("placed_baked_body_run"), "{source}");
        let s = written.params.iter().position(|p| *p == lit(100.0)).expect("the first body's move");
        assert!(
            source.contains(&format!("= params[{}] * n", s + 6)),
            "a placed body's value is its scale times its leaf's reading: {source}"
        );
    }

    /// **Where a part is moved changes no text**, as no number does: the walk finds a member's
    /// placement through the buffer.
    #[test]
    fn moving_a_placed_mesh_is_only_numbers() {
        let build = |x: f64| {
            let mut document = Document::new();
            let mut graph = Graph::empty();
            for i in 0..3 {
                let id = mesh(&mut document, i as f64 * 30.0);
                let leaf = graph.add(Node::Mesh(id));
                let body = placed(&mut graph, leaf, x + i as f64);
                made(&mut document, body, i as u64 + 1);
            }
            // The meshes are named by ids drawn afresh, which no text holds.
            generate_with_body_floor(&document, &graph, BODY_RUN_FLOOR).expect("generates")
        };
        let (here, there) = (build(10.0), build(-400.0));
        assert!(here.field_function().contains("placed_baked_body_run("), "the control: they are walked");
        assert_eq!(here.source, there.source);
        assert_ne!(here.params, there.params, "the control: the numbers do differ");
    }

    /// **A lone moved mesh keeps its function**, and so does one beside a body of another kind:
    /// a run is two or more.
    #[test]
    fn one_placed_mesh_is_not_a_run() {
        let mut document = Document::new();
        let mut graph = Graph::empty();
        let id = mesh(&mut document, 0.0);
        let leaf = graph.add(Node::Mesh(id));
        let body = placed(&mut graph, leaf, 50.0);
        made(&mut document, body, 1);
        let ball = sphere(&mut graph, 200.0);
        made(&mut document, ball, 2);
        let program = generate_with_body_floor(&document, &graph, BODY_RUN_FLOOR).expect("generates");
        validated(&program.source).expect("a shader naga accepts");
        let source = program.field_function();
        assert!(!source.contains("placed_baked_body_run"), "{source}");
        assert!(source.contains("fn body_0("), "{source}");
    }

    /// **A run of plain meshes after a run of placed ones ends at a bake the placed run has
    /// bound.** A plain run counts its bindings from its first, so they have to stand in a row,
    /// and a bake bound already stands where it was bound: the body that reads it again keeps
    /// its function, and the run takes up after it.
    #[test]
    fn a_plain_run_after_a_placed_one_does_not_take_a_bake_already_bound() {
        let mut document = Document::new();
        let mut graph = Graph::empty();
        let ids: Vec<_> = (0..5).map(|i| mesh(&mut document, i as f64 * 30.0)).collect();
        let body = |document: &mut Document, graph: &mut Graph, order: u64, which: usize, moved: bool| {
            let leaf = graph.add(Node::Mesh(ids[which]));
            let body = if moved { placed(graph, leaf, 100.0 + which as f64) } else { leaf };
            made(document, body, order);
        };
        // Placed: the first mesh moved and the second left. Then a ball, which ends the stretch.
        body(&mut document, &mut graph, 1, 0, true);
        body(&mut document, &mut graph, 2, 1, false);
        let ball = sphere(&mut graph, 400.0);
        made(&mut document, ball, 3);
        // The first mesh again, left where it was read, and three more.
        body(&mut document, &mut graph, 4, 0, false);
        body(&mut document, &mut graph, 5, 2, false);
        body(&mut document, &mut graph, 6, 3, false);
        body(&mut document, &mut graph, 7, 4, false);
        let program = generate_with_body_floor(&document, &graph, BODY_RUN_FLOOR).expect("generates");
        validated(&program.source).expect("a shader naga accepts");
        let source = program.field_function();
        assert!(source.contains("best = placed_baked_body_run(0u, u32(params["), "{source}");
        assert!(source.contains("fn body_3("), "the first mesh's second body keeps its function: {source}");
        // The plain run is the three after it, from the binding of the first of them.
        let first = program.baked.iter().position(|leaf| *leaf == BakedLeaf::Mesh(ids[2])).expect("bound");
        assert_eq!(program.baked[first + 1], BakedLeaf::Mesh(ids[3]));
        assert_eq!(program.baked[first + 2], BakedLeaf::Mesh(ids[4]));
        assert!(source.contains(&format!("best = baked_body_run({first}u, 0u, u32(params[")), "{source}");
        assert!(source.contains("4u, p, best);"), "the plain run stands where its first member did: {source}");
    }

    /// **Pipes left as bodies are one walk over their spines**, each spine a binding of the
    /// run's in the order the pipes fold and each radius a slot of its table. And a pipe whose
    /// spine another block walks too keeps its function: that spine has one binding.
    #[test]
    fn pipes_side_by_side_are_one_walk_over_their_spines() {
        use fieldform_scene::{Curve, CurveId};
        let mut document = Document::new();
        let mut graph = Graph::empty();
        let mut spines = Vec::new();
        for i in 0..5 {
            let id = CurveId::new();
            let x = i as f64 * 30.0;
            let at = |y: f64, z: f64| nalgebra::Point3::new(x, y, z);
            document
                .curves
                .insert(id, Curve::polyline(id, "spine", vec![at(0.0, 0.0), at(8.0, 3.0), at(16.0, -2.0)], false).expect("a bent line"));
            let pipe = graph.add(Node::Pipe { curve: id.into(), radius: lit(2.0 + i as f64) });
            document.created.insert(pipe, 1_700_000_000_000_000 + i as u64 + 1);
            spines.push(id);
        }
        let program = generate_with_body_floor(&document, &graph, BODY_RUN_FLOOR).expect("generates");
        validated(&program.source).expect("a shader naga accepts");
        let source = program.field_function();
        assert!(source.contains("best = pipe_body_run(0u, u32(params["), "{source}");
        assert!(source.contains("= pipe_body_run_nearest(0u, u32(params["), "{source}");
        assert!(!source.contains("fn body_0("), "{source}");
        let bound: Vec<CurveUse> = spines.iter().map(|id| CurveUse::Spine(*id)).collect();
        assert_eq!(&program.curves[..5], &bound[..], "binding k is the run's k-th spine");
        // Where the table starts and its count, the cull's six a body, then a radius a pipe.
        assert_eq!(program.params.len(), 2 + 5 * 6 + 5);
        assert_eq!(&program.params[32..], &(0..5).map(|i| lit(2.0 + i as f64)).collect::<Vec<_>>()[..]);

        // The third spine walked by a second pipe as well: neither of the two is in a run, and
        // what is left either side of the third is under the floor.
        let twin = graph.add(Node::Pipe { curve: spines[2].into(), radius: lit(9.0) });
        document.created.insert(twin, 1_700_000_000_000_000 + 9);
        let shared = generate_with_body_floor(&document, &graph, BODY_RUN_FLOOR).expect("generates");
        validated(&shared.source).expect("a shader naga accepts");
        assert!(!shared.field_function().contains("pipe_body_run"), "{}", shared.field_function());
        assert!(shared.field_function().contains("fn body_5("));
    }

    /// A rectangle about `x`, extruded, as a body: plain unless `rimmed`.
    fn blade(document: &mut Document, graph: &mut Graph, x: f64, made: u64, rimmed: bool) -> NodeId {
        use fieldform_scene::{Curve, CurveId};
        let id = CurveId::new();
        let at = |a: f64, b: f64| nalgebra::Point3::new(x + a, b, 0.0);
        document.curves.insert(
            id,
            Curve::polyline(id, "outline", vec![at(-6.0, -3.0), at(6.0, -3.0), at(6.0, 3.0), at(-6.0, 3.0)], true)
                .expect("a rectangle"),
        );
        let mut rims = fieldform_scene::Rims::default();
        if rimmed {
            rims.radius = lit(1.0);
        }
        let body = graph.add(Node::Extrude {
            rims,
            outline: fieldform_scene::Outline::closed(id),
            sweep: fieldform_scene::Sweep::Normal,
            height: lit(8.0 + x * 0.1),
            start: lit(0.0),
            sides: fieldform_scene::Sides::One,
            draft: lit(0.0),
            corners: Default::default(),
        });
        document.created.insert(body, 1_700_000_000_000_000 + made);
        body
    }

    /// **Extrudes left as bodies are one walk over their profiles**, fifteen slots a member in
    /// the run's table -- and the normal's walk reads the profile through its bake's copy, as a
    /// body's own normal function does. An extrude with a rim is another call and keeps its
    /// function, ending the run where it stands.
    #[test]
    fn extrudes_side_by_side_are_one_walk_over_their_profiles() {
        let mut document = Document::new();
        let mut graph = Graph::empty();
        let bodies: Vec<NodeId> =
            (0..5).map(|i| blade(&mut document, &mut graph, i as f64 * 30.0, i as u64 + 1, false)).collect();
        let program = generate_with_body_floor(&document, &graph, BODY_RUN_FLOOR).expect("generates");
        validated(&program.source).expect("a shader naga accepts");
        let source = program.field_function();
        assert!(source.contains("best = extrude_body_run(0u, u32(params["), "{source}");
        assert!(source.contains("= extrude_body_run_nearest(0u, u32(params["), "{source}");
        assert!(!source.contains("fn body_0("), "{source}");
        let bound: Vec<CurveUse> = bodies.iter().map(|id| CurveUse::Profile(*id)).collect();
        assert_eq!(&program.curves[..5], &bound[..], "binding k is the run's k-th profile");
        assert_eq!(program.params.len(), 2 + 5 * 6 + 5 * 15, "fifteen slots a member, in the table");
        // The value's walk reads the outline's own function and the normal's walk its bake's.
        assert!(source.contains("let v = extrude_distance(b, local, dir, depth);"), "{source}");
        assert!(source.contains("let v = extrude_distance_bake(b, local, dir, depth);"), "{source}");
        assert!(source.contains("extrude_normal_bake(b, local, dir, depth, euler)"), "{source}");

        // A sixth with a rim: its own call, its own function, and no part of the run.
        blade(&mut document, &mut graph, 150.0, 6, true);
        let rimmed = generate_with_body_floor(&document, &graph, BODY_RUN_FLOOR).expect("generates");
        validated(&rimmed.source).expect("a shader naga accepts");
        let source = rimmed.field_function();
        assert!(source.contains(", 0u, p, best);"), "the five are still a run: {source}");
        assert!(source.contains("fn body_5("), "the rimmed one has its function: {source}");
        assert!(source.contains("extrude_rim_distance("), "{source}");
    }

    /// **Thin extrudes left as bodies are one walk over their walls**, three polylines and
    /// nineteen slots a member, from two of them as a union walks two.
    #[test]
    fn thin_extrudes_side_by_side_are_one_walk_over_their_walls() {
        use fieldform_scene::{Curve, CurveId, Outline, WallEnds, WallSide};
        let mut document = Document::new();
        let mut graph = Graph::empty();
        let mut bodies = Vec::new();
        for i in 0..3 {
            let id = CurveId::new();
            let x = i as f64 * 30.0;
            let at = |a: f64, b: f64| nalgebra::Point3::new(x + a, b, 0.0);
            document
                .curves
                .insert(id, Curve::polyline(id, "wall", vec![at(-6.0, -2.0), at(0.0, 3.0), at(6.0, -2.0)], false).expect("a bent line"));
            let body = graph.add(Node::Extrude {
                rims: Default::default(),
                outline: Outline::Wall { curve: id.into(), thickness: lit(1.5), side: WallSide::Centre, ends: WallEnds::Round },
                sweep: fieldform_scene::Sweep::Normal,
                height: lit(6.0 + i as f64),
                start: lit(0.0),
                sides: fieldform_scene::Sides::One,
                draft: lit(0.0),
                corners: Default::default(),
            });
            document.created.insert(body, 1_700_000_000_000_000 + i as u64 + 1);
            bodies.push(body);
        }
        let program = generate_with_body_floor(&document, &graph, BODY_RUN_FLOOR).expect("generates");
        validated(&program.source).expect("a shader naga accepts");
        let source = program.field_function();
        assert!(source.contains("best = wall_body_run(0u, u32(params["), "{source}");
        assert!(source.contains("= wall_body_run_nearest(0u, u32(params["), "{source}");
        assert!(source.contains("let b = first + (k) * 3u;"), "three polylines a member: {source}");
        assert!(!source.contains("fn body_0("), "{source}");
        let bound: Vec<CurveUse> =
            bodies.iter().flat_map(|id| WALL_PARTS.iter().map(move |part| CurveUse::Wall(*id, *part))).collect();
        assert_eq!(&program.curves[..9], &bound[..], "bindings 3k to 3k + 2 are the run's k-th wall");
        assert_eq!(program.params.len(), 2 + 3 * 6 + 3 * 19, "nineteen slots a member, in the table");
    }

    /// Every shape a run takes has a walk naga accepts, called by both folds, reading the
    /// slots its single arm pushes: the stride written into the walk is `Primitive::slots`.
    #[test]
    fn every_shape_a_run_takes_has_a_walk_of_its_own() {
        use fieldform_scene::Ends;
        let at = |x: f64| Place::At([lit(x), lit(0.0), lit(0.0)]);
        let ends = |x: f64| Ends::At {
            from: Place::At([lit(x), lit(0.0), lit(0.0)]),
            to: Place::At([lit(x), lit(0.0), lit(20.0)]),
        };
        let shapes: Vec<(Primitive, Box<dyn Fn(f64) -> Node>)> = vec![
            (Primitive::Sphere, Box::new(|x| Node::Sphere { centre: at(x), radius: lit(5.0) })),
            (
                Primitive::Cuboid,
                Box::new(|x| Node::Cuboid {
                    edge: Default::default(),
                    centre: at(x),
                    size: [lit(8.0); 3],
                    turn: fieldform_scene::no_turn(),
                }),
            ),
            (
                Primitive::Cylinder,
                Box::new(|x| Node::Cylinder { ends: ends(x), radius: lit(4.0), edge: Default::default() }),
            ),
            (
                Primitive::Cone,
                Box::new(|x| Node::Cone {
                    ends: ends(x),
                    base_radius: lit(4.0),
                    top_radius: lit(1.0),
                    edge: Default::default(),
                }),
            ),
            (
                Primitive::Capsule,
                Box::new(|x| Node::Capsule { ends: ends(x), start_radius: lit(4.0), end_radius: lit(2.0) }),
            ),
            (
                Primitive::Torus,
                Box::new(|x| Node::Torus {
                    centre: at(x),
                    major_radius: lit(9.0),
                    minor_radius: lit(2.0),
                    turn: fieldform_scene::no_turn(),
                }),
            ),
        ];
        for (shape, make) in shapes {
            let mut graph = Graph::empty();
            for i in 0..4 {
                graph.add(make(i as f64 * 30.0));
            }
            let program = generated(&graph, 4);
            let source = program.field_function();
            let (value_walk, normal_walk) = shape.body_walkers();
            assert!(source.contains(&format!("best = {value_walk}(")), "{shape:?}: {source}");
            assert!(source.contains(&format!("= {normal_walk}(")), "{shape:?}: {source}");
            assert!(
                source.contains(&format!("let s = slot + k * {}u;", shape.slots())),
                "{shape:?} steps by its own slots: {source}",
            );
            // Two header slots, then the table at the buffer's end, with nothing between but
            // the cull's six a body.
            assert_eq!(program.params.len(), 2 + 4 * 6 + 4 * shape.slots(), "{shape:?}");
        }
    }

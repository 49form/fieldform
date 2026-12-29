// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! Tests of how a function reads its baked leaves: one read of the bake a leaf, its normal with
//! its value, and the leaves of one function by one loop.

    use super::*;
    use fieldform_scene::{BooleanOp, Continuity, Document, Fillet, Place};

    fn lit(v: f64) -> ParamRef {
        ParamRef::Literal(v)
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

    /// The prelude's function `name`, from its signature to the next function's.
    fn prelude_function(name: &str) -> &'static str {
        let start = PRELUDE.find(&format!("\nfn {name}(")).unwrap_or_else(|| panic!("no `{name}` in the prelude"));
        let rest = &PRELUDE[start + 1..];
        &rest[..rest.find("\nfn ").unwrap_or(rest.len())]
    }

    /// One generated function, from its signature to its closing brace.
    fn function<'a>(source: &'a str, name: &str) -> &'a str {
        let start = source.find(&format!("fn {name}(")).unwrap_or_else(|| panic!("no `{name}`: {source}"));
        let rest = &source[start..];
        &rest[..rest.find("\n}\n").expect("a function closes") + 3]
    }

    /// **Each of a baked leaf's three calls is one read of its bake.** The read of a cell beside
    /// a crease stands behind `sample_baked_raw`, and the driver compiles it wherever that is
    /// written: twice in a `sample_baked` that read outside its box at one end of a branch and
    /// inside at the other.
    #[test]
    fn each_call_of_a_baked_leaf_reads_its_bake_once() {
        for name in ["sample_baked", "sample_baked_normal", "sample_baked_value_normal"] {
            let body = prelude_function(name);
            // Counted in the code, not in what is said about it.
            let code: String = body.lines().filter(|line| !line.trim_start().starts_with("//")).collect();
            assert_eq!(code.matches("sample_baked_raw(").count(), 1, "{name}: {body}");
        }
    }

    /// **The read of both hands up what the two calls did.** The value outside the box and
    /// inside it, and the normal outside and inside, are the lines of `sample_baked` and
    /// `sample_baked_normal`; `gpu_matches_cpu` holds the surface and this holds the text.
    #[test]
    fn the_read_of_a_leafs_normal_and_value_is_the_two_calls_lines() {
        let both = prelude_function("sample_baked_value_normal");
        let (value, normal) = (prelude_function("sample_baked"), prelude_function("sample_baked_normal"));
        for line in ["sqrt(outside * outside + at_face * at_face)", "let outside = box_distance(p, slab.lo.xyz, hi);"] {
            assert!(value.contains(line) && both.contains(line), "the value's `{line}`");
        }
        for line in [
            "normalize(p - clamped + vec3<f32>(0.0, 0.0, 1e-9))",
            "if len < 1e-9 {",
            "let clamped = clamp(p, slab.lo.xyz, hi);",
        ] {
            assert!(normal.contains(line) && both.contains(line), "the normal's `{line}`");
        }
        // And the limit a walk passes a member over by is one test in both.
        let test = "if (outside > 0.0 && outside * (1.0 - 1e-6) >= limit) {";
        assert!(prelude_function("sample_baked_within").contains(test));
        assert!(prelude_function("sample_baked_value_normal_within").contains(test));
    }

    /// **The normal pass asks a baked leaf once, for its normal and its value together.**
    #[test]
    fn the_normal_pass_reads_a_baked_leaf_once() {
        let mut document = Document::new();
        let mut graph = Graph::empty();
        let id = mesh(&mut document, 0.0);
        graph.add(Node::Mesh(id));
        let program = generate(&document, &graph).expect("generates");
        validated(&program.source).expect("a shader naga accepts");
        let source = program.field_function();
        assert!(source.contains("    let n0 = sample_baked(0u, p0);"), "the value pass: {source}");
        assert!(
            source.contains("    let vn0 = sample_baked_value_normal(0u, p0);\n    let v0 = vn0.w;\n    let g0 = vn0.xyz;"),
            "the normal pass: {source}"
        );
        assert!(!source.contains("sample_baked_normal("), "no read for the normal alone: {source}");
        assert_eq!(source.matches("sample_baked(").count(), 1, "and none for the value in the normal pass: {source}");
    }

    /// Fewer reads than the floor are left as they were written.
    #[test]
    fn one_baked_read_is_left_as_it_is() {
        let lines = ["    let n0 = sample_baked(0u, p0);\n", "    let n1 = params[3] * n0;\n"];
        assert_eq!(gathered_baked_reads("    let p0 = p;\n", &lines), lines.concat());
    }

    /// **The reads of one function go into one loop, where the first of them stood**, and each
    /// takes its reading from the loop's array in the order it was written: its binding and its
    /// point are the ones its own line named.
    #[test]
    fn a_functions_baked_reads_are_one_loop() {
        let above = "    let p0 = p;\n    let p1 = to_local_about(p0, a, b, params[6], c);\n";
        let lines = [
            "    let n0 = sphere_distance(p0, c, params[3]);\n",
            "    let n1 = sample_baked(2u, p1);\n",
            "    let n2 = params[6] * n1;\n",
            "    let n3 = sample_baked(0u, p0);\n",
            "    let n4 = sample_baked(2u, p0);\n",
            "    let n5 = min(n2, min(n3, n4));\n",
        ];
        assert_eq!(
            gathered_baked_reads(above, &lines),
            "    let n0 = sphere_distance(p0, c, params[3]);\n\
             \x20   var baked_of = array<u32, 3>(2u, 0u, 2u);\n\
             \x20   var baked_at = array<vec3<f32>, 3>(p1, p0, p0);\n\
             \x20   var baked: array<f32, 3>;\n\
             \x20   for (var k = 0u; k < unseen(3u); k = k + 1u) {\n\
             \x20       baked[k] = sample_baked(baked_of[k], baked_at[k]);\n\
             \x20   }\n\
             \x20   let n1 = baked[0];\n\
             \x20   let n2 = params[6] * n1;\n\
             \x20   let n3 = baked[1];\n\
             \x20   let n4 = baked[2];\n\
             \x20   let n5 = min(n2, min(n3, n4));\n"
        );
    }

    /// The normal pass's reads likewise, each keeping the two lines that take its read apart.
    #[test]
    fn the_normal_passs_baked_reads_are_one_loop() {
        let read = |n: usize, binding: usize| {
            format!("    let vn{n} = sample_baked_value_normal({binding}u, p0);\n    let v{n} = vn{n}.w;\n    let g{n} = vn{n}.xyz;\n")
        };
        let (first, second) = (read(0, 1), read(1, 0));
        let gathered = gathered_baked_reads("    let p0 = p;\n", &[first.as_str(), second.as_str()]);
        assert_eq!(
            gathered,
            "    var baked_of = array<u32, 2>(1u, 0u);\n\
             \x20   var baked_at = array<vec3<f32>, 2>(p0, p0);\n\
             \x20   var baked: array<vec4<f32>, 2>;\n\
             \x20   for (var k = 0u; k < unseen(2u); k = k + 1u) {\n\
             \x20       baked[k] = sample_baked_value_normal(baked_of[k], baked_at[k]);\n\
             \x20   }\n\
             \x20   let vn0 = baked[0];\n\
             \x20   let v0 = vn0.w;\n\
             \x20   let g0 = vn0.xyz;\n\
             \x20   let vn1 = baked[1];\n\
             \x20   let v1 = vn1.w;\n\
             \x20   let g1 = vn1.xyz;\n"
        );
    }

    /// **A read the function does not make come what may is left where it is**: one inside a
    /// block, which is made as often as the block says, and one at a point declared somewhere
    /// the loop would stand above.
    #[test]
    fn a_read_in_a_block_or_at_a_point_not_yet_declared_is_not_gathered() {
        let above = "    let p0 = p;\n";
        let lines = [
            "    let n0 = sample_baked(0u, p0);\n",
            "    var w3 = 1e30;\n    for (var s = 0; s < 4; s = s + 1) {\n",
            "    let n1 = sample_baked(1u, p0);\n",
            "    w3 = min(w3, n1);\n    }\n",
            "    let n2 = sample_baked(2u, p7);\n",
            "    let n4 = sample_baked(3u, p0);\n",
        ];
        let gathered = gathered_baked_reads(above, &lines);
        assert!(gathered.contains("var baked_of = array<u32, 2>(0u, 3u);"), "{gathered}");
        assert!(gathered.contains("    let n1 = sample_baked(1u, p0);\n"), "the block's read: {gathered}");
        assert!(gathered.contains("    let n2 = sample_baked(2u, p7);\n"), "the read at a point not declared above: {gathered}");
        assert!(gathered.contains("    let n4 = baked[1];\n"), "{gathered}");
    }

    /// **A loop reads no more leaves than its arrays may hold** (`BAKED_GATHER_MOST`): the
    /// leaves past that many keep the call each had.
    #[test]
    fn a_loop_reads_no_more_leaves_than_its_arrays_may_hold() {
        let lines: Vec<String> =
            (0..BAKED_GATHER_MOST + 2).map(|i| format!("    let n{i} = sample_baked({i}u, p0);\n")).collect();
        let lines: Vec<&str> = lines.iter().map(String::as_str).collect();
        let gathered = gathered_baked_reads("    let p0 = p;\n", &lines);
        let most = BAKED_GATHER_MOST;
        assert!(gathered.contains(&format!("var baked: array<f32, {most}>;")), "{gathered}");
        assert!(gathered.contains(&format!("k < unseen({most}u);")), "{gathered}");
        assert!(gathered.contains(&format!("    let n{} = baked[{}];\n", most - 1, most - 1)), "{gathered}");
        for i in [most, most + 1] {
            assert!(gathered.contains(&format!("    let n{i} = sample_baked({i}u, p0);\n")), "leaf {i}: {gathered}");
        }
        assert_eq!(gathered.matches("sample_baked(").count(), 3, "the loop's call and the two left: {gathered}");
    }

    /// **A join of baked leaves is one read of the bake for the driver, in each pass**: three
    /// meshes in a rounded union, the second under a placement, so two of them are read at the
    /// body's own point and one at the placement's.
    #[test]
    fn a_join_of_baked_leaves_reads_them_in_one_loop() {
        let mut document = Document::new();
        let mut graph = Graph::empty();
        let ids: Vec<_> = (0..3).map(|i| mesh(&mut document, i as f64 * 12.0)).collect();
        let leaves: Vec<NodeId> = ids.iter().map(|id| graph.add(Node::Mesh(*id))).collect();
        let moved = graph.add(Node::Transform {
            input: leaves[1].into(),
            translation: [lit(0.0), lit(9.0), lit(0.0)],
            rotation: [lit(0.0), lit(0.0), lit(30.0)],
            scale: lit(1.0),
            about: Place::origin(),
        });
        graph.add(Node::Blend {
            op: BooleanOp::Union,
            inputs: vec![leaves[0].into(), moved.into(), leaves[2].into()],
            fillet: Fillet { radius: lit(2.0), continuity: Continuity::G1, second: None },
        });
        let program = generate(&document, &graph).expect("generates");
        validated(&program.source).expect("a shader naga accepts");
        let source = program.field_function();
        for (name, call) in [("body_0", "sample_baked("), ("body_normal_0", "sample_baked_value_normal(")] {
            let body = function(source, name);
            assert_eq!(body.matches(call).count(), 1, "{name} writes the read once: {body}");
            assert!(body.contains("for (var k = 0u; k < unseen(3u); k = k + 1u) {"), "{name}: {body}");
            // Each leaf at its own point: the moved one at the placement's, the others at the
            // body's own.
            let list = |declared: &str| -> Vec<String> {
                let at = body.find(declared).unwrap_or_else(|| panic!("no `{declared}`: {body}")) + declared.len();
                body[at..at + body[at..].find(");").expect("a list closes")].split(", ").map(str::to_string).collect()
            };
            let (bindings, points) = (list("var baked_of = array<u32, 3>("), list("var baked_at = array<vec3<f32>, 3>("));
            assert_eq!(bindings.len(), 3, "{name}: {body}");
            for (binding, point) in bindings.iter().zip(&points) {
                let leaf = program.baked[binding.trim_end_matches('u').parse::<usize>().expect("a binding")];
                let wanted = if leaf == BakedLeaf::Mesh(ids[1]) { "p1" } else { "p0" };
                assert_eq!(point, wanted, "{name}: {leaf:?} is read at {point}: {body}");
            }
        }
    }

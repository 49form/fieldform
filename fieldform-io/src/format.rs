// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! The `.fform` container.
//!
//! A zip holding an inspectable tree of parts, in the tradition of 3MF and ODF,
//! and other zip-based formats. Any of them can be opened with the unzip tool already on the machine, which is
//! what an open-format claim has to survive; an opaque blob cannot be checked by a third party
//! no matter what the specification says about it.
//!
//! ```text
//! bracket.fform
//! ├── manifest.json              format version, producer, authoring unit
//! ├── document.json              parts, graph, curves, parameters
//! ├── cages/<id>.json            cage snapshots
//! ├── sources/<id>.obj           imported files, exactly as they arrived
//! └── ext/<vendor>.<id>.<ver>/   third-party data, never interpreted here
//! ```
//!
//! # The property this exists for
//!
//! A user without plugin X opens a document containing X's data, saves, and **X's bytes come
//! back unchanged**. Without that, one person on a team lacking one paid module silently
//! destroys other people's work by opening a file, and a marketplace is not viable in any team
//! setting.
//!
//! [`Archive`] gets this by not being clever: it is a map from path to bytes, and reading then
//! writing is the identity on every entry it was not asked to change. Nothing is interpreted
//! on load beyond the manifest, so nothing can be lost by failing to understand it.
//!
//! To be precise about "byte-intact": it is the *entry contents* that are preserved, not the
//! containing zip's own bytes. Rewriting recompresses, so the file on disk differs while every
//! entry inside it is identical. That is the guarantee that matters — the plugin reads its
//! entry, not the archive framing around it.
//!
//! # Versioning policy
//!
//! Two numbers, with different promises:
//!
//! - **Major** changes when a reader that does not know it would misread the file — or, as at
//!   2.0, could not read it at all. A *newer* major is refused
//!   ([`FormatError::UnsupportedVersion`]) rather than guessed at; an *older* one is read,
//!   because what it meant is known and refusing would make each format change destroy the
//!   documents written before it.
//! - **Minor** changes when something is added that an older reader can safely ignore. A
//!   higher minor loads, and whatever the reader does not recognise is preserved by the rule
//!   above.
//!
//! So a newer file opens in an older build whenever it honestly can, and refuses when it
//! cannot — instead of the third option, which is opening it wrongly.
//!
//! # Imported files, and what keeping them makes possible
//!
//! `sources/` holds what was imported, byte for byte, because import is lossy: an OBJ carries
//! names, groups, materials, normals and texture coordinates that a
//! [`Cage`](fieldform_cage::Cage) does not keep.
//!
//! That buys more than provenance. **While the cage's topology still matches its source, the
//! two are index-compatible**, so a changed cage can be written back into the original file by
//! replacing its `v` lines and leaving every other line alone — materials, groups and UVs
//! intact. Import an OBJ, adjust the form, hand it back to the pipeline it came from. The
//! discarded data was never lost, only unused.
//!
//! That correspondence holds exactly as long as the topology does. Moving vertices preserves
//! it; extrude, bevel or a loop insert does not, and once it breaks, anything the source
//! indexes by vertex or face — `vt`/`vn` references, per-face `usemtl` — no longer lines up.
//! `SourceProvenance` records enough at import to tell the two cases apart rather than
//! guessing, and the projection is refused when the fingerprint no longer matches.
//!
//! None of this makes import *replayable*. The projection runs forward, from current positions
//! onto a preserved template; nothing below the line is re-executed, so the direct layer stays
//! destructive and the two-layer rule holds.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::{Read, Seek, Write};
use std::path::Path;

/// Path of the manifest within the archive. The only entry whose absence is an error.
pub(crate) const MANIFEST_PATH: &str = "manifest.json";

/// Directory prefix for imported files kept verbatim.
///
/// Like `EXTENSIONS_PREFIX`, reading needs no list of places: entries under it are carried
/// because every entry is. Only storing a source and finding its record need the prefix, and
/// only the tests do either until the application keeps what it imports, so only the tests
/// compile it.
#[cfg(test)]
const SOURCES_PREFIX: &str = "sources/";

/// Directory prefix for third-party data this crate never interprets.
///
/// Nothing here needs to know where that data sits, since every entry the core does not read
/// is carried wherever it is. Only the tests that put foreign data in a file read this, and only
/// the tests compile it.
#[cfg(test)]
pub(crate) const EXTENSIONS_PREFIX: &str = "ext/";

/// The container revision this build writes.
///
/// Bump the major only when an older reader would *misread* the result; bump the minor when it
/// would merely miss something.
/// 2.0 made a part's shape the union of its graph's **bodies** — the nodes nothing else
/// consumes — and stopped writing the single `output` a 1.x graph named. A 1.x reader meets a
/// graph with no `output` at all, which its parse requires, so it cannot open the file rather
/// than misreading it. That is what makes this a major bump.
///
/// Reading *older* majors is a different question from reading newer ones, and this build does
/// read 1.x: see [`Archive::read_from`].
///
/// 3.0 made a boolean a **list**: `a` and `b` became `inputs`. A 2.x reader meets `inputs` in
/// the field list it holds for `"boolean"`, does not recognise it, and refuses the document
/// rather than reading a boolean with no operands. Going the other way, this build does **not**
/// read `a`/`b` into a two-element list — deliberately. That would be a migration, and the
/// standing rule while nobody depends on saved files is not to write them: a 2.x document with a
/// boolean in it is refused at open with the field named. Revisit at the first release.
pub(crate) const FORMAT_MAJOR: u32 = 3;
/// 2.1 added the `sphere` and `cube` node kinds. Adding a kind is the additive path: a 2.0
/// reader meets one it does not know, preserves it, and refuses to evaluate that node rather
/// than misreading the document. (1.1 had added `op` and `continuity` to `blend`, both still
/// read and written.)
///
/// 2.2 replaced an extrude's `frame` with a `sweep`. Additive in the same sense and for the same
/// reason: a 2.1 reader meets `sweep` in the field list it holds for `"extrude"`, does not
/// recognise it, and preserves the node unevaluated rather than reading an extrude with no aim
/// as one aimed along Z. Going the other way, this build reads a `frame` where it wants a
/// `sweep` and migrates it — `read_sweep` says why straight-out is the faithful answer — so
/// documents written either side of the change open on both.
///
/// 3.1 added a graph's `critical` list (the blend integrity spec §4). Left out of the file when
/// empty, so a part with no marks is byte for byte what 3.0 wrote and a 3.0 build opens it. A
/// part *with* marks is refused by a 3.0 build — `GraphData` denies fields it does not know —
/// rather than opened with the marks dropped. That is deliberate and is why this is not the
/// "ignores it and round-trips" the spec first described: once a mark tapers a fillet (§6) it
/// changes the shape, and dropping it silently would be opening the file wrongly.
///
/// 3.2 added `history/relations.json` (the profile group spec §5.5): which curve follows
/// which, and how. The other kind of side entry from 3.1's: a relation changes no shape, since
/// the points it drives are already in the curves, so a 3.1 build opens the file, draws it
/// exactly, and carries the entry through byte-intact. What it cannot do is keep the relation
/// true while editing, and a 3.2 build reports that on the next open rather than snapping
/// anything.
///
/// 3.3 added two kinds of relation, concentric and mirror (the profile group spec §5.1). They
/// are written to `history/relations-added.json` rather than beside the others, because a 3.2
/// build reads `relations.json` strictly and one kind it did not know there would stop it
/// opening the file. In an entry of their own a 3.2 build opens the file, draws it exactly --
/// a relation changes no shape -- and carries the entry through byte-intact.
///
/// Four changes to what a file holds came with no minor of their own, so the number does
/// not tell a reader about them.
///
/// `history/profile-names.json` (the profile group spec §3.3) went in within 3.1, as
/// `history/curves-created.json` had within 2.1. A name changes no shape, so an older build
/// draws the file exactly and carries the entry through byte-intact.
///
/// An extrude's `symmetric` (2026-09-07) is written only when true, and the fields the reader
/// admits for `"extrude"` left it out until 2026-09-26. A build from that window keeps a
/// symmetric extrude as an unknown node, preserved but never evaluated, even one it wrote
/// itself. A current build reads it, and `every_node_this_build_writes_is_a_node_it_can_read_back`
/// round-trips the fields that are written only when they are not the default.
///
/// Since 2026-09-26 an expression says a parameter name that is not an identifier in square
/// brackets: `[cap-1] * 2` (the expression parameters spec §3). An older build cannot parse
/// the bracket, and its `parameters_from_json` turns that into [`FormatError::Parameter`], so
/// it refuses the whole file at open, naming the parameter, rather than misreading it. This
/// arrived during 3.2, so a 3.2 file written from then on may not open in an earlier 3.2 build.
///
/// `history/arrangement.json` (the block order spec, 2026-09-27) holds where a person has dragged
/// each block in the list. It went in within 3.3, and as an entry of its own rather than a field
/// on `NodeMeta`, which is `deny_unknown_fields` and read with `get_json(..)?` — so a field there
/// would be a failed load in an older build rather than a dropped name. An older build carries the
/// entry through untouched, and where a row sits changes no shape.
///
/// 3.4 let a pattern's copy count be a variable (`Node::Pattern::count`, 2026-09-30). Additive in
/// the only sense that matters here: a count that is just a number is still written as the bare
/// `"count": 6` it always was, so a document nobody has parameterized is byte for byte what 3.3
/// wrote and opens in a 3.3 build. Only a count that genuinely names a variable is written in the
/// `ParamRef` spelling, and a 3.3 build refuses that file at open with the field named rather than
/// reading a count it cannot evaluate — which is the right half of additive, and the same bargain
/// 3.1 struck over `critical`. Always writing the richer spelling would have made every patterned
/// document ever saved unopenable in every shipped build, for nothing; `count_json` is where that
/// is decided. The reader goes the other way and takes both, because `6` has exactly one reading
/// and refusing it would destroy work — `read_count` says so at more length.
///
/// 3.5 added `history/declared-curves.json` (`Document::declared_curves`, 2026-10-01): which curves
/// have been asked to keep a row of their own rather than be drawn inside the block that reads them.
/// The same bargain every side entry since 3.1 has struck — an older build opens the file, draws it
/// **identically**, because a declaration moves a row and no geometry, and carries the entry through
/// byte-intact. Left out of the file when empty, so a document nobody has declared a curve in is byte
/// for byte what 3.4 wrote.
///
/// 3.6 added `history/ungrouped-curves.json` (`Document::ungrouped_curves`, 2026-10-01): the curves
/// that decline to be gathered into a profile row. The same bargain as 3.5 and every side entry since
/// 3.1 -- an older build opens the file and draws it **identically**, because a dismissal changes which
/// rows the list shows and no geometry, and carries the entry through byte-intact. Left out when empty.
///
/// 3.7 let an extrude be built on a *wall* -- a curve given a thickness -- where it had only
/// been built on a closed profile (the outline wall spec §4). A wall is written in the
/// profile's place: `wall` and `thickness`, then `side` and `ends` where they are not the
/// defaults. Additive in 2.2's sense and for 2.2's reason: a 3.6 reader meets `wall` in the
/// field list it holds for `"extrude"`, does not recognise it, and preserves the node
/// unevaluated rather than reading an extrude with no profile. An extrude of a closed profile
/// writes what it always wrote, so a document with no wall in it differs from a 3.6 one only in
/// this number.
///
/// 3.8 gave an extrude a `start` -- where along the sweep its material begins -- and a second
/// side, `height_2` and `draft_2`, where it had one side or the `symmetric` flag
/// (the extrude revolve options spec §2.1). Each is written only when it is not what an
/// older document means, so an extrude using none of them writes 3.7's bytes. Additive for
/// 2.2's reason: a 3.7 reader meets `height_2` or `start` in the field list it holds for
/// `"extrude"` and preserves the node unevaluated rather than building half of a solid.
///
/// 3.9 added `history/surface-axes.json` (`Document::surface_axes`, 2026-10-02): which curves are
/// axes stood on a body's surface, and the body, direction, U, V and length each is derived from. The
/// same bargain as 3.5 and every side entry since 3.1 -- the curve is an ordinary two-point line with
/// its points stored, so an older build opens the file and draws the axis **identically**, and carries
/// the entry through byte-intact; what it lacks is the rule that re-derives the points when the body
/// moves. Left out when empty.
///
/// 3.10 gave a surface axis an optional `seed` -- a point 0 to 1 across the body's box -- and
/// placed the axis at the surface point *nearest* it instead of where a ray meets the surface
/// (`surface_axis.rs`, 2026-10-03). Additive in the strictest sense: the key is written only when
/// there is a seed, so an axis placed by a ray writes 3.9's bytes exactly, and an entry without
/// the key means the ray, which is what every 3.9 file means. The stored two points are unchanged
/// either way, so the 3.1 bargain holds and an older build draws any of them identically.
///
/// 3.11 gave a pattern options (`PatternOptions`, 2026-10-03): `symmetric` to centre the copies on
/// the body, `skip` to leave copies out, `spacing: "extent"` to read a row's step as its whole run,
/// `step2` with `count2` to repeat a row along a second step into a grid (the two are written
/// together or not at all, and a file with one is kept and refused), and `angle` to stop a ring
/// short of a turn. Each is written only when it is not what an older
/// document meant, so a pattern using none of them writes 3.10's bytes exactly. Additive for 2.2's
/// reason: a 3.10 reader meets `symmetric` or `angle` in the field list it holds for `"pattern"`,
/// does not recognise it, and preserves the node unevaluated rather than drawing a full ring where
/// the file describes an arc. A new node kind, `skewed_box`, went in the same day and needs no
/// number of its own — a kind a reader does not know is already kept and refused (2.1).
///
/// 3.12 gave a sweep a **section law**: how its section tapers (`taper_scale` or
/// `taper_draft`, never both), how far it turns (`twist`), how the two are spread along the
/// path (`law`, one of the three a ramp has), and the stretch of path it runs over (`extent`,
/// two percentages) -- the sweep v2 spec §6. Each is written only when it is not the default,
/// so a sweep that has not asked writes the bytes it wrote before, and its shader is the call
/// it always was. Additive for 2.2's reason: an older reader meets `twist` in the field list
/// it holds for `"sweep"`, does not recognise it, and preserves the node unevaluated rather
/// than drawing a prism where a taper was meant.
///
/// It was written as 3.11 and renumbered here: the pattern options of 3.11 above landed on
/// master the same day, and two changes cannot share a minor.
///
/// 3.13 let a draft say how it cuts the section's **corners**: `corners` on an extrude and
/// on a sweep's law, `"sharp"` where the two walls are to stay planes and meet at an edge
/// rather than rounding by the offset's own amount (`fieldform_scene::Corners`, the owner's
/// ruling of 2026-10-03). Written only when sharp, so every drafted solid saved before the
/// choice existed writes the bytes it wrote. Additive for 2.2's reason: an older reader meets
/// `corners` in the field list it holds for `"extrude"`, does not recognise it, and preserves
/// the node rather than drawing rounded corners where mitred ones were meant -- which is the
/// one failure here that would be invisible, both being perfectly ordinary shapes.
///
/// It was written as 3.12 and renumbered here, for the reason the entry above gives.
///
/// 3.14 added a node kind, `"loft"`: closed sections interpolated along a centerline
/// (the loft spec §7). Its `sections` are a list of outline objects spelled exactly as an
/// extrude's profile is; `spine` is written only when a centerline is named, absent meaning one
/// derived from the sections; `smooth` only when it is not G0. A new kind rather than new fields
/// on an old one, so an older reader meets `"kind": "loft"`, does not know it, and preserves the
/// node byte for byte and refuses to draw it — D3's arrangement for every kind added since 2.0.
///
/// It was written as 3.13 and renumbered here, for the reason the entries above give.
///
/// 3.15 added `history/ownership.json` (`Document::ownership_nodes` and `ownership_curves`,
/// 2026-10-11, the block ownership spec §9): where every block sits in the list — inside the one
/// block that owns it, free, or a variable — stored where it had been read off each block's name
/// and how many blocks read it. The same bargain as 3.5 and every side entry since 3.1: an older
/// build opens the file and draws it **identically**, because where a row sits changes no geometry,
/// and carries the entry through byte-intact. `node-meta.json` and `declared-curves.json` are
/// written as they were, so that build also lays the list out as it always did, by its own rule —
/// a block named while inside another is lifted out there, a row difference and no geometry
/// difference. Since the curve row's V writes the ownership (refactor plan 2.19),
/// `declared-curves.json` is worked out from it on the way out: the curve variables that build's
/// rule would not find without the entry (`Document::curves_declared_for_older_builds`).
///
/// Two things set it apart from the side entries before it. It is written **in full**, every node
/// and every curve with free ones included, where they are left out when empty: an id it does not
/// name has to mean "the writer did not know this block", which is what a block an older build
/// added to a 3.15 file is. And the reader acts on that, placing such a block, and every block of a
/// file from before 3.15, by the rule that build laid its list out by
/// (`Document::legacy_ownership`) rather than as free — which is what keeps a file from before the
/// change opening with every row where it was.
///
/// It was specified as 3.7 and renumbered here: walls had taken 3.7, and 3.14 was the latest when
/// it was built.
///
/// 3.16 respells what that entry *holds* (the notebook spec §12, backlog item 112, 2026-10-16):
/// a nested block is written `"nested"` where 3.15 wrote `{"inside": "<id>"}`, because a block
/// nested in the notebook's model is drawn inside **every** block that reads it and so names no
/// one parent.
///
/// **This is the first entry whose bargain is not kept in both directions, and the asymmetry is
/// the whole of what to know about it.** Every side entry since 3.1 could be met by an older
/// build and carried through byte-intact, because an entry it does not understand is one it
/// ignores. Here the *values inside* a known entry changed, not a field beside them: a 3.15 build
/// reads `history/ownership.json` into a `deny_unknown_fields` struct with `?`, meets `"nested"`,
/// and refuses **the whole document** rather than one block. So a 3.16 file does not open in a
/// 3.15 build at all. Forwards is fine and is what matters for anyone's existing work: 3.16 reads
/// `{"inside": "<id>"}`, taking the id for its shape and discarding it, so every file a shipped
/// 3.15 build wrote opens with its rows where they were.
///
/// `declared-curves.json` keeps its job unchanged. A curve two blocks read is a shared instance
/// now and stays `Nested`, but the migration an older build applies
/// (`Document::legacy_ownership`) still answers `Variable` for one — §15 promises an old file
/// draws what it drew, and the old list gave such a curve a row of its own — so that entry's
/// `len() < 2` filter still names the same curves.
///
/// 3.17 adds a value, not a field: a fillet's `"continuity"` may be `"chamfer"` (backlog item 66,
/// the round chamfer spec §2), the same form at exponent one. A blend or a pattern carrying it is
/// kept byte for byte and refused by a build that has not heard of it, the vocabulary's own
/// arrangement, so the bargain holds in both directions again: a 3.17 file opens in a 3.16 build
/// with only its chamfered joins unread, and every 3.16 file is a 3.17 file.
///
/// And it adds two fields to the profile solids, `rims` and `rims_continuity` on an extrude, a
/// sweep and a loft (the round chamfer spec §4): how far back the rims are cut where the side
/// meets each end, and at which shape, written flat as a blend's fillet is and only when the rims
/// are not hard. A 3.16 build meets an unknown field and keeps the node rather than drawing it
/// with a hard rim it does not have, so the bargain is the same one in the same direction.
///
/// 3.18 adds `rims_at` beside them: which ends the rims round, `"start"` or `"end"`, written only
/// when not both -- which is what every rimmed solid of 3.17 means, so every 3.17 file is a 3.18
/// file. A 3.17 build meets the unknown field and keeps the node rather than rounding an end it
/// was told to leave sharp.
///
/// 3.19 adds `edge` and `edge_continuity` to a cuboid and a cylinder (the round chamfer spec
/// §3): every edge rounded or chamfered alike, written flat and only when not hard. A 3.18 build
/// keeps such a node rather than drawing it with the sharp edges it does not have.
///
/// 3.20 adds the same two fields to a cone (the round chamfer spec §3.2): its circular edges,
/// and its apex where a radius is nought, cut back alike. The same bargain with a 3.19 build.
///
/// 3.21 adds `rims`, `rims_continuity` and `rims_at` to a revolve (the round chamfer spec
/// §4.3): a partial revolve's two flat ends rounded or chamfered where the turned side meets
/// them, written as an extrude's are and only when not hard. A 3.20 build keeps such a node.
///
/// 3.22 adds a chamfer's second leg (the round chamfer spec §9.2): `second` on a blend and
/// `rims_second` on an extrude, a sweep, a loft and a revolve, how far the bevel reaches along
/// the second face where that differs from the first, written only when it does. A 3.21 build
/// keeps such a node rather than drawing the bevel with equal legs it was not given.
///
/// **3.23 adds the `scale` node** (item 69): a body stretched by a factor along each of a frame's
/// three axes, `factors` and `frame` with its `input`. A 3.22 build keeps the node rather than
/// drawing the body unstretched.
///
/// **3.24 adds the `coil` and `thread` nodes** (item 67): a wire of round or square section wound
/// about a frame's axis, and the metric basic profile carried helically and cut to a length. A
/// 3.23 build keeps either rather than drawing nothing where a spring or a screw was.
///
/// **3.25 adds the `hole` node** (item 68): a drilled hole as a cutter, simple, counterbored,
/// countersunk or tapped, blind or through, flat or drill-pointed. A 3.24 build keeps it rather
/// than leaving the body it was cut from whole.
///
/// `history/graph-layout.json` (the notebook graph view spec, 2026-10-30) holds which view the blocks
/// panel shows and where nodes were dragged in the graph. Written only once somebody has used the
/// graph, and read as absent otherwise, so it did not move the minor: an older build carries the
/// entry through untouched, and a node's position changes no shape.
///
/// 3.26 lets an axis on a surface (`history/surface-axes.json`) name a parameter for its `u`, `v`,
/// `length` or a seed's number, written `{"named": …}` where a literal is still the bare number
/// it always was. A file that names none is byte-for-byte a 3.25 one; one that does is refused by
/// a 3.25 build rather than read as nought.
///
/// **3.27 lets a blend take a list** (the owner, 2026-10-28), as a boolean does: a rounded
/// subtract of a body and five holes is one block. Its first two operands are written as `a` and
/// `b` as they always were, and a third and on in `more`, written only where there is one -- so a
/// blend of two is byte-for-byte a 3.26 one, and a 3.26 build keeps a longer one as a block it
/// cannot read rather than drawing its first two with the rest dropped.
///
/// 3.28 adds `history/surface-points.json` (`Document::surface_points`, 2026-10-30): which point
/// blocks stand on a body's surface, and how each one's position is derived. Additive as 3.9's
/// surface axes were: the block is an ordinary point with its position stored, so a 3.27 build
/// shows it where it last stood and carries the entry through. Left out when there are none.
///
/// 3.29 adds `history/sketches.json` (`Document::sketches`, 2026-10-31): which curves lie on a
/// plane block and follow it, with their points across that plane. Additive in the same way: the
/// curve stores its points as any curve does, so a 3.28 build draws the sketch where it last lay
/// and carries the entry through. Left out when there are none.
///
/// **3.30 adds the `infill` node** (item 129): a body with a skin of `wall` and its inside filled
/// from a second slot, `fill`, with `join` where it is rounded. A 3.29 build keeps the node rather
/// than drawing the body solid.
///
/// 3.31 adds `outputs/images.json` (`Document::images`, 2026-11-02): the Save Image blocks, each
/// the request a picture of the viewport is made from and where the file goes (item 117).
/// Additive as the other two output entries are, and left out when there are none; a 3.30 build
/// carries the entry through untouched and draws nothing differently, since the blocks are not
/// geometry.
///
/// 3.32 adds the `expression` node (item 40): a field written as arithmetic over the point,
/// held as its text with a region, a divisor and a claim. Its text is parsed back under the
/// document's parameter names on read, after the parts are read, and a name it cannot find
/// refuses the file by node. A 3.31 build keeps the node rather than drawing nothing.
///
/// 3.33 adds `view/sections.json` (`Document::sections`, 2026-11-07): the section cuts, which were
/// application state until the owner asked for them to be blocks that are saved and undone. Each is
/// a plane placed as a plane block is, an origin and a turn. Additive and left out when there are
/// none; a 3.32 build carries the entry through and shows the part uncut.
///
/// 3.34 adds `history/combs.json` (`Document::combs`, 2026-11-08): curvature combs, readings of a
/// curve drawn along it. A comb changes no shape, so a 3.33 build draws every curve exactly as
/// saved and carries the entry through. Left out when there are none.
///
/// 3.35 adds a cage's creased edges: `creases`, a list of `{ "edge": [a, b] }`, beside its
/// positions and faces, and left out when there are none, so an uncreased cage is written exactly
/// as before. A 3.34 build refuses a creased cage rather than drawing it smooth: the cage's shape
/// denies fields it does not know, which is the refusal, since a higher minor loads by design.
///
/// 3.36 adds the `oloid` node: the convex hull of two equal circles in perpendicular planes, by
/// a centre, a radius, the spread between the circles' centres in radii, and a turn. A 3.35
/// build keeps the node rather than drawing nothing.
///
/// 3.37 adds `history/reads.json` (`Document::reads`, 2026-11-22): surface reads, which paint one
/// body with isophotes, highlight lines or a curvature colour map, or tint it with a draft read --
/// which until then was a view setting, never saved. A read changes no shape, so a 3.36 build
/// draws every body lit as saved and carries the entry through. Left out when there are none.
/// The same minor lets a curvature comb read the outline a section cuts from a body: `section`, a
/// section and a body, in place of `curve`, which is then left out. A curve comb is written as
/// before; a 3.36 build refuses one on a section by its unknown field, as 3.34 refuses a crease.
///
/// 3.38 lets a section cut show the field across its plane (2026-11-28): `field`, true, on a cut
/// in `view/sections.json`, and left out while it is off, so a section that cuts solid is
/// written exactly as before. A 3.37 build refuses a document holding one that shows the field,
/// by the unknown field, as 3.34 refuses a crease: a cut's shape denies what it does not know.
///
/// 3.39 adds `history/notebook.json` (`Document::notebook`, 2026-11-27, backlog item 112 phase B):
/// the notebook's sections, which heading each top-level row of the block list is drawn under. A
/// section changes no shape and is never a node, so a 3.38 build draws every body as saved, shows one
/// list, and carries the entry through. Left out while the notebook is the one section every
/// document starts with, so a file nobody sectioned is written exactly as before.
/// The same minor carries the model's inputs and output in that entry (phase D), and (phase C) a
/// block variable whose contents were removed as a node of kind `empty`, with the type it still
/// takes in the entry's `declared`. A 3.38 build keeps an empty node as one from a newer build and
/// draws what does not read it. (Written as 3.38 on its branch; the section cut's field took that
/// minor on master first.)
///
/// 3.40 adds `history/lighting.json` (`Document::lighting`, 2026-11-28, backlog item 164): the
/// light-and-shadow block, the document's own lights -- the view's three studio lights as the block
/// found them, and lights fixed in the world -- and the plane the latter's shadows fall on. It
/// changes no shape, so a 3.39 build draws every body as saved, lit by the view's own lights, and
/// carries the entry through. Left out while there is no block. (Written as 3.39 on its branch;
/// the notebook took that minor when it reached master.)
///
/// 3.41 lets a place, a turn and a frame stand partway along a curve (2026-11-29, backlog item 85):
/// a place or a turn `{ "on_curve": <curve>, "at": <number> }`, a frame `{ "on_curve": { "curve":
/// <curve>, "at": <number> } }`, `at` 0 to 1 by arc length. Every other place, turn and frame is
/// written exactly as before. A 3.40 build refuses a document holding one by its unknown shape,
/// which is the intended refusal: it cannot say where the plane stands.
///
/// 3.42 lets an Expression block's divisor be measured (2026-12-12, backlog item 195): the
/// field holds the word `"measured"` where it held a number or a parameter, which every block
/// written before still holds and still reads as. A 3.41 build refuses a document holding the
/// word by its unknown shape, which is the refusal wanted: read as any number, the field would
/// be a different shape from the one saved.
///
/// 3.43 adds `history/airfoils.json` (`Document::airfoils`, 2026-12-28, backlog item 232): wing
/// profiles kept live, each the numbers it is drawn from and the three curves it draws. Additive
/// in the way a sketch is: the curves store their points as any curve does, so a 3.42 build draws
/// the same profile and carries the entry through. A curve it lets somebody edit is found by the
/// check on open here, which marks the airfoil broken and moves nothing. Left out when there are
/// none.
pub(crate) const FORMAT_MINOR: u32 = 43;

/// Why a `.fform` container or the document in it could not be read or written.
#[derive(thiserror::Error, Debug)]
pub enum FormatError {
    /// The file itself could not be read or written.
    #[error("failed to read or write the archive: {0}")]
    Io(#[from] std::io::Error),
    /// The bytes are not a zip archive, or an entry in it is damaged.
    #[error("the file is not a valid zip container: {0}")]
    Zip(#[from] zip::result::ZipError),
    /// A zip with no manifest: not a fieldform file at all.
    #[error("the archive has no {MANIFEST_PATH}, so it is not a fieldform document")]
    MissingManifest,
    /// A container with a manifest and no document entry.
    #[error(
        "the archive has no {}, so it is a container but not a document",
        crate::document::DOCUMENT_PATH
    )]
    MissingDocument,
    /// An entry, named by its path, under a directory this build lays out and does not
    /// recognise -- which is a file from a newer build, not one to load in part.
    #[error(
        "entry {0:?} is not something this build knows how to read, and it sits where this \
         build owns the layout — the file was written by a newer fieldform"
    )]
    UnexpectedEntry(String),
    /// An entry that would not parse as, or serialise to, the JSON its path calls for.
    #[error("{path} is not valid JSON: {source}")]
    Json {
        /// The entry's path inside the archive.
        path: String,
        /// What the JSON library said.
        #[source]
        source: serde_json::Error,
    },
    /// The manifest names a major format revision this build does not read.
    #[error(
        "the file is format {found_major}.{found_minor}, and this build reads up to \
         {FORMAT_MAJOR} — it was written by a newer fieldform and cannot be read safely"
    )]
    UnsupportedVersion {
        /// The major revision the manifest names.
        found_major: u32,
        /// The minor revision beside it, reported but not the cause.
        found_minor: u32,
    },
    /// An entry whose path is absolute or climbs out with `..`, refused before anything is
    /// read from it.
    #[error("entry path {0:?} is not permitted: it escapes the archive root")]
    UnsafePath(String),
    /// A parameter the file describes cannot be what it says: an expression naming a
    /// parameter the file does not have, two parameters sharing the name one of them uses, or
    /// a loop of parameters reading one another. Refused and reported (D3), never opened with
    /// a number substituted.
    #[error("parameter {name:?}: {reason}")]
    Parameter {
        /// The parameter's name as the file gives it; for a loop, the first in the loop.
        name: String,
        /// What is wrong with it, in a sentence.
        reason: String,
    },
    /// An Expression block's text that does not parse under the document's parameters -- a
    /// name it reads is not there. Refused by node rather than drawn as nothing (D3).
    #[error("the written field {node}: {reason}")]
    Expression {
        /// The block's name, or its id where it has none.
        node: String,
        /// The parser's account of what it could not read.
        reason: String,
    },
}

/// What the container is, independent of what it holds.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct Manifest {
    /// Incompatible revision. A reader that does not know this number refuses the file.
    pub format_major: u32,
    /// Additive revision. A reader may load a higher minor and preserve what it cannot read.
    pub format_minor: u32,
    /// What wrote the file, for diagnosing a bad file in the wild. Advisory only — nothing
    /// branches on it, because behaviour keyed to a producer string is how formats rot.
    pub producer: String,
    /// The unit the document was authored in. Presentation only: geometry is always stored in
    /// millimetres (see [`fieldform_scene::Unit`]).
    pub unit: fieldform_scene::Unit,
}

impl Default for Manifest {
    fn default() -> Self {
        Self {
            format_major: FORMAT_MAJOR,
            format_minor: FORMAT_MINOR,
            producer: format!("fieldform {}", env!("CARGO_PKG_VERSION")),
            unit: fieldform_scene::Unit::Millimetre,
        }
    }
}

/// What a cage was imported from, and whether it can still be written back.
///
/// Stored beside the source bytes as `sources/<name>.provenance.json`. The fingerprint is the
/// point: it answers "is this cage still index-compatible with the file it came from?" without
/// re-reading or re-parsing that file, so a write-back can be offered when it is honest and
/// refused when it is not.
///
/// Nothing writes `sources/` outside the tests until the application keeps what it imports
/// (see `Archive::put_source`), so nothing reads a record back either. This, `ImportedAs` and
/// `TopologyFingerprint` are the record's layout, held by the tests that write and read one,
/// and only the tests compile them (decision 1.4). They become public again with their first
/// caller.
#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct SourceProvenance {
    /// The `sources/` entry this describes.
    pub source_path: String,
    /// What the file was called when it was imported. Advisory, for showing the user.
    pub original_name: String,
    /// The unit the file's coordinates were read as. An OBJ declares none; an IGES declares
    /// its own, and this records what was actually used.
    pub unit: fieldform_scene::Unit,
    /// What the import produced, and therefore what the source is still good for.
    pub imported_as: ImportedAs,
}

/// What an import turned a source file into.
///
/// The variants differ in what keeping the source buys, which is why this is an enum rather
/// than a bag of optional fields — the two cases have genuinely different payoffs and neither
/// should be described in the other's terms.
///
/// Test-only for the same reason as `SourceProvenance`.
#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
enum ImportedAs {
    /// A cage, below the line and edited destructively.
    ///
    /// Worth keeping the source because vertex *i* means the same thing in both while the
    /// topology holds, so edits can be written back into the original file.
    Cage {
        /// Connectivity at import: vertex count, then each face's vertex indices.
        ///
        /// Positions are deliberately excluded — moving a vertex is exactly the edit that must
        /// *not* invalidate the correspondence.
        topology: TopologyFingerprint,
    },
    /// Curves, above the line and parametric. IGES arrives this way.
    ///
    /// There is no index correspondence to write back through: an IGES entity becomes a
    /// [`Curve`](fieldform_scene::Curve) by conversion, not by renaming. The payoff is the
    /// other one, and it is larger.
    ///
    /// IGES import is **partial by design** — surfaces, solids and annotations are not
    /// converted, and `import_iges` reports what it skipped precisely so a run that dropped
    /// the interesting half of a file cannot look like a clean one. Those entities are not
    /// recoverable from the curves that did come through. They are recoverable from the source,
    /// so a later build that understands more of the format can re-import and pick them up.
    ///
    /// That is the sharpest argument for `sources/` in the whole design: **the document gets
    /// better when the software does**, instead of being permanently limited to what the
    /// importer understood on the day it was first opened.
    Curves {
        count: usize,
        /// Entity kinds present in the source that this build could not convert, by name and
        /// count — what a future re-import would stand to recover.
        unconverted: BTreeMap<String, usize>,
    },
    /// Compressed, and not interpreted by this build at all.
    ///
    /// A file imported by a plugin the core knows nothing about lands here, and rides along
    /// under the same rule as everything else it does not understand.
    Opaque,
}

/// A cage's connectivity, independent of where its vertices are.
///
/// Test-only for the same reason as `SourceProvenance`.
#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct TopologyFingerprint {
    pub vertex_count: usize,
    /// Face-vertex indices, in file order. Compressed in full rather than hashed: it is small, it
    /// makes a mismatch inspectable in the file rather than merely reported, and an open
    /// format should not require the reader to know which hash was used.
    pub faces: Vec<Vec<u32>>,
}

#[cfg(test)]
impl TopologyFingerprint {
    /// Takes a cage's connectivity, ignoring where its vertices are.
    fn of(cage: &fieldform_cage::Cage) -> Self {
        Self {
            vertex_count: cage.vertex_ids().count(),
            faces: cage
                .face_ids()
                .map(|f| cage.face_vertices(f).iter().map(|v| v.index() as u32).collect())
                .collect(),
        }
    }

    /// Whether a cage with this connectivity can still be projected onto that one.
    fn matches(&self, other: &TopologyFingerprint) -> bool {
        self == other
    }
}

/// A `.fform` file, as a set of named byte entries.
///
/// Deliberately untyped. Higher layers ask for the entries they understand and write the ones
/// they own; everything else is carried along untouched. That is the whole preservation
/// mechanism, and keeping it at this level means no future part of the system can accidentally
/// opt out of it.
///
/// Entries are held in a [`BTreeMap`], so a given set of entries always writes in the same
/// order. Reproducible output is a requirement for certified releases (D7) and costs nothing
/// to get here rather than retrofit.
#[derive(Debug, Clone, Default)]
pub struct Archive {
    entries: BTreeMap<String, Vec<u8>>,
}

/// Entries as they were last compressed, kept from one write of an archive to the next.
///
/// **Saving a document compressed every entry again every time, and nearly all of that was
/// meshes that had not changed since they were imported.** An imported mesh is written as text,
/// a hundred megabytes of it for a million triangles, and compressing that is a second and a
/// half -- at every save, and at every recovery copy, which the application writes from its own
/// interface thread as often as once a minute while a document is being worked on. So a
/// document holding a large import stopped answering for that long, that often
/// (`fieldform-field/examples/kernel_audit.rs`, `io`).
///
/// An entry that is large enough to matter is compressed once, as an archive of itself, and
/// that is what is copied into each file written until its bytes change. Whether they have
/// changed is asked of the bytes and not of whoever made them -- a length and a hash -- so
/// nothing that builds an archive has to know this exists or say what it touched, and a caller
/// that does not use it loses nothing.
///
/// **The file is the same file to the byte**, which the tests hold: an entry copied in is what
/// compressing it in place would have written. What it costs is the compressed size held in
/// memory, about nine megabytes for a million triangles, and for no longer than the entry goes
/// on being written.
#[derive(Default)]
pub struct Compressed {
    held: std::collections::HashMap<String, Held>,
    /// How many archives have been written with this.
    writes: u64,
    /// How many entries have been compressed for it.
    made: u64,
}

/// One entry as it was compressed.
struct Held {
    /// What its bytes were, as far as telling them from others goes.
    length: usize,
    hash: u64,
    /// An archive of the one entry.
    zipped: Vec<u8>,
    /// The last write that asked for it.
    used: u64,
}

impl Compressed {
    /// Smaller than this, an entry is compressed as it always was: it takes less than asking
    /// whether it has changed.
    const WORTH_KEEPING: usize = 64 * 1024;
    /// How many writes an entry may go unasked for before it is let go. More than one, because
    /// a document is written two ways turn about -- its own file, and the recovery copy that
    /// has only what the application itself wrote -- and an entry in one and not the other has
    /// not left the document.
    const UNUSED_FOR: u64 = 4;

    /// How many entries have been compressed for this so far: one for each that was new or had
    /// changed, at each write.
    pub fn made(&self) -> u64 {
        self.made
    }

    /// The same for the same bytes, in this process and the next; sixty-four bits, with the
    /// length beside it, against the one mistake there is to make: taking a changed entry for
    /// the one it was.
    fn hash_of(bytes: &[u8]) -> u64 {
        use std::hash::Hasher;
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        hasher.write(bytes);
        hasher.finish()
    }
}

impl Archive {
    /// A new archive containing just a manifest.
    pub(crate) fn new(manifest: &Manifest) -> Self {
        let mut archive = Self::default();
        archive.put_json(MANIFEST_PATH, manifest).expect("a Manifest always serializes");
        archive
    }

    /// Reads an archive, interpreting nothing but the manifest.
    ///
    /// The version check happens here and only here: a file this build cannot read correctly
    /// is refused up front, rather than being partially understood and then written back with
    /// the parts it misread replaced by its own guesses.
    pub(crate) fn read(path: &Path) -> Result<Self, FormatError> {
        let file = std::fs::File::open(path)?;
        Self::read_from(std::io::BufReader::new(file))
    }

    /// Reads from any seekable stream, for callers holding a document in memory.
    pub fn read_from<R: Read + Seek>(reader: R) -> Result<Self, FormatError> {
        let mut zip = zip::ZipArchive::new(reader)?;
        let mut entries = BTreeMap::new();

        for i in 0..zip.len() {
            let mut entry = zip.by_index(i)?;
            if entry.is_dir() {
                continue;
            }
            // A name is decoded when it is asked for, and one that will not decode is the
            // archive's fault and is refused as such: a guessed name is a key nothing else in
            // the container would be looking for.
            let name = entry.name()?.into_owned();
            // `enclosed_name` rejects absolute paths and `..` traversal. A malicious archive
            // must not be able to name an entry that escapes the container, because this map
            // is what a later write walks.
            if entry.enclosed_name().is_none() {
                return Err(FormatError::UnsafePath(name));
            }
            let mut bytes = Vec::with_capacity(entry.size() as usize);
            entry.read_to_end(&mut bytes)?;
            entries.insert(name, bytes);
        }

        let archive = Self { entries };
        let manifest = archive.manifest()?;
        // Newer is refused; older is read. The two are not symmetric: a file from the future
        // may mean things this build would misread, while a file from the past means only what
        // it meant then, and this build knows what that was. Refusing those would make every
        // format change destroy the documents that came before it, which is a worse promise
        // than any version policy is worth.
        if manifest.format_major > FORMAT_MAJOR {
            return Err(FormatError::UnsupportedVersion {
                found_major: manifest.format_major,
                found_minor: manifest.format_minor,
            });
        }
        Ok(archive)
    }

    /// Writes the archive, entries and all.
    ///
    /// Every entry present is written, whether or not this build knows what it means. There is
    /// no filtering step, by construction rather than by discipline.
    ///
    /// Written beside the target and renamed over it, never into it. A save that fails
    /// halfway — disk full, process killed, a network share that dropped — would otherwise
    /// leave a truncated zip where the user's work used to be, and the previous version is
    /// already gone by then. The rename is atomic on every platform this runs on, so the file
    /// at `path` is either the old document or the new one.
    pub fn write(&self, path: &Path) -> Result<(), FormatError> {
        let mut temporary = path.as_os_str().to_os_string();
        temporary.push(".saving");
        let temporary = std::path::PathBuf::from(temporary);

        let result = (|| {
            let file = std::fs::File::create(&temporary)?;
            self.write_to(std::io::BufWriter::new(file))?;
            std::fs::rename(&temporary, path).map_err(FormatError::from)
        })();
        if result.is_err() {
            // Nothing useful to do if this fails too, and the original is still intact —
            // which is the outcome that matters.
            let _ = std::fs::remove_file(&temporary);
        }
        result
    }

    /// Writes to any seekable sink.
    pub fn write_to<W: Write + Seek>(&self, writer: W) -> Result<(), FormatError> {
        let mut zip = zip::ZipWriter::new(writer);
        let options = Self::as_written();
        for (name, bytes) in &self.entries {
            zip.start_file(name, options)?;
            zip.write_all(bytes)?;
        }
        zip.finish()?;
        Ok(())
    }

    /// How every entry is written.
    fn as_written() -> zip::write::SimpleFileOptions {
        // The host an entry says it was made on is written as one value everywhere. Left to the
        // writer it is the machine's own, so a document saved on two platforms would be two
        // files; this is the value every archive written so far carries.
        zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Deflated)
            .system(zip::System::Unix)
    }

    /// [`Self::write`], compressing only what has changed since `kept` last saw it.
    ///
    /// The file is the file [`Self::write`] writes, to the byte; see [`Compressed`] for what is saved
    /// and why it is worth a second way in.
    pub fn write_keeping(&self, path: &Path, kept: &mut Compressed) -> Result<(), FormatError> {
        let mut temporary = path.as_os_str().to_os_string();
        temporary.push(".saving");
        let temporary = std::path::PathBuf::from(temporary);

        let result = (|| {
            let file = std::fs::File::create(&temporary)?;
            self.write_to_keeping(std::io::BufWriter::new(file), kept)?;
            std::fs::rename(&temporary, path).map_err(FormatError::from)
        })();
        if result.is_err() {
            let _ = std::fs::remove_file(&temporary);
        }
        result
    }

    /// [`Self::write_to`], compressing only what has changed since `kept` last saw it.
    pub fn write_to_keeping<W: Write + Seek>(
        &self,
        writer: W,
        kept: &mut Compressed,
    ) -> Result<(), FormatError> {
        let mut zip = zip::ZipWriter::new(writer);
        let options = Self::as_written();
        kept.writes += 1;
        for (name, bytes) in &self.entries {
            if bytes.len() < Compressed::WORTH_KEEPING {
                zip.start_file(name, options)?;
                zip.write_all(bytes)?;
                continue;
            }
            let hash = Compressed::hash_of(bytes);
            let known = kept
                .held
                .get(name)
                .is_some_and(|held| held.length == bytes.len() && held.hash == hash);
            if !known {
                // Compressed as an archive of the one entry, written exactly as it would be
                // written here: what is copied out of it below is then the bytes this archive
                // would have had from compressing the entry in place.
                let mut alone = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
                alone.start_file(name, options)?;
                alone.write_all(bytes)?;
                let zipped = alone.finish()?.into_inner();
                kept.made += 1;
                kept.held
                    .insert(name.clone(), Held { length: bytes.len(), hash, zipped, used: 0 });
            }
            let held = kept.held.get_mut(name).expect("found there, or just put there");
            held.used = kept.writes;
            let mut alone = zip::ZipArchive::new(std::io::Cursor::new(&held.zipped[..]))?;
            zip.raw_copy_file(alone.by_index_raw(0)?)?;
        }
        zip.finish()?;
        let writes = kept.writes;
        kept.held.retain(|_, held| writes - held.used < Compressed::UNUSED_FOR);
        Ok(())
    }

    /// The manifest, which every valid archive has.
    pub(crate) fn manifest(&self) -> Result<Manifest, FormatError> {
        self.get_json(MANIFEST_PATH)?.ok_or(FormatError::MissingManifest)
    }

    /// The raw bytes of an entry.
    pub(crate) fn get(&self, path: &str) -> Option<&[u8]> {
        self.entries.get(path).map(|v| v.as_slice())
    }

    /// Replaces or adds an entry.
    pub(crate) fn put(&mut self, path: impl Into<String>, bytes: Vec<u8>) {
        self.entries.insert(path.into(), bytes);
    }

    /// Removes an entry, returning its bytes.
    pub(crate) fn remove(&mut self, path: &str) -> Option<Vec<u8>> {
        self.entries.remove(path)
    }

    /// Deserializes an entry as JSON, or `None` if it is absent.
    pub(crate) fn get_json<T: for<'de> Deserialize<'de>>(
        &self,
        path: &str,
    ) -> Result<Option<T>, FormatError> {
        let Some(bytes) = self.get(path) else {
            return Ok(None);
        };
        serde_json::from_slice(bytes)
            .map(Some)
            .map_err(|source| FormatError::Json { path: path.to_string(), source })
    }

    /// Serializes a value into an entry as pretty-printed JSON.
    ///
    /// Pretty rather than compact on purpose. These files are meant to be opened and read, and
    /// a graph diff is only reviewable — the argument for versioning a document semantically —
    /// if the serialized form breaks across lines.
    pub(crate) fn put_json<T: Serialize>(
        &mut self,
        path: impl Into<String>,
        value: &T,
    ) -> Result<(), FormatError> {
        let path = path.into();
        let bytes = serde_json::to_vec_pretty(value)
            .map_err(|source| FormatError::Json { path: path.clone(), source })?;
        self.put(path, bytes);
        Ok(())
    }

    /// Every entry path, in sorted order.
    pub(crate) fn paths(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(|s| s.as_str())
    }

    /// Paths under a prefix — `sources/`, `ext/`, `cages/`.
    pub(crate) fn paths_under<'a>(&'a self, prefix: &'a str) -> impl Iterator<Item = &'a str> {
        self.paths().filter(move |p| p.starts_with(prefix))
    }

    /// Stores an imported file exactly as it arrived, under `sources/`.
    ///
    /// Only the tests store a source until the application writes `sources/` on import, which
    /// the cad import block spec §6 still lists as open, so only the tests compile it.
    /// `pub(crate)` because the document's tests store one too, and they are not a child of
    /// this module.
    #[cfg(test)]
    pub(crate) fn put_source(&mut self, name: &str, bytes: Vec<u8>) {
        self.put(format!("{SOURCES_PREFIX}{name}"), bytes);
    }

    /// Where a source's provenance sidecar lives, given the source's name.
    ///
    /// Test-only with `put_import`, the one writer that names it.
    #[cfg(test)]
    fn provenance_path(name: &str) -> String {
        format!("{SOURCES_PREFIX}{name}.provenance.json")
    }

    /// Stores an import: the file exactly as it arrived, and the record of what was made of it.
    ///
    /// One call rather than two, because the source and its provenance are only useful
    /// together — bytes with no record of how they were read cannot be re-imported
    /// consistently, and a record pointing at bytes that were not kept is worse than neither.
    /// Making the correct thing the single obvious call is what stops them drifting apart.
    ///
    /// Test-only for the same reason as `put_source`. When the application does keep what it
    /// imports, this is the call it should make, and it becomes public again then.
    #[cfg(test)]
    fn put_import(
        &mut self,
        name: &str,
        bytes: Vec<u8>,
        imported_as: ImportedAs,
        unit: fieldform_scene::Unit,
    ) -> Result<(), FormatError> {
        let source_path = format!("{SOURCES_PREFIX}{name}");
        let provenance = SourceProvenance {
            source_path: source_path.clone(),
            original_name: name.to_string(),
            unit,
            imported_as,
        };
        self.put(source_path, bytes);
        self.put_json(Self::provenance_path(name), &provenance)
    }

    /// Every import in the archive, paired with its bytes.
    ///
    /// Skips sidecars whose source is missing and sources with no sidecar: both are archives
    /// written by something else, and neither is this build's to repair. They stay in the file
    /// regardless — being unreadable here is not grounds for dropping anything.
    ///
    /// Test-only for the same reason as `put_source`: only the tests store an import, so only
    /// they read one back.
    #[cfg(test)]
    fn imports(&self) -> impl Iterator<Item = (SourceProvenance, &[u8])> {
        self.paths_under(SOURCES_PREFIX)
            .filter(|p| p.ends_with(".provenance.json"))
            .filter_map(move |p| {
                let provenance: SourceProvenance = self.get_json(p).ok().flatten()?;
                let bytes = self.get(&provenance.source_path)?;
                Some((provenance, bytes))
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn round_trip(archive: &Archive) -> Archive {
        let mut buf = Vec::new();
        archive.write_to(Cursor::new(&mut buf)).expect("writes");
        Archive::read_from(Cursor::new(buf)).expect("reads back")
    }

    /// The property the marketplace rests on, stated as directly as it can be.
    ///
    /// A build that has never heard of `acme.lattice` opens the file, changes something it
    /// does own, saves, and Acme's bytes are the bytes Acme wrote. If this ever fails, one
    /// person on a team without one plugin destroys everyone else's work by opening a
    /// document.
    #[test]
    fn data_from_an_unknown_extension_survives_a_round_trip_byte_for_byte() {
        // Deliberately not valid JSON, and deliberately containing a NUL: the core must not be
        // parsing, re-encoding or even assuming text.
        let plugin_bytes: Vec<u8> = vec![0x00, 0xFF, 0x10, b'{', b'n', b'o', 0x80, 0x7F];

        let path = format!("{EXTENSIONS_PREFIX}acme.lattice.3/state.bin");
        let mut archive = Archive::new(&Manifest::default());
        archive.put(path.as_str(), plugin_bytes.clone());

        let mut reopened = round_trip(&archive);
        // The user edits something this build *does* understand, then saves.
        reopened.put_json("document.json", &serde_json::json!({ "parts": [] })).unwrap();
        let saved = round_trip(&reopened);

        assert_eq!(
            saved.get(&path),
            Some(plugin_bytes.as_slice()),
            "an unknown extension's bytes must come back exactly"
        );
    }

    /// Preservation must not be a property of the `ext/` prefix specifically. Anything the
    /// core does not recognise is carried, wherever it sits — the rule is "do not interpret",
    /// not "interpret a known list of places".
    #[test]
    fn unrecognised_entries_anywhere_are_carried_untouched() {
        let mut archive = Archive::new(&Manifest::default());
        archive.put("who/knows/what.dat", vec![1, 2, 3]);
        archive.put("cages/from-a-newer-build.json", b"{\"shape\":\"unknown\"}".to_vec());

        let saved = round_trip(&round_trip(&archive));
        assert_eq!(saved.get("who/knows/what.dat"), Some([1u8, 2, 3].as_slice()));
        assert_eq!(
            saved.get("cages/from-a-newer-build.json"),
            Some(b"{\"shape\":\"unknown\"}".as_slice())
        );
    }

    /// An imported file is kept as it arrived, including the parts import throws away.
    #[test]
    fn an_imported_obj_is_kept_exactly_as_it_arrived() {
        // Comments, groups and a material reference — none of which survive into a Cage.
        let obj = b"# exported by something else\nmtllib bracket.mtl\ng shell\nv 0 0 0\n";

        let mut archive = Archive::new(&Manifest::default());
        archive.put_source("bracket.obj", obj.to_vec());

        let saved = round_trip(&archive);
        assert_eq!(saved.get("sources/bracket.obj"), Some(obj.as_slice()));
        assert_eq!(saved.paths_under(SOURCES_PREFIX).count(), 1);
    }

    /// The distinction the whole write-back idea rests on: moving vertices must not break the
    /// correspondence with the source file, and changing connectivity must.
    ///
    /// If a position edit invalidated the fingerprint, write-back would be refused after the
    /// single most common edit there is, and preserving the source would buy nothing beyond
    /// provenance.
    #[test]
    fn moving_a_vertex_keeps_the_source_correspondence_and_retopology_breaks_it() {
        use fieldform_cage::Cage;
        use nalgebra::Vector3;

        let mut cage = Cage::cube();
        let at_import = TopologyFingerprint::of(&cage);

        for v in cage.vertex_ids().collect::<Vec<_>>() {
            let p = cage.vertex_position(v);
            cage.set_vertex_position(v, p + Vector3::new(0.3, -1.7, 12.0));
        }
        assert!(
            at_import.matches(&TopologyFingerprint::of(&cage)),
            "moving every vertex must leave the cage index-compatible with its source"
        );

        // Connectivity that is not the one imported: vertex i no longer means what the file
        // says it means, so anything the file indexes by vertex or face no longer lines up.
        let mut retopologised = at_import.clone();
        retopologised.faces[0].swap(0, 2);
        assert!(!at_import.matches(&retopologised));

        let mut extra_vertex = at_import.clone();
        extra_vertex.vertex_count += 1;
        assert!(!at_import.matches(&extra_vertex));
    }

    /// Provenance rides in the archive like everything else, so it survives a build that does
    /// not know what to do with it.
    #[test]
    fn an_import_round_trips_with_the_record_of_how_it_was_read() {
        let mut archive = Archive::new(&Manifest::default());
        archive
            .put_import(
                "bracket.obj",
                b"v 0 0 0\n".to_vec(),
                ImportedAs::Cage { topology: TopologyFingerprint::of(&fieldform_cage::Cage::cube()) },
                fieldform_scene::Unit::Millimetre,
            )
            .unwrap();

        let saved = round_trip(&archive);
        let (provenance, bytes) = saved.imports().next().expect("one import");
        assert_eq!(provenance.original_name, "bracket.obj");
        assert_eq!(bytes, b"v 0 0 0\n");
    }

    /// An IGES keeps its own bytes, and the record says what a re-import would be worth.
    ///
    /// IGES import is partial by design: curves convert, surfaces and solids do not. Those
    /// entities cannot be recovered from the curves that came through — only from the source.
    /// So the source is what lets a later build that understands more of the format pick up
    /// what this one skipped, and `unconverted` is the record of how much is waiting.
    #[test]
    fn an_iges_keeps_the_entities_this_build_could_not_convert() {
        // Fixed-column IGES cards, including a trailing section terminator — the kind of exact
        // formatting a re-encode would disturb and a byte-preserving store will not.
        let igs = b"                                                                        S      1\n\
                    1H,,1H;,4Hpart,                                                         G      1\n\
                    S      1G      1D      2P      1                                        T      1\n";

        let unconverted = BTreeMap::from([
            ("Rational B-Spline Surface".to_string(), 12usize),
            ("Trimmed Surface".to_string(), 4),
        ]);

        let mut archive = Archive::new(&Manifest::default());
        archive
            .put_import(
                "housing.igs",
                igs.to_vec(),
                ImportedAs::Curves { count: 37, unconverted: unconverted.clone() },
                fieldform_scene::Unit::Millimetre,
            )
            .unwrap();

        let saved = round_trip(&round_trip(&archive));
        let (provenance, bytes) = saved.imports().next().expect("the IGES import");

        assert_eq!(bytes, igs.as_slice(), "the IGES must survive column-exact");
        match provenance.imported_as {
            ImportedAs::Curves { count, unconverted: skipped } => {
                assert_eq!(count, 37);
                assert_eq!(skipped, unconverted, "what a re-import would recover");
            }
            other => panic!("expected Curves, got {other:?}"),
        }
    }

    /// A file this build cannot interpret at all is still kept, and still described. An
    /// importer that arrives as a plugin later is the case this covers.
    #[test]
    fn an_import_the_core_cannot_interpret_is_still_kept() {
        let mut archive = Archive::new(&Manifest::default());
        archive
            .put_import(
                "scan.e57",
                vec![0x00, 0xE5, 0x07, 0xFF],
                ImportedAs::Opaque,
                fieldform_scene::Unit::Metre,
            )
            .unwrap();

        let saved = round_trip(&archive);
        let (provenance, bytes) = saved.imports().next().expect("the opaque import");
        assert_eq!(bytes, [0x00, 0xE5, 0x07, 0xFF]);
        assert_eq!(provenance.imported_as, ImportedAs::Opaque);
        assert_eq!(provenance.unit, fieldform_scene::Unit::Metre);
    }

    /// Several imports of different kinds coexist without interfering.
    #[test]
    fn imports_of_different_kinds_coexist() {
        let mut archive = Archive::new(&Manifest::default());
        archive
            .put_import(
                "a.obj",
                b"v 1 2 3\n".to_vec(),
                ImportedAs::Cage { topology: TopologyFingerprint::of(&fieldform_cage::Cage::cube()) },
                fieldform_scene::Unit::Millimetre,
            )
            .unwrap();
        archive
            .put_import(
                "b.igs",
                b"S      1\n".to_vec(),
                ImportedAs::Curves { count: 2, unconverted: BTreeMap::new() },
                fieldform_scene::Unit::Inch,
            )
            .unwrap();

        let saved = round_trip(&archive);
        let names: Vec<String> =
            saved.imports().map(|(p, _)| p.original_name.clone()).collect();
        assert_eq!(names, vec!["a.obj".to_string(), "b.igs".to_string()]);
    }

    /// A file from a future incompatible revision is refused rather than half-understood.
    /// Reading it wrongly and then writing it back is the outcome worth preventing.
    #[test]
    fn a_newer_major_version_is_refused_rather_than_guessed_at() {
        let manifest = Manifest { format_major: FORMAT_MAJOR + 1, ..Manifest::default() };
        let mut archive = Archive::default();
        archive.put_json(MANIFEST_PATH, &manifest).unwrap();

        let mut buf = Vec::new();
        archive.write_to(Cursor::new(&mut buf)).unwrap();
        let err = Archive::read_from(Cursor::new(buf)).unwrap_err();
        assert!(matches!(err, FormatError::UnsupportedVersion { .. }), "got {err:?}");
    }

    /// An older major is a document this build knows how to read, and refusing it would mean
    /// every format change destroys what came before it.
    #[test]
    fn an_older_major_version_still_opens() {
        let manifest = Manifest { format_major: 1, format_minor: 1, ..Manifest::default() };
        let mut archive = Archive::default();
        archive.put_json(MANIFEST_PATH, &manifest).unwrap();

        let mut buf = Vec::new();
        archive.write_to(Cursor::new(&mut buf)).unwrap();
        let reopened = Archive::read_from(Cursor::new(buf)).expect("format 1 still opens");
        assert_eq!(reopened.manifest().unwrap().format_major, 1);
    }

    /// A higher minor is additive by definition, so it must load — and the thing the older
    /// reader does not understand must still be there afterwards.
    #[test]
    fn a_newer_minor_version_loads_and_keeps_what_it_does_not_understand() {
        let manifest = Manifest { format_minor: FORMAT_MINOR + 7, ..Manifest::default() };
        let mut archive = Archive::default();
        archive.put_json(MANIFEST_PATH, &manifest).unwrap();
        archive.put("something-added-later.json", b"{}".to_vec());

        let saved = round_trip(&round_trip(&archive));
        assert_eq!(saved.get("something-added-later.json"), Some(b"{}".as_slice()));
        assert_eq!(saved.manifest().unwrap().format_minor, FORMAT_MINOR + 7);
    }

    /// Not a fieldform document, and said so plainly rather than failing later on a missing key.
    #[test]
    fn an_archive_without_a_manifest_is_not_a_document() {
        let mut archive = Archive::default();
        archive.put("random.txt", b"hello".to_vec());
        let mut buf = Vec::new();
        archive.write_to(Cursor::new(&mut buf)).unwrap();

        assert!(matches!(
            Archive::read_from(Cursor::new(buf)).unwrap_err(),
            FormatError::MissingManifest
        ));
    }

    /// Certified releases need the same input to produce the same output (D7). Entry order is
    /// the part of that this layer controls, so it is fixed here rather than left to
    /// insertion order.
    #[test]
    fn entry_order_does_not_depend_on_insertion_order() {
        let mut a = Archive::new(&Manifest::default());
        a.put("z.json", b"1".to_vec());
        a.put("a.json", b"2".to_vec());

        let mut b = Archive::new(&Manifest::default());
        b.put("a.json", b"2".to_vec());
        b.put("z.json", b"1".to_vec());

        let paths_a: Vec<_> = a.paths().collect();
        let paths_b: Vec<_> = b.paths().collect();
        assert_eq!(paths_a, paths_b);

        let mut buf_a = Vec::new();
        let mut buf_b = Vec::new();
        a.write_to(Cursor::new(&mut buf_a)).unwrap();
        b.write_to(Cursor::new(&mut buf_b)).unwrap();
        assert_eq!(buf_a, buf_b, "the same entries should produce the same file");
    }

    /// The other half of the same promise: an entry records neither the machine that wrote it
    /// nor the moment. Both are the writer's to fill in when nobody says, and two saves in one
    /// process agree about both, so the test above cannot see either.
    #[test]
    fn a_written_entry_carries_nothing_of_the_machine_or_the_moment() {
        let mut archive = Archive::new(&Manifest::default());
        archive.put("a.json", b"2".to_vec());
        let mut buf = Vec::new();
        archive.write_to(Cursor::new(&mut buf)).unwrap();

        let mut zip = zip::ZipArchive::new(Cursor::new(buf)).unwrap();
        assert_eq!(zip.len(), 2);
        for i in 0..zip.len() {
            let entry = zip.by_index(i).unwrap();
            assert_eq!(entry.system(), zip::System::Unix);
            assert_eq!(entry.last_modified(), Some(zip::DateTime::DEFAULT));
        }
    }

    /// Text long enough to be worth keeping, and not all one character, so compressing it is
    /// work and its compressed bytes are not trivially alike.
    fn a_large_entry(seed: u64) -> Vec<u8> {
        let mut state = seed;
        let mut text = String::new();
        while text.len() < 5 * Compressed::WORTH_KEEPING {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            text.push_str(&format!("      {:.6},\n", (state >> 11) as f64 / (1u64 << 53) as f64));
        }
        text.into_bytes()
    }

    /// **An archive written from kept entries is the archive written from none, to the byte**:
    /// the first time, when everything is compressed afresh, and the second, when the large
    /// entries are copied in. Reproducible output is the container's own promise, and a quicker
    /// way to write it that wrote something else would have broken it quietly.
    #[test]
    fn an_archive_written_from_kept_entries_is_the_archive_written_from_none() {
        let mut archive = Archive::new(&Manifest::default());
        archive.put("document.json", b"{}".to_vec());
        archive.put("meshes/a.json", a_large_entry(1));
        archive.put("meshes/b.json", a_large_entry(2));
        archive.put("sources/small.obj", b"v 0 0 0".to_vec());

        let mut plain = Vec::new();
        archive.write_to(Cursor::new(&mut plain)).unwrap();
        let mut kept = Compressed::default();
        for write in 0..3 {
            let mut again = Vec::new();
            archive.write_to_keeping(Cursor::new(&mut again), &mut kept).unwrap();
            assert!(again == plain, "write {write} from kept entries is not the plain file");
        }
        assert_eq!(kept.made(), 2, "each large entry compressed once in three writes");
    }

    /// **An entry is compressed again when its bytes change, and only then**, and what is
    /// written is the entry as it now is: one byte different, at the same length, is a
    /// different entry.
    #[test]
    fn an_entry_is_compressed_again_only_when_it_has_changed() {
        let mut archive = Archive::new(&Manifest::default());
        archive.put("meshes/a.json", a_large_entry(1));
        archive.put("meshes/b.json", a_large_entry(2));
        let mut kept = Compressed::default();
        archive.write_to_keeping(Cursor::new(Vec::new()), &mut kept).unwrap();
        archive.write_to_keeping(Cursor::new(Vec::new()), &mut kept).unwrap();
        assert_eq!(kept.made(), 2);

        let mut changed = a_large_entry(1);
        let last = changed.len() - 3;
        changed[last] = if changed[last] == b'7' { b'8' } else { b'7' };
        archive.put("meshes/a.json", changed.clone());
        let mut written = Vec::new();
        archive.write_to_keeping(Cursor::new(&mut written), &mut kept).unwrap();
        assert_eq!(kept.made(), 3, "the changed entry, and not the other");

        let read = Archive::read_from(Cursor::new(written)).unwrap();
        assert!(read.get("meshes/a.json") == Some(&changed[..]), "the entry as it now is");
        assert!(read.get("meshes/b.json") == Some(&a_large_entry(2)[..]));
    }

    /// **What has left the archive is let go**, after the few writes an entry may sit out: a
    /// mesh deleted from a document is not held compressed for as long as the document is open.
    #[test]
    fn an_entry_that_has_left_the_archive_is_not_kept() {
        let mut archive = Archive::new(&Manifest::default());
        archive.put("meshes/a.json", a_large_entry(1));
        let mut kept = Compressed::default();
        archive.write_to_keeping(Cursor::new(Vec::new()), &mut kept).unwrap();
        assert_eq!(kept.held.len(), 1);

        archive.remove("meshes/a.json");
        for _ in 0..Compressed::UNUSED_FOR {
            archive.write_to_keeping(Cursor::new(Vec::new()), &mut kept).unwrap();
        }
        assert!(kept.held.is_empty(), "still held after {} writes without it", Compressed::UNUSED_FOR);
    }

    /// An entry naming its way out of the archive is rejected on read, since the entry map is
    /// what a later write walks.
    #[test]
    fn an_entry_escaping_the_archive_root_is_rejected() {
        let mut buf = Vec::new();
        {
            let mut zip = zip::ZipWriter::new(Cursor::new(&mut buf));
            let options = zip::write::SimpleFileOptions::default();
            zip.start_file("../../etc/passwd", options).unwrap();
            zip.write_all(b"nope").unwrap();
            zip.finish().unwrap();
        }
        assert!(matches!(
            Archive::read_from(Cursor::new(buf)).unwrap_err(),
            FormatError::UnsafePath(_)
        ));
    }
}

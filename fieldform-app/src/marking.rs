// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026 49form
//! The marking menu's slots and the gesture that picks one (the interaction spec §7).
//!
//! **Eight directions, fixed per kind of thing selected.** A slot table says, for a body, a curve,
//! a profile, a plane, a cage and empty space, which command sits in which direction; a command not
//! in the table gets no slot, and a command not on offer keeps its place, dimmed, rather than
//! letting the others slide round into it -- a direction has to mean the same command every time
//! for the hand to learn it (§7.3: never reorder). South is always More…, which opens the palette
//! on what is on offer. The centre is empty, so a second click where a stray right-click landed
//! closes the menu (the owner's ruling, 2026-10-17; it used to repeat the last command, §8).
//!
//! The tables were drafted from what each kind is most often given next in this application and
//! **approved by the owner 2026-10-17** (§14), and are held by `the_slot_tables_are_the_ones_approved`
//! so a change to one is a decision, not a drift.
//!
//! Free of the `App`, so the gesture's geometry is a unit test (T8).

/// What a right-click is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Subject {
    /// Nothing selected: what can be made.
    Empty,
    Body,
    /// A curve that closes no loop.
    Curve,
    /// A closed loop of curves.
    Profile,
    Plane,
    Cage,
    /// The second ring a curve's Degree… opens: the degrees to pick from.
    Degree,
    /// Faces of the cage: what a face can take (backlog item 137, the owner, 2026-11-27).
    CageFaces,
    /// Edges of the cage: what an edge can take, Crease among them.
    CageEdges,
    /// Vertices of the cage.
    CageVertices,
    /// A join, where two curve ends meet: what holds there.
    Joint,
}

impl Subject {
    /// Whether this is one of the three cage-element tables.
    pub fn is_cage_elements(self) -> bool {
        matches!(self, Subject::CageFaces | Subject::CageEdges | Subject::CageVertices)
    }
}

/// The eight directions, clockwise from up, by name, for the test that walks them. South is More….
#[cfg(test)]
pub const DIRECTIONS: [&str; 8] = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];

/// The slot South always holds.
pub const MORE: usize = 4;

/// How far the pointer must move from where the menu opened before a direction counts, in points.
pub const DEAD_ZONE: f32 = 18.0;

/// The command in each direction for `subject`, clockwise from North; `None` where nothing sits,
/// and South always `None` here since it is More….
pub fn slots(subject: Subject) -> [Option<&'static str>; 8] {
    match subject {
        Subject::Empty => [
            Some("create.sphere"),
            Some("create.cube"),
            Some("create.cylinder"),
            Some("create.curve"),
            None,
            Some("create.plane"),
            Some("create.tpms"),
            Some("edit.paste_here"),
        ],
        Subject::Body => [
            Some("create.boolean"),
            Some("modify.offset"),
            Some("modify.shell"),
            Some("modify.pattern"),
            None,
            Some("modify.mirror"),
            Some("modify.split"),
            Some("edit.duplicate"),
        ],
        // Degree… at North-West in place of Frame, which is under View and More… (the owner,
        // 2026-10-31, sketching): changing a curve's degree is the edit a sketch asks for most.
        Subject::Curve => [
            Some("create.extrude"),
            Some("create.revolve"),
            Some("create.sweep"),
            Some("create.pipe"),
            None,
            Some("edit.duplicate"),
            Some("edit.delete_body"),
            Some("curve.degree_menu"),
        ],
        Subject::Profile => [
            Some("create.extrude"),
            Some("create.revolve"),
            Some("create.sweep"),
            Some("create.loft"),
            None,
            Some("edit.duplicate"),
            Some("edit.delete_body"),
            Some("curve.degree_menu"),
        ],
        // The ring Degree… opens: the degrees worth picking, clockwise from North, and the two
        // slots after More… left empty rather than filled with degrees nobody asks for.
        Subject::Degree => [
            Some("curve.degree.1"),
            Some("curve.degree.2"),
            Some("curve.degree.3"),
            Some("curve.degree.5"),
            None,
            Some("curve.degree.7"),
            None,
            None,
        ],
        // Sketch on at North, the rest turned one slot clockwise, and Frame under More… (the
        // owner, 2026-10-31): once a plane can stand on a surface, drawing on it is what a plane
        // is most often for.
        Subject::Plane => [
            Some("draw.sketch"),
            Some("modify.split"),
            Some("create.boolean"),
            Some("view.section"),
            None,
            Some("edit.duplicate"),
            Some("view.toggle_visibility"),
            Some("edit.delete_body"),
        ],
        Subject::Cage => [
            Some("cage.refine"),
            Some("create.boolean"),
            Some("modify.offset"),
            Some("modify.shell"),
            None,
            Some("modify.pattern"),
            Some("modify.mirror"),
            Some("edit.duplicate"),
        ],
        // **A table per kind of cage element**, approved by the owner 2026-11-27 (backlog item
        // 137), reversing R10's one table for all three: each holds only what that kind can take,
        // so nothing is dimmed for being the wrong kind. A command keeps one direction on every
        // table it is on -- Knife West, Crease North-West -- and the two that differ by kind
        // keep the place they share an idea: Extrude North and Bridge South-East, of faces or
        // of edges. Crease reads Uncrease when everything picked is already creased; on faces it
        // creases the outline of the region (the owner's ruling the same day).
        Subject::CageFaces => [
            Some("cage.extrude"),
            Some("cage.inset"),
            Some("cage.delete_faces"),
            Some("cage.bridge_faces"),
            None,
            None,
            Some("cage.cut"),
            Some("cage.crease"),
        ],
        Subject::CageEdges => [
            Some("cage.extrude_edges"),
            Some("cage.dissolve_edges"),
            Some("cage.insert_ring"),
            Some("cage.bridge"),
            None,
            Some("cage.fill_hole"),
            Some("cage.cut"),
            Some("cage.crease"),
        ],
        Subject::CageVertices => [None, None, None, None, None, None, Some("cage.cut"), Some("cage.weld")],
        // **G0, G1, G2 left to right across the top half**, ninety degrees apart rather than
        // forty-five, so the three are the easiest slots to tell apart, and continuity rises the
        // way the hand moves; Break below them, away from the three that hold. Drafted 2026-11-05
        // and 2026-11-07 for the owner's requests; not yet ruled on.
        Subject::Joint => [
            Some("curve.continuity.1"),
            None,
            Some("curve.continuity.2"),
            None,
            None,
            Some("curve.continuity.break"),
            Some("curve.continuity.0"),
            None,
        ],
    }
}

/// The direction a pointer `delta` from where the menu opened points at, or `None` inside the dead
/// zone. Screen coordinates: `y` grows downward, so up is North.
pub fn slot_at(delta: (f32, f32)) -> Option<usize> {
    let (dx, dy) = delta;
    if dx.hypot(dy) < DEAD_ZONE {
        return None;
    }
    // Degrees clockwise from North, so the eight slots sit at multiples of 45.
    let bearing = dx.atan2(-dy).to_degrees();
    let slot = ((bearing + 360.0 + 22.5) / 45.0).floor() as usize % 8;
    Some(slot)
}

/// Where slot `i`'s label sits, `radius` from the centre, in the same screen coordinates.
pub fn slot_offset(i: usize, radius: f32) -> (f32, f32) {
    let bearing = (i as f32 * 45.0).to_radians();
    (radius * bearing.sin(), -radius * bearing.cos())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **T8, the unit half: a drag picks the slot it points at, and a short one picks nothing**
    /// (the interaction spec §7.3, §11). Every direction, its neighbours' edges, and the dead zone.
    #[test]
    fn a_drag_picks_the_slot_it_points_at() {
        let r = 60.0;
        for (i, name) in DIRECTIONS.iter().enumerate() {
            let (dx, dy) = slot_offset(i, r);
            assert_eq!(slot_at((dx, dy)), Some(i), "{name}");
            // Twenty degrees either side is still that slot; the edge is at 22.5.
            for nudge in [-20.0_f32, 20.0] {
                let b = (i as f32 * 45.0 + nudge).to_radians();
                assert_eq!(slot_at((r * b.sin(), -r * b.cos())), Some(i), "{name} {nudge:+}°");
            }
        }
        assert_eq!(slot_at((0.0, -40.0)), Some(0), "up is North");
        assert_eq!(slot_at((40.0, 0.0)), Some(2), "right is East");
        assert_eq!(slot_at((0.0, 40.0)), Some(MORE), "down is More…");
        assert_eq!(slot_at((5.0, -5.0)), None, "inside the dead zone nothing is picked");
    }

    /// **The tables are the ones drafted, slot for slot**, so a change to one is made here on
    /// purpose; and South is More… in every one (§7.2). Stable across sessions because nothing
    /// about them is computed (§7.3).
    #[test]
    fn the_slot_tables_are_the_ones_approved() {
        for subject in [
            Subject::Empty,
            Subject::Body,
            Subject::Curve,
            Subject::Profile,
            Subject::Plane,
            Subject::Cage,
            Subject::Degree,
            Subject::CageFaces,
            Subject::CageEdges,
            Subject::CageVertices,
            Subject::Joint,
        ] {
            let table = slots(subject);
            assert_eq!(table[MORE], None, "{subject:?}: South is More…");
            for id in table.into_iter().flatten() {
                assert!(crate::commands::by_id(id).is_some(), "{subject:?}: {id} is a registry command");
            }
            let mut seen = std::collections::HashSet::new();
            assert!(table.iter().flatten().all(|id| seen.insert(*id)), "{subject:?}: a command in two slots");
        }
        assert_eq!(
            slots(Subject::Body),
            [
                Some("create.boolean"),
                Some("modify.offset"),
                Some("modify.shell"),
                Some("modify.pattern"),
                None,
                Some("modify.mirror"),
                Some("modify.split"),
                Some("edit.duplicate"),
            ]
        );
        assert_eq!(slots(Subject::Profile)[0], Some("create.extrude"), "North on a profile extrudes");
        assert_eq!(slots(Subject::Plane)[0], Some("draw.sketch"), "North on a plane sketches on it");
        assert_eq!(slots(Subject::Curve)[7], Some("curve.degree_menu"), "North-West on a curve opens the degrees");
        assert_eq!(slots(Subject::Profile)[7], Some("curve.degree_menu"));
        assert_eq!(slots(Subject::Degree)[0], Some("curve.degree.1"), "and the ring starts at one");
        assert_eq!(
            slots(Subject::Joint),
            [
                Some("curve.continuity.1"),
                None,
                Some("curve.continuity.2"),
                None,
                None,
                Some("curve.continuity.break"),
                Some("curve.continuity.0"),
                None,
            ],
            "a join: G0 West, G1 North, G2 East, Break South-West"
        );
        assert!(!slots(Subject::Plane).contains(&Some("view.frame_selection")), "Frame moved under More…");

        // The three cage tables, approved 2026-11-27 (item 137).
        assert_eq!(
            slots(Subject::CageFaces),
            [
                Some("cage.extrude"),
                Some("cage.inset"),
                Some("cage.delete_faces"),
                Some("cage.bridge_faces"),
                None,
                None,
                Some("cage.cut"),
                Some("cage.crease"),
            ]
        );
        assert_eq!(
            slots(Subject::CageEdges),
            [
                Some("cage.extrude_edges"),
                Some("cage.dissolve_edges"),
                Some("cage.insert_ring"),
                Some("cage.bridge"),
                None,
                Some("cage.fill_hole"),
                Some("cage.cut"),
                Some("cage.crease"),
            ]
        );
        assert_eq!(slots(Subject::CageVertices), [None, None, None, None, None, None, Some("cage.cut"), Some("cage.weld")]);
        // A command keeps its direction on every cage table it is on.
        let tables = [Subject::CageFaces, Subject::CageEdges, Subject::CageVertices].map(slots);
        for (i, a) in tables.iter().enumerate() {
            for b in &tables[i + 1..] {
                for (slot, id) in a.iter().enumerate() {
                    if let Some(id) = id
                        && let Some(other) = b.iter().position(|x| x == &Some(*id))
                    {
                        assert_eq!(slot, other, "{id} sits in one direction on every cage table");
                    }
                }
            }
        }
        // And nothing on the face table is a tool an edge or a vertex cannot take, nor the reverse.
        assert!(!slots(Subject::CageEdges).contains(&Some("cage.extrude")) && !slots(Subject::CageEdges).contains(&Some("cage.inset")));
    }
}

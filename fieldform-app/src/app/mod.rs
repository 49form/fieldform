// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026 49form
//! App's methods, by what they serve: each module adds an `impl App` of its own to `main.rs`'s.

pub(crate) mod document_io;
mod import;
mod console;
mod menu;
pub(crate) mod appearance;
pub(crate) mod display_corner;
// What every surface that runs a command shares: the context it is offered in, and the one door.
mod commanding;
// The GUI's edits written as the console lines that make them.
pub(crate) mod echoing;
// A command's block, pending until it is kept or taken back.
pub(crate) mod sessions;
// Its numbers, typed or scrubbed in place.
pub(crate) mod tool_panel;
// Space, a few letters, Enter.
pub(crate) mod palette_ui;
// Every command's keys, rebound by pressing them.
mod keys_panel;
pub(crate) mod check_model;
mod graph_panel;
pub(crate) mod cage_tools;
pub(crate) mod knife_tool;
pub(crate) mod click_panel;
pub(crate) mod cage_panel;
// Right-click: eight directions, fixed per kind of thing selected.
pub(crate) mod marking_ui;
// A person's own strip of commands, and the hint an empty document shows.
pub(crate) mod shelf;
pub(crate) mod block_list;
pub(crate) mod active_section;
pub(crate) mod notebook_sections;
pub(crate) mod variable_contents;
pub(crate) mod block_controls;
mod frame_controls;
mod operations;
mod curves;
mod manipulator;
mod measure;
// The one rule the three statements about the part ask before making one.
pub(crate) use measure::no_statement_while_a_slot_is_empty;
pub(crate) mod inspector;
pub(crate) mod written_panel;
mod startup;
mod scene_resources;
mod dispatch;
mod document_state;
mod controls;
mod display;
mod placements;
mod overlay_state;
mod curve_handles;
mod selecting;
mod part_graph;
mod verifying;
mod look;
mod stamps;
mod naming;
mod compile_words;
mod deleting;
mod clipboard;
pub(crate) mod extensions;
mod pivot;
mod traced_view;
mod grid_view;
mod display_console;
mod keys;
mod viewport;
pub(crate) mod dock;
pub(crate) mod floating;
pub(crate) mod readout;

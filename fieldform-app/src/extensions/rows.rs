// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026 49form
//! The Extensions menu's own rows, worked out from a scan.
//!
//! **Beside the registry, not in it.** The registry is a static table and the library is read from
//! folders, so these rows are made from the last scan each time the menu opens, and drawn above
//! the registry's static entries with a line between. Every one of them runs a console line, so
//! the menu still teaches the slow path, and a click is that line typed.

use super::library::{inputs_words, Entry, Library};

/// One row above the menu's static entries.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Row {
    /// A greyed line saying why there is nothing to pick: *Scanning…*, *No extensions installed*.
    Note(&'static str),
    /// A group's submenu, holding its entries.
    Group(String, Vec<Row>),
    /// An entry: its name, the line that inserts it, and whether it can be, or why not.
    Entry {
        label: String,
        line: String,
        available: Result<(), String>,
        /// What hovering says when it can be inserted.
        hover: String,
    },
}

fn entry_row(e: &Entry) -> Row {
    let mut hover = match &e.definition {
        Some(def) => format!("{} — {}", inputs_words(def), e.state_words()),
        None => e.state_words(),
    };
    if e.hides_bundled {
        hover.push_str(". Yours, in place of the bundled one of this name");
    }
    Row::Entry { label: e.name.clone(), line: e.console_line(), available: e.insertable(), hover }
}

/// The rows for `library`: ungrouped entries first, then one submenu per group, bundled groups
/// before the person's own, each by name — the library's own order. With nothing installed, one
/// greyed line saying so; before the first scan is in, one saying it is under way.
pub(crate) fn menu_rows(library: Option<&Library>) -> Vec<Row> {
    let Some(library) = library else { return vec![Row::Note("Scanning\u{2026}")] };
    if library.entries.is_empty() {
        return vec![Row::Note("No extensions installed")];
    }
    library
        .groups()
        .into_iter()
        .flat_map(|(group, entries)| match group {
            None => entries.into_iter().map(entry_row).collect::<Vec<_>>(),
            Some(name) => vec![Row::Group(name.to_string(), entries.into_iter().map(entry_row).collect())],
        })
        .collect()
}

/// What the palette lists: every entry that can be inserted, as *Group › Name*, with the line
/// that inserts it. Matched on both words, since the label holds both.
pub(crate) fn palette_entries(library: Option<&Library>) -> Vec<(String, String)> {
    let Some(library) = library else { return Vec::new() };
    library
        .entries
        .iter()
        .filter(|e| e.insertable().is_ok())
        .map(|e| (e.label(), e.console_line()))
        .collect()
}

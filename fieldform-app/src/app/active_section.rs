// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026 49form
//! The notebook's active section: the one new blocks go to (backlog item 230).
//!
//! **One section is always active, its heading is marked, and every new block goes there** -- from
//! the command line, a menu, the search, a paste, an import or a script. A click in the notebook
//! moves it: on a heading, on a row, or by adding a section. A click in the viewport does not, since
//! nothing under the pointer there would say that the next block now goes somewhere else.
//!
//! An extension is the exception: it brings a section of its own (item 231), and leaves the active
//! one where it was.

use crate::*;
use fieldform_scene::{NotebookSectionId, SectionRow};
use std::collections::{HashMap, HashSet};

/// Which section is active, and which rows have been given a section.
///
/// How the notebook is being worked in rather than what is in it, so none of it is saved and none
/// of it is undone: a document opens with its first section active.
#[derive(Default)]
pub(crate) struct ActiveSection {
    /// The sections that have been active, the latest last. The last that is still there is active,
    /// so undoing the section just added goes back to the one before it.
    order: Vec<NotebookSectionId>,
    /// Every row there has been, with the section it was last under and whether it is in the
    /// document now. A row not in here is a new one.
    rows: HashMap<SectionRow, (NotebookSectionId, bool)>,
}

impl App {
    /// The section new blocks go to.
    pub(crate) fn active_section(&self) -> NotebookSectionId {
        let shown = self.doc.notebook.shown();
        let there = |id: &&NotebookSectionId| shown.iter().any(|s| s.id == **id);
        self.notebook.active.order.iter().rev().find(there).copied().unwrap_or_else(|| self.doc.notebook.home())
    }

    /// Makes `section` the one new blocks go to.
    pub(crate) fn activate_section(&mut self, section: NotebookSectionId) {
        if self.active_section() == section {
            return;
        }
        // Whatever is new already belongs to the section that was active when it was made.
        self.place_new_rows();
        let order = &mut self.notebook.active.order;
        order.retain(|id| *id != section);
        order.push(section);
    }

    /// Another document has taken this one's place: its rows are where its file has them, and its
    /// first section is active.
    pub(crate) fn start_sections_afresh(&mut self) {
        let book = &self.doc.notebook;
        let rows = self.doc.section_rows().into_iter().map(|row| (row, (book.section_of(row), true))).collect();
        self.notebook.active = ActiveSection { order: Vec::new(), rows };
    }

    /// Puts every row that is new since this was last asked under the active section, and unfolds
    /// that section so that what was just made is on screen.
    ///
    /// **Here and not in each command that makes a block**, for the reason creation stamps are
    /// ([`Self::stamp_new_nodes`], which calls this): a rule each of some sixty places had to
    /// remember is one the next place would forget. And **off the history, as a stamp is**: undoing
    /// a block takes the block, and one that comes back goes where it was, which is what `rows`
    /// remembers for a row whose section was itself undone and redone in between.
    ///
    /// A row a command already put somewhere -- an extension's, in the section it brought -- is left
    /// there.
    pub(crate) fn place_new_rows(&mut self) {
        let book = &self.doc.notebook;
        let (home, active) = (book.home(), self.active_section());
        let sections: HashSet<NotebookSectionId> = book.shown().iter().map(|s| s.id).collect();
        let put: HashMap<SectionRow, NotebookSectionId> =
            book.members.iter().filter(|m| sections.contains(&m.section)).map(|m| (m.row, m.section)).collect();

        let mut moved: Vec<(SectionRow, NotebookSectionId)> = Vec::new();
        let mut arrived = false;
        let present = self.doc.section_rows();
        let seen = &mut self.notebook.active.rows;
        let mut here: HashMap<SectionRow, NotebookSectionId> = HashMap::with_capacity(present.len());
        for row in present {
            let written = put.get(&row).copied();
            let at = match (written, seen.get(&row)) {
                (Some(section), _) => section,
                (None, Some((_, true))) => home,
                (None, Some((was, false))) if sections.contains(was) => *was,
                (None, Some(_)) => home,
                (None, None) => {
                    arrived = true;
                    active
                }
            };
            if written.is_none() && at != home {
                moved.push((row, at));
            }
            here.insert(row, at);
        }
        for (row, (_, there)) in seen.iter_mut() {
            *there = here.contains_key(row);
        }
        seen.extend(here.into_iter().map(|(row, at)| (row, (at, true))));

        if !moved.is_empty() {
            self.doc.notebook.assign_all(moved);
        }
        if arrived && self.doc.notebook.shown().iter().any(|s| s.id == active && s.collapsed) {
            let _ = self.doc.notebook.set_collapsed(active, false);
        }
    }
}

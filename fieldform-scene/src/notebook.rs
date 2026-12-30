// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! The notebook's sections: named runs of the block list's top-level rows (backlog item 112,
//! phase B of the notebook spec, §8).
//!
//! **Presentation only.** A section is never a node, never an operand and never in generated
//! source; nothing that builds, evaluates or writes a shader reads it. It says which heading a
//! row of the list is drawn under, and that is all. The order of rows *within* a section is the
//! list's own order (`Document::arrangement`), untouched: sections partition the list, they do not
//! re-sort it.
//!
//! **Not `Document::sections`,** which are section *cuts* of the view and older than this. In code
//! these are notebook sections throughout, so the two cannot be mistaken for each other.
//!
//! **A row nobody has put anywhere lives in the home section.** That is what makes an old file need
//! no migration -- every row of a document saved before sections existed is unassigned, so all of
//! them are in the one section a notebook starts with -- and what keeps a file small: only a row
//! moved out of the home section is written down. The home is a section by id, not "the first",
//! so moving sections up and down never moves a row from one to another.

use crate::id::{CurveId, ExportId, NodeId, NotebookSectionId, ParamId, QuadMeshId, SaveImageId, SourceId, TessellationId};
use serde::{Deserialize, Serialize};

/// What a notebook starts with, and what a section added without a name is called.
pub const NEW_SECTION: &str = "New Section";

/// A row of the block list that sits at the top level, by what it is: the rows a section can hold.
///
/// A nested row is never one of these: it belongs to its readers' sections implicitly (§8), and is
/// drawn inside them. A comb and a surface read are drawn under what they read, for the same
/// reason. A profile row is held by the curve that keys it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind", content = "id")]
pub enum SectionRow {
    /// A block of a part's graph.
    Node(NodeId),
    /// A curve, or a profile row by its first curve.
    Curve(CurveId),
    /// A named number.
    Parameter(ParamId),
    /// An open surface.
    Surface(QuadMeshId),
    /// A tessellation block.
    Tessellation(TessellationId),
    /// An export block.
    Export(ExportId),
    /// A Save Image block.
    Image(SaveImageId),
    /// An import's row.
    Import(SourceId),
}

/// One heading of the list.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NotebookSection {
    /// Which section this is, for as long as it exists.
    pub id: NotebookSectionId,
    /// What its heading says.
    pub name: String,
    /// Whether its rows are hidden under the heading.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub collapsed: bool,
}

/// A row moved out of the home section, and the section it was moved to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SectionMember {
    /// The row.
    pub row: SectionRow,
    /// The section it is drawn under.
    pub section: NotebookSectionId,
}

/// Every notebook section of a document, in the order they are drawn, and which rows are where.
///
/// **Empty is the one section every notebook starts with**, `New Section`, holding everything, and
/// is what a document nobody has sectioned stores: nothing. [`Notebook::shown`] is that section
/// made concrete, with an id that is the same every time it is asked for, so a heading drawn
/// before the first edit and the section the first edit stores are the same section.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Notebook {
    /// The sections, top to bottom. Empty for a notebook nobody has sectioned.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sections: Vec<NotebookSection>,
    /// Where a row nobody has moved lives. Always one of `sections` while any exist.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub home: Option<NotebookSectionId>,
    /// The rows moved out of the home section.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub members: Vec<SectionMember>,
    /// The model's inputs (the notebook spec §9, phase D): variables only, in the order they are
    /// drawn above the sections, each with what is sensible to give it. A row here is in no section.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inputs: Vec<ModelInput>,
    /// The model's output: at most one variable, drawn as a chip below the sections. It stays in its
    /// section as well; the output region only names it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<SectionRow>,
    /// A block variable's declared type where one is written down (the notebook spec §6.4, phase
    /// C): a node kind's tag (`"sphere"`), [`BODY`] for any body, or [`ANY`] for anything. A
    /// variable with no entry is declared as the kind of its contents.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub declared: Vec<Declared>,
}

/// A declared type that accepts any body: what `Sphere` widens to.
pub const BODY: &str = "body";

/// A declared type that accepts anything: what an empty variable with nothing written down takes.
pub const ANY: &str = "any";

/// One block variable's declared type.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Declared {
    /// The variable.
    pub node: NodeId,
    /// What it accepts: a node kind's tag, [`BODY`] or [`ANY`].
    pub kind: String,
}

/// One of the model's inputs: a variable, and an optional note on what to give it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelInput {
    /// The variable.
    pub row: SectionRow,
    /// What values are sensible, units, what it costs -- free text, empty for none.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub description: String,
}

/// Why a section edit was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SectionError {
    /// No section has that id.
    Unknown,
    /// The last section cannot be deleted: every row has to be under one.
    LastSection,
    /// A section's name has to say something.
    EmptyName,
    /// Another section has that name; a line names a section by it, so two would be one too many.
    Taken,
}

impl std::fmt::Display for SectionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SectionError::Unknown => write!(f, "there is no such section"),
            SectionError::LastSection => write!(f, "the last section cannot be deleted: every block has to be under one"),
            SectionError::EmptyName => write!(f, "a section's name cannot be empty"),
            SectionError::Taken => write!(f, "another section already has that name"),
        }
    }
}

impl std::error::Error for SectionError {}

impl Notebook {
    /// The id of the section a notebook starts with, before anything is stored: fixed, so the
    /// heading drawn for an unsectioned notebook and the section its first edit stores agree.
    pub fn starting_id() -> NotebookSectionId {
        NotebookSectionId::from_raw(1)
    }

    /// Whether there is nothing to save: the one starting section, unnamed, open, holding everything,
    /// and no inputs or output declared.
    pub fn is_default(&self) -> bool {
        self.sections.is_empty()
            && self.members.is_empty()
            && self.inputs.is_empty()
            && self.output.is_none()
            && self.declared.is_empty()
    }

    /// The type written down for variable `node`, if one is.
    pub fn declared_kind(&self, node: NodeId) -> Option<&str> {
        self.declared.iter().find(|d| d.node == node).map(|d| d.kind.as_str())
    }

    /// Writes down `kind` as variable `node`'s declared type.
    pub fn declare(&mut self, node: NodeId, kind: &str) {
        match self.declared.iter_mut().find(|d| d.node == node) {
            Some(d) => d.kind = kind.to_string(),
            None => self.declared.push(Declared { node, kind: kind.to_string() }),
        }
    }

    /// Whether `row` is one of the model's inputs, drawn in the Inputs region rather than a section.
    pub fn is_input(&self, row: SectionRow) -> bool {
        self.inputs.iter().any(|i| i.row == row)
    }

    /// Makes `row` a model input, at the end of the inputs, with `description`; a row already an
    /// input keeps its place and takes the new description. The caller makes it a variable first.
    pub fn add_input(&mut self, row: SectionRow, description: &str) {
        match self.inputs.iter_mut().find(|i| i.row == row) {
            Some(input) => input.description = description.trim().to_string(),
            None => self.inputs.push(ModelInput { row, description: description.trim().to_string() }),
        }
    }

    /// Takes `row` out of the inputs, back to the section it was in. `false` if it was not one.
    pub fn remove_input(&mut self, row: SectionRow) -> bool {
        let before = self.inputs.len();
        self.inputs.retain(|i| i.row != row);
        self.inputs.len() != before
    }

    /// The sections as drawn: the stored ones, or the one a notebook starts with.
    pub fn shown(&self) -> Vec<NotebookSection> {
        if self.sections.is_empty() {
            vec![NotebookSection { id: Self::starting_id(), name: NEW_SECTION.to_string(), collapsed: false }]
        } else {
            self.sections.clone()
        }
    }

    /// The section rows nobody has moved live in.
    pub fn home(&self) -> NotebookSectionId {
        self.home.filter(|h| self.sections.iter().any(|s| s.id == *h)).unwrap_or_else(|| {
            self.sections.first().map(|s| s.id).unwrap_or_else(Self::starting_id)
        })
    }

    /// The section `row` is drawn under.
    pub fn section_of(&self, row: SectionRow) -> NotebookSectionId {
        self.members
            .iter()
            .find(|m| m.row == row && self.sections.iter().any(|s| s.id == m.section))
            .map(|m| m.section)
            .unwrap_or_else(|| self.home())
    }

    /// Stores the starting section, so it can be edited, named or joined by another.
    fn materialise(&mut self) {
        if self.sections.is_empty() {
            self.sections = self.shown();
            self.home = Some(Self::starting_id());
        }
    }

    fn index(&self, id: NotebookSectionId) -> Result<usize, SectionError> {
        self.sections.iter().position(|s| s.id == id).ok_or(SectionError::Unknown)
    }

    /// Adds a section below `after` -- or at the bottom, with `None` -- and returns it. An empty
    /// name is `New Section`.
    pub fn add(&mut self, after: Option<NotebookSectionId>, name: &str) -> Result<NotebookSectionId, SectionError> {
        self.materialise();
        let at = match after {
            Some(id) => self.index(id)? + 1,
            None => self.sections.len(),
        };
        let id = NotebookSectionId::new();
        let asked = if name.trim().is_empty() { NEW_SECTION } else { name.trim() };
        // A name already taken is numbered, as a second sphere is: sections are named by lines.
        let taken = |n: &str| self.sections.iter().any(|s| s.name.eq_ignore_ascii_case(n));
        let mut name = asked.to_string();
        let mut k = 2;
        while taken(&name) {
            name = format!("{asked} {k}");
            k += 1;
        }
        self.sections.insert(at, NotebookSection { id, name, collapsed: false });
        Ok(id)
    }

    /// Renames a section.
    pub fn rename(&mut self, id: NotebookSectionId, name: &str) -> Result<(), SectionError> {
        if name.trim().is_empty() {
            return Err(SectionError::EmptyName);
        }
        self.materialise();
        let i = self.index(id)?;
        if self.sections.iter().any(|s| s.id != id && s.name.eq_ignore_ascii_case(name.trim())) {
            return Err(SectionError::Taken);
        }
        self.sections[i].name = name.trim().to_string();
        Ok(())
    }

    /// Moves a section `by` places, up for negative; clamped to the ends of the list.
    pub fn shift(&mut self, id: NotebookSectionId, by: i64) -> Result<(), SectionError> {
        self.materialise();
        let from = self.index(id)?;
        let to = (from as i64 + by).clamp(0, self.sections.len() as i64 - 1) as usize;
        let section = self.sections.remove(from);
        self.sections.insert(to, section);
        Ok(())
    }

    /// Collapses or expands a section.
    pub fn set_collapsed(&mut self, id: NotebookSectionId, collapsed: bool) -> Result<(), SectionError> {
        self.materialise();
        let i = self.index(id)?;
        self.sections[i].collapsed = collapsed;
        Ok(())
    }

    /// Puts `row` under `section`.
    pub fn assign(&mut self, row: SectionRow, section: NotebookSectionId) -> Result<(), SectionError> {
        self.materialise();
        self.index(section)?;
        self.assign_all([(row, section)]);
        Ok(())
    }

    /// Puts each row under the section beside it, sorting once however many there are: an import
    /// brings hundreds. A section that is not there takes nothing.
    pub fn assign_all(&mut self, rows: impl IntoIterator<Item = (SectionRow, NotebookSectionId)>) {
        self.materialise();
        let put: std::collections::HashMap<SectionRow, NotebookSectionId> =
            rows.into_iter().filter(|(_, section)| self.index(*section).is_ok()).collect();
        let home = self.home();
        self.members.retain(|m| !put.contains_key(&m.row));
        self.members.extend(put.into_iter().filter(|(_, s)| *s != home).map(|(row, section)| SectionMember { row, section }));
        self.members.sort_by_key(|m| m.row);
    }

    /// The section a deleted one's released rows go to: the one above it, or below if it was
    /// first (the owner, 2026-11-27).
    pub fn beside(&self, id: NotebookSectionId) -> Result<NotebookSectionId, SectionError> {
        let i = self.index(id)?;
        if self.sections.len() < 2 {
            return Err(SectionError::LastSection);
        }
        Ok(if i > 0 { self.sections[i - 1].id } else { self.sections[1].id })
    }

    /// Removes a section, and returns the section beside it, which its unassigned rows and the
    /// home move to. Deleting the rows themselves is the caller's: a section holds no blocks, it
    /// only says where they are drawn. Refused for the last section.
    pub fn remove(&mut self, id: NotebookSectionId) -> Result<NotebookSectionId, SectionError> {
        self.materialise();
        let beside = self.beside(id)?;
        let was_home = self.home() == id;
        self.sections.retain(|s| s.id != id);
        self.members.retain(|m| m.section != id);
        if was_home {
            // Everything unassigned was in the deleted section; it now lives beside it, and rows
            // that had been moved to that section are home already.
            self.members.retain(|m| m.section != beside);
            self.home = Some(beside);
        }
        Ok(beside)
    }

    /// Forgets rows that are no longer in the document, as members, inputs and the output.
    pub fn prune(&mut self, alive: &dyn Fn(SectionRow) -> bool) {
        self.members.retain(|m| alive(m.row));
        self.inputs.retain(|i| alive(i.row));
        if self.output.is_some_and(|o| !alive(o)) {
            self.output = None;
        }
    }

    /// The section with this name, any case.
    pub fn named(&self, name: &str) -> Option<NotebookSectionId> {
        self.shown().into_iter().find(|s| s.name.eq_ignore_ascii_case(name.trim())).map(|s| s.id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node() -> SectionRow {
        SectionRow::Node(NodeId::new())
    }

    /// **A notebook nobody has sectioned is one section holding everything, and stores nothing.**
    /// Every file written before sections existed reads this way, which is its whole migration.
    #[test]
    fn an_unsectioned_notebook_is_one_section_holding_everything() {
        let book = Notebook::default();
        assert!(book.is_default());
        let shown = book.shown();
        assert_eq!(shown.len(), 1);
        assert_eq!(shown[0].name, NEW_SECTION);
        assert_eq!(book.section_of(node()), shown[0].id);
        assert_eq!(book.shown()[0].id, Notebook::starting_id(), "the same id every time it is asked for");
    }

    /// **Moving sections never moves a row between them.** The home is a section by id, so the
    /// rows nobody moved stay with it wherever it goes.
    #[test]
    fn moving_sections_never_moves_a_row_between_them() {
        let mut book = Notebook::default();
        let first = book.shown()[0].id;
        let second = book.add(None, "Wheels").unwrap();
        let (a, b) = (node(), node());
        book.assign(b, second).unwrap();
        book.shift(first, 1).unwrap();
        assert_eq!(book.sections.iter().map(|s| s.id).collect::<Vec<_>>(), vec![second, first]);
        assert_eq!(book.section_of(a), first, "a row nobody moved stays home");
        assert_eq!(book.section_of(b), second);
    }

    /// **Deleting a section moves what it held, home included, to the section beside it**: the one
    /// above, or below if it was first (the owner, 2026-11-27). The last section is kept.
    #[test]
    fn a_deleted_sections_rows_go_to_the_section_beside_it() {
        let mut book = Notebook::default();
        let first = book.shown()[0].id;
        let second = book.add(Some(first), "Frame").unwrap();
        let third = book.add(Some(second), "Wheels").unwrap();
        let (home_row, framed, wheeled) = (node(), node(), node());
        book.assign(framed, second).unwrap();
        book.assign(wheeled, third).unwrap();

        assert_eq!(book.remove(third).unwrap(), second, "the one above");
        assert_eq!(book.section_of(wheeled), first, "its own row was moved out by name, so it goes home");
        assert_eq!(book.section_of(framed), second);

        assert_eq!(book.remove(first).unwrap(), second, "the first goes below");
        assert_eq!(book.section_of(home_row), second, "the home moved with it");
        assert_eq!(book.section_of(framed), second);
        assert_eq!(book.remove(second), Err(SectionError::LastSection));
    }

    /// A row put back in the home section is forgotten rather than stored twice.
    #[test]
    fn a_row_put_home_is_not_written_down() {
        let mut book = Notebook::default();
        let home = book.shown()[0].id;
        let other = book.add(None, "").unwrap();
        assert_eq!(book.sections[1].name, "New Section 2", "an empty name is the starting one, numbered once taken");
        assert_eq!(book.rename(other, "new section"), Err(SectionError::Taken), "two sections cannot share a name");
        let row = node();
        book.assign(row, other).unwrap();
        assert_eq!(book.members.len(), 1);
        book.assign(row, home).unwrap();
        assert!(book.members.is_empty());
        assert_eq!(book.rename(home, " "), Err(SectionError::EmptyName));
        assert_eq!(book.named("new section"), Some(home), "names read in any case, the first that matches");
    }

    /// **Inputs and the output are declarations, not places** (phase D): an input keeps one entry
    /// with its latest description, comes out again, and a pruned row takes its input and the
    /// output with it.
    #[test]
    fn inputs_and_the_output_are_declared_and_pruned_with_their_rows() {
        let mut book = Notebook::default();
        let (d, ball) = (SectionRow::Parameter(ParamId::new()), node());
        book.add_input(d, "2 to 10 mm");
        book.add_input(d, " the wall ");
        assert_eq!(book.inputs, vec![ModelInput { row: d, description: "the wall".to_string() }]);
        assert!(book.is_input(d) && !book.is_default());
        book.output = Some(ball);
        book.prune(&|r| r != ball);
        assert_eq!(book.output, None, "the output went with its row");
        assert!(book.remove_input(d) && !book.remove_input(d));
        assert!(book.is_default());
    }

    /// The record round-trips through JSON, and an empty one writes nothing but braces.
    #[test]
    fn a_notebook_round_trips_and_an_empty_one_is_empty() {
        let mut book = Notebook::default();
        let s = book.add(None, "Ribs").unwrap();
        book.assign(SectionRow::Curve(CurveId::new()), s).unwrap();
        book.set_collapsed(s, true).unwrap();
        let text = serde_json::to_string(&book).unwrap();
        assert_eq!(serde_json::from_str::<Notebook>(&text).unwrap(), book);
        assert_eq!(serde_json::to_string(&Notebook::default()).unwrap(), "{}");
    }
}

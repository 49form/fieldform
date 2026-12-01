// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026 49form
//! The Expression block's formula editor (backlog item 170): the text over as many lines as it
//! is written on, numbered, coloured from the parser's own reading of it, with the brackets
//! at the caret marked and the piece a parse stops at underlined where it stands.
//!
//! **One reading, two uses.** The colours come from `fieldform_scene::highlight_field`, which
//! reads the scanner the parser reads and the names the parser would look up, so the editor
//! cannot colour a name as known that the parse then refuses. The layout job is built here as
//! plain data ([`formula_job`]), so what each character is drawn in can be tested without a
//! window.
//!
//! **Enter starts a line.** A formula laid out over lines wants Enter for a new one, so the
//! text is applied by Ctrl+Enter (Cmd+Enter on a Mac) or the Apply button, and until then it
//! is a draft the document does not see -- exactly as a draft was before, when Enter applied
//! it (item 40's §9).

use eframe::egui;
use egui::text::{LayoutJob, TextFormat};
use egui::{FontId, Stroke};
use fieldform_scene::{Highlight, ParamId, Piece};

use crate::theme;

/// Spaces a Tab becomes: the editor takes Tab as indentation, and a tab character's width is
/// the font's to decide, which would put a laid-out formula out of line.
const TAB: &str = "    ";

/// What one frame of the editor did.
pub(crate) struct FormulaOutput {
    pub(crate) response: egui::Response,
    /// Ctrl+Enter was pressed in it.
    pub(crate) apply: bool,
}

/// Where a parse of `text` stops, as a character range to underline and the message: `None`
/// when it parses.
pub(crate) fn parse_error(text: &str, names: &dyn Fn(&str) -> Option<ParamId>) -> Option<(usize, usize, String)> {
    match fieldform_scene::Expression::parse_field(text, names) {
        Ok(_) => None,
        Err(e) => Some((e.offset, fieldform_scene::parse_error_end(text, e.offset), e.message)),
    }
}

/// The line and column of character `offset`, both from one, as a person counts them.
pub(crate) fn line_and_column(text: &str, offset: usize) -> (usize, usize) {
    let mut line = 1;
    let mut column = 1;
    for c in text.chars().take(offset) {
        if c == '\n' {
            line += 1;
            column = 1;
        } else {
            column += 1;
        }
    }
    (line, column)
}

/// The bracket beside the caret at `caret` and its partner: the one just before the caret
/// first, then the one just after it, as an editor's bracket match reads. `Some((at, None))`
/// for a bracket with no partner, which the editor marks as a mistake.
pub(crate) fn brackets_at(highlights: &[Highlight], caret: usize) -> Option<(usize, Option<usize>)> {
    let brackets: Vec<&Highlight> = highlights.iter().filter(|h| matches!(h.piece, Piece::Open | Piece::Close)).collect();
    // Each bracket's partner, by index into `brackets`.
    let mut partner: Vec<Option<usize>> = vec![None; brackets.len()];
    let mut open: Vec<usize> = Vec::new();
    for (i, b) in brackets.iter().enumerate() {
        if b.piece == Piece::Open {
            open.push(i);
        } else if let Some(o) = open.pop() {
            partner[o] = Some(i);
            partner[i] = Some(o);
        }
    }
    let here = brackets
        .iter()
        .position(|b| b.end == caret)
        .or_else(|| brackets.iter().position(|b| b.start == caret))?;
    Some((brackets[here].start, partner[here].map(|p| brackets[p].start)))
}

/// The layout of `text` as the editor draws it: every piece in its colour, the brackets at
/// `caret` marked, and characters `error.0..error.1` underlined in the error colour. Wrapped at
/// `wrap_width` (infinite for none).
pub(crate) fn formula_job(
    text: &str,
    names: &dyn Fn(&str) -> Option<ParamId>,
    caret: Option<usize>,
    error: Option<(usize, usize)>,
    visuals: &egui::Visuals,
    font: FontId,
    wrap_width: f32,
) -> LayoutJob {
    let highlights = fieldform_scene::highlight_field(text, names);
    let tokens = theme::code_tokens(visuals.dark_mode);
    let plain = TextFormat { font_id: font, color: visuals.text_color(), ..Default::default() };
    let chars: Vec<char> = text.chars().collect();
    let mut formats = vec![plain.clone(); chars.len()];
    let len = chars.len();
    let span = |from: usize, to: usize| from.min(len)..to.min(len);
    let error_colour = visuals.error_fg_color;
    let param_tint = theme::family_tint(fieldform_scene::Family::Reference, visuals.dark_mode);
    for h in &highlights {
        for f in &mut formats[span(h.start, h.end)] {
            match h.piece {
                Piece::Number => f.color = tokens.number,
                Piece::Coord => f.color = tokens.coord,
                Piece::Function => f.color = tokens.function,
                // A parameter on its family's tint, as a chip is: the text stays the theme's.
                Piece::Param => {
                    f.color = visuals.strong_text_color();
                    f.background = param_tint;
                }
                Piece::Unknown => {
                    f.color = error_colour;
                    f.underline = Stroke::new(1.0_f32, error_colour);
                }
                Piece::Invalid => {
                    f.color = error_colour;
                    f.background = error_colour.gamma_multiply(0.15);
                }
                Piece::Operator | Piece::Open | Piece::Close | Piece::Comma => {}
            }
        }
    }
    if let Some(caret) = caret
        && let Some((at, partner)) = brackets_at(&highlights, caret)
    {
        match partner {
            Some(other) => {
                let mark = visuals.widgets.hovered.bg_fill;
                for i in [at, other] {
                    for f in &mut formats[span(i, i + 1)] {
                        f.background = mark;
                    }
                }
            }
            None => {
                for f in &mut formats[span(at, at + 1)] {
                    f.color = error_colour;
                }
            }
        }
    }
    if let Some((from, to)) = error {
        for f in &mut formats[span(from, to)] {
            f.underline = Stroke::new(1.5_f32, error_colour);
        }
    }

    let mut job = LayoutJob::default();
    job.wrap.max_width = wrap_width;
    let mut run = String::new();
    let mut run_format: Option<TextFormat> = None;
    for (c, f) in chars.iter().zip(formats) {
        if run_format.as_ref().is_some_and(|r| *r != f) {
            job.append(&run, 0.0, run_format.take().unwrap_or_default());
            run.clear();
        }
        run.push(*c);
        run_format = Some(f);
    }
    match run_format {
        Some(f) => job.append(&run, 0.0, f),
        // Nothing typed: an empty section in the plain format, so the caret has a height.
        None => job.append("", 0.0, plain),
    }
    job
}

/// Each Tab in `text` made [`TAB`], and the caret at `caret` moved past what was inserted
/// before it. `None` when there was no Tab.
pub(crate) fn expand_tabs(text: &mut String, caret: usize) -> Option<usize> {
    if !text.contains('\t') {
        return None;
    }
    let before = text.chars().take(caret).filter(|c| *c == '\t').count();
    *text = text.replace('\t', TAB);
    Some(caret + before * (TAB.len() - 1))
}

/// The editor for `draft`, with the id `id`: line numbers in a gutter inside its frame, the text
/// coloured by [`formula_job`], at least `rows` rows and `min_height` points high, wrapped to its
/// width or not at all.
pub(crate) fn formula_editor(
    ui: &mut egui::Ui,
    id: egui::Id,
    draft: &mut String,
    names: &dyn Fn(&str) -> Option<ParamId>,
    wrap: bool,
    rows: usize,
    min_height: f32,
) -> FormulaOutput {
    let apply = ui.memory(|m| m.has_focus(id))
        && ui.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::Enter));
    let caret = egui::TextEdit::load_state(ui.ctx(), id).and_then(|s| s.cursor.char_range()).map(|r| r.primary.index);
    let font = egui::TextStyle::Monospace.resolve(ui.style());
    let lines = draft.split('\n').count().max(1);
    let digits = lines.to_string().len().max(2);
    let glyph = ui.fonts_mut(|f| f.glyph_width(&font, '0'));
    // Rows enough to fill `min_height`: this egui sizes a text field by its rows alone.
    let row_height = ui.fonts_mut(|f| f.row_height(&font));
    let rows = rows.max(((min_height - 4.0) / row_height).floor().max(0.0) as usize);
    // The numbers' width and a little room left of them; the text starts a gap to their right.
    let gutter = glyph * digits as f32 + 6.0;
    let visuals = ui.visuals().clone();
    let mut layouter = |ui: &egui::Ui, buffer: &dyn egui::TextBuffer, wrap_width: f32| {
        let text = buffer.as_str();
        let error = parse_error(text, names).map(|(from, to, _)| (from, to));
        let width = if wrap { wrap_width } else { f32::INFINITY };
        let job = formula_job(text, names, caret, error, &visuals, font.clone(), width);
        ui.fonts_mut(|f| f.layout_job(job))
    };
    let output = egui::TextEdit::multiline(draft)
        .id(id)
        .font(egui::TextStyle::Monospace)
        .lock_focus(true)
        .desired_rows(rows)
        .desired_width(f32::INFINITY)
        .margin(egui::Margin { left: (gutter + 10.0).ceil() as i8, right: 4, top: 2, bottom: 2 })
        .hint_text("sqrt(x*x + y*y + z*z) - radius")
        .layouter(&mut layouter)
        .show(ui);

    // The gutter's numbers, one at the first row of each line, in the frame's left margin.
    let painter = ui.painter_at(output.response.rect);
    let weak = ui.visuals().weak_text_color();
    let mut line = 1;
    let mut starts_line = true;
    for row in &output.galley.rows {
        if starts_line {
            let y = output.galley_pos.y + row.pos.y;
            let x = output.response.rect.left() + gutter + 2.0;
            painter.text(egui::pos2(x, y), egui::Align2::RIGHT_TOP, line.to_string(), font.clone(), weak);
            line += 1;
        }
        starts_line = row.ends_with_newline;
    }

    // A Tab typed is indentation: four spaces, the caret after them.
    if let Some(caret) = output.cursor_range.map(|r| r.primary.index)
        && let Some(moved) = expand_tabs(draft, caret)
    {
        let mut state = output.state.clone();
        state.cursor.set_char_range(Some(egui::text::CCursorRange::one(egui::text::CCursor::new(moved))));
        state.store(ui.ctx(), id);
    }
    FormulaOutput { response: output.response.response, apply }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn section_colour(job: &LayoutJob, char_at: usize) -> TextFormat {
        let byte = job.text.char_indices().nth(char_at).map(|(b, _)| b).unwrap();
        job.sections.iter().find(|s| s.byte_range.contains(&byte)).unwrap().format.clone()
    }

    #[test]
    fn every_piece_of_a_formula_is_drawn_in_its_own_colour_and_a_mistake_in_the_error_colour() {
        let r = ParamId::new();
        let names = |n: &str| (n == "r").then_some(r);
        let visuals = egui::Visuals::dark();
        let tokens = theme::code_tokens(true);
        let font = FontId::monospace(12.0);
        let text = "sqrt(x) - 2 * r + foo";
        let job = formula_job(text, &names, None, Some((18, 21)), &visuals, font, f32::INFINITY);
        assert_eq!(job.text, text, "the text is drawn as typed");
        assert_eq!(section_colour(&job, 0).color, tokens.function, "sqrt");
        assert_eq!(section_colour(&job, 5).color, tokens.coord, "x");
        assert_eq!(section_colour(&job, 10).color, tokens.number, "2");
        let param = section_colour(&job, 14);
        assert_eq!(param.color, visuals.strong_text_color(), "r keeps the text's colour");
        assert_eq!(param.background, theme::family_tint(fieldform_scene::Family::Reference, true), "on its family's tint");
        let unknown = section_colour(&job, 19);
        assert_eq!(unknown.color, visuals.error_fg_color, "foo is nobody");
        assert_eq!(unknown.underline.color, visuals.error_fg_color);
        assert_eq!(section_colour(&job, 8).color, visuals.text_color(), "an operator is plain text");
    }

    #[test]
    fn the_brackets_at_the_caret_are_found_from_either_side_and_an_unpaired_one_alone() {
        let names = |_: &str| None;
        let text = "min(abs(x), (y))";
        let h = fieldform_scene::highlight_field(text, &names);
        // Just after `abs(`'s bracket: it, and the `)` after x.
        assert_eq!(brackets_at(&h, 8), Some((7, Some(9))));
        // After `(y)`'s close: it, and its open; at the end, the outer pair.
        assert_eq!(brackets_at(&h, 15), Some((14, Some(12))));
        assert_eq!(brackets_at(&h, 16), Some((15, Some(3))));
        // Before `min(`'s bracket, with nothing before the caret: the one after it.
        assert_eq!(brackets_at(&h, 3), Some((3, Some(15))));
        assert_eq!(brackets_at(&h, 1), None, "no bracket beside the caret");
        let open = fieldform_scene::highlight_field("(1 + 2", &names);
        assert_eq!(brackets_at(&open, 1), Some((0, None)), "an open bracket nobody closes");
    }

    #[test]
    fn lines_and_columns_count_from_one_and_a_tab_becomes_indentation() {
        let text = "a +\n  bc";
        assert_eq!(line_and_column(text, 0), (1, 1));
        assert_eq!(line_and_column(text, 6), (2, 3));
        let mut typed = "a\n\tb\t".to_string();
        assert_eq!(expand_tabs(&mut typed, 4), Some(7), "one tab before the caret, three spaces more");
        assert_eq!(typed, "a\n    b    ");
        assert_eq!(expand_tabs(&mut typed, 2), None);
    }
}

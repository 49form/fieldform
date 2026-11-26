// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026 49form
//! The words a direction is described in -- for a sweep, and for the surface reads' directions:
//! the draft's pull, the isophotes' direction and the highlight lights'.

/// What the shared direction editor calls its choices, which depends on what the direction is
/// for. An extrude *sweeps along a line*; a draft read has a *vector*, and the curve you pick is
/// that vector. Same editor, same type, different nouns — the nouns are the only thing that
/// differs, and they are the thing a person reads.
#[derive(Clone, Copy)]
pub(crate) struct DirectionWords {
    /// The choice that takes a curve.
    pub(crate) along: &'static str,
    pub(crate) along_hint: &'static str,
    /// The row that names the curve, once that choice is made.
    pub(crate) curve_row: &'static str,
    /// Why the choice is disabled, when no curve can be picked.
    pub(crate) none_hint: &'static str,
}

pub(crate) const SWEEP_WORDS: DirectionWords = DirectionWords {
    along: "Line",
    along_hint: "Lean it the way a curve runs, end to end. Where the curve sits does not \
                 matter — only which way it points — so it need not touch the \
                 profile or be anywhere near it.",
    curve_row: "Line:",
    none_hint: "Needs a curve that is not part of the profile. Every curve here is one the \
                profile is made of, and a profile cannot be swept along itself — draw \
                another line first.",
};

pub(crate) const DRAFT_WORDS: DirectionWords = DirectionWords {
    along: "Vector",
    along_hint: "A curve whose direction, start to end, is the draft vector. A line — a \
                 two-point curve — is the natural pick. Where it sits does not matter, \
                 only which way it points.",
    curve_row: "Curve:",
    none_hint: "No curves in the document yet. Add a line and this can point along it.",
};

pub(crate) const ISOPHOTE_WORDS: DirectionWords = DirectionWords {
    along: "Vector",
    along_hint: "A curve whose direction, start to end, is the one the angle is measured from. \
                 A line -- a two-point curve -- is the natural pick. Where it sits does not \
                 matter, only which way it points.",
    curve_row: "Curve:",
    none_hint: "No curves in the document yet. Add a line and this can point along it.",
};

pub(crate) const LIGHTS_WORDS: DirectionWords = DirectionWords {
    along: "Vector",
    along_hint: "A curve whose direction, start to end, is the way to the lights. A line -- a \
                 two-point curve -- is the natural pick. Where it sits does not matter, only \
                 which way it points.",
    curve_row: "Curve:",
    none_hint: "No curves in the document yet. Add a line and this can point along it.",
};

pub(crate) const LIGHTS_ALONG_WORDS: DirectionWords = DirectionWords {
    along: "Vector",
    along_hint: "A curve whose direction, start to end, is the way the lights run. Where it sits \
                 does not matter, only which way it points.",
    curve_row: "Curve:",
    none_hint: "No curves in the document yet. Add a line and this can point along it.",
};

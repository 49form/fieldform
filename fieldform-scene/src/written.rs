// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! A field written as arithmetic: the Expression block's text and what it claims -- backlog
//! item 40, the expression field spec.
//!
//! **The text is structure.** Its tree is what both compilers lower, so editing it recompiles
//! the shader; the parameters it names are slots, so dragging one does not. The tree holds
//! parameter *ids*, as a parameter's own expression does, and the text is re-rendered when one
//! is renamed (`Expression`'s module notes say why names would not do). A file writes the text
//! alone, and a reader parses it back under the document's names once those are known -- which
//! is after the parts are read, so a node read from a file carries its text unparsed until the
//! document resolves it ([`Written::resolve`]). A compile refuses an unresolved one by name
//! rather than drawing nothing in its place.

use crate::expression::{Expression, ParseError};
use crate::graph::ParamRef;
use crate::id::ParamId;
use serde::{Deserialize, Serialize};

/// What a written field says about its value (the expression field spec §3.1).
///
/// `LowerBound` is the safe default: booleans are exact under it, tracing and pruning are safe
/// under it, and a blend that uses it announces itself. `Distance` is the opt-in that buys an
/// exact fillet radius, and the block's verify action is how it is checked.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WrittenClaim {
    /// The value is the true Euclidean distance to the surface, so a blend against it is exact.
    Distance,
    /// The value never overestimates the distance to the surface: the safe default.
    LowerBound,
}

impl WrittenClaim {
    /// The word the console's `claim=` key writes for it.
    pub fn word(self) -> &'static str {
        match self {
            WrittenClaim::Distance => "distance",
            WrittenClaim::LowerBound => "bound",
        }
    }

    /// The claim a typed word names, ignoring case and surrounding space: `distance` or `exact`,
    /// and `bound`, `lower_bound`, `lowerbound` or `lower`. `None` for any other word.
    pub fn from_word(word: &str) -> Option<Self> {
        match word.trim().to_ascii_lowercase().as_str() {
            "distance" | "exact" => Some(WrittenClaim::Distance),
            "bound" | "lower_bound" | "lowerbound" | "lower" => Some(WrittenClaim::LowerBound),
            _ => None,
        }
    }
}

/// What a written field's value is divided by, so that it never claims more room than there is.
///
/// **Measured unless somebody types one.** The divisor has to cover the steepest the text's
/// value rises anywhere in its region, and a person reckoning that by hand has left it at one,
/// reckoned it low, and divided the text by it where nothing could put it back: three documents
/// wrong three ways. So the block measures it, whenever its text, a number its text reads or its
/// region changes, and a typed number is an override for whoever knows better than the
/// measurement -- which is a measurement and not a proof, so the verify action stays.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum WrittenDivisor {
    /// The steepest slope the text reaches over its region, as the field crate measures it.
    Measured,
    /// A number somebody typed, or a parameter: taken as it stands.
    Typed(ParamRef),
}

impl WrittenDivisor {
    /// The word a file and the console write for the measured one.
    pub const MEASURED: &'static str = "measured";

    /// The reference behind a typed divisor; a measured one reads no parameter of its own.
    pub fn typed(&self) -> Option<&ParamRef> {
        match self {
            WrittenDivisor::Measured => None,
            WrittenDivisor::Typed(r) => Some(r),
        }
    }

    /// [`Self::typed`], to change.
    pub fn typed_mut(&mut self) -> Option<&mut ParamRef> {
        match self {
            WrittenDivisor::Measured => None,
            WrittenDivisor::Typed(r) => Some(r),
        }
    }

    /// Whether a typed word asks for the measured divisor: `measured`, or `auto`.
    pub fn is_measured_word(word: &str) -> bool {
        matches!(word.trim().to_ascii_lowercase().as_str(), "measured" | "auto")
    }
}

// The measured one as its word and a typed one as the reference it always was, so a document
// written before there was a choice reads as typed with nothing migrated.
impl Serialize for WrittenDivisor {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            WrittenDivisor::Measured => serializer.serialize_str(Self::MEASURED),
            WrittenDivisor::Typed(r) => r.serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for WrittenDivisor {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        use serde::de::Error as _;
        let value = serde_json::Value::deserialize(deserializer)?;
        match value.as_str() {
            Some(Self::MEASURED) => Ok(WrittenDivisor::Measured),
            Some(other) => Err(D::Error::custom(format!("a divisor is a number or \"measured\", not {other:?}"))),
            None => ParamRef::deserialize(value).map(WrittenDivisor::Typed).map_err(D::Error::custom),
        }
    }
}

/// The text of a field expression and, once the document's names have been looked up, its tree.
#[derive(Clone, Debug, PartialEq)]
pub struct Written {
    source: String,
    /// `None` for a text read from a file and not yet resolved against the document's names,
    /// and for one that did not parse the last time it was.
    parsed: Option<Expression>,
}

impl Written {
    /// A text as read from a file, not yet parsed: [`Self::resolve`] is what parses it.
    pub fn unparsed(text: impl Into<String>) -> Self {
        Self { source: text.into(), parsed: None }
    }

    /// Parses `text` in the field scope -- `x`, `y`, `z` the coordinates, every other name a
    /// parameter through `names` -- and keeps both.
    pub fn parse(text: &str, names: &dyn Fn(&str) -> Option<ParamId>) -> Result<Self, ParseError> {
        let parsed = Expression::parse_field(text, names)?;
        Ok(Self { source: parsed.source().to_string(), parsed: Some(parsed) })
    }

    /// Parses the text in place under `names`. On failure the tree is cleared and the error
    /// says where, so a text that stopped parsing -- a parameter it read was deleted -- is a
    /// block that says so rather than one drawing its last good shape.
    pub fn resolve(&mut self, names: &dyn Fn(&str) -> Option<ParamId>) -> Result<(), ParseError> {
        match Expression::parse_field(&self.source, names) {
            Ok(parsed) => {
                self.parsed = Some(parsed);
                Ok(())
            }
            Err(e) => {
                self.parsed = None;
                Err(e)
            }
        }
    }

    /// The text, as typed or as last re-rendered.
    pub fn source(&self) -> &str {
        &self.source
    }

    /// The tree, once resolved.
    pub fn expression(&self) -> Option<&Expression> {
        self.parsed.as_ref()
    }

    /// Every parameter the text reads, once resolved; none before.
    pub fn references(&self) -> Vec<ParamId> {
        self.parsed.as_ref().map(Expression::references).unwrap_or_default()
    }

    /// Writes the names `names` gives into the text -- what a rename does to every expression
    /// that read the renamed parameter. **Only the names change**: a formula laid out over
    /// several lines keeps its lines and indentation (backlog item 170), where a parameter's
    /// one-line expression is rendered afresh. An unresolved text is left as it is.
    pub fn rerender(&mut self, names: &dyn Fn(ParamId) -> String) {
        if let Some(parsed) = &mut self.parsed {
            parsed.rerender_keeping_layout(names);
            self.source = parsed.source().to_string();
        }
    }

    /// The text laid out by [`Expression::tidied`] with the names `names` gives, or `None` for a
    /// text not yet resolved.
    pub fn tidied(&self, names: &dyn Fn(ParamId) -> String, width: usize) -> Option<String> {
        self.parsed.as_ref().map(|p| p.tidied(names, width))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A measured divisor is one word in the file, and a typed one is the reference it was
    /// before there was a choice, so a document written then reads as typed with nothing moved.
    #[test]
    fn a_measured_divisor_is_written_as_its_word_and_a_typed_one_as_it_always_was() {
        let measured = serde_json::to_value(WrittenDivisor::Measured).unwrap();
        assert_eq!(measured, serde_json::json!("measured"));
        assert_eq!(serde_json::from_value::<WrittenDivisor>(measured).unwrap(), WrittenDivisor::Measured);
        let typed = WrittenDivisor::Typed(ParamRef::Literal(2.5));
        let written = serde_json::to_value(typed).unwrap();
        assert_eq!(written, serde_json::to_value(ParamRef::Literal(2.5)).unwrap(), "exactly the reference's own shape");
        assert_eq!(serde_json::from_value::<WrittenDivisor>(written).unwrap(), typed);
        assert!(serde_json::from_value::<WrittenDivisor>(serde_json::json!("steepest")).is_err(), "no other word");
        assert!(WrittenDivisor::Measured.typed().is_none() && typed.typed() == Some(&ParamRef::Literal(2.5)));
        assert!(WrittenDivisor::is_measured_word(" Measured ") && WrittenDivisor::is_measured_word("auto"));
        assert!(!WrittenDivisor::is_measured_word("2.5"));
    }

    #[test]
    fn a_written_text_resolves_under_the_documents_names_and_says_where_it_cannot() {
        let radius = ParamId::new();
        let names = |name: &str| (name == "radius").then_some(radius);
        let mut w = Written::unparsed("sqrt(x*x + y*y + z*z) - radius");
        assert!(w.expression().is_none(), "a text read from a file is not yet a tree");
        w.resolve(&names).expect("resolves");
        assert_eq!(w.references(), vec![radius]);
        assert!(w.expression().unwrap().is_spatial());
        let mut gone = Written::unparsed("x - wall");
        let err = gone.resolve(&|_| None).expect_err("wall is nobody");
        assert_eq!(err.offset, 4);
        assert!(gone.expression().is_none(), "a text that stopped parsing holds no tree");
    }

    #[test]
    fn a_rename_re_renders_the_text_and_a_claim_reads_its_words() {
        let r = ParamId::new();
        let mut w = Written::parse("x - r", &|n| (n == "r").then_some(r)).unwrap();
        w.rerender(&|_| "radius".to_string());
        assert_eq!(w.source(), "x - radius");
        assert_eq!(WrittenClaim::from_word("exact"), Some(WrittenClaim::Distance));
        assert_eq!(WrittenClaim::from_word("bound"), Some(WrittenClaim::LowerBound));
        assert_eq!(WrittenClaim::from_word("maybe"), None);
    }

    /// A rename changes the names and nothing else, so a formula laid out over lines stays laid
    /// out (backlog item 170) -- and a name inside another (`r` in `r2`) is not touched.
    #[test]
    fn a_rename_keeps_the_lines_and_spacing_the_formula_was_written_with() {
        let (r, r2) = (ParamId::new(), ParamId::new());
        let names = |n: &str| match n {
            "r" => Some(r),
            "r2" => Some(r2),
            _ => None,
        };
        let typed = "sqrt(x*x + y*y)\n    - r   // keep\n    + 0.5e1 * r2";
        // `//` is not a comment: this text does not parse, and a rename leaves it alone.
        assert!(Written::parse(typed, &names).is_err());
        let typed = "sqrt(x*x + y*y)\n    - r\n    + 0.5e1 * r2";
        let mut w = Written::parse(typed, &names).unwrap();
        w.rerender(&|id| if id == r { "radius".into() } else { "cap-2".into() });
        assert_eq!(w.source(), "sqrt(x*x + y*y)\n    - radius\n    + 0.5e1 * [cap-2]");
        let again = Written::parse(w.source(), &|n| match n {
            "radius" => Some(r),
            "cap-2" => Some(r2),
            _ => None,
        })
        .unwrap();
        assert_eq!(again.expression().unwrap().tree(), w.expression().unwrap().tree());
    }
}

// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! Arithmetic on named numbers — `boss_r = radius * 5 - 2`.
//!
//! One text field, not an operator per block: `(a + b) * c` is one expression, the way other
//! CAD packages' expression fields read, rather than an `Add` feeding a `Multiply`.
//!
//! # References are ids; the text is a rendering
//!
//! A parsed [`Expression`] holds [`ParamId`]s, never names. If a reference were the *name*
//! `wall`, renaming that parameter to `wall_thickness` would either break every expression that
//! used it or need a text rewrite that gets string boundaries right — and `wall` is a substring
//! of `wall_thickness`, which is exactly how such a rewrite goes wrong. With ids a rename costs
//! nothing, and the text is re-rendered from the tree ([`Expression::rerender`]).
//!
//! # Two scopes, one grammar
//!
//! A *parameter* expression is one number for the whole document. It may read literals and
//! other parameters, and nothing else — not a node, a field, a ramp or a point's position. A
//! value that varied with position would stop the node it drives from being a distance field,
//! and a ramp is the one construction whose rate of change is known in closed form (see
//! `ParamRef::Field`). Positions get warps, amounts get ramps, constants get expressions.
//!
//! A *field* expression (the Expression block, item 40) is the same grammar read in a second
//! scope, where `x`, `y` and `z` name the point's coordinates in the block's own frame and
//! anything else is a parameter as before. **The scope is what keeps the parameter rule true**:
//! the parameter resolver knows no coordinate, so `x` is an unknown name there exactly as it
//! always was, and nothing about the grammar decides which is which. A field written as
//! arithmetic is a source, not a parameter.
//!
//! **Angles are in degrees in both scopes.** `sin(90)` is one. `Node::Transform` stores its
//! rotation in degrees because that is a number a person types and reads back, and a `sin()`
//! that disagreed with the rotation field beside it would be a nasty surprise. So `pi` is a
//! reserved name and a parse error that says so: pasted radian code parses under a degrees
//! rule and draws plausible, wrong geometry, and a red caret is the better of the two.
//!
//! # No units
//!
//! A number is an `f64` and nothing checks dimensions: `wall * wall` is read as a length by
//! whatever consumes it. A literal means exactly what the same digits typed into a plain field
//! mean — canonical millimetres — because the fields never convert either.
//!
//! # Failure is not a number
//!
//! Division by zero, the root of a negative, an overflow: any step that is not finite makes the
//! whole expression fail ([`EvalError::NotFinite`]), and a failed expression has *no value*
//! rather than a NaN one. A NaN radius makes a field NaN everywhere, and the symptom is a blank
//! viewport a long way from the cause. Failing on the step rather than the final result is
//! deliberate: `min(1 / 0, 5)` is 5 arithmetically and a division by zero the person did not
//! mean, and saying so beats quietly picking 5.
//!
//! # The grammar
//!
//! ```text
//! expr    := term (('+' | '-') term)*
//! term    := power (('*' | '/') power)*
//! power   := unary ('^' power)?          -- right associative: 2 ^ 3 ^ 2 = 512
//! unary   := '-' unary | primary         -- binds tighter than '^': -2 ^ 2 = 4
//! primary := number | name | '(' expr ')' | function '(' expr (',' expr)* ')'
//! ```
//!
//! Functions of one argument: `abs`, `sqrt`, `floor`, `ceil`, `round`, `sin`, `cos`, `tan`,
//! `exp`, `log`, `sign`; of two: `atan2`, `mod`; of three: `clamp`; of two or more: `min`,
//! `max`. Trigonometry takes and gives **degrees**. `mod` is the floored remainder, which keeps
//! the sign of its second argument, so a tiling written with it tiles the negative side too;
//! `log` is the natural logarithm. Deliberately absent: comparisons, conditionals (`min`, `max`,
//! `clamp` and `sign` are what to reach for instead) and constants such as `pi`.

use crate::id::ParamId;
use crate::Axis;

mod program;
pub use program::Program;

/// An expression as typed, parsed, with the text kept beside the tree for display.
///
/// The tree is the truth and the text is derived from it after a rename; between renames the
/// text is what was typed, spacing and all, because a person expects to see their own writing.
#[derive(Clone, Debug, PartialEq)]
pub struct Expression {
    source: String,
    expr: Expr,
}

/// The point's coordinates are named by the one `Axis` the document has (D9: a pattern's axis
/// and a coordinate are the same three letters), read here in lower case.
impl Axis {
    /// The axis as a lower-case letter, which is what a field expression calls the coordinate.
    pub fn letter(self) -> &'static str {
        match self {
            Axis::X => "x",
            Axis::Y => "y",
            Axis::Z => "z",
        }
    }

    fn named(name: &str) -> Option<Self> {
        match name {
            "x" => Some(Axis::X),
            "y" => Some(Axis::Y),
            "z" => Some(Axis::Z),
            _ => None,
        }
    }
}

/// What a name resolves to: a parameter in either scope, a coordinate in the field scope only.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Name {
    /// A parameter, by id.
    Param(ParamId),
    /// One of the point's coordinates in the block's own frame.
    Coord(Axis),
}

/// The parsed tree. References are ids — see the module notes.
#[derive(Clone, Debug, PartialEq)]
pub enum Expr {
    /// A number as typed, with no unit: millimetres wherever the same digits in a plain field
    /// would be.
    Number(f64),
    /// A parameter's value, by id.
    Param(ParamId),
    /// The point's coordinate: only a field expression ever holds one.
    Coord(Axis),
    /// A unary minus: the negation of what it holds.
    Neg(Box<Expr>),
    /// An operator between its left operand and its right.
    Binary(BinOp, Box<Expr>, Box<Expr>),
    /// A function applied to its arguments, in the order written.
    Call(Function, Vec<Expr>),
}

/// An arithmetic operator between two operands.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum BinOp {
    /// `+`.
    Add,
    /// `-`: the left less the right.
    Sub,
    /// `*`.
    Mul,
    /// `/`: the left over the right; by nought, the expression fails.
    Div,
    /// `^`: the left raised to the right, right associative.
    Pow,
}

/// The functions known. See the module notes for what is deliberately not here.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Function {
    /// The size of a number.
    Abs,
    /// The least of two or more.
    Min,
    /// The greatest of two or more.
    Max,
    /// The square root; of a negative it is not a number, and the expression fails.
    Sqrt,
    /// Down to a whole number.
    Floor,
    /// Up to a whole number.
    Ceil,
    /// To the nearest whole number, halves away from nought.
    Round,
    /// Degrees in, as every angle here is.
    Sin,
    /// Degrees in.
    Cos,
    /// Degrees in.
    Tan,
    /// Degrees out: `atan2(y, x)`.
    Atan2,
    /// e to the power.
    Exp,
    /// Natural.
    Log,
    /// Minus one, nought or one.
    Sign,
    /// `clamp(v, lo, hi)`.
    Clamp,
    /// The floored remainder, `a − b·floor(a / b)`: it keeps the sign of `b`, so a tiling
    /// written with it tiles the negative side too. The same on the CPU and in the shader.
    Mod,
}

impl Function {
    /// Every function, in the order the help lists them.
    pub const ALL: [Function; 16] = [
        Function::Abs,
        Function::Min,
        Function::Max,
        Function::Sqrt,
        Function::Floor,
        Function::Ceil,
        Function::Round,
        Function::Sin,
        Function::Cos,
        Function::Tan,
        Function::Atan2,
        Function::Exp,
        Function::Log,
        Function::Sign,
        Function::Clamp,
        Function::Mod,
    ];

    /// What the help says beside it.
    pub fn describes(self) -> &'static str {
        match self {
            Function::Abs => "the size of a number",
            Function::Min => "the least of two or more",
            Function::Max => "the greatest of two or more",
            Function::Sqrt => "the square root",
            Function::Floor => "down to a whole number",
            Function::Ceil => "up to a whole number",
            Function::Round => "to the nearest whole number, halves away from nought",
            Function::Sin => "sine of an angle in degrees",
            Function::Cos => "cosine of an angle in degrees",
            Function::Tan => "tangent of an angle in degrees",
            Function::Atan2 => "the angle of (y, x) in degrees",
            Function::Exp => "e to the power",
            Function::Log => "the natural logarithm",
            Function::Sign => "-1, 0 or 1",
            Function::Clamp => "clamp(v, lo, hi): v held between lo and hi",
            Function::Mod => "mod(a, b): the floored remainder, with b's sign",
        }
    }
}

/// Why a text is not an expression, and where it stopped being one.
///
/// `offset` counts characters from zero, which is what a caret in a text field wants; the
/// message says "column" and counts from one, which is what a person wants.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{message} at column {}", .offset + 1)]
pub struct ParseError {
    /// Where it stopped being an expression, in characters from nought.
    pub offset: usize,
    /// What was wrong there, said for a person.
    pub message: String,
}

/// Why an expression has no value.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum EvalError {
    /// The step named — `5 / 0`, `sqrt(-4)`, `10 ^ 400` — did not produce a finite number.
    #[error("{0} is not a number")]
    NotFinite(String),
    /// A parameter it reads has no value of its own.
    #[error("a parameter it reads has no value")]
    Unresolved(ParamId),
}

impl Expression {
    /// Parses `text`, resolving every name through `names`.
    ///
    /// A name `names` does not know is a parse error at that name, not a reference left to
    /// fail later: an expression that is stored is one whose every reference exists.
    pub fn parse(
        text: &str,
        names: &dyn Fn(&str) -> Option<ParamId>,
    ) -> Result<Self, ParseError> {
        // The parameter scope: every name is a parameter or nothing, so `x` is unknown here.
        Self::parse_in(text, &|name| names(name).map(Name::Param))
    }

    /// Parses `text` in the field scope: `x`, `y` and `z` are the point's coordinates, and
    /// every other name resolves through `names` as a parameter.
    pub fn parse_field(
        text: &str,
        names: &dyn Fn(&str) -> Option<ParamId>,
    ) -> Result<Self, ParseError> {
        Self::parse_in(text, &|name| match Axis::named(name) {
            Some(axis) => Some(Name::Coord(axis)),
            None => names(name).map(Name::Param),
        })
    }

    /// Parses `text` with `names` saying what each name is: the one parser both scopes use.
    pub fn parse_in(text: &str, names: &dyn Fn(&str) -> Option<Name>) -> Result<Self, ParseError> {
        let tokens = lex(text)?;
        let mut parser = Parser { tokens, at: 0, names };
        let expr = parser.expr()?;
        if !matches!(parser.peek(), Token::End) {
            return Err(ParseError {
                offset: parser.offset(),
                message: format!("unexpected {}", parser.peek().describe()),
            });
        }
        Ok(Self { source: text.trim().to_string(), expr })
    }

    /// The text, as typed or as last re-rendered.
    pub fn source(&self) -> &str {
        &self.source
    }

    /// The parsed tree, for the two compilers that lower a field expression.
    pub fn tree(&self) -> &Expr {
        &self.expr
    }

    /// Whether any coordinate is read: a field expression, as against a parameter's.
    pub fn is_spatial(&self) -> bool {
        self.expr.is_spatial()
    }

    /// Every parameter this reads, each once, in a stable order.
    pub fn references(&self) -> Vec<ParamId> {
        let mut out = Vec::new();
        self.expr.collect_references(&mut out);
        out.sort();
        out.dedup();
        out
    }

    /// The value, given a value for each parameter it reads.
    pub(crate) fn evaluate(&self, lookup: &dyn Fn(ParamId) -> Option<f64>) -> Result<f64, EvalError> {
        self.expr.evaluate(lookup, None)
    }

    /// The value at a point of a field expression, with every parameter it reads resolved by
    /// `lookup`. A step that is not finite is `Err`, as a parameter's is: a written field that
    /// takes `log` of a negative somewhere in its region has no value there, and the verify
    /// action counts those rather than the march meeting a NaN.
    pub fn evaluate_at(&self, lookup: &dyn Fn(ParamId) -> Option<f64>, at: [f64; 3]) -> Result<f64, EvalError> {
        self.expr.evaluate(lookup, Some(at))
    }

    /// The tree written out with the names `names` gives, parenthesised where the tree needs
    /// it and nowhere else. Parsing the result gives the same tree back.
    ///
    /// Public for a copy between documents, where the ids change as well as the names: the text
    /// is rendered with the names the copies will have and parsed again among them, which is the
    /// one way to point a tree at new ids without a second walk over it.
    pub fn rendered(&self, names: &dyn Fn(ParamId) -> String) -> String {
        self.expr.render(names)
    }

    /// Replaces the text with a fresh rendering — what a rename does to every expression that
    /// read the renamed parameter.
    pub(crate) fn rerender(&mut self, names: &dyn Fn(ParamId) -> String) {
        self.source = self.rendered(names);
    }

    /// A rename that keeps the text as it was typed, with only the names changed: what a field
    /// expression laid out over several lines needs, where a fresh rendering would put it back on
    /// one (backlog item 170). Falls back to the fresh rendering if the text and the tree do not
    /// line up, which they always do for a text parsed into this tree.
    pub(crate) fn rerender_keeping_layout(&mut self, names: &dyn Fn(ParamId) -> String) {
        self.source = renamed_in_place(&self.source, &self.expr, names).unwrap_or_else(|| self.rendered(names));
    }

    /// The tree written out with line breaks, for an editor's Tidy (backlog item 170): on one
    /// line when it fits in `width` characters, and otherwise broken at its loosest operators --
    /// each further operand of a sum on its own line, an operator first and indented under the
    /// first -- and inside a call too long for its line, one argument a line. Parenthesised as
    /// [`Self::rendered`] is, so parsing it gives the same tree back.
    pub fn tidied(&self, names: &dyn Fn(ParamId) -> String, width: usize) -> String {
        self.expr.pretty(names, 0, width.max(8))
    }
}

impl Expr {
    fn is_spatial(&self) -> bool {
        match self {
            Expr::Number(_) | Expr::Param(_) => false,
            Expr::Coord(_) => true,
            Expr::Neg(x) => x.is_spatial(),
            Expr::Binary(_, l, r) => l.is_spatial() || r.is_spatial(),
            Expr::Call(_, args) => args.iter().any(Expr::is_spatial),
        }
    }
    fn collect_references(&self, out: &mut Vec<ParamId>) {
        match self {
            Expr::Number(_) | Expr::Coord(_) => {}
            Expr::Param(id) => out.push(*id),
            Expr::Neg(x) => x.collect_references(out),
            Expr::Binary(_, l, r) => {
                l.collect_references(out);
                r.collect_references(out);
            }
            Expr::Call(_, args) => args.iter().for_each(|a| a.collect_references(out)),
        }
    }

    fn evaluate(&self, lookup: &dyn Fn(ParamId) -> Option<f64>, at: Option<[f64; 3]>) -> Result<f64, EvalError> {
        match self {
            Expr::Number(v) => Ok(*v),
            Expr::Param(id) => lookup(*id).ok_or(EvalError::Unresolved(*id)),
            // Only a field expression holds one, and only a field evaluation hands a point in;
            // a parameter's resolver cannot make a coordinate, so this arm is never reached from
            // the parameter scope, and reads as a step with no value if it ever were.
            Expr::Coord(axis) => match at {
                Some(p) => Ok(p[*axis as usize]),
                None => Err(EvalError::NotFinite(axis.letter().to_string())),
            },
            Expr::Neg(x) => Ok(-x.evaluate(lookup, at)?),
            Expr::Binary(op, l, r) => {
                let a = l.evaluate(lookup, at)?;
                let b = r.evaluate(lookup, at)?;
                finite(op.apply(a, b), || format!("{} {} {}", number(a), op.symbol(), number(b)))
            }
            Expr::Call(function, args) => {
                let values = args
                    .iter()
                    .map(|a| a.evaluate(lookup, at))
                    .collect::<Result<Vec<f64>, EvalError>>()?;
                finite(function.apply(&values), || {
                    let shown: Vec<String> = values.iter().map(|v| number(*v)).collect();
                    format!("{}({})", function.name(), shown.join(", "))
                })
            }
        }
    }

    /// How tightly this binds, for deciding where a rendering needs parentheses. Higher binds
    /// tighter; a leaf or a call never needs them.
    fn precedence(&self) -> u8 {
        match self {
            Expr::Binary(op, ..) => op.precedence(),
            Expr::Neg(_) => 4,
            Expr::Number(_) | Expr::Param(_) | Expr::Coord(_) | Expr::Call(..) => 5,
        }
    }

    fn render(&self, names: &dyn Fn(ParamId) -> String) -> String {
        match self {
            Expr::Number(v) => number(*v),
            Expr::Param(id) => name_in_expression(&names(*id)),
            Expr::Coord(axis) => axis.letter().to_string(),
            Expr::Neg(x) => {
                let inner = x.render(names);
                // `-(a + b)` and `-(-a)`: anything that is not a leaf goes in parentheses, so a
                // minus reads as applying to the whole of it.
                if x.precedence() < 5 { format!("-({inner})") } else { format!("-{inner}") }
            }
            Expr::Binary(op, l, r) => {
                let p = op.precedence();
                // A looser child always needs them. The power is right-associative, so a power on
                // its *left* needs them — `(2 ^ 3) ^ 2` — and a negation there gets them for
                // legibility even though the grammar would read `-2 ^ 2` the same way. Every
                // other operator associates left, so an equal child on the *right* needs them:
                // `2 - (3 - 4)`, `2 / (3 / 4)`.
                let left_needs = l.precedence() < p
                    || (*op == BinOp::Pow && (l.precedence() == p || matches!(**l, Expr::Neg(_))));
                let right_needs = r.precedence() < p || (r.precedence() == p && *op != BinOp::Pow);
                let left = wrap(l.render(names), left_needs);
                let right = wrap(r.render(names), right_needs);
                format!("{left} {} {right}", op.symbol())
            }
            Expr::Call(function, args) => {
                let inner: Vec<String> = args.iter().map(|a| a.render(names)).collect();
                format!("{}({})", function.name(), inner.join(", "))
            }
        }
    }
}

impl Expr {
    /// [`Self::render`] laid out over lines for [`Expression::tidied`]: `indent` is the column
    /// this starts at, so the lines after the first are written from there.
    fn pretty(&self, names: &dyn Fn(ParamId) -> String, indent: usize, width: usize) -> String {
        let flat = self.render(names);
        if indent + flat.chars().count() <= width {
            return flat;
        }
        let pad = |n: usize| " ".repeat(n);
        match self {
            // A run of operators of one precedence, read as the parser built it: the left child
            // of each is the run so far. The power is not broken -- it is never long on its own.
            Expr::Binary(op, ..) if *op != BinOp::Pow => {
                let p = op.precedence();
                let mut rest: Vec<(BinOp, &Expr)> = Vec::new();
                let mut first = self;
                while let Expr::Binary(o, l, r) = first
                    && *o != BinOp::Pow
                    && o.precedence() == p
                {
                    rest.push((*o, r));
                    first = l;
                }
                rest.reverse();
                // As `render` decides: a looser child needs parentheses on either side, and an
                // equal one on the right, since these operators associate left.
                let operand = |e: &Expr, needs: bool, at: usize| {
                    if needs { format!("({})", e.pretty(names, at + 1, width.saturating_sub(1))) } else { e.pretty(names, at, width) }
                };
                let mut out = operand(first, first.precedence() < p, indent);
                for (o, r) in rest {
                    let at = indent + 2;
                    out.push('\n');
                    out.push_str(&pad(at));
                    out.push_str(o.symbol());
                    out.push(' ');
                    out.push_str(&operand(r, r.precedence() <= p, at + o.symbol().len() + 1));
                }
                out
            }
            Expr::Call(function, args) => {
                let inner = indent + 4;
                // Each argument but the last is followed by its comma, so it has one less to fit.
                let last = args.len().saturating_sub(1);
                let lines: Vec<String> = args
                    .iter()
                    .enumerate()
                    .map(|(i, a)| format!("{}{}", pad(inner), a.pretty(names, inner, if i < last { width.saturating_sub(1) } else { width })))
                    .collect();
                format!("{}(\n{}\n{})", function.name(), lines.join(",\n"), pad(indent))
            }
            Expr::Neg(x) if x.precedence() < 5 => format!("-({})", x.pretty(names, indent + 2, width.saturating_sub(1))),
            _ => flat,
        }
    }
}

fn wrap(text: String, needs: bool) -> String {
    if needs { format!("({text})") } else { text }
}

/// Letters, digits and underscores, not starting with a digit: a name an expression says
/// bare. Any other name it says in square brackets.
pub(crate) fn is_identifier(name: &str) -> bool {
    let mut chars = name.chars();
    matches!(chars.next(), Some(c) if c == '_' || c.is_ascii_alphabetic())
        && chars.all(|c| c == '_' || c.is_ascii_alphanumeric())
}

/// A parameter's name as an expression writes it: bare when it is an identifier, in square
/// brackets when it is not -- `[cap-1] * 2` -- which the lexer reads back as one name. So a
/// name is a label and never arithmetic: `cap-1` the name and `cap - 1` the difference are
/// told apart by the brackets, not by refusing the dash.
pub(crate) fn name_in_expression(name: &str) -> String {
    if is_identifier(name) { name.to_string() } else { format!("[{name}]") }
}

fn finite(value: f64, step: impl FnOnce() -> String) -> Result<f64, EvalError> {
    if value.is_finite() { Ok(value) } else { Err(EvalError::NotFinite(step())) }
}

/// A number as it is written back: `23` rather than `23.0`, so a rendered expression reads
/// as something a person would have typed.
fn number(v: f64) -> String {
    format!("{v}")
}

impl BinOp {
    fn symbol(self) -> &'static str {
        match self {
            BinOp::Add => "+",
            BinOp::Sub => "-",
            BinOp::Mul => "*",
            BinOp::Div => "/",
            BinOp::Pow => "^",
        }
    }

    fn precedence(self) -> u8 {
        match self {
            BinOp::Add | BinOp::Sub => 1,
            BinOp::Mul | BinOp::Div => 2,
            BinOp::Pow => 3,
        }
    }

    fn apply(self, a: f64, b: f64) -> f64 {
        match self {
            BinOp::Add => a + b,
            BinOp::Sub => a - b,
            BinOp::Mul => a * b,
            BinOp::Div => a / b,
            BinOp::Pow => a.powf(b),
        }
    }
}

impl Function {
    fn named(name: &str) -> Option<Self> {
        Function::ALL.into_iter().find(|f| f.name() == name)
    }

    /// What an expression calls it: `abs`, `atan2` and so on, always lower case.
    pub fn name(self) -> &'static str {
        match self {
            Function::Abs => "abs",
            Function::Min => "min",
            Function::Max => "max",
            Function::Sqrt => "sqrt",
            Function::Floor => "floor",
            Function::Ceil => "ceil",
            Function::Round => "round",
            Function::Sin => "sin",
            Function::Cos => "cos",
            Function::Tan => "tan",
            Function::Atan2 => "atan2",
            Function::Exp => "exp",
            Function::Log => "log",
            Function::Sign => "sign",
            Function::Clamp => "clamp",
            Function::Mod => "mod",
        }
    }

    /// How many arguments it takes: a fixed count, or `None` for two or more.
    pub fn arity(self) -> Option<usize> {
        match self {
            Function::Min | Function::Max => None,
            Function::Atan2 | Function::Mod => Some(2),
            Function::Clamp => Some(3),
            _ => Some(1),
        }
    }
    fn check_arity(self, given: usize) -> Result<(), String> {
        match self.arity() {
            None if given < 2 => Err(format!("{} takes at least two arguments", self.name())),
            None => Ok(()),
            Some(1) if given != 1 => Err(format!("{} takes one argument", self.name())),
            Some(n) if given != n => Err(format!("{} takes {n} arguments", self.name())),
            Some(_) => Ok(()),
        }
    }

    fn apply(self, args: &[f64]) -> f64 {
        match self {
            Function::Abs => args[0].abs(),
            Function::Min => args.iter().copied().fold(f64::INFINITY, f64::min),
            Function::Max => args.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            Function::Sqrt => args[0].sqrt(),
            Function::Floor => args[0].floor(),
            Function::Ceil => args[0].ceil(),
            // Half away from zero, which is what `f64::round` does and what a person expects
            // of `round(2.5)`; banker's rounding would read as a bug here.
            Function::Round => args[0].round(),
            Function::Sin => args[0].to_radians().sin(),
            Function::Cos => args[0].to_radians().cos(),
            Function::Tan => args[0].to_radians().tan(),
            Function::Atan2 => args[0].atan2(args[1]).to_degrees(),
            Function::Exp => args[0].exp(),
            Function::Log => args[0].ln(),
            // Nought at nought, which `f64::signum` does not give (it answers one).
            Function::Sign => {
                if args[0] > 0.0 { 1.0 } else if args[0] < 0.0 { -1.0 } else { 0.0 }
            }
            Function::Clamp => args[0].max(args[1]).min(args[2]),
            Function::Mod => args[0] - args[1] * (args[0] / args[1]).floor(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
enum Token {
    Number(f64),
    Ident(String),
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    Open,
    Close,
    Comma,
    End,
}

impl Token {
    fn describe(&self) -> String {
        match self {
            Token::Number(v) => format!("`{}`", number(*v)),
            Token::Ident(s) => format!("`{s}`"),
            Token::Plus => "`+`".into(),
            Token::Minus => "`-`".into(),
            Token::Star => "`*`".into(),
            Token::Slash => "`/`".into(),
            Token::Caret => "`^`".into(),
            Token::Open => "`(`".into(),
            Token::Close => "`)`".into(),
            Token::Comma => "`,`".into(),
            Token::End => "the end".into(),
        }
    }
}

/// Splits the text into tokens, each with the character offset it starts at: the scan, stopped
/// at the first piece of text that is not part of an expression.
fn lex(text: &str) -> Result<Vec<(Token, usize)>, ParseError> {
    let scanned = scan(text);
    let mut out = Vec::with_capacity(scanned.len() + 1);
    for piece in scanned {
        match piece.token {
            Ok(token) => out.push((token, piece.start)),
            Err(message) => return Err(ParseError { offset: piece.start, message }),
        }
    }
    out.push((Token::End, text.chars().count()));
    Ok(out)
}

/// One piece of a text as the scanner read it: a token, or why the characters it covers are not
/// part of an expression. Offsets are characters from nought, `end` exclusive.
struct Scanned {
    token: Result<Token, String>,
    start: usize,
    end: usize,
}

/// **The one reading of a text into tokens**, for the parser and for an editor that colours it
/// (backlog item 170): every piece of the text in order, whitespace skipped -- line breaks
/// included, so a formula may be laid out over several lines -- and a piece that is not part of
/// an expression recorded where it stands and stepped over, so the colouring of a text with a
/// mistake in it goes on past the mistake. The parser stops at the first such piece.
fn scan(text: &str) -> Vec<Scanned> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut at = 0;
    while at < chars.len() {
        let c = chars[at];
        let start = at;
        if c.is_whitespace() {
            at += 1;
            continue;
        }
        let single = match c {
            '+' => Some(Token::Plus),
            '-' => Some(Token::Minus),
            '*' => Some(Token::Star),
            '/' => Some(Token::Slash),
            '^' => Some(Token::Caret),
            '(' => Some(Token::Open),
            ')' => Some(Token::Close),
            ',' => Some(Token::Comma),
            _ => None,
        };
        if let Some(token) = single {
            at += 1;
            out.push(Scanned { token: Ok(token), start, end: at });
            continue;
        }
        let starts_number =
            c.is_ascii_digit() || (c == '.' && chars.get(at + 1).is_some_and(|d| d.is_ascii_digit()));
        if starts_number {
            while at < chars.len() && (chars[at].is_ascii_digit() || chars[at] == '.') {
                at += 1;
            }
            // An exponent only if digits follow it, so `2e` is the number 2 and a stray `e`
            // rather than a malformed number.
            if at < chars.len() && (chars[at] == 'e' || chars[at] == 'E') {
                let mut probe = at + 1;
                if probe < chars.len() && (chars[probe] == '+' || chars[probe] == '-') {
                    probe += 1;
                }
                if probe < chars.len() && chars[probe].is_ascii_digit() {
                    at = probe;
                    while at < chars.len() && chars[at].is_ascii_digit() {
                        at += 1;
                    }
                }
            }
            let text: String = chars[start..at].iter().collect();
            let token = match text.parse::<f64>() {
                Err(_) => Err(format!("`{text}` is not a number")),
                // `1e999` parses as infinity, which is refused here rather than allowed to fail
                // at evaluation as "inf is not a number" — the mistake is in the text.
                Ok(value) if !value.is_finite() => Err(format!("`{text}` is too large")),
                Ok(value) => Ok(Token::Number(value)),
            };
            out.push(Scanned { token, start, end: at });
            continue;
        }
        if c == '_' || c.is_ascii_alphabetic() {
            while at < chars.len() && (chars[at] == '_' || chars[at].is_ascii_alphanumeric()) {
                at += 1;
            }
            out.push(Scanned { token: Ok(Token::Ident(chars[start..at].iter().collect())), start, end: at });
            continue;
        }
        // A name an expression could not otherwise say -- `[cap-1]`, `[wall 2]` -- in square
        // brackets, which is what the renderer writes for one. Everything up to the closing
        // bracket is the name.
        if c == '[' {
            let Some(close) = chars[at + 1..].iter().position(|&d| d == ']').map(|p| at + 1 + p)
            else {
                // The rest of the text is the unclosed name: nothing after it can be read.
                out.push(Scanned { token: Err("`[` without a closing `]`".into()), start, end: chars.len() });
                break;
            };
            let name: String = chars[at + 1..close].iter().collect();
            at = close + 1;
            let token = if name.trim().is_empty() { Err("`[]` names nothing".into()) } else { Ok(Token::Ident(name)) };
            out.push(Scanned { token, start, end: at });
            continue;
        }
        at += 1;
        out.push(Scanned { token: Err(format!("`{c}` is not part of an expression")), start, end: at });
    }
    out
}

/// What a piece of a formula is, for an editor to colour it (backlog item 170). Read off the
/// scanner and the names the parser would look up, so the colouring and the parse never
/// disagree about what a piece of text is.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Piece {
    /// A number as typed.
    Number,
    /// `x`, `y` or `z` in a field expression.
    Coord,
    /// A name followed by `(` that is one of [`Function::ALL`].
    Function,
    /// A name that is one of the document's parameters.
    Param,
    /// A name that is none of those -- `foo`, `pi`, a function that does not exist -- which the
    /// parser refuses where it stands.
    Unknown,
    /// `+`, `-`, `*`, `/` or `^`.
    Operator,
    /// `(`.
    Open,
    /// `)`.
    Close,
    /// `,` between a function's arguments.
    Comma,
    /// Characters that are not part of an expression at all: `$`, `1.2.3`, an unclosed `[`.
    Invalid,
}

/// One coloured stretch of a formula: characters `start..end` from nought, and what they are.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Highlight {
    /// The first character, from nought.
    pub start: usize,
    /// One past the last character.
    pub end: usize,
    /// What the stretch is.
    pub piece: Piece,
}

/// Every piece of `text` in order with what it is, `names` saying what each name resolves to as
/// it does for [`Expression::parse_in`]. Whitespace is not a piece. Never fails: a text with a
/// mistake in it is coloured up to and past the mistake, which is marked [`Piece::Unknown`] or
/// [`Piece::Invalid`].
pub fn highlight_in(text: &str, names: &dyn Fn(&str) -> Option<Name>) -> Vec<Highlight> {
    let scanned = scan(text);
    let mut out = Vec::with_capacity(scanned.len());
    for (i, piece) in scanned.iter().enumerate() {
        let next_opens = matches!(scanned.get(i + 1).map(|n| &n.token), Some(Ok(Token::Open)));
        let kind = match &piece.token {
            Err(_) => Piece::Invalid,
            Ok(Token::Number(_)) => Piece::Number,
            Ok(Token::Ident(name)) if next_opens => {
                if Function::named(name).is_some() { Piece::Function } else { Piece::Unknown }
            }
            // `pi` is refused before any lookup, as the parser refuses it.
            Ok(Token::Ident(name)) if name == "pi" => Piece::Unknown,
            Ok(Token::Ident(name)) => match names(name) {
                Some(Name::Param(_)) => Piece::Param,
                Some(Name::Coord(_)) => Piece::Coord,
                None => Piece::Unknown,
            },
            Ok(Token::Plus | Token::Minus | Token::Star | Token::Slash | Token::Caret) => Piece::Operator,
            Ok(Token::Open) => Piece::Open,
            Ok(Token::Close) => Piece::Close,
            Ok(Token::Comma) => Piece::Comma,
            Ok(Token::End) => continue,
        };
        out.push(Highlight { start: piece.start, end: piece.end, piece: kind });
    }
    out
}

/// [`highlight_in`] in the field scope: `x`, `y` and `z` the coordinates, every other name a
/// parameter through `names` -- the scope [`Expression::parse_field`] reads.
pub fn highlight_field(text: &str, names: &dyn Fn(&str) -> Option<ParamId>) -> Vec<Highlight> {
    highlight_in(text, &|name| match Axis::named(name) {
        Some(axis) => Some(Name::Coord(axis)),
        None => names(name).map(Name::Param),
    })
}

/// The character where the piece the parser stopped at ends, for underlining the whole of it
/// rather than its first character: the scanned piece starting at `offset`, or one character
/// on (or nothing, at the end of the text).
pub fn parse_error_end(text: &str, offset: usize) -> usize {
    let len = text.chars().count();
    scan(text).iter().find(|p| p.start == offset).map_or((offset + 1).min(len), |p| p.end)
}

/// The text with each parameter's name replaced by the one `names` gives, **every other
/// character kept as typed** -- line breaks, indentation, spacing, the way numbers were
/// written -- so a rename leaves a laid-out formula laid out. `None` when the text's names and
/// numbers do not line up one for one with the tree's leaves, which a text parsed into this
/// tree always does; the caller then renders afresh.
///
/// The tree's leaves, read left to right, are the text's numbers and names in the order they
/// were written: no rule of the grammar reorders an operand, folds a constant or drops one.
fn renamed_in_place(source: &str, tree: &Expr, names: &dyn Fn(ParamId) -> String) -> Option<String> {
    fn leaves<'a>(e: &'a Expr, out: &mut Vec<&'a Expr>) {
        match e {
            Expr::Number(_) | Expr::Param(_) | Expr::Coord(_) => out.push(e),
            Expr::Neg(x) => leaves(x, out),
            Expr::Binary(_, l, r) => {
                leaves(l, out);
                leaves(r, out);
            }
            Expr::Call(_, args) => args.iter().for_each(|a| leaves(a, out)),
        }
    }
    let mut tree_leaves = Vec::new();
    leaves(tree, &mut tree_leaves);
    let scanned = scan(source);
    let text_leaves: Vec<&Scanned> = scanned
        .iter()
        .enumerate()
        .filter(|(i, p)| match &p.token {
            Ok(Token::Number(_)) => true,
            Ok(Token::Ident(_)) => !matches!(scanned.get(i + 1).map(|n| &n.token), Some(Ok(Token::Open))),
            _ => false,
        })
        .map(|(_, p)| p)
        .collect();
    if text_leaves.len() != tree_leaves.len() {
        return None;
    }
    let chars: Vec<char> = source.chars().collect();
    let mut out = String::with_capacity(source.len());
    let mut at = 0;
    for (piece, leaf) in text_leaves.iter().zip(&tree_leaves) {
        match (&piece.token, leaf) {
            (Ok(Token::Number(_)), Expr::Number(_)) | (Ok(Token::Ident(_)), Expr::Coord(_)) => {}
            (Ok(Token::Ident(_)), Expr::Param(id)) => {
                out.extend(&chars[at..piece.start]);
                out.push_str(&name_in_expression(&names(*id)));
                at = piece.end;
            }
            _ => return None,
        }
    }
    out.extend(&chars[at..]);
    Some(out)
}

struct Parser<'a> {
    tokens: Vec<(Token, usize)>,
    at: usize,
    names: &'a dyn Fn(&str) -> Option<Name>,
}

impl Parser<'_> {
    fn peek(&self) -> &Token {
        &self.tokens[self.at].0
    }

    fn offset(&self) -> usize {
        self.tokens[self.at].1
    }

    /// Takes the current token. The end stays put, so a parser that runs off the text keeps
    /// seeing the end rather than indexing past it.
    fn bump(&mut self) -> (Token, usize) {
        let current = self.tokens[self.at].clone();
        if self.at + 1 < self.tokens.len() {
            self.at += 1;
        }
        current
    }

    fn expr(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.term()?;
        loop {
            let op = match self.peek() {
                Token::Plus => BinOp::Add,
                Token::Minus => BinOp::Sub,
                _ => return Ok(lhs),
            };
            self.bump();
            let rhs = self.term()?;
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(rhs));
        }
    }

    fn term(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.power()?;
        loop {
            let op = match self.peek() {
                Token::Star => BinOp::Mul,
                Token::Slash => BinOp::Div,
                _ => return Ok(lhs),
            };
            self.bump();
            let rhs = self.power()?;
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(rhs));
        }
    }

    fn power(&mut self) -> Result<Expr, ParseError> {
        let base = self.unary()?;
        if matches!(self.peek(), Token::Caret) {
            self.bump();
            let exponent = self.power()?;
            return Ok(Expr::Binary(BinOp::Pow, Box::new(base), Box::new(exponent)));
        }
        Ok(base)
    }

    fn unary(&mut self) -> Result<Expr, ParseError> {
        if matches!(self.peek(), Token::Minus) {
            self.bump();
            return Ok(Expr::Neg(Box::new(self.unary()?)));
        }
        self.primary()
    }

    fn primary(&mut self) -> Result<Expr, ParseError> {
        let (token, offset) = self.bump();
        match token {
            Token::Number(v) => Ok(Expr::Number(v)),
            Token::Open => {
                let inner = self.expr()?;
                self.expect_close()?;
                Ok(inner)
            }
            Token::Ident(name) => {
                if matches!(self.peek(), Token::Open) {
                    let Some(function) = Function::named(&name) else {
                        return Err(ParseError {
                            offset,
                            message: format!("`{name}` is not a function"),
                        });
                    };
                    self.bump();
                    let mut args = vec![self.expr()?];
                    while matches!(self.peek(), Token::Comma) {
                        self.bump();
                        args.push(self.expr()?);
                    }
                    self.expect_close()?;
                    function
                        .check_arity(args.len())
                        .map_err(|message| ParseError { offset, message })?;
                    return Ok(Expr::Call(function, args));
                }
                // Reserved before any lookup, so a parameter called `pi` cannot smuggle radians
                // back in: the degrees rule is document-wide, and this is the half of it that
                // turns a pasted radian formula into a caret instead of a plausible wrong shape.
                if name == "pi" {
                    return Err(ParseError {
                        offset,
                        message: "angles here are in degrees; `pi` is not defined".into(),
                    });
                }
                match (self.names)(&name) {
                    Some(Name::Param(id)) => Ok(Expr::Param(id)),
                    Some(Name::Coord(axis)) => Ok(Expr::Coord(axis)),
                    None => Err(ParseError { offset, message: format!("`{name}` is not a parameter") }),
                }
            }
            Token::End => Err(ParseError { offset, message: "expected a number or a name".into() }),
            other => Err(ParseError { offset, message: format!("unexpected {}", other.describe()) }),
        }
    }

    fn expect_close(&mut self) -> Result<(), ParseError> {
        if matches!(self.peek(), Token::Close) {
            self.bump();
            Ok(())
        } else {
            Err(ParseError { offset: self.offset(), message: "expected `)`".into() })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A name table for the tests: each name is a fresh id.
    fn table(names: &[&str]) -> Vec<(String, ParamId)> {
        names.iter().map(|n| (n.to_string(), ParamId::new())).collect()
    }

    fn parse(text: &str, table: &[(String, ParamId)]) -> Result<Expression, ParseError> {
        Expression::parse(text, &|name| {
            table.iter().find(|(n, _)| n == name).map(|(_, id)| *id)
        })
    }

    /// Parses and evaluates against no parameters at all.
    fn value(text: &str) -> f64 {
        parse(text, &[]).expect(text).evaluate(&|_| None).expect(text)
    }

    #[test]
    fn precedence_and_associativity_follow_the_grammar() {
        assert_eq!(value("2 + 3 * 4"), 14.0);
        assert_eq!(value("(2 + 3) * 4"), 20.0);
        assert_eq!(value("2 ^ 3 ^ 2"), 512.0, "the power is right associative");
        assert_eq!(value("10 - 4 - 3"), 3.0, "subtraction is left associative");
        assert_eq!(value("12 / 4 / 3"), 1.0, "so is division");
        assert_eq!(value("2 * 3 ^ 2"), 18.0);
    }

    /// The convention, tested and therefore documented: the grammar reads `-2 ^ 2` as
    /// `(-2) ^ 2`, the way Excel does and Python does not. Writing `-(2 ^ 2)` gets the other.
    #[test]
    fn unary_minus_binds_tighter_than_the_power() {
        assert_eq!(value("-2 ^ 2"), 4.0);
        assert_eq!(value("-(2 ^ 2)"), -4.0);
        assert_eq!(value("2 * -3"), -6.0);
        assert_eq!(value("--2"), 2.0);
        assert_eq!(value("2 ^ -1"), 0.5);
    }

    #[test]
    fn every_function_computes_what_its_name_says() {
        assert_eq!(value("abs(-3)"), 3.0);
        assert_eq!(value("min(3, 1, 2)"), 1.0);
        assert_eq!(value("max(3, 1, 2)"), 3.0);
        assert_eq!(value("sqrt(16)"), 4.0);
        assert_eq!(value("floor(2.7)"), 2.0);
        assert_eq!(value("ceil(2.1)"), 3.0);
        assert_eq!(value("round(2.5)"), 3.0, "half away from zero");
        assert_eq!(value("round(-2.5)"), -3.0);
        assert_eq!(value("min(2, 3) + max(4, 5)"), 7.0);
    }

    #[test]
    fn numbers_take_decimals_and_exponents() {
        assert_eq!(value("1.5e2"), 150.0);
        assert_eq!(value(".5"), 0.5);
        assert_eq!(value("2e-1"), 0.2);
        assert_eq!(value("2E+1"), 20.0);
    }

    #[test]
    fn a_parse_error_says_what_and_where() {
        let table = table(&["a"]);
        let err = |text: &str| parse(text, &table).expect_err(text);
        assert_eq!(err("2 +"), ParseError { offset: 3, message: "expected a number or a name".into() });
        assert_eq!(err("(2 + 3"), ParseError { offset: 6, message: "expected `)`".into() });
        assert_eq!(err("2 + 3)"), ParseError { offset: 5, message: "unexpected `)`".into() });
        assert_eq!(err("foo + 1"), ParseError { offset: 0, message: "`foo` is not a parameter".into() });
        assert_eq!(err("a + foo(1)"), ParseError { offset: 4, message: "`foo` is not a function".into() });
        assert_eq!(err("abs(1, 2)"), ParseError { offset: 0, message: "abs takes one argument".into() });
        assert_eq!(err("min(1)"), ParseError { offset: 0, message: "min takes at least two arguments".into() });
        assert_eq!(err(""), ParseError { offset: 0, message: "expected a number or a name".into() });
        assert_eq!(err("2 x"), ParseError { offset: 2, message: "unexpected `x`".into() });
        assert_eq!(err("2 $ 3"), ParseError { offset: 2, message: "`$` is not part of an expression".into() });
        assert_eq!(err("1.2.3"), ParseError { offset: 0, message: "`1.2.3` is not a number".into() });
        assert_eq!(err("1e999"), ParseError { offset: 0, message: "`1e999` is too large".into() });
        assert_eq!(err("2 +").to_string(), "expected a number or a name at column 4");
    }

    /// The field scope: `x`, `y`, `z` are the point, a name is a parameter, and the functions
    /// item 40 adds compute what their names say -- in degrees, with the floored `mod` and a
    /// `sign` that is nought at nought.
    #[test]
    fn a_field_expression_reads_the_point_and_every_added_function_computes_what_its_name_says() {
        let table = table(&["r"]);
        let names = |name: &str| table.iter().find(|(n, _)| n == name).map(|(_, id)| *id);
        let at = |text: &str, p: [f64; 3]| {
            Expression::parse_field(text, &names)
                .expect(text)
                .evaluate_at(&|_| Some(5.0), p)
                .expect(text)
        };
        assert_eq!(at("sqrt(x*x + y*y + z*z) - r", [3.0, 4.0, 0.0]), 0.0);
        assert!(Expression::parse_field("x - r", &names).unwrap().is_spatial());
        assert!(!Expression::parse_field("2 * r", &names).unwrap().is_spatial());
        assert!((at("sin(90)", [0.0; 3]) - 1.0).abs() < 1e-12, "degrees");
        assert!((at("cos(180)", [0.0; 3]) + 1.0).abs() < 1e-12);
        assert!((at("tan(45)", [0.0; 3]) - 1.0).abs() < 1e-12);
        assert!((at("atan2(1, 1)", [0.0; 3]) - 45.0).abs() < 1e-12, "degrees out");
        assert!((at("exp(1)", [0.0; 3]) - std::f64::consts::E).abs() < 1e-12);
        assert!((at("log(exp(2))", [0.0; 3]) - 2.0).abs() < 1e-12, "natural");
        assert_eq!(at("sign(-3)", [0.0; 3]), -1.0);
        assert_eq!(at("sign(0)", [0.0; 3]), 0.0, "nought at nought");
        assert_eq!(at("clamp(x, 1, 2)", [9.0, 0.0, 0.0]), 2.0);
        assert_eq!(at("mod(7, 3)", [0.0; 3]), 1.0);
        assert_eq!(at("mod(-7, 3)", [0.0; 3]), 2.0, "the floored remainder keeps the divisor's sign");
        assert_eq!(at("mod(7, -3)", [0.0; 3]), -2.0);
        assert_eq!(at("mod(x, 10)", [-25.0, 0.0, 0.0]), 5.0, "a tiling written with it tiles the negative side");
        for f in Function::ALL {
            assert_eq!(Function::named(f.name()), Some(f), "{} is in the table under its name", f.name());
        }
    }

    /// The two halves of the degrees ruling, and the scope split that keeps the parameter spec
    /// true: `pi` is refused with the reason in both scopes, a parameter expression does not
    /// know `x`, and a parameter called `x` cannot shadow the coordinate in the field scope.
    #[test]
    fn pi_is_refused_with_a_word_about_degrees_and_a_parameter_expression_still_refuses_x() {
        let table = table(&["x", "wall"]);
        let names = |name: &str| table.iter().find(|(n, _)| n == name).map(|(_, id)| *id);
        let err = Expression::parse_field("2 * pi", &names).expect_err("pi is reserved");
        assert_eq!(err.offset, 4);
        assert!(err.message.contains("degrees") && err.message.contains("`pi`"), "{}", err.message);
        let err = Expression::parse("pi", &names).expect_err("in the parameter scope too");
        assert!(err.message.contains("degrees"), "{}", err.message);
        // The parameter scope: `x` is nobody, even though a parameter is called that here --
        // that parameter *is* resolved, as a parameter, since the scope has no coordinates.
        let as_param = Expression::parse("x + 1", &names).expect("x resolves to the parameter named x");
        assert!(!as_param.is_spatial());
        let unknown = Expression::parse("y + 1", &names).expect_err("no coordinate in the parameter scope");
        assert_eq!(unknown.message, "`y` is not a parameter");
        // The field scope: `x` is the coordinate, and the parameter called `x` is unreachable
        // by that name, which is what keeps a formula meaning the same thing in every document.
        let as_coord = Expression::parse_field("x + wall", &names).expect("parses");
        assert!(as_coord.is_spatial());
        assert_eq!(as_coord.references().len(), 1, "only `wall` is a parameter here");
        // Arity is held for the new functions too.
        assert!(Expression::parse_field("atan2(1)", &names).is_err());
        assert!(Expression::parse_field("clamp(1, 2)", &names).is_err());
        assert!(Expression::parse_field("sin(1, 2)", &names).is_err());
        // And a field expression renders its coordinates back as the letters typed.
        let e = Expression::parse_field("sqrt(x*x+y*y) - wall", &names).unwrap();
        let rendered = e.rendered(&|_| "wall".to_string());
        assert_eq!(rendered, "sqrt(x * x + y * y) - wall");
        assert_eq!(Expression::parse_field(&rendered, &names).unwrap().tree(), e.tree());
    }

    #[test]
    fn names_resolve_to_ids_and_are_case_sensitive() {
        let table = table(&["wall"]);
        let wall = table[0].1;
        let expr = parse("wall * 2", &table).unwrap();
        assert_eq!(expr.tree(), &Expr::Binary(BinOp::Mul, Box::new(Expr::Param(wall)), Box::new(Expr::Number(2.0))));
        assert_eq!(expr.references(), vec![wall]);
        assert_eq!(parse("Wall * 2", &table).unwrap_err().message, "`Wall` is not a parameter");
        assert_eq!(expr.evaluate(&|id| (id == wall).then_some(2.4)).unwrap(), 4.8);
    }

    #[test]
    fn a_non_finite_step_is_an_error_not_a_number() {
        let fails = |text: &str, step: &str| {
            let err = parse(text, &[]).unwrap().evaluate(&|_| None).expect_err(text);
            assert_eq!(err, EvalError::NotFinite(step.into()), "{text}");
        };
        fails("1 / 0", "1 / 0");
        fails("sqrt(-4)", "sqrt(-4)");
        fails("10 ^ 400", "10 ^ 400");
        fails("min(1 / 0, 5)", "1 / 0");
        fails("-1 / 0", "-1 / 0");
        assert_eq!(
            parse("2 / 0", &[]).unwrap().evaluate(&|_| None).unwrap_err().to_string(),
            "2 / 0 is not a number"
        );
    }

    #[test]
    fn an_unresolved_reference_is_an_error() {
        let table = table(&["a"]);
        let a = table[0].1;
        let expr = parse("a + 1", &table).unwrap();
        assert_eq!(expr.evaluate(&|_| None), Err(EvalError::Unresolved(a)));
    }

    #[test]
    fn references_are_listed_once_each() {
        let table = table(&["a", "b"]);
        let (a, b) = (table[0].1, table[1].1);
        let expr = parse("a + a * b + min(a, b)", &table).unwrap();
        let mut expected = vec![a, b];
        expected.sort();
        assert_eq!(expr.references(), expected);
    }

    /// A name that is not an identifier is said in square brackets, and reads back as itself.
    #[test]
    fn a_name_beyond_an_identifier_is_said_in_brackets_and_reads_back() {
        let table = table(&["cap-1", "cap", "wall 2"]);
        let names = |id: ParamId| table.iter().find(|(_, i)| *i == id).unwrap().0.clone();
        let expr = parse("[cap-1] * 2 + cap - [wall 2]", &table).unwrap();
        assert_eq!(expr.rendered(&names), "[cap-1] * 2 + cap - [wall 2]");
        // Without the brackets the same characters are a difference, which is what the
        // brackets are for.
        assert_eq!(parse("cap-1", &table).unwrap().rendered(&names), "cap - 1");
        assert_eq!(parse("[cap", &table).unwrap_err().message, "`[` without a closing `]`");
        assert_eq!(parse("[] + 1", &table).unwrap_err().message, "`[]` names nothing");
        assert!(is_identifier("cap0") && is_identifier("_a2") && !is_identifier("cap-1"));
        assert!(!is_identifier("2x") && !is_identifier("boss r") && !is_identifier(""));
    }

    #[test]
    fn rendering_from_the_tree_reparses_to_the_same_tree() {
        let table = table(&["a", "b", "c"]);
        let names = |id: ParamId| table.iter().find(|(_, i)| *i == id).unwrap().0.clone();
        for source in [
            "2 + 3 * 4",
            "(2 + 3) * 4",
            "2 - (3 - 4)",
            "2 / (3 / 4)",
            "10 - 4 - 3",
            "(2 ^ 3) ^ 2",
            "2 ^ 3 ^ 2",
            "-2 ^ 2",
            "2 ^ -1",
            "-(a + b)",
            "--a",
            "a * (b + c)",
            "min(a, b + 1) - abs(-c)",
            "1.5e2 * a",
        ] {
            let once = parse(source, &table).expect(source);
            let rendered = once.rendered(&names);
            let twice = parse(&rendered, &table).unwrap_or_else(|e| panic!("{source} rendered as {rendered:?}: {e}"));
            assert_eq!(once.tree(), twice.tree(), "{source} rendered as {rendered:?}");
        }
    }

    #[test]
    fn rendering_uses_the_current_name_and_no_more_parentheses_than_the_tree_needs() {
        let table = table(&["wall", "inner"]);
        let (wall, inner) = (table[0].1, table[1].1);
        let mut expr = parse("inner+2*wall", &table).unwrap();
        assert_eq!(expr.source(), "inner+2*wall", "as typed until a rename");
        expr.rerender(&|id| if id == wall { "wall_thickness".into() } else if id == inner { "inner".into() } else { unreachable!() });
        assert_eq!(expr.source(), "inner + 2 * wall_thickness");
        assert_eq!(parse("(a)", &self::table(&["a"])).unwrap().rendered(&|_| "a".into()), "a");
    }

    /// The colouring reads the scanner the parser reads: every piece in order, whitespace and
    /// line breaks skipped, a name told apart by what it resolves to and by a `(` after it, and
    /// a mistake marked where it stands with the colouring going on past it (backlog item 170).
    #[test]
    fn the_colouring_names_every_piece_as_the_parser_reads_it() {
        let r = ParamId::new();
        let names = |n: &str| (n == "r").then_some(r);
        let text = "sqrt(x*x)\n  - r + foo(2) ^ pi $ [cap";
        let pieces: Vec<(String, Piece)> = highlight_field(text, &names)
            .into_iter()
            .map(|h| (text.chars().skip(h.start).take(h.end - h.start).collect(), h.piece))
            .collect();
        let expected: Vec<(&str, Piece)> = vec![
            ("sqrt", Piece::Function),
            ("(", Piece::Open),
            ("x", Piece::Coord),
            ("*", Piece::Operator),
            ("x", Piece::Coord),
            (")", Piece::Close),
            ("-", Piece::Operator),
            ("r", Piece::Param),
            ("+", Piece::Operator),
            ("foo", Piece::Unknown),
            ("(", Piece::Open),
            ("2", Piece::Number),
            (")", Piece::Close),
            ("^", Piece::Operator),
            ("pi", Piece::Unknown),
            ("$", Piece::Invalid),
            ("[cap", Piece::Invalid),
        ];
        let expected: Vec<(String, Piece)> = expected.into_iter().map(|(s, p)| (s.to_string(), p)).collect();
        assert_eq!(pieces, expected);
        // A parameter scope has no coordinates: `x` there is a name nobody has.
        assert_eq!(highlight_in("x", &|_| None)[0].piece, Piece::Unknown);
        // A bracketed name is one piece, brackets and all.
        let p = highlight_field("[r] , 1.5e-2", &names);
        assert_eq!((p[0].start, p[0].end, p[0].piece), (0, 3, Piece::Param));
        assert_eq!(p[1].piece, Piece::Comma);
        assert_eq!((p[2].start, p[2].end, p[2].piece), (6, 12, Piece::Number));
    }

    /// A text over several lines is the same expression as on one: line breaks and indentation
    /// are whitespace. And the underline for an error covers the piece the parser stopped at.
    #[test]
    fn a_formula_may_be_written_over_lines_and_an_error_marks_its_whole_piece() {
        let table = table(&["radius", "wall"]);
        let one = parse("sqrt(radius * radius) - wall", &table).unwrap();
        let laid = parse("sqrt(\n    radius * radius\n)\n  - wall\n", &table).unwrap();
        assert_eq!(one.tree(), laid.tree());
        let text = "radius +\n  walls";
        let err = parse(text, &table).unwrap_err();
        assert_eq!((err.offset, parse_error_end(text, err.offset)), (11, 16), "`walls` underlined whole");
        assert_eq!(parse_error_end("2 +", 3), 3, "at the end there is nothing to underline");
    }

    /// Tidy lays a long formula out over lines and changes nothing it means: every sample parses
    /// back to the tree it came from, a short one stays on one line, and no line is longer than
    /// asked for where a break could help.
    #[test]
    fn tidy_breaks_a_long_formula_at_its_loosest_operators_and_means_the_same() {
        let table = table(&["a", "b", "c", "wall_thickness"]);
        let names = |id: ParamId| table.iter().find(|(_, i)| *i == id).map(|(n, _)| n.clone()).unwrap();
        assert_eq!(parse("a+b", &table).unwrap().tidied(&names, 40), "a + b");
        let long = parse(
            "min(sqrt(a*a + b*b) - wall_thickness, max(abs(c) - wall_thickness, a - b - (c - a))) + 2 * (a + b) / -(c + 1) ^ 2",
            &table,
        )
        .unwrap();
        for width in [16, 24, 40, 80] {
            let tidy = long.tidied(&names, width);
            let back = parse(&tidy, &table).unwrap_or_else(|e| panic!("width {width}: {tidy}\n{e}"));
            assert_eq!(back.tree(), long.tree(), "width {width}:\n{tidy}");
            assert!(tidy.contains('\n'), "width {width} breaks it:\n{tidy}");
            for line in tidy.lines() {
                // A line still too long is a leaf or a power that cannot be broken.
                assert!(line.chars().count() <= width.max(30), "width {width}: {line:?}\n{tidy}");
            }
        }
        let tidy = long.tidied(&names, 40);
        assert!(tidy.starts_with("min(\n    "), "a long call puts an argument a line:\n{tidy}");
        assert!(tidy.lines().any(|l| l.trim_start().starts_with("+ 2 * ")), "the sum's second operand starts its line:\n{tidy}");
    }
}

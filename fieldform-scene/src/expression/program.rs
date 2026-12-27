// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! A field expression made ready to be read at a great many points.
//!
//! [`Expression::evaluate_at`] walks the parsed tree: a box followed at every node, a parameter
//! looked up in the caller's map every time its name appears, and the arguments of every call
//! gathered into a list allocated for the purpose. That is the right shape for a parameter,
//! which is evaluated once when a number changes. A written field is read at every point a mesh
//! asks about, and its text is the same text every time: `benchmarks/stress` measured the
//! bundled trefoil knot at 23.6 microseconds a reading that way, and a Coarse tessellation of
//! the third Menger sponge at 30 seconds, nearly all of it this walk.
//!
//! A [`Program`] is the same arithmetic laid out flat, once:
//!
//! - **Every parameter is its number**, since a written field's numbers are resolved when it
//!   is compiled and do not change while it is read.
//! - **A step that reads no coordinate is worked out here**, by the same functions, so
//!   `size / 18` is a constant and not a division at every point.
//! - **A step written twice is taken once.** A formula for a distance repeats itself -- the
//!   knot's text holds `sqrt(x*x + y*y)` forty times -- and the tree holds each as its own
//!   subtree. Two steps that apply the same operation to the same values have the same value,
//!   so the second reads the first's.
//!
//! **The value is the tree's, to the bit, and has none where the tree has none.** The steps
//! apply [`BinOp::apply`] and [`Function::apply`], the very functions the tree walk calls, to
//! the same operands in the same order, and nothing is rearranged: no `a + b` for `b + a`, no
//! multiplication for a power. The tree walk evaluates every node it holds and fails on the
//! first operator or function whose result is not finite, so it has a value exactly when every
//! one of them is finite; a program checks the same results, each once. A step worked out here
//! that is not finite would fail at every point, and so would a parameter with no value, and
//! the program made of either has no value anywhere. `a_program_reads_what_the_tree_reads`
//! holds the two to one another.

use super::{BinOp, Expr, Expression, Function};
use crate::id::ParamId;
use std::cell::RefCell;
use std::collections::HashMap;

/// Where a value a step reads is, while the program is being laid out.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
enum Value {
    /// One of the constants, by its place among them.
    Constant(u32),
    /// A coordinate of the point: nought, one or two.
    Coordinate(u8),
    /// What an earlier step made, by its place among the steps.
    Made(u32),
}

/// One step, as the layout knows it: what it does to which values. Two that are equal have
/// the same value, which is what lets the second read the first's.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Laid {
    Negate(Value),
    Binary(BinOp, Value, Value),
    Call(Function, Vec<Value>),
}

/// One step, as it is run: each number is a slot holding a value made earlier.
#[derive(Copy, Clone, Debug)]
enum Step {
    Negate(u32),
    Binary(BinOp, u32, u32),
    /// A function of `count` slots, listed from `first` in [`Program::operands`].
    Call(Function, u32, u32),
}

/// A field expression laid out to be read at many points: see the module notes.
#[derive(Clone, Debug)]
pub struct Program {
    /// The numbers the text holds and the ones worked out from them, which fill the first
    /// slots. The point's three coordinates fill the next three, and each step one more.
    constants: Vec<f64>,
    steps: Vec<Step>,
    /// The slots every call reads, end to end.
    operands: Vec<u32>,
    /// The slot holding the expression's value once every step has run.
    result: u32,
    /// The text has no value at any point: a step of it that reads no coordinate is not
    /// finite, or a parameter it reads has no value.
    never: bool,
}

/// How many arguments a call's values are gathered for without a list of their own. `min` and
/// `max` take any number; the bundled texts' widest takes four.
const HELD: usize = 8;

thread_local! {
    /// The slots of the program being run on this thread, kept between readings so that a
    /// reading allocates nothing. A reading runs no code but arithmetic, so it is never
    /// borrowed twice.
    static SLOTS: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
}

/// The program while it is being laid out.
struct Layout<'a> {
    lookup: &'a dyn Fn(ParamId) -> Option<f64>,
    constants: Vec<f64>,
    /// By the bits, so nought and minus nought stay two numbers.
    constant_at: HashMap<u64, u32>,
    steps: Vec<Laid>,
    step_at: HashMap<Laid, u32>,
}

/// The text has no value anywhere: see [`Program::never`].
struct NoValue;

impl Layout<'_> {
    fn constant(&mut self, value: f64) -> Value {
        let at = *self.constant_at.entry(value.to_bits()).or_insert_with(|| {
            self.constants.push(value);
            self.constants.len() as u32 - 1
        });
        Value::Constant(at)
    }

    /// The number `value` is, where it reads no coordinate.
    fn known(&self, value: Value) -> Option<f64> {
        match value {
            Value::Constant(at) => Some(self.constants[at as usize]),
            Value::Coordinate(_) | Value::Made(_) => None,
        }
    }

    fn step(&mut self, laid: Laid) -> Value {
        if let Some(at) = self.step_at.get(&laid) {
            return Value::Made(*at);
        }
        let at = self.steps.len() as u32;
        self.steps.push(laid.clone());
        self.step_at.insert(laid, at);
        Value::Made(at)
    }

    /// A result worked out here: finite or the text has no value, as the tree walk has it.
    fn checked(&mut self, value: f64) -> Result<Value, NoValue> {
        if value.is_finite() { Ok(self.constant(value)) } else { Err(NoValue) }
    }

    fn lay(&mut self, expr: &Expr) -> Result<Value, NoValue> {
        match expr {
            Expr::Number(v) => Ok(self.constant(*v)),
            Expr::Param(id) => (self.lookup)(*id).map(|v| self.constant(v)).ok_or(NoValue),
            Expr::Coord(axis) => Ok(Value::Coordinate(*axis as u8)),
            // Not checked, as the tree walk does not check it: a minus makes nothing a finite
            // number was not already.
            Expr::Neg(x) => {
                let x = self.lay(x)?;
                Ok(match self.known(x) {
                    Some(v) => self.constant(-v),
                    None => self.step(Laid::Negate(x)),
                })
            }
            Expr::Binary(op, l, r) => {
                let (a, b) = (self.lay(l)?, self.lay(r)?);
                match (self.known(a), self.known(b)) {
                    (Some(a), Some(b)) => self.checked(op.apply(a, b)),
                    _ => Ok(self.step(Laid::Binary(*op, a, b))),
                }
            }
            Expr::Call(function, args) => {
                let values = args.iter().map(|a| self.lay(a)).collect::<Result<Vec<Value>, NoValue>>()?;
                let known: Option<Vec<f64>> = values.iter().map(|v| self.known(*v)).collect();
                match known {
                    Some(known) => self.checked(function.apply(&known)),
                    None => Ok(self.step(Laid::Call(*function, values))),
                }
            }
        }
    }
}

impl Program {
    /// A program with no value at any point.
    fn never() -> Self {
        Self { constants: Vec::new(), steps: Vec::new(), operands: Vec::new(), result: 0, never: true }
    }

    fn of(expr: &Expr, lookup: &dyn Fn(ParamId) -> Option<f64>) -> Self {
        let mut layout =
            Layout { lookup, constants: Vec::new(), constant_at: HashMap::new(), steps: Vec::new(), step_at: HashMap::new() };
        let Ok(result) = layout.lay(expr) else { return Self::never() };
        let constants = layout.constants;
        let slot = |value: Value| -> u32 {
            match value {
                Value::Constant(at) => at,
                Value::Coordinate(axis) => constants.len() as u32 + u32::from(axis),
                Value::Made(at) => constants.len() as u32 + 3 + at,
            }
        };
        let mut operands = Vec::new();
        let steps = layout
            .steps
            .iter()
            .map(|laid| match laid {
                Laid::Negate(x) => Step::Negate(slot(*x)),
                Laid::Binary(op, a, b) => Step::Binary(*op, slot(*a), slot(*b)),
                Laid::Call(function, values) => {
                    let first = operands.len() as u32;
                    operands.extend(values.iter().map(|v| slot(*v)));
                    Step::Call(*function, first, values.len() as u32)
                }
            })
            .collect();
        let result = slot(result);
        Self { constants, steps, operands, result, never: false }
    }

    /// The value at `at`, or `None` where a step of the text is not a number: what
    /// [`Expression::evaluate_at`] answers with the numbers this was made from, to the bit.
    pub fn value_at(&self, at: [f64; 3]) -> Option<f64> {
        if self.never {
            return None;
        }
        SLOTS.with(|slots| self.run(&mut slots.borrow_mut(), at))
    }

    fn run(&self, slots: &mut Vec<f64>, at: [f64; 3]) -> Option<f64> {
        slots.clear();
        slots.reserve(self.constants.len() + 3 + self.steps.len());
        slots.extend_from_slice(&self.constants);
        slots.extend_from_slice(&at);
        for step in &self.steps {
            let value = match *step {
                Step::Negate(x) => -slots[x as usize],
                Step::Binary(op, a, b) => {
                    let value = op.apply(slots[a as usize], slots[b as usize]);
                    if !value.is_finite() {
                        return None;
                    }
                    value
                }
                Step::Call(function, first, count) => {
                    let reads = &self.operands[first as usize..(first + count) as usize];
                    let value = if reads.len() <= HELD {
                        let mut held = [0.0; HELD];
                        for (held, slot) in held.iter_mut().zip(reads) {
                            *held = slots[*slot as usize];
                        }
                        function.apply(&held[..reads.len()])
                    } else {
                        let listed: Vec<f64> = reads.iter().map(|slot| slots[*slot as usize]).collect();
                        function.apply(&listed)
                    };
                    if !value.is_finite() {
                        return None;
                    }
                    value
                }
            };
            slots.push(value);
        }
        Some(slots[self.result as usize])
    }

    /// How many operations a reading runs: the text's, less every one worked out beforehand
    /// and every one written more than once.
    pub fn steps(&self) -> usize {
        self.steps.len()
    }
}

impl Expression {
    /// This expression laid out to be read at many points, its parameters the numbers `lookup`
    /// gives now. A parameter that changes afterwards wants a new program.
    pub fn program(&self, lookup: &dyn Fn(ParamId) -> Option<f64>) -> Program {
        Program::of(self.tree(), lookup)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fixed generator: the same points every run.
    struct Draws(u64);

    impl Draws {
        fn unit(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    /// Texts that reach every operator and function, with steps that repeat, steps that read
    /// no coordinate, and steps that have no value at some points or at all.
    const TEXTS: &[&str] = &[
        "sqrt(x*x + y*y + z*z) - radius",
        "x",
        "-x",
        "-(-x)",
        "3",
        "radius",
        "-radius",
        "radius * 2 + wall / 3 - 1",
        "(x + y) * (x + y) - (x + y)",
        "x - y - z",
        "x / y / z",
        "x ^ y ^ 0.5",
        "2 ^ 3 ^ 2 + x",
        "abs(x) + abs(-x) + abs(y - z)",
        "min(x, y) + max(x, y) + min(x, y, z, radius) + max(x, y, z, radius, wall, 1, 2, 3, 4)",
        "sqrt(x) + sqrt(y * y)",
        "floor(x) + ceil(y) + round(z) + round(x + 0.5)",
        "sin(x * 9) + cos(y * 9) + tan(z * 9)",
        "atan2(y, x) * 1.5 + atan2(x, y) + atan2(0, x)",
        "exp(x / 10) + log(y) + log(abs(z) + 1)",
        "sign(x) + sign(y - y) + sign(-z)",
        "clamp(x, -1, 1) + clamp(y, radius, wall) + clamp(z, wall, radius)",
        "mod(x, 3) + mod(y + radius / 6, radius / 3) - radius / 6 + mod(z, -2)",
        "1 / (x - x)",
        "1 / 0 + x",
        "x + sqrt(0 - radius)",
        "log(0 - 1) * x",
        "10 ^ 400 + x",
        "x * 0 + 5 / (y - 2)",
        "max(sqrt(max(abs(x) - radius/2, 0)^2 + max(abs(y) - radius/2, 0)^2 + max(abs(z) - radius/2, 0)^2) \
         + min(max(abs(x), abs(y), abs(z)) - radius/2, 0), radius/6 - min(max(abs(x), abs(y)), max(abs(y), \
         abs(z)), max(abs(z), abs(x))), radius/18 - min(max(abs(mod(x + radius/6, radius/3) - radius/6), \
         abs(mod(y + radius/6, radius/3) - radius/6)), max(abs(mod(y + radius/6, radius/3) - radius/6), \
         abs(mod(z + radius/6, radius/3) - radius/6)), max(abs(mod(z + radius/6, radius/3) - radius/6), \
         abs(mod(x + radius/6, radius/3) - radius/6))))",
        "(sqrt(x*x + y*y) - radius)^2 + z*z + wall * wall - 2 * wall * (((sqrt(x*x + y*y) - radius) * \
         cos(atan2(y, x) * 1.5) + z * sin(atan2(y, x) * 1.5)) * cos(128.9 * wall * (z * cos(atan2(y, x) * 1.5) \
         - (sqrt(x*x + y*y) - radius) * sin(atan2(y, x) * 1.5)) / max(2.25 * wall * ((sqrt(x*x + y*y) - \
         radius) * cos(atan2(y, x) * 1.5) + z * sin(atan2(y, x) * 1.5)) + sqrt(x*x + y*y) * (radius + wall \
         * cos(atan2(y, x) * 1.5)), wall * wall)))",
    ];

    fn points() -> Vec<[f64; 3]> {
        let mut draws = Draws(0x9E37_79B9_7F4A_7C15);
        let mut points: Vec<[f64; 3]> = (0..4000)
            .map(|_| [60.0 * draws.unit() - 30.0, 60.0 * draws.unit() - 30.0, 60.0 * draws.unit() - 30.0])
            .collect();
        // And the places arithmetic goes wrong at: the axes, the origin, whole numbers, the
        // very large, the very small and what is not a number at all.
        let awkward = [0.0, -0.0, 1.0, -1.0, 2.0, 3.0, 0.5, -2.5, 1e-300, -1e-300, 1e300, f64::INFINITY, f64::NAN];
        for a in awkward {
            for b in awkward {
                points.push([a, b, 1.0]);
                points.push([b, 0.0, a]);
            }
        }
        points
    }

    /// **The one property this module is for**: at every point, the program's value is the
    /// tree walk's to the bit, and it has none exactly where the tree walk has none.
    #[test]
    fn a_program_reads_what_the_tree_reads() {
        let (radius, wall) = (ParamId::new(), ParamId::new());
        let names = |name: &str| match name {
            "radius" => Some(radius),
            "wall" => Some(wall),
            _ => None,
        };
        for values in [[5.0, 1.5], [60.0, 7.0], [0.0, -3.0]] {
            let lookup = |id: ParamId| {
                if id == radius {
                    Some(values[0])
                } else if id == wall {
                    Some(values[1])
                } else {
                    None
                }
            };
            for text in TEXTS {
                let expression = Expression::parse_field(text, &names).expect(text);
                let program = expression.program(&lookup);
                for at in points() {
                    let tree = expression.evaluate_at(&lookup, at).ok();
                    let laid = program.value_at(at);
                    assert_eq!(
                        tree.map(f64::to_bits),
                        laid.map(f64::to_bits),
                        "{text} at {at:?} with {values:?}: the tree reads {tree:?} and the program {laid:?}"
                    );
                }
            }
        }
    }

    /// A parameter with no value fails the tree walk at every point, so the program has no
    /// value at any.
    #[test]
    fn a_parameter_with_no_value_leaves_no_value_anywhere() {
        let radius = ParamId::new();
        let expression = Expression::parse_field("x + radius", &|n| (n == "radius").then_some(radius)).unwrap();
        let program = expression.program(&|_| None);
        assert_eq!(program.value_at([1.0, 2.0, 3.0]), None);
        assert!(expression.evaluate_at(&|_| None, [1.0, 2.0, 3.0]).is_err());
    }

    /// What the layout is for: a step written twice is run once, and one that reads no
    /// coordinate is not run at all.
    #[test]
    fn a_repeated_step_is_run_once_and_a_constant_one_not_at_all() {
        let radius = ParamId::new();
        let names = |n: &str| (n == "radius").then_some(radius);
        let lookup = |_: ParamId| Some(6.0);
        // `x*x + y*y` twice and its root twice: three steps for the sum, one for the root, one
        // for the product of the two roots.
        let twice = Expression::parse_field("sqrt(x*x + y*y) * sqrt(x*x + y*y)", &names).unwrap();
        assert_eq!(twice.program(&lookup).steps(), 5);
        // `radius / 3 + 1` is a number, so the whole text is one addition.
        let folded = Expression::parse_field("x + (radius / 3 + 1)", &names).unwrap();
        assert_eq!(folded.program(&lookup).steps(), 1);
        assert_eq!(folded.program(&lookup).value_at([2.0, 0.0, 0.0]), Some(5.0));
        // And a text that reads no coordinate at all is its value, with nothing to run.
        let number = Expression::parse_field("radius * 2", &names).unwrap();
        assert_eq!(number.program(&lookup).steps(), 0);
        assert_eq!(number.program(&lookup).value_at([9.0, 9.0, 9.0]), Some(12.0));
    }
}

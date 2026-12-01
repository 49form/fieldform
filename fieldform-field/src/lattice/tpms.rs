// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! The minimal-surface cells: each one's trig sum, its gradient bounds, and its measured tables.

use fieldform_scene::Banding;
use nalgebra::{Point3, Vector3};
#[cfg(doc)] use super::r3_point;

/// Which triply periodic minimal surface.
///
/// One enum rather than three node kinds: all three share the whole evaluation shape — scale
/// the point by the frequency, evaluate a trig sum, band it by an isovalue — and differ only in
/// the sum. Written so a fourth is a variant and a formula, which is what makes this the
/// canonical example of D5's plugin surface.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TpmsKind {
    /// The gyroid: `sin x cos y + sin y cos z + sin z cos x`.
    Gyroid,
    /// The primitive surface: `cos x + cos y + cos z`.
    SchwarzP,
    /// The diamond surface: the four-term sum of sines and cosines in [`TpmsKind::f`].
    SchwarzD,
    /// The I-WP surface: `2(cos x cos y + cos y cos z + cos z cos x) − (cos 2x + cos 2y + cos 2z)`.
    SchoenIwp,
    /// `3(cos x + cos y + cos z) + 4 cos x cos y cos z`.
    Neovius,
    /// `cos 2x sin y cos z + cos x cos 2y sin z + sin x cos y cos 2z`.
    FischerKochS,
}

impl From<fieldform_scene::LatticeCell> for TpmsKind {
    /// The scene names the cell and this crate does its arithmetic, the same split
    /// `Continuity` and `BooleanOp` already live under. Two enums, but they cannot drift: the
    /// match is total, so adding a cell to the vocabulary without giving it a formula does not
    /// compile.
    fn from(cell: fieldform_scene::LatticeCell) -> Self {
        match cell {
            fieldform_scene::LatticeCell::Gyroid => TpmsKind::Gyroid,
            fieldform_scene::LatticeCell::SchwarzP => TpmsKind::SchwarzP,
            fieldform_scene::LatticeCell::SchwarzD => TpmsKind::SchwarzD,
            fieldform_scene::LatticeCell::SchoenIwp => TpmsKind::SchoenIwp,
            fieldform_scene::LatticeCell::Neovius => TpmsKind::Neovius,
            fieldform_scene::LatticeCell::FischerKochS => TpmsKind::FischerKochS,
            // Not surfaces at all, and there is no sensible TPMS to stand in for one. The
            // conversion that matters is `CellKind::from`, which routes these to `BeamKind`
            // before this impl is ever reached; this arm exists because the match is total
            // and is the loudest thing that can go here.
            cell @ (fieldform_scene::LatticeCell::Cubic
            | fieldform_scene::LatticeCell::Bcc
            | fieldform_scene::LatticeCell::Fcc
            | fieldform_scene::LatticeCell::Octet
            | fieldform_scene::LatticeCell::Diamond
            | fieldform_scene::LatticeCell::Honeycomb
            | fieldform_scene::LatticeCell::VoronoiFoam { .. }
            | fieldform_scene::LatticeCell::VoronoiBeam { .. }) => {
                panic!("{cell:?} is not a surface — convert through CellKind")
            }
        }
    }
}

impl TpmsKind {
    /// Every surface once. The order is load-bearing: the measured `SOLID_FLOOR` table is indexed
    /// by position in it.
    pub const ALL: [TpmsKind; 6] = [
        TpmsKind::Gyroid,
        TpmsKind::SchwarzP,
        TpmsKind::SchwarzD,
        TpmsKind::SchoenIwp,
        TpmsKind::Neovius,
        TpmsKind::FischerKochS,
    ];

    /// The surface's name as the panel and the console's messages show it.
    pub fn label(self) -> &'static str {
        match self {
            TpmsKind::Gyroid => "Gyroid",
            TpmsKind::SchwarzP => "Schwarz P",
            TpmsKind::SchwarzD => "Schwarz D",
            TpmsKind::SchoenIwp => "Schoen IWP",
            TpmsKind::Neovius => "Neovius",
            TpmsKind::FischerKochS => "Fischer-Koch S",
        }
    }

    /// The surface's defining sum, at unit frequency.
    ///
    /// The standard trig approximations, not exact Weierstrass minimal surfaces — the ones
    /// every tool that ships these actually uses.
    pub fn f(self, p: Point3<f64>) -> f64 {
        let (x, y, z) = (p.x, p.y, p.z);
        match self {
            TpmsKind::Gyroid => x.sin() * y.cos() + y.sin() * z.cos() + z.sin() * x.cos(),
            TpmsKind::SchwarzP => x.cos() + y.cos() + z.cos(),
            // 2(cos x cos y + cos y cos z + cos z cos x) - (cos 2x + cos 2y + cos 2z).
            TpmsKind::SchoenIwp => {
                2.0 * (x.cos() * y.cos() + y.cos() * z.cos() + z.cos() * x.cos())
                    - ((2.0 * x).cos() + (2.0 * y).cos() + (2.0 * z).cos())
            }
            // The factored form is kept rather than expanded: it is cheaper, and it is the
            // reason the bound below is 7 rather than an argument about six separate terms.
            TpmsKind::Neovius => {
                3.0 * (x.cos() + y.cos() + z.cos()) + 4.0 * x.cos() * y.cos() * z.cos()
            }
            TpmsKind::FischerKochS => {
                (2.0 * x).cos() * y.sin() * z.cos()
                    + x.cos() * (2.0 * y).cos() * z.sin()
                    + x.sin() * y.cos() * (2.0 * z).cos()
            }
            TpmsKind::SchwarzD => {
                x.sin() * y.sin() * z.sin()
                    + x.sin() * y.cos() * z.cos()
                    + x.cos() * y.sin() * z.cos()
                    + x.cos() * y.cos() * z.sin()
            }
        }
    }

    /// `∇F` at unit frequency, analytically.
    pub fn gradient(self, p: Point3<f64>) -> Vector3<f64> {
        let (x, y, z) = (p.x, p.y, p.z);
        match self {
            TpmsKind::Gyroid => Vector3::new(
                x.cos() * y.cos() - z.sin() * x.sin(),
                y.cos() * z.cos() - x.sin() * y.sin(),
                z.cos() * x.cos() - y.sin() * z.sin(),
            ),
            TpmsKind::SchwarzP => Vector3::new(-x.sin(), -y.sin(), -z.sin()),
            TpmsKind::SchoenIwp => Vector3::new(
                -2.0 * x.sin() * (y.cos() + z.cos()) + 2.0 * (2.0 * x).sin(),
                -2.0 * y.sin() * (z.cos() + x.cos()) + 2.0 * (2.0 * y).sin(),
                -2.0 * z.sin() * (x.cos() + y.cos()) + 2.0 * (2.0 * z).sin(),
            ),
            TpmsKind::Neovius => Vector3::new(
                -x.sin() * (3.0 + 4.0 * y.cos() * z.cos()),
                -y.sin() * (3.0 + 4.0 * z.cos() * x.cos()),
                -z.sin() * (3.0 + 4.0 * x.cos() * y.cos()),
            ),
            // Cyclic, not fully symmetric, so each partial is written out: the three are the
            // same expression under x -> y -> z -> x, and reading them as such is the check.
            TpmsKind::FischerKochS => Vector3::new(
                -2.0 * (2.0 * x).sin() * y.sin() * z.cos()
                    - x.sin() * (2.0 * y).cos() * z.sin()
                    + x.cos() * y.cos() * (2.0 * z).cos(),
                (2.0 * x).cos() * y.cos() * z.cos()
                    - 2.0 * (2.0 * y).sin() * x.cos() * z.sin()
                    - x.sin() * y.sin() * (2.0 * z).cos(),
                -(2.0 * x).cos() * y.sin() * z.sin() + x.cos() * (2.0 * y).cos() * z.cos()
                    - 2.0 * (2.0 * z).sin() * x.sin() * y.cos(),
            ),
            TpmsKind::SchwarzD => Vector3::new(
                x.cos() * (y.sin() * z.sin() + y.cos() * z.cos())
                    - x.sin() * (y.sin() * z.cos() + y.cos() * z.sin()),
                y.cos() * (x.sin() * z.sin() + x.cos() * z.cos())
                    - y.sin() * (x.sin() * z.cos() + x.cos() * z.sin()),
                z.cos() * (x.sin() * y.sin() + x.cos() * y.cos())
                    - z.sin() * (x.sin() * y.cos() + x.cos() * y.sin()),
            ),
        }
    }

    /// A proven upper bound on `|∇F|` at unit frequency.
    ///
    /// Safety depends on this being a true bound, so each is argued rather than fitted, and
    /// `tpms_profile.rs` checks numerically that no sample exceeds it.
    ///
    /// - **Gyroid**: `√3`, exactly, and it attains it. Each partial is an inner product with a
    ///   *unit* vector — `gx = cos a cos b − sin a sin c = ⟨(cos a, −sin a), (cos b, sin c)⟩` —
    ///   so Cauchy–Schwarz gives `|gx| ≤ √(cos²b + sin²c)`, and cyclically
    ///   `|gy| ≤ √(cos²c + sin²a)` and `|gz| ≤ √(cos²a + sin²b)`. Summing the squares pairs
    ///   every `cos²` with its own `sin²`:
    ///
    ///   ```text
    ///   |∇F|² ≤ (cos²a + sin²a) + (cos²b + sin²b) + (cos²c + sin²c) = 3
    ///   ```
    ///
    ///   Attained at the origin, where all three partials are 1 — which is the maximum
    ///   `tpms_profile.rs` measures, so the proof and the sampling agree to six figures.
    ///
    ///   The earlier argument bounded each partial separately at `√2` and multiplied up to
    ///   `√6`. That is true and 41% loose: the three partials share `a`, `b` and `c`, so they
    ///   cannot all reach `√2` at once, and it is the *sum* that has to be bounded rather than
    ///   each term on its own.
    /// - **Schwarz P**: the gradient is `(−sin x, −sin y, −sin z)`, so it is bounded by `√3`
    ///   exactly, and attains it.
    /// - **Schwarz D**: `√3`, by the same Cauchy–Schwarz step applied *twice*. Each partial
    ///   factors two ways — group by its own variable or by the third:
    ///
    ///   ```text
    ///   gx = cos x · cos(y−z) − sin x · sin(y+z)
    ///      = cos z · cos(x+y) − sin z · sin(x−y)
    ///   ```
    ///
    ///   Each gives an upper bound on the same `|∇F|²`, and summing the three terms of each
    ///   with `cos²u = (1+cos2u)/2` leaves
    ///
    ///   ```text
    ///   B₁ = 3 + S,   B₂ = 3 − S,   S = sin2x·sin2y + sin2y·sin2z + sin2z·sin2x
    ///   ```
    ///
    ///   so `B₁ + B₂ = 6`. Neither alone is enough — `S` reaches ±1, so each is only a bound of
    ///   4 — but both bound the same quantity, so `|∇F|² ≤ min(B₁, B₂) = 3 − |S| ≤ 3`.
    ///
    /// **All three are now proved and all three are attained**, so `tpms_profile.rs` reports no
    /// headroom on any of them — which is what a bound that is doing its job looks like. Every
    /// unit of slack in one is a proportional slowdown, since it divides every step the tracer
    /// takes, and the gyroid carried 41% of it for as long as the loose argument stood.
    ///
    /// The rule that got them here is worth keeping: **prove it before tightening it.** A grid
    /// showing that a maximum has not been *reached* is not a demonstration that it cannot be,
    /// and this constant is the one place where being wrong means stepping through a wall.
    pub fn gradient_bound(self) -> f64 {
        match self {
            // All three proved above, and each attains it.
            TpmsKind::Gyroid | TpmsKind::SchwarzP | TpmsKind::SchwarzD => 3f64.sqrt(),
            // The three below are bounded **termwise**, which is sound and loose. Each partial
            // is bounded by the sum of the magnitudes of its terms, and the vector by `√3` times
            // that — an argument that never asks whether the terms can be extreme together, and
            // they cannot. So these carry slack where the first three carry none, and
            // `tpms_profile.rs` prints the cost ratio that says how much.
            //
            // **Shipped loose on purpose.** The gyroid carried 41% of slack for months under a
            // `√6` argument until Cauchy–Schwarz tightened it to `√3`, and the rule that got it
            // there is the rule here: *prove it before tightening it*. A grid showing a maximum
            // has not been reached is not a demonstration that it cannot be, and this constant
            // is the one place where being wrong means a ray through a wall. Slack is a
            // proportional slowdown; a wrong bound is a hole.

            // |Fx| <= 2·(1 + 1) + 2 = 6, termwise.
            TpmsKind::SchoenIwp => 6.0 * 3f64.sqrt(),
            // |Fx| = |sin x|·|3 + 4 cos y cos z| <= 1 · 7. The factored form is what makes this
            // a single product to bound rather than four terms to add up.
            TpmsKind::Neovius => 7.0 * 3f64.sqrt(),
            // |Fx| <= 2 + 1 + 1 = 4, termwise.
            TpmsKind::FischerKochS => 4.0 * 3f64.sqrt(),
        }
    }

    /// Typical `|∇F|` on the surface at unit frequency, for converting a wall thickness into a
    /// threshold on `|F|`.
    ///
    /// **Measured, not derived** — it is the mean over the surface, and the gradient varies, so
    /// the thickness it produces is nominal rather than exact. That error is the same one D8
    /// names for distance and it goes away for free when local-gradient normalization lands.
    /// `tpms_profile.rs` prints both the mean these come from and the spread around it.
    ///
    /// The mean is measured by `tpms_profile.rs`. What it *costs* is measured the honest way by
    /// `a_wall_comes_out_within_the_band_its_doc_comment_promises`: from thousands of points
    /// inside the wall, march across it along the gradient both ways and take the chord. That
    /// test asserts the two right-hand columns, so this table cannot go stale unread.
    ///
    /// | kind | mean \|∇F\| | 2 mm asked → 10th–90th | median |
    /// |---|---|---|---|
    /// | Gyroid | 1.530 | 1.87 – 2.18 mm | 2.09 |
    /// | Schwarz P | 1.321 | 1.71 – 2.46 mm | 2.13 |
    /// | Schwarz D | 1.486 | 1.84 – 2.18 mm | 2.09 |
    /// | Schoen IWP | 4.328 | 1.86 – 2.51 mm | 2.05 |
    /// | Neovius | 2.401 | **1.36 – 6.23 mm** | 2.21 |
    /// | Fischer-Koch S | 1.759 | 1.65 – 2.73 mm | 2.25 |
    ///
    /// **Two things this table says that the previous one did not.** The earlier bands were a
    /// tangent estimate — `2·iso / |∇F|` at each surface point — which is what `tpms_profile.rs`
    /// still prints, and it understates wherever `F` is flat and curves back rather than
    /// continuing straight. For the three original cells the two methods agree within a few per
    /// cent. For the three added in item 42 they do not: Neovius's tangent estimate said a 2 mm
    /// wall reaches 3.64 mm, and the chord says **6.23** — more than three times what was typed,
    /// in the flat regions where its gradient collapses. The old rows were wrong, and the test
    /// that replaced them is what found it.
    ///
    /// And **every median sits above the number asked for**, by 2% (IWP) to 13% (Fischer-Koch S).
    /// The conversion divides by the *mean* gradient, and every one of these surfaces has a
    /// right-skewed gradient — a steep tail pulls the mean above the typical value — so the
    /// typical wall comes out fat. That is inherent to converting one number through an average,
    /// not a defect in the constant; it is what "nominal" means here, and it is the cell where
    /// local-gradient normalization (D8) would buy the most.
    pub fn surface_gradient(self) -> f64 {
        match self {
            TpmsKind::Gyroid => 1.530,
            TpmsKind::SchwarzP => 1.321,
            TpmsKind::SchwarzD => 1.486,
            TpmsKind::SchoenIwp => 4.328,
            TpmsKind::Neovius => 2.401,
            TpmsKind::FischerKochS => 1.759,
        }
    }

    /// The thickest a wall can be, as a fraction of its cell, and still be a wall.
    ///
    /// Past it the wall has met its neighbour: a march across it finds no far side, or finds
    /// one more than twice the thickness away. Measured by
    /// `a_wall_past_its_cells_limit_has_met_its_neighbours` as the largest ratio at which no
    /// more than a tenth of the probes read that way, and asserted there, so the panel's
    /// warning cannot drift from the geometry:
    ///
    /// | kind | limit | just past it |
    /// |---|---|---|
    /// | Gyroid | 25% | 92% merged at 30% |
    /// | Schwarz P | 22% | 22% at 25% |
    /// | Schwarz D | 20% | 35% at 22% |
    /// | Schoen IWP | 18% | 22% at 20% |
    /// | Fischer-Koch S | 10% | 17% at 12% |
    /// | Neovius | 6% | 30% at 8% |
    ///
    /// Found when a graded Fischer-Koch S "went solid" and a typed wall of the same thickness
    /// turned out to have done the same (the graded lattice spec section 6). The limit is the
    /// cell's, typed or graded, and nothing said so where the number is typed.
    pub fn wall_limit(self) -> f64 {
        match self {
            TpmsKind::Gyroid => 0.25,
            TpmsKind::SchwarzP => 0.22,
            TpmsKind::SchwarzD => 0.20,
            TpmsKind::SchoenIwp => 0.18,
            TpmsKind::FischerKochS => 0.10,
            TpmsKind::Neovius => 0.06,
        }
    }

    /// How far a sheet's wall actually comes out from the number typed: the 10th and 90th
    /// percentile of the measured chord, over the thickness asked for.
    ///
    /// The right-hand column of [`Self::surface_gradient`]'s table, as ratios, so that the one
    /// set of numbers is read twice: the panel says it where the wall is typed, and
    /// `a_wall_comes_out_within_the_band_its_doc_comment_promises` holds it to the code. The
    /// panel used to say "roughly a tenth either way" for every cell, which these numbers make
    /// true of two of the six -- and an approximation announced inaccurately is the thing the
    /// announcing rule exists to prevent.
    ///
    /// Measured at a wall a tenth of the cell size. A wall thicker than that for its cell
    /// reaches further into the flat regions and varies more.
    pub fn wall_band(self) -> (f64, f64) {
        match self {
            TpmsKind::Gyroid => (0.935, 1.09),
            TpmsKind::SchwarzP => (0.855, 1.23),
            TpmsKind::SchwarzD => (0.92, 1.09),
            TpmsKind::SchoenIwp => (0.93, 1.255),
            TpmsKind::Neovius => (0.68, 3.115),
            TpmsKind::FischerKochS => (0.825, 1.365),
        }
    }

    /// Per-argument RMS gradient magnitude at unit frequency, as a vector.
    ///
    /// What a cell map needs in order to size walls under a coordinate map that does *not*
    /// scale all three axes equally — a cylindrical map, where the circumferential frequency
    /// varies with radius. `Lattice::sheet_scale` is the consumer.
    ///
    /// **A vector rather than a scalar, though all three components are equal here.** For these
    /// three surfaces they are equal for a nameable reason: Schwarz P and Schwarz D are fully
    /// symmetric under any permutation of their arguments, and the gyroid is cyclically
    /// symmetric, so the partial derivatives have identical distributions. That is a property
    /// of *these cells* and not of unit cells generally — a beam cell with different struts per
    /// axis has direction-dependent gradient statistics, and a scalar would silently mis-size
    /// its walls. The vector costs nothing and is right for both.
    ///
    /// **The `1/√3` is the whole of the convention, and getting it wrong scales every wall in
    /// the model by that factor.** [`TpmsKind::surface_gradient`] is the magnitude of the whole
    /// gradient vector, `|∇F|`; three equal components of a vector with that magnitude are each
    /// `|∇F|/√3`. The check is that the rectangular case must come back out unchanged: with
    /// every frequency equal to `ω`, `sqrt((ω·g/√3)² × 3)` is `ω·g`, which is exactly the
    /// formula this replaces.
    pub fn argument_gradient(self) -> Vector3<f64> {
        let g = self.surface_gradient() / 3f64.sqrt();
        Vector3::new(g, g, g)
    }

    /// Which bandings this cell can give.
    ///
    /// Every surface here gives both, because a minimal surface has two sides and two
    /// labyrinths. It is stated as a set anyway: the answer stops being "both" at the first
    /// family that is not a minimal surface — a beam cell is struts, so it is [`Banding::Solid`]
    /// only and a sheet of it is not a thing to ask for. A panel that asks this question offers
    /// the right choices for free when that lands, instead of offering one that does not exist.
    pub(crate) fn supported_bandings(self) -> &'static [Banding] {
        match self {
            TpmsKind::Gyroid
            | TpmsKind::SchwarzP
            | TpmsKind::SchwarzD
            | TpmsKind::SchoenIwp
            | TpmsKind::Neovius
            | TpmsKind::FischerKochS => &[Banding::Sheet, Banding::Solid],
        }
    }

    /// The isovalue at which `F <= iso` fills the requested fraction of a cell.
    ///
    /// **Measured, because there is no closed form for any of these surfaces.** The table is
    /// the quantiles of `F` over one full period, sampled by `tpms_profile.rs`, with linear
    /// interpolation between tenths.
    ///
    /// **Five of the six are antisymmetric about zero, and Schoen IWP is not.** For the five,
    /// `F <= 0` is exactly half the cell and the table's two halves are the same numbers negated
    /// — each is a trig sum that negates under a half-period shift. Schoen IWP has no such shift:
    /// its value runs from −5 to +3, and half its volume lies below **0.232**.
    ///
    /// That is the whole justification for the table, and it is worth saying which cell supplied
    /// it, because the spec predicted a different one. The lattice cell additions spec §4 named
    /// *Neovius* as the cell whose labyrinths are unequal; measured, Neovius is antisymmetric
    /// (±13) and Schoen IWP is the odd one. Either way a build that had assumed symmetry from
    /// the first three cells would return a different amount of material than the number typed,
    /// with nothing about the result looking wrong — which is the failure D8 exists to name.
    ///
    /// **What reading through tenths costs**, measured by `tpms_profile.rs` ("Solid density
    /// built") as the density each typed number actually builds, relative to the number typed:
    ///
    /// | kind | 0.03 | 0.05 | 0.08 | 0.15 | 0.95 | worst in 0.10–0.90 |
    /// |---|---|---|---|---|---|---|
    /// | Gyroid | 0.019 (−37%) | 0.043 (−14%) | 0.078 (−3%) | 0.151 (+1%) | 0.957 (+1%) | 0.69% at 0.14 |
    /// | Schwarz P | 0.014 (−55%) | 0.031 (−39%) | 0.067 (−16%) | 0.143 (−5%) | 0.969 (+2%) | 4.6% at 0.15 |
    /// | Schwarz D | 0.012 (−59%) | 0.028 (−44%) | 0.063 (−21%) | 0.150 (0%) | 0.972 (+2%) | 0.36% at 0.20 |
    /// | Schoen IWP | 0.013 (−58%) | 0.029 (−42%) | 0.065 (−19%) | 0.150 (0%) | 0.940 (−1%) | 0.35% at 0.85 |
    /// | Neovius | 0.011 (−63%) | 0.026 (−48%) | 0.063 (−22%) | 0.141 (−6%) | 0.974 (+3%) | 5.9% at 0.15 |
    /// | Fischer-Koch S | 0.012 (−59%) | 0.028 (−44%) | 0.064 (−20%) | 0.149 (−1%) | 0.972 (+2%) | 3.1% at 0.12 |
    ///
    /// **The table this replaced was in absolute percentage points and covered three kinds**
    /// (worst 1.18, 1.94 and 2.20 points; under 0.7 between 10% and 90%), which read as "within
    /// about one per cent" and is not: relative to a small number typed, the first tenth is off by
    /// up to two thirds. At the tenths themselves typed and built agree; between them the fill
    /// curves and the table does not. The error lives at the *ends* — Schwarz P's first step runs
    /// from −3.000 to −1.621 — and, for Neovius, Schwarz P and Fischer-Koch S, in the second tenth
    /// as well; Neovius is more than 1% off across most of 0.11–0.37.
    ///
    /// So nothing quoted a solid at the number typed: [`Self::solid_density_built`] is what the
    /// property readout reads, and still does. **Closed 2026-11-30** by reading hundredths (item
    /// 101, the owner's ruling: saved low-density parts change to build what they say).
    ///
    /// **Read through hundredths since 2026-11-30** (backlog item 101, ruled by the owner: saved
    /// parts change to match), so the table above is what the tenths cost, kept for the record;
    /// the fill now follows the number typed to within what `SOLID_BUILT_*` measures.
    pub fn isovalue_for_density(self, density: f64) -> f64 {
        let table = self.density_isovalues();
        let d = density.clamp(0.0, 1.0);
        let x = d / Self::DENSITY_STEP;
        let i = (x.floor() as usize).min(table.len() - 2);
        let t = x - i as f64;
        table[i] * (1.0 - t) + table[i + 1] * t
    }

    /// The steepest the isovalue moves per unit of density, anywhere in the table.
    ///
    /// What a *driven* density multiplies the ramp's own rate by: the value is
    /// `(F - iso(density)) / bound`, so a density that changes through space moves it at
    /// `iso'` times the ramp's rate, and the divisor that keeps the pair honest is built from
    /// the worst of it. See `driven_lattice_divisor`.
    pub(crate) fn density_slope(self) -> f64 {
        self.density_isovalues()
            .windows(2)
            .map(|w| (w[1] - w[0]).abs() / Self::DENSITY_STEP)
            .fold(0.0, f64::max)
    }

    /// The spacing of [`Self::density_isovalues`], as a fraction: hundredths (item 101).
    pub(crate) const DENSITY_STEP: f64 = 0.01;

    /// Isovalue at 0%, 1%, ... 100% relative density.
    ///
    /// **Measured by `tpms_profile.rs`; re-run it and paste the row back after touching any
    /// `f`.** A stale row here returns a different amount of material than the number typed,
    /// and nothing about the result looks wrong — which is the failure D8 exists to name.
    pub fn density_isovalues(self) -> [f64; 101] {
        match self {
            TpmsKind::Gyroid => DENSITY_GYROID,
            TpmsKind::SchwarzP => DENSITY_SCHWARZ_P,
            TpmsKind::SchwarzD => DENSITY_SCHWARZ_D,
            TpmsKind::SchoenIwp => DENSITY_SCHOEN_IWP,
            TpmsKind::Neovius => DENSITY_NEOVIUS,
            TpmsKind::FischerKochS => DENSITY_FISCHER_KOCH_S,
        }
    }

    /// The typed density whose isovalue is `iso`: the exact inverse of
    /// [`Self::isovalue_for_density`], which is piecewise linear and strictly rising.
    ///
    /// What turns an isovalue the geometry cares about -- a saddle, say -- back into the number a
    /// person types. Clamped to the table's own ends, as the forward reading is.
    pub fn density_for_isovalue(self, iso: f64) -> f64 {
        let table = self.density_isovalues();
        if iso <= table[0] {
            return 0.0;
        }
        if iso >= table[table.len() - 1] {
            return 1.0;
        }
        let i = table.windows(2).position(|w| iso <= w[1]).unwrap_or(table.len() - 2);
        let t = (iso - table[i]) / (table[i + 1] - table[i]);
        (i as f64 + t) * Self::DENSITY_STEP
    }

    /// The fraction of a cell a solid actually fills at [`Self::isovalue_for_density`]`(typed)`.
    ///
    /// **The number typed, to within a hundredth of a per cent, since 2026-11-30** (backlog item
    /// 101: the isovalue table is read through hundredths). Through tenths it was not, below a
    /// tenth: the table was linear across tenths and the fill is not, so typed 0.05 built 0.026
    /// (Neovius) to 0.043 (gyroid), and a fit read at the typed number would have overstated a part
    /// by the ratio to the power `n`. The readout still reads this, so it says what the field has
    /// whichever table it is read through. Where a solid holds
    /// together, that is up to about 2.7× at `n = 2`: a gyroid just above its floor, typed 0.028,
    /// builds 0.017. (A Neovius typed 0.05 would read 4.4× by Alabort's `ρ^2.28`, but it is
    /// separate pieces and refused before any fit is read.) This is what the property readout
    /// and its inverse read a solid at: the density the field has, not the one asked for.
    /// Closing the gap, by reading the table through hundredths, was the owner's ruling of
    /// 2026-11-30: every saved low-density part builds what it says when next opened.
    ///
    /// Measured: `SOLID_BUILT_*`, 101 rows at typed 0.00, 0.01, … 1.00, linear between them --
    /// within each tenth both the isovalue and the fill are smooth in the typed number, so
    /// hundredths interpolate near-exactly. `the_solid_density_table_is_the_fraction_the_field_fills`
    /// holds it to `Lattice::distance`.
    pub fn solid_density_built(self, typed: f64) -> f64 {
        if !typed.is_finite() {
            return f64::NAN;
        }
        let rows = self.solid_built_rows();
        let x = typed.clamp(0.0, 1.0) * 100.0;
        let i = (x.floor() as usize).min(rows.len() - 2);
        let t = x - i as f64;
        rows[i] * (1.0 - t) + rows[i + 1] * t
    }

    fn solid_built_rows(self) -> &'static [f64; 101] {
        match self {
            TpmsKind::Gyroid => &SOLID_BUILT_GYROID,
            TpmsKind::SchwarzP => &SOLID_BUILT_SCHWARZ_P,
            TpmsKind::SchwarzD => &SOLID_BUILT_SCHWARZ_D,
            TpmsKind::SchoenIwp => &SOLID_BUILT_SCHOEN_IWP,
            TpmsKind::Neovius => &SOLID_BUILT_NEOVIUS,
            TpmsKind::FischerKochS => &SOLID_BUILT_FISCHER_KOCH_S,
        }
    }

    /// The isovalue at or below which the solid `{F ≤ t}` is separate pieces, and the fill
    /// there.
    ///
    /// **Below it a solid is not a lattice.** `{F ≤ t}` gains a loop round the period only at
    /// an index-1 critical point of `F` -- a saddle -- so until `t` passes the right one the
    /// material is blobs, each round a minimum of `F`, touching nothing: no stiffness to quote
    /// and nothing to print as one part. A Neovius solid joins only above about a third full,
    /// so a typed 0.30 Neovius solid is separate pieces however lattice-like it looks drawn.
    ///
    /// The isovalue is the saddle's own value, exact where it has a closed form -- gyroid `−√2`,
    /// Schwarz P and D `−1`, Schoen IWP `−3` (on the line `(π, 0, z)` `F = −4 − cos 2z`, whose
    /// highest point is `−3`), Neovius `−3/4` (on `(π, y, y)`, `F = −3 + 6c − 4c²` at `c = 3/4`)
    /// -- and Fischer-Koch S's by Newton's method on `∇F = 0`. Which saddle is decided by a lifted
    /// flood fill. `tpms_profile.rs` measures all of it; see `SOLID_FLOOR` for its table, and
    /// `a_solid_below_its_saddle_is_separate_pieces` pins each one either side.
    pub fn solid_floor(self) -> (f64, f64) {
        let i = TpmsKind::ALL
            .iter()
            .position(|k| *k == self)
            .expect("every kind is in ALL");
        SOLID_FLOOR[i]
    }

    /// The fraction of a cubic cell a centred wall fills, against the wall over the cell.
    ///
    /// Exactly what `Lattice::distance` calls material for a sheet on a cubic rectangular map,
    /// `|F| ≤ π·g·(t/L)` with `g` the [`Self::surface_gradient`] the wall is converted through --
    /// so it is the fill of the wall as built, nominal thickness and all, not of an ideal wall.
    ///
    /// Measured: `SHEET_DENSITY_*` holds `ρ/(t/L)` at every 1% of wall to cell from 1% up to the
    /// [`Self::wall_limit`] -- item 87's rows, and its material-fraction column: one table of
    /// one field, not two. The coefficient is nearly flat (it tends to the surface's area per
    /// cell), so 1% rows interpolate near-exactly, and below the first row its coefficient is
    /// used. `None` past the wall limit, where the walls have met and this is not a sheet.
    pub fn sheet_density(self, wall_over_cell: f64) -> Option<f64> {
        let w = wall_over_cell;
        if !(w.is_finite() && w >= 0.0) || w > self.wall_limit() + 1e-9 {
            return None;
        }
        let rows = self.sheet_rows();
        // Row `i` is at `(i + 1)/100`.
        let x = w * 100.0 - 1.0;
        let coefficient = if x <= 0.0 {
            rows[0]
        } else {
            let i = (x.floor() as usize).min(rows.len() - 2);
            let t = x - i as f64;
            rows[i] * (1.0 - t) + rows[i + 1] * t
        };
        Some(coefficient * w)
    }

    fn sheet_rows(self) -> &'static [f64] {
        match self {
            TpmsKind::Gyroid => &SHEET_DENSITY_GYROID,
            TpmsKind::SchwarzP => &SHEET_DENSITY_SCHWARZ_P,
            TpmsKind::SchwarzD => &SHEET_DENSITY_SCHWARZ_D,
            TpmsKind::SchoenIwp => &SHEET_DENSITY_SCHOEN_IWP,
            TpmsKind::Neovius => &SHEET_DENSITY_NEOVIUS,
            TpmsKind::FischerKochS => &SHEET_DENSITY_FISCHER_KOCH_S,
        }
    }
}

/// Isovalue at 0%, 1%, ... 100% relative density for each cell, measured over one full period
/// by `fieldform-field/examples/tpms_profile.rs` (`-- hundredths`): the quantiles of 2^24 points
/// of `F`, each row filling its hundredth to within 5.2e-8.
///
/// **Hundredths since 2026-11-30** (backlog item 101, the owner's ruling: saved parts change to
/// match). Through tenths the fill curved between rows where the table did not, so a typed 0.05
/// built 0.026 (Neovius) to 0.043 (gyroid). Five of the six negate under a half-period shift, and
/// their rows are averaged with their mirror so the middle is nought exactly; Schoen IWP does not,
/// and is the measured quantiles as they came.
///
/// The end entries are the extremes of `F` over a cell, at their analytic values: ±1.5 for the
/// gyroid, ±3 for Schwarz P, ±√2 for Schwarz D and for Fischer-Koch S, ±13 for Neovius
/// (`3·3 + 4` at the origin), and **−5 to +3** for Schoen IWP, which is the asymmetry itself.
const DENSITY_GYROID: [f64; 101] = [
    -1.50000, -1.43566, -1.40602, -1.38119, -1.35591, -1.33024, -1.30422, -1.27788,
    -1.25122, -1.22432, -1.19714, -1.16974, -1.14206, -1.11419, -1.08613, -1.05783,
    -1.02941, -1.00079, -0.97200, -0.94305, -0.91396, -0.88471, -0.85537, -0.82586,
    -0.79625, -0.76649, -0.73663, -0.70669, -0.67666, -0.64650, -0.61627, -0.58598,
    -0.55556, -0.52509, -0.49455, -0.46394, -0.43329, -0.40257, -0.37182, -0.34098,
    -0.31014, -0.27921, -0.24829, -0.21730, -0.18632, -0.15529, -0.12427, -0.09321,
    -0.06216, -0.03109, 0.00000, 0.03109, 0.06216, 0.09321, 0.12427, 0.15529,
    0.18632, 0.21730, 0.24829, 0.27921, 0.31014, 0.34098, 0.37182, 0.40257,
    0.43329, 0.46394, 0.49455, 0.52509, 0.55556, 0.58598, 0.61627, 0.64650,
    0.67666, 0.70669, 0.73663, 0.76649, 0.79625, 0.82586, 0.85537, 0.88471,
    0.91396, 0.94305, 0.97200, 1.00079, 1.02941, 1.05783, 1.08613, 1.11419,
    1.14206, 1.16974, 1.19714, 1.22432, 1.25122, 1.27788, 1.30422, 1.33024,
    1.35591, 1.38119, 1.40602, 1.43566, 1.50000,
];
const DENSITY_SCHWARZ_P: [f64; 101] = [
    -3.00000, -2.65977, -2.47117, -2.31935, -2.18867, -2.07252, -1.96741, -1.87095,
    -1.78188, -1.69887, -1.62129, -1.54841, -1.47982, -1.41512, -1.35398, -1.29615,
    -1.24143, -1.18969, -1.14085, -1.09487, -1.05186, -1.01218, -0.97694, -0.94237,
    -0.90770, -0.87308, -0.83837, -0.80364, -0.76889, -0.73413, -0.69932, -0.66453,
    -0.62970, -0.59482, -0.55990, -0.52503, -0.49008, -0.45517, -0.42022, -0.38523,
    -0.35025, -0.31529, -0.28026, -0.24524, -0.21021, -0.17522, -0.14020, -0.10509,
    -0.07011, -0.03504, 0.00000, 0.03504, 0.07011, 0.10509, 0.14020, 0.17522,
    0.21021, 0.24524, 0.28026, 0.31529, 0.35025, 0.38523, 0.42022, 0.45517,
    0.49008, 0.52503, 0.55990, 0.59482, 0.62970, 0.66453, 0.69932, 0.73413,
    0.76889, 0.80364, 0.83837, 0.87308, 0.90770, 0.94237, 0.97694, 1.01218,
    1.05186, 1.09487, 1.14085, 1.18969, 1.24143, 1.29615, 1.35398, 1.41512,
    1.47982, 1.54841, 1.62129, 1.69887, 1.78188, 1.87095, 1.96741, 2.07252,
    2.18867, 2.31935, 2.47117, 2.65977, 3.00000,
];
const DENSITY_SCHOEN_IWP: [f64; 101] = [
    -5.00000, -4.48400, -4.20174, -3.97690, -3.78541, -3.61756, -3.46774, -3.33283,
    -3.21096, -3.10106, -3.00436, -2.92040, -2.83637, -2.75231, -2.66855, -2.58459,
    -2.50078, -2.41698, -2.33331, -2.24960, -2.16613, -2.08274, -1.99950, -1.91646,
    -1.83347, -1.75063, -1.66811, -1.58566, -1.50342, -1.42144, -1.33967, -1.25812,
    -1.17685, -1.09568, -1.01509, -0.93450, -0.85435, -0.77445, -0.69478, -0.61556,
    -0.53670, -0.45811, -0.38001, -0.30200, -0.22458, -0.14754, -0.07073, 0.00552,
    0.08122, 0.15675, 0.23160, 0.30601, 0.38023, 0.45367, 0.52665, 0.59920,
    0.67116, 0.74272, 0.81362, 0.88395, 0.95382, 1.02305, 1.09169, 1.15968,
    1.22699, 1.29371, 1.35968, 1.42507, 1.48977, 1.55373, 1.61698, 1.67948,
    1.74114, 1.80200, 1.86219, 1.92146, 1.97992, 2.03749, 2.09408, 2.14973,
    2.20448, 2.25821, 2.31088, 2.36255, 2.41309, 2.46250, 2.51064, 2.55761,
    2.60318, 2.64745, 2.69026, 2.73150, 2.77114, 2.80898, 2.84495, 2.87884,
    2.91032, 2.93916, 2.96472, 2.98608, 3.00000,
];
const DENSITY_NEOVIUS: [f64; 101] = [
    -13.00000, -10.71055, -9.52169, -8.60558, -7.84630, -7.19397, -6.62181, -6.11208,
    -5.65310, -5.23696, -4.85671, -4.50756, -4.18589, -3.88811, -3.61177, -3.35454,
    -3.11476, -2.89057, -2.68079, -2.48417, -2.29968, -2.12654, -1.96389, -1.81076,
    -1.66694, -1.53175, -1.40484, -1.28559, -1.17391, -1.06949, -0.97443, -0.89870,
    -0.83363, -0.77694, -0.72976, -0.68522, -0.64031, -0.59529, -0.55007, -0.50470,
    -0.45916, -0.41356, -0.36784, -0.32203, -0.27616, -0.23026, -0.18425, -0.13820,
    -0.09216, -0.04612, 0.00000, 0.04612, 0.09216, 0.13820, 0.18425, 0.23026,
    0.27616, 0.32203, 0.36784, 0.41356, 0.45916, 0.50470, 0.55007, 0.59529,
    0.64031, 0.68522, 0.72976, 0.77694, 0.83363, 0.89870, 0.97443, 1.06949,
    1.17391, 1.28559, 1.40484, 1.53175, 1.66694, 1.81076, 1.96389, 2.12654,
    2.29968, 2.48417, 2.68079, 2.89057, 3.11476, 3.35454, 3.61177, 3.88811,
    4.18589, 4.50756, 4.85671, 5.23696, 5.65310, 6.11208, 6.62181, 7.19397,
    7.84630, 8.60558, 9.52169, 10.71055, 13.00000,
];
const DENSITY_FISCHER_KOCH_S: [f64; 101] = [
    -1.41400, -1.24744, -1.15718, -1.08596, -1.02582, -0.97345, -0.92700, -0.88558,
    -0.84835, -0.81495, -0.78526, -0.75947, -0.74085, -0.72413, -0.70684, -0.68919,
    -0.67125, -0.65311, -0.63471, -0.61616, -0.59744, -0.57856, -0.55957, -0.54044,
    -0.52121, -0.50187, -0.48242, -0.46294, -0.44331, -0.42364, -0.40388, -0.38408,
    -0.36420, -0.34427, -0.32428, -0.30421, -0.28416, -0.26401, -0.24384, -0.22365,
    -0.20342, -0.18317, -0.16286, -0.14254, -0.12223, -0.10187, -0.08151, -0.06114,
    -0.04077, -0.02040, 0.00000, 0.02040, 0.04077, 0.06114, 0.08151, 0.10187,
    0.12223, 0.14254, 0.16286, 0.18317, 0.20342, 0.22365, 0.24384, 0.26401,
    0.28416, 0.30421, 0.32428, 0.34427, 0.36420, 0.38408, 0.40388, 0.42364,
    0.44331, 0.46294, 0.48242, 0.50187, 0.52121, 0.54044, 0.55957, 0.57856,
    0.59744, 0.61616, 0.63471, 0.65311, 0.67125, 0.68919, 0.70684, 0.72413,
    0.74085, 0.75947, 0.78526, 0.81495, 0.84835, 0.88558, 0.92700, 0.97345,
    1.02582, 1.08596, 1.15718, 1.24744, 1.41400,
];
const DENSITY_SCHWARZ_D: [f64; 101] = [
    -1.41400, -1.29439, -1.22859, -1.17616, -1.13163, -1.09274, -1.05831, -1.02783,
    -1.00137, -0.97876, -0.95600, -0.93327, -0.91034, -0.88740, -0.86429, -0.84119,
    -0.81793, -0.79466, -0.77127, -0.74784, -0.72430, -0.70077, -0.67711, -0.65344,
    -0.62968, -0.60587, -0.58204, -0.55812, -0.53419, -0.51017, -0.48617, -0.46210,
    -0.43796, -0.41384, -0.38964, -0.36545, -0.34120, -0.31696, -0.29265, -0.26838,
    -0.24401, -0.21969, -0.19531, -0.17093, -0.14657, -0.12212, -0.09771, -0.07329,
    -0.04884, -0.02445, 0.00000, 0.02445, 0.04884, 0.07329, 0.09771, 0.12212,
    0.14657, 0.17093, 0.19531, 0.21969, 0.24401, 0.26838, 0.29265, 0.31696,
    0.34120, 0.36545, 0.38964, 0.41384, 0.43796, 0.46210, 0.48617, 0.51017,
    0.53419, 0.55812, 0.58204, 0.60587, 0.62968, 0.65344, 0.67711, 0.70077,
    0.72430, 0.74784, 0.77127, 0.79466, 0.81793, 0.84119, 0.86429, 0.88740,
    0.91034, 0.93327, 0.95600, 0.97876, 1.00137, 1.02783, 1.05831, 1.09274,
    1.13163, 1.17616, 1.22859, 1.29439, 1.41400,
];

/// What each typed solid density builds, at typed 0.00, 0.01, ... 1.00: the fill of
/// `F ≤ isovalue_for_density(typed)` over one period, read by [`TpmsKind::solid_density_built`].
///
/// **Measured by `tpms_profile.rs`** ("Solid density built"), from 2²⁴ points of [`r3_point`]
/// over one period. Its error bound, the 2²² prefix against the whole: at most 0.047% where the
/// fill is at least 0.02 (Fischer-Koch S; gyroid 0.034%, Schwarz P 0.030%, Schwarz D 0.035%,
/// Schoen IWP 0.029%, Neovius 0.012%), and 2.7e-5 absolute below, where a relative figure says
/// nothing about a shape. The same run counts `Lattice::distance`'s own sign on 2²⁰ points of a
/// 10 mm lattice at typed 0.05, 0.50 and 0.95 and finds it identical, point for point, to the
/// formula's -- the conversion from a typed number to a field is the one this table assumes.
///
/// **Re-run it and paste the six arrays back after touching any `f` or `density_isovalues`.**
/// `the_solid_density_table_is_the_fraction_the_field_fills` is what fails first if they drift.
const SOLID_BUILT_GYROID: [f64; 101] = [
    0.000000, 0.010001, 0.020001, 0.029995, 0.040002, 0.049993, 0.060006, 0.070011,
    0.080009, 0.090001, 0.099999, 0.109999, 0.119990, 0.130001, 0.140000, 0.149998,
    0.159996, 0.170001, 0.179998, 0.189995, 0.200000, 0.210001, 0.220004, 0.229999,
    0.240006, 0.249999, 0.260001, 0.270003, 0.280005, 0.289996, 0.299998, 0.310009,
    0.320001, 0.329998, 0.340004, 0.349991, 0.360000, 0.369993, 0.379993, 0.390002,
    0.399997, 0.409996, 0.420000, 0.430002, 0.439996, 0.449998, 0.459998, 0.470011,
    0.479993, 0.489990, 0.499998, 0.509995, 0.519998, 0.530005, 0.539993, 0.550000,
    0.559997, 0.570007, 0.579996, 0.589996, 0.600001, 0.610003, 0.619994, 0.629995,
    0.640000, 0.649994, 0.660000, 0.669998, 0.680003, 0.690010, 0.699998, 0.710000,
    0.720007, 0.730004, 0.739995, 0.749998, 0.760010, 0.770003, 0.780009, 0.790000,
    0.800001, 0.809998, 0.819996, 0.830002, 0.839995, 0.849993, 0.859998, 0.869999,
    0.879995, 0.889999, 0.900003, 0.909999, 0.920003, 0.930006, 0.940011, 0.949995,
    0.960000, 0.969995, 0.980004, 0.989999, 1.000000,
];
const SOLID_BUILT_SCHWARZ_P: [f64; 101] = [
    0.000000, 0.009999, 0.020000, 0.029997, 0.039999, 0.050000, 0.059999, 0.069996,
    0.079998, 0.090000, 0.100000, 0.110001, 0.119998, 0.129999, 0.139999, 0.150001,
    0.159999, 0.169999, 0.179996, 0.189998, 0.199997, 0.210000, 0.219996, 0.229998,
    0.240005, 0.249999, 0.259998, 0.270003, 0.279997, 0.289996, 0.300003, 0.310003,
    0.320001, 0.330000, 0.340004, 0.349998, 0.360001, 0.370000, 0.379999, 0.390010,
    0.400003, 0.410004, 0.419994, 0.430008, 0.440000, 0.449999, 0.460002, 0.469994,
    0.479995, 0.490004, 0.500000, 0.510001, 0.519991, 0.529993, 0.540001, 0.550000,
    0.559997, 0.570008, 0.579997, 0.590004, 0.599999, 0.610006, 0.620000, 0.629998,
    0.639997, 0.649998, 0.660000, 0.669998, 0.680007, 0.690006, 0.700001, 0.709996,
    0.719998, 0.730002, 0.739995, 0.750000, 0.760003, 0.769999, 0.779997, 0.790000,
    0.799995, 0.809999, 0.819994, 0.829999, 0.840000, 0.850000, 0.859998, 0.869998,
    0.879994, 0.890002, 0.900000, 0.910000, 0.919997, 0.929995, 0.939998, 0.949999,
    0.959999, 0.969998, 0.980000, 0.989999, 1.000000,
];
const SOLID_BUILT_SCHWARZ_D: [f64; 101] = [
    0.000001, 0.010004, 0.019992, 0.030000, 0.040000, 0.049995, 0.060005, 0.069998,
    0.080001, 0.089997, 0.100007, 0.110003, 0.120002, 0.130001, 0.140005, 0.149995,
    0.159996, 0.170001, 0.180006, 0.189997, 0.199996, 0.210000, 0.219995, 0.229989,
    0.239995, 0.250012, 0.259997, 0.270005, 0.280003, 0.290000, 0.299990, 0.310006,
    0.319998, 0.329992, 0.339997, 0.349995, 0.359995, 0.369995, 0.379997, 0.389999,
    0.399996, 0.410010, 0.420005, 0.430007, 0.439999, 0.450001, 0.459998, 0.470001,
    0.480003, 0.490000, 0.499998, 0.509996, 0.519999, 0.529996, 0.539997, 0.550002,
    0.560005, 0.570008, 0.580004, 0.590016, 0.599998, 0.609996, 0.619997, 0.629997,
    0.639989, 0.650000, 0.659995, 0.669998, 0.679990, 0.690006, 0.699992, 0.710000,
    0.720010, 0.730002, 0.739998, 0.750007, 0.759996, 0.769985, 0.780002, 0.790002,
    0.799998, 0.809994, 0.819999, 0.830001, 0.839996, 0.850001, 0.860004, 0.869996,
    0.879995, 0.890006, 0.899999, 0.909993, 0.920001, 0.929998, 0.940004, 0.949999,
    0.960002, 0.970002, 0.979995, 0.990004, 0.999999,
];
const SOLID_BUILT_SCHOEN_IWP: [f64; 101] = [
    0.000000, 0.010000, 0.020000, 0.030000, 0.040000, 0.050000, 0.060000, 0.070000,
    0.080000, 0.090000, 0.100000, 0.110000, 0.120000, 0.130000, 0.140000, 0.150000,
    0.160000, 0.170000, 0.180000, 0.190000, 0.199999, 0.210000, 0.219999, 0.230000,
    0.240000, 0.250000, 0.260000, 0.270000, 0.280000, 0.290000, 0.300001, 0.310000,
    0.320000, 0.330000, 0.340000, 0.350000, 0.360000, 0.369999, 0.379999, 0.390000,
    0.400001, 0.409999, 0.420001, 0.430000, 0.440000, 0.450000, 0.460000, 0.470000,
    0.480000, 0.490000, 0.500000, 0.510000, 0.520000, 0.530000, 0.540000, 0.550000,
    0.560001, 0.570000, 0.580000, 0.590000, 0.600000, 0.610001, 0.620000, 0.629999,
    0.640000, 0.650001, 0.660000, 0.670000, 0.680000, 0.690000, 0.700001, 0.710000,
    0.720000, 0.730000, 0.740000, 0.750000, 0.760000, 0.770001, 0.779999, 0.790000,
    0.800000, 0.810001, 0.820001, 0.830001, 0.840000, 0.850001, 0.859999, 0.870001,
    0.880000, 0.890000, 0.900001, 0.909999, 0.920000, 0.930000, 0.940000, 0.950000,
    0.960000, 0.969999, 0.980000, 0.990000, 1.000000,
];
const SOLID_BUILT_NEOVIUS: [f64; 101] = [
    0.000000, 0.009999, 0.020000, 0.030003, 0.039998, 0.050001, 0.060000, 0.070005,
    0.080000, 0.090002, 0.099997, 0.110000, 0.119999, 0.130001, 0.140005, 0.149998,
    0.160004, 0.169994, 0.180007, 0.189998, 0.199998, 0.209994, 0.220005, 0.229995,
    0.240000, 0.250002, 0.260001, 0.270004, 0.279995, 0.290009, 0.300003, 0.309997,
    0.319997, 0.330001, 0.340002, 0.349998, 0.360003, 0.369998, 0.380001, 0.389991,
    0.400004, 0.409995, 0.420001, 0.430000, 0.439996, 0.450005, 0.459988, 0.469997,
    0.480003, 0.489990, 0.500001, 0.509994, 0.520003, 0.529997, 0.539986, 0.550007,
    0.559995, 0.569997, 0.580002, 0.589998, 0.600006, 0.609994, 0.620001, 0.629997,
    0.640001, 0.649998, 0.660004, 0.670003, 0.679999, 0.689997, 0.700003, 0.710010,
    0.719995, 0.730004, 0.740000, 0.750001, 0.760000, 0.769994, 0.780006, 0.789995,
    0.799998, 0.809998, 0.820006, 0.829995, 0.840003, 0.849998, 0.860004, 0.870001,
    0.879999, 0.890000, 0.899997, 0.910001, 0.920000, 0.930003, 0.940000, 0.950001,
    0.959998, 0.970004, 0.979999, 0.989998, 1.000000,
];
const SOLID_BUILT_FISCHER_KOCH_S: [f64; 101] = [
    0.000000, 0.010000, 0.019999, 0.029995, 0.039998, 0.049996, 0.059997, 0.070000,
    0.080004, 0.090000, 0.100000, 0.110009, 0.119987, 0.129990, 0.140007, 0.149995,
    0.160009, 0.169992, 0.179998, 0.190004, 0.199997, 0.210011, 0.220003, 0.229998,
    0.240012, 0.249992, 0.259997, 0.270004, 0.279997, 0.290001, 0.299991, 0.310010,
    0.319999, 0.329995, 0.340004, 0.350017, 0.360000, 0.369997, 0.380004, 0.390017,
    0.400000, 0.409991, 0.420000, 0.429996, 0.439999, 0.450002, 0.459991, 0.469998,
    0.480004, 0.490008, 0.499988, 0.510001, 0.520000, 0.529998, 0.539989, 0.549998,
    0.560001, 0.569997, 0.579993, 0.589993, 0.600000, 0.610016, 0.620003, 0.629997,
    0.640006, 0.650015, 0.660008, 0.669995, 0.680002, 0.690009, 0.699989, 0.710001,
    0.719999, 0.730004, 0.739990, 0.749991, 0.760010, 0.769997, 0.779998, 0.790012,
    0.799993, 0.810009, 0.820002, 0.829999, 0.840005, 0.849995, 0.860008, 0.869987,
    0.879989, 0.890008, 0.899995, 0.909997, 0.920003, 0.930003, 0.939998, 0.949998,
    0.960000, 0.969996, 0.979999, 0.990001, 0.999999,
];

/// Where each TPMS solid stops being separate pieces, in [`TpmsKind::ALL`] order: the saddle's
/// isovalue, and the fill there. Read by [`TpmsKind::solid_floor`].
///
/// **Measured by `tpms_profile.rs`** ("Solid floor"). Newton's method on `∇F = 0` from 14³
/// starts finds the index-1 critical points; a lifted flood fill of `{F ≤ t}` on a 64³ grid,
/// bisected forty times, finds where a component first wraps the period -- a little above the
/// saddle, since a neck must be a voxel wide -- and the floor is the highest index-1 value at or
/// below that. Newton landed on every closed form to 1e-12, and the 40³ flood that
/// `a_solid_below_its_saddle_is_separate_pieces` runs reads apart at 0.05 below and joined at
/// 0.05 above, for all six. The fill is from 2²⁴ points, within the solid table's bound.
///
/// | kind | saddle | the 64³ grid spans above | fill there | typed density at the saddle |
/// |---|---|---|---|---|
/// | Gyroid | −√2 | −1.4084 | 0.0167 | 0.028 |
/// | Schwarz P | −1 | −0.9988 | 0.2133 | 0.215 |
/// | Schwarz D | −1 | −0.9940 | 0.0806 | 0.090 |
/// | Schoen IWP | −3 | −2.9904 | 0.1005 | 0.100 |
/// | Neovius | −3/4 | −0.7416 | 0.3354 | 0.344 |
/// | Fischer-Koch S | −0.749168 (Newton) | −0.7471 | 0.1148 | 0.119 |
///
/// A Neovius solid typed below about 0.34 is therefore not one lattice, and a Schwarz P solid
/// below about 0.21; a gyroid holds together down to 2.8% typed, 1.7% built.
const SOLID_FLOOR: [(f64, f64); 6] = [
    (-std::f64::consts::SQRT_2, 0.01666),
    (-1.0, 0.21334),
    (-1.0, 0.08059),
    (-3.0, 0.10051),
    (-0.75, 0.33544),
    (-0.749_167_700_349, 0.11480),
];

/// A centred sheet's fill over the wall-to-cell ratio `w`, as `ρ/w`, at `w` = 0.01, 0.02, ...
/// up to the kind's [`TpmsKind::wall_limit`]: item 87's rows, and its material-fraction column.
/// Read by [`TpmsKind::sheet_density`].
///
/// **Measured by `tpms_profile.rs`** ("Sheet density"): the fraction of 2²⁴ points of
/// [`r3_point`] with `|F| ≤ π·surface_gradient·w`, which is what `Lattice::distance` calls
/// material for a centred sheet on a cubic rectangular map. Its error bound, the 2²² prefix
/// against the whole, row by row: at most 0.018% gyroid, 0.032% Schwarz P, 0.054% Schwarz D,
/// 0.039% Schoen IWP, 0.096% Neovius, 0.091% Fischer-Koch S. The field's own sign on 2²⁰ points
/// of a 10 mm lattice matches the formula's point for point at the first, middle and last rows.
///
/// **Re-run and paste back after touching any `f` or `surface_gradient`, and when item 86's exact
/// wall replaces the nominal one** -- the sheet field changes then and
/// `the_sheet_density_table_is_the_fraction_the_field_fills` fails until this is re-measured.
const SHEET_DENSITY_GYROID: [f64; 25] = [
    3.09232, 3.09432, 3.09488, 3.09618, 3.09701, 3.09915, 3.10124, 3.10329,
    3.10604, 3.10924, 3.11249, 3.11648, 3.12062, 3.12518, 3.13032, 3.13575,
    3.14178, 3.14835, 3.15536, 3.16314, 3.17142, 3.18061, 3.19043, 3.20131,
    3.21317,
];
const SHEET_DENSITY_SCHWARZ_P: [f64; 22] = [
    2.36847, 2.36795, 2.36851, 2.36896, 2.36913, 2.36897, 2.36933, 2.36969,
    2.36987, 2.37025, 2.37054, 2.37101, 2.37144, 2.37199, 2.37255, 2.37315,
    2.37374, 2.37453, 2.37515, 2.37583, 2.37666, 2.37755,
];
const SHEET_DENSITY_SCHWARZ_D: [f64; 20] = [
    3.82214, 3.82186, 3.82277, 3.82419, 3.82608, 3.82778, 3.82994, 3.83293,
    3.83605, 3.83949, 3.84347, 3.84777, 3.85277, 3.85795, 3.86384, 3.87018,
    3.87722, 3.88473, 3.89287, 3.90181,
];
const SHEET_DENSITY_SCHOEN_IWP: [f64; 18] = [
    3.57518, 3.57592, 3.57877, 3.58182, 3.58634, 3.59185, 3.59793, 3.60562,
    3.61430, 3.62446, 3.63602, 3.64938, 3.66433, 3.68142, 3.70101, 3.72376,
    3.74997, 3.78092,
];
const SHEET_DENSITY_NEOVIUS: [f64; 6] = [
    3.27436, 3.27429, 3.27592, 3.27822, 3.28097, 3.28512,
];
const SHEET_DENSITY_FISCHER_KOCH_S: [f64; 10] = [
    5.42147, 5.42479, 5.42996, 5.43542, 5.44427, 5.45515, 5.46851, 5.48442,
    5.50374, 5.52688,
];

// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! The environment as a table by elevation, for a room that is the same all the way round.
//!
//! # Why a table and not a cube
//!
//! A cube map spends its texels on every direction alike, and the sharpest edge it can show is a
//! texel of its first level: at 256 a face, about 0.35° in the middle of a side. A room that
//! depends on elevation alone — the horizon, the zebra — needs none of that. Turned about the
//! vertical it is itself, so what it shows along a direction depends only on that direction's
//! elevation; and so does every lobe the prefilter blurs it with, since the lobe about a turned
//! direction is the turned lobe. The whole prefiltered environment is then one row per roughness,
//! and a row can be as fine as the room's own sharpest edge asks.
//!
//! The second gain is roughness. A cube's levels step by 0.2 of perceptual roughness, and the
//! shader reads between them, so a chrome at 0.02 was the mirror mixed one part in ten with a
//! level blurred for 0.2. Rows here step by 1/31.
//!
//! # How a row is made
//!
//! As the cube's prefilter is, so the two agree wherever both can see: the lobe is
//! importance-sampled with the same point set, weighted by `n·l` with the view along the
//! reflected direction (the split sum), and each sample reads the room averaged over its own
//! footprint (filtered importance sampling). The footprint here is a span of elevation rather
//! than a mip level, read from a running integral of the room in two lookups, so it widens
//! continuously rather than in steps of two. The mirror row is the room itself, read where each
//! column is. Irradiance needs no sampling at all: a ring of the room at one elevation meets a
//! cosine lobe in closed form, so it is one integral over elevation.

use super::{d_ggx, hammersley, importance_sample_ggx, Environment};
use nalgebra::Vector3;
use rayon::prelude::*;
use std::f64::consts::{FRAC_PI_2, PI};

/// Columns from straight down to straight up, both ends included: 0.088° a column, a sixth of a
/// row of the horizon's own picture, so the table adds nothing the picture does not have.
pub(crate) const COLUMNS: u32 = 2048;

/// Roughness rows from a mirror to 1, both ends included.
pub(crate) const ROWS: u32 = 32;

/// Lobe samples per entry, as many as the cube's prefilter takes per texel and then some.
const SAMPLES: u32 = 512;

/// Intervals the room is read at over a half turn of elevation: 0.022° each, four to a column.
const SOURCE_INTERVALS: usize = 8192;

/// Columns of the irradiance, which a cosine lobe a hemisphere wide leaves smooth: 0.7° each.
pub(crate) const IRRADIANCE_COLUMNS: u32 = 256;

/// Everything a room the same all the way round needs, by elevation.
#[derive(Clone, Debug)]
pub struct ElevationTable {
    /// Columns of `specular`, from straight down to straight up, both ends included.
    pub columns: u32,
    /// Rows of `specular`, one to a roughness, from a mirror to 1, both ends included.
    pub rows: u32,
    /// `specular[row × columns + column]`: the room prefiltered for a perceptual roughness of
    /// `row / (rows − 1)`, seen along the direction at [`column_elevation`]. Row 0 is the room.
    pub specular: Vec<[f32; 4]>,
    /// Diffuse irradiance divided by π for a normal at the elevation of each of
    /// `irradiance_columns` columns, so `albedo × lookup` is the Lambert response, as the cube's
    /// irradiance map is.
    pub irradiance: Vec<[f32; 4]>,
    /// Columns of `irradiance`, over the same span of elevation.
    pub irradiance_columns: u32,
}

/// The elevation, in radians, column `column` of `columns` stands for.
pub(crate) fn column_elevation(column: u32, columns: u32) -> f64 {
    -FRAC_PI_2 + PI * column as f64 / (columns - 1) as f64
}

/// How many columns apart a row of `roughness` is computed: an eighth of the lobe's width, which
/// for GGX is about `2α` either side of the direction, at most sixteen columns (1.4°) and at
/// least one. A row narrower than eight columns is computed at every column.
fn lobe_step(roughness: f64, columns: u32) -> u32 {
    let alpha = (roughness * roughness).max(1e-3);
    let spacing = PI / (columns - 1) as f64;
    ((2.0 * alpha / (8.0 * spacing)).floor() as u32).clamp(1, 16)
}

/// The uniform Catmull-Rom spline through `nodes` at `x`, in node units, with the end nodes
/// repeated beyond the ends.
fn catmull_rom(nodes: &[[f64; 3]], x: f64) -> [f64; 3] {
    let last = nodes.len() - 1;
    let i = (x.floor().max(0.0) as usize).min(last.saturating_sub(1));
    let t = (x - i as f64).clamp(0.0, 1.0);
    let at = |k: isize| nodes[k.clamp(0, last as isize) as usize];
    let (p0, p1, p2, p3) = (at(i as isize - 1), at(i as isize), at(i as isize + 1), at(i as isize + 2));
    let (t2, t3) = (t * t, t * t * t);
    [0, 1, 2].map(|k| {
        0.5 * (2.0 * p1[k]
            + (p2[k] - p0[k]) * t
            + (2.0 * p0[k] - 5.0 * p1[k] + 4.0 * p2[k] - p3[k]) * t2
            + (3.0 * p1[k] - p0[k] - 3.0 * p2[k] + p3[k]) * t3)
    })
}

/// The direction at elevation `e`, at azimuth nought: any azimuth would do.
fn direction_at(e: f64) -> Vector3<f32> {
    Vector3::new(e.cos() as f32, 0.0, e.sin() as f32)
}

impl ElevationTable {
    pub(crate) fn bake(env: &dyn Environment) -> Self {
        Self::bake_with(env, COLUMNS, ROWS, SAMPLES)
    }

    pub(crate) fn bake_with(env: &dyn Environment, columns: u32, rows: u32, samples: u32) -> Self {
        let columns = columns.max(2);
        let rows = rows.max(2);
        let room = Room::read(env, SOURCE_INTERVALS);
        let mut specular = Vec::with_capacity((rows * columns) as usize);
        for row in 0..rows {
            if row == 0 {
                specular.extend((0..columns).into_par_iter().map(|column| {
                    let [r, g, b] = env.radiance(direction_at(column_elevation(column, columns)));
                    [r, g, b, 1.0]
                }).collect::<Vec<_>>());
                continue;
            }
            // **A wide lobe is read at fewer elevations with more samples each.** Its row is as
            // smooth as the lobe is wide, so it is computed at `step` times the column spacing and
            // filled between by a cubic; the samples saved go into the lobe, whose error falls
            // with their number (on the zebra at roughness 1: 0.012 at 512, 0.0016 at 4096,
            // 0.0001 at 32768). The cost of a row stays `columns × samples` whatever the
            // roughness. A lobe's samples depend on the roughness alone, so each row's are drawn
            // once rather than once a column.
            let roughness = row as f64 / (rows - 1) as f64;
            let step = lobe_step(roughness, columns);
            let lobe = Lobe::new(roughness, samples * step);
            let intervals = (columns - 1).div_ceil(step);
            let coarse: Vec<[f64; 3]> = (0..=intervals)
                .into_par_iter()
                .map(|k| room.prefiltered(-FRAC_PI_2 + PI * k as f64 / intervals as f64, &lobe))
                .collect();
            specular.extend((0..columns).map(|column| {
                let x = column as f64 / (columns - 1) as f64 * intervals as f64;
                let [r, g, b] = catmull_rom(&coarse, x);
                [r as f32, g as f32, b as f32, 1.0]
            }));
        }
        let irradiance_columns = IRRADIANCE_COLUMNS.min(columns);
        let irradiance = (0..irradiance_columns)
            .into_par_iter()
            .map(|column| {
                let [r, g, b] = room.irradiance(column_elevation(column, irradiance_columns));
                [r as f32, g as f32, b as f32, 1.0]
            })
            .collect();
        Self { columns, rows, specular, irradiance, irradiance_columns }
    }

    /// The prefiltered room at `elevation` and `roughness`, bilinear between columns and rows —
    /// what the shader's sampler returns, for tests that want a number.
    #[cfg(test)]
    pub(crate) fn specular_at(&self, elevation: f64, roughness: f64) -> [f64; 3] {
        let x = ((elevation + FRAC_PI_2) / PI * (self.columns - 1) as f64)
            .clamp(0.0, (self.columns - 1) as f64);
        let y = (roughness.clamp(0.0, 1.0) * (self.rows - 1) as f64).clamp(0.0, (self.rows - 1) as f64);
        let (x0, y0) = (x.floor() as u32, y.floor() as u32);
        let (x1, y1) = ((x0 + 1).min(self.columns - 1), (y0 + 1).min(self.rows - 1));
        let (tx, ty) = (x - x0 as f64, y - y0 as f64);
        let at = |c: u32, r: u32| self.specular[(r * self.columns + c) as usize];
        let mut out = [0.0; 3];
        for (c, r, w) in [
            (x0, y0, (1.0 - tx) * (1.0 - ty)),
            (x1, y0, tx * (1.0 - ty)),
            (x0, y1, (1.0 - tx) * ty),
            (x1, y1, tx * ty),
        ] {
            for (o, v) in out.iter_mut().zip(at(c, r)) {
                *o += f64::from(v) * w;
            }
        }
        out
    }

    /// The irradiance at a normal of `elevation`, linear between columns.
    #[cfg(test)]
    pub(crate) fn irradiance_at(&self, elevation: f64) -> [f64; 3] {
        let last = (self.irradiance_columns - 1) as f64;
        let x = ((elevation + FRAC_PI_2) / PI * last).clamp(0.0, last);
        let x0 = x.floor() as u32;
        let x1 = (x0 + 1).min(self.irradiance_columns - 1);
        let t = x - x0 as f64;
        let (a, b) = (self.irradiance[x0 as usize], self.irradiance[x1 as usize]);
        [0, 1, 2].map(|k| f64::from(a[k]) * (1.0 - t) + f64::from(b[k]) * t)
    }
}

/// One roughness's lobe, as samples about a reflected direction: how far each sample's half
/// vector leans toward the zenith and along the direction, its `n·l`, and the half-width of the
/// span of elevation its footprint averages.
///
/// The cube's prefilter draws these afresh for every texel; they depend on the roughness alone.
/// Two components of a half vector are kept, because only the reflected sample's height is read,
/// and the level component adds nothing to it.
struct Lobe {
    /// `(toward the zenith, along the direction, n·l, half-width)` for each sample that reflects
    /// above the surface.
    samples: Vec<(f64, f64, f64, f64)>,
    weight: f64,
}

impl Lobe {
    fn new(roughness: f64, samples: u32) -> Self {
        // The same floor the cube's prefilter puts under the lobe's width.
        let alpha = ((roughness * roughness) as f32).max(1e-3);
        let mut kept = Vec::with_capacity(samples as usize);
        let mut weight = 0.0;
        for i in 0..samples {
            let (u, v) = hammersley(i, samples);
            let h = importance_sample_ggx(u, v, alpha);
            let n_dot_h = f64::from(h.z);
            // With the view along the direction, `n·l = 2 (n·h)² − 1`.
            let n_dot_l = 2.0 * n_dot_h * n_dot_h - 1.0;
            if n_dot_l <= 0.0 {
                continue;
            }
            // The sample's own solid angle, as the cube's prefilter reckons it, read as a span of
            // elevation as wide as the texel a cube would have chosen for it.
            let pdf = f64::from(d_ggx(h.z, alpha)) * 0.25;
            let solid_angle = 1.0 / (samples as f64 * pdf + 1e-6);
            kept.push((f64::from(h.x), n_dot_h, n_dot_l, solid_angle.sqrt()));
            weight += n_dot_l;
        }
        Self { samples: kept, weight }
    }
}

/// The room read at evenly spaced elevations over a whole turn through both poles, with its
/// running integral, so any span of elevation is averaged in two lookups.
///
/// **Folded at the poles**: an elevation past straight up is the elevation on the far side of
/// it, since a direction carried over the pole comes down the other side at the same height.
/// A footprint that reaches over a pole therefore averages what is really there, rather than a
/// clamped edge counted twice.
struct Room {
    step: f64,
    /// At `−π + i·step`, for `i` in `0..=2n`.
    values: Vec<[f64; 3]>,
    /// The integral from `−π` to each of those.
    integral: Vec<[f64; 3]>,
}

impl Room {
    fn read(env: &dyn Environment, half_turn_intervals: usize) -> Self {
        let n = half_turn_intervals.max(2);
        let step = PI / n as f64;
        let fold = |e: f64| {
            if e > FRAC_PI_2 {
                PI - e
            } else if e < -FRAC_PI_2 {
                -PI - e
            } else {
                e
            }
        };
        let values: Vec<[f64; 3]> = (0..=2 * n)
            .into_par_iter()
            .map(|i| env.radiance(direction_at(fold(-PI + i as f64 * step))).map(f64::from))
            .collect();
        let mut integral = Vec::with_capacity(values.len());
        let mut sum = [0.0; 3];
        integral.push(sum);
        for pair in values.windows(2) {
            for k in 0..3 {
                sum[k] += 0.5 * (pair[0][k] + pair[1][k]) * step;
            }
            integral.push(sum);
        }
        Self { step, values, integral }
    }

    /// Which interval `e` falls in, and how far into it, with `e` held to the whole turn.
    fn locate(&self, e: f64) -> (usize, f64) {
        let last = self.values.len() - 2;
        let x = (e.clamp(-PI, PI) + PI) / self.step;
        let i = (x.floor().max(0.0) as usize).min(last);
        (i, (x - i as f64).clamp(0.0, 1.0))
    }

    fn at(&self, e: f64) -> [f64; 3] {
        let (i, t) = self.locate(e);
        let (a, b) = (self.values[i], self.values[i + 1]);
        [0, 1, 2].map(|k| a[k] + (b[k] - a[k]) * t)
    }

    /// The integral from `−π` to `e`, exact for the piecewise-linear reading.
    fn integral_to(&self, e: f64) -> [f64; 3] {
        let (i, t) = self.locate(e);
        let (a, b) = (self.values[i], self.values[i + 1]);
        let h = t * self.step;
        [0, 1, 2].map(|k| self.integral[i][k] + a[k] * h + (b[k] - a[k]) * t * h * 0.5)
    }

    /// The room averaged over elevations `lo` to `hi`.
    fn mean(&self, lo: f64, hi: f64) -> [f64; 3] {
        let (lo, hi) = (lo.max(-PI), hi.min(PI));
        if hi - lo < self.step * 1e-3 {
            return self.at(0.5 * (lo + hi));
        }
        let (a, b) = (self.integral_to(lo), self.integral_to(hi));
        [0, 1, 2].map(|k| (b[k] - a[k]) / (hi - lo))
    }

    /// The room seen in a reflection with `lobe` along the direction at elevation `e`, with the
    /// view along that direction: the cube's `prefilter`, with the footprint a span of elevation.
    ///
    /// The lobe's frame about the direction is one vector toward the zenith and one level: any
    /// pair would do for a round lobe, and this one puts all of a sample's height in two terms.
    /// A sample `h` reflects to `l = 2 (n·h) h − n`, whose height is `2 (n·h)(h·z) − sin e`, with
    /// `h·z = cos e · h_up + sin e · (n·h)`.
    fn prefiltered(&self, e: f64, lobe: &Lobe) -> [f64; 3] {
        if lobe.weight <= 0.0 {
            return self.at(e);
        }
        let (s, c) = e.sin_cos();
        let mut sum = [0.0f64; 3];
        for &(up, n_dot_h, n_dot_l, half) in &lobe.samples {
            let height = 2.0 * n_dot_h * (c * up + s * n_dot_h) - s;
            let at = height.clamp(-1.0, 1.0).asin();
            let value = self.mean(at - half, at + half);
            for (o, v) in sum.iter_mut().zip(value) {
                *o += v * n_dot_l;
            }
        }
        sum.map(|v| v / lobe.weight)
    }

    /// Diffuse irradiance over π for a normal at elevation `e`.
    ///
    /// A ring of the room at elevation `φ` meets the cosine lobe in closed form: with
    /// `a = cos e cos φ` and `b = sin e sin φ`, `n·l = a cos ψ + b` round the ring, whose positive
    /// part integrates to `2(b ψ₀ + a sin ψ₀)` with `cos ψ₀ = −b/a`, or to the whole ring or none
    /// of it. What remains is one integral over `φ`, by the midpoint rule over the reading.
    fn irradiance(&self, e: f64) -> [f64; 3] {
        let n = ((self.values.len() - 1) / 2).max(1);
        let step = PI / n as f64;
        let (se, ce) = e.sin_cos();
        let mut sum = [0.0f64; 3];
        for i in 0..n {
            let phi = -FRAC_PI_2 + (i as f64 + 0.5) * step;
            let (sp, cp) = phi.sin_cos();
            let a = ce * cp;
            let b = se * sp;
            let ring = if b >= a {
                2.0 * PI * b
            } else if b <= -a {
                0.0
            } else {
                let psi = (-b / a).clamp(-1.0, 1.0).acos();
                2.0 * (b * psi + a * psi.sin())
            };
            let w = ring * cp * step;
            if w > 0.0 {
                for (o, v) in sum.iter_mut().zip(self.at(phi)) {
                    *o += v * w;
                }
            }
        }
        sum.map(|v| v / PI)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{BakeSettings, EnvironmentMaps, Horizon, Zebra};
    use super::*;

    /// The same radiance in every direction, said to be by elevation, which it is.
    struct Even(f32);

    impl Environment for Even {
        fn radiance(&self, _dir: Vector3<f32>) -> [f32; 3] {
            [self.0; 3]
        }
        fn by_elevation(&self) -> bool {
            true
        }
    }

    /// The prefiltered room by brute force, sharing nothing with either bake but the lobe's
    /// formula: the split sum's `∫ L(l) (n·l) D(h)/4 dΩ / ∫ (n·l) D(h)/4 dΩ`, in polar
    /// coordinates about the reflected direction, read off the room itself on a grid that is fine
    /// where the lobe is narrow (the angle from the direction goes as the square of the step).
    fn reference(env: &dyn Environment, e: f64, roughness: f64) -> f64 {
        let alpha = ((roughness * roughness) as f32).max(1e-3);
        let (s, c) = e.sin_cos();
        let (steps, turns) = (3000, 360);
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for k in 0..steps {
            let (a, b) = (k as f64 / steps as f64, (k + 1) as f64 / steps as f64);
            let (g0, g1) = (a * a * FRAC_PI_2, b * b * FRAC_PI_2);
            let gamma = 0.5 * (g0 + g1);
            let d = f64::from(d_ggx((0.5 * gamma).cos() as f32, alpha));
            let ring = d * 0.25 * gamma.cos() * gamma.sin() * (g1 - g0);
            for t in 0..turns {
                let psi = 2.0 * PI * (t as f64 + 0.5) / turns as f64;
                let height = s * gamma.cos() + c * gamma.sin() * psi.cos();
                let l = f64::from(env.radiance(direction_at(height.clamp(-1.0, 1.0).asin()))[0]);
                num += l * ring;
                den += ring;
            }
        }
        num / den
    }

    /// The cosine-weighted mean of the room about the direction at `e`, on a plain grid of the
    /// sphere: what the irradiance's closed form is held to.
    fn cosine_mean(env: &dyn Environment, e: f64) -> f64 {
        let n = 600;
        let r = Vector3::new(e.cos(), 0.0, e.sin());
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for a in 0..n {
            let el = -FRAC_PI_2 + PI * (a as f64 + 0.5) / n as f64;
            let room = f64::from(env.radiance(direction_at(el))[0]);
            for b in 0..2 * n {
                let az = 2.0 * PI * (b as f64 + 0.5) / (2 * n) as f64;
                let cos = r.dot(&Vector3::new(el.cos() * az.cos(), el.cos() * az.sin(), el.sin()));
                if cos > 0.0 {
                    num += room * cos * el.cos();
                    den += cos * el.cos();
                }
            }
        }
        num / den
    }

    /// Elevations where the horizon is flat, where it climbs to its line, at the line's edge, and
    /// below it on the floor.
    const PROBES_DEG: [f64; 8] = [-40.0, -5.0, 3.0, 6.5, 7.5, 9.0, 20.0, 60.0];

    /// The furnace: blurring a constant changes nothing, and the Lambert response to a constant is
    /// that constant, so every entry of every row and the irradiance are the room's value.
    #[test]
    fn an_even_room_reads_its_own_value_at_every_elevation_and_roughness() {
        let table = ElevationTable::bake_with(&Even(0.7), 257, 9, 256);
        for (k, v) in table.specular.iter().enumerate() {
            assert!((v[0] - 0.7).abs() < 1e-5, "entry {k}: {v:?}");
        }
        for (k, v) in table.irradiance.iter().enumerate() {
            assert!((v[0] - 0.7).abs() < 1e-4, "irradiance {k}: {v:?}");
        }
    }

    /// Row 0 is the room, read where each column is: a mirror shows the environment itself, to
    /// the precision a texel is stored at.
    #[test]
    fn the_mirror_row_is_the_room_itself() {
        let table = ElevationTable::bake(&Horizon);
        for column in 0..table.columns {
            let e = column_elevation(column, table.columns);
            let want = Horizon.radiance(direction_at(e));
            let got = table.specular[column as usize];
            for k in 0..3 {
                assert!((got[k] - want[k]).abs() < 1e-6, "column {column}: {got:?} against {want:?}");
            }
        }
    }

    /// **Held to the integral itself, and more nearly than the cube is.** A brute-force integral
    /// of the lobe over the room shares nothing with either bake. At a row's own roughness the
    /// table is within 0.002 of it, in a room that spans 0.07 to 0.88 in linear light; between
    /// rows it is linear in roughness, which near the line's edge costs a little more. The cube
    /// is held to the same integral beside it: measured 2026-11-21, 0.012 to 0.023 off at its
    /// five blurred levels against the table's 0.0005 to 0.0014, because its last levels are 16
    /// and 8 texels a face.
    #[test]
    fn the_table_is_the_lobe_integral_and_nearer_it_than_the_cube() {
        let table = ElevationTable::bake(&Horizon);
        let cube = EnvironmentMaps::bake_cubes(&Horizon, BakeSettings::sharp());
        let last = (table.rows - 1) as f64;
        let at_rows: Vec<f64> = [1.0, 2.0, 4.0, 8.0, 16.0, 31.0].iter().map(|r| r / last).collect();
        let between = [0.02, 0.05, 0.1, 0.3];
        let levels = cube.specular.len() - 1;
        let cube_levels: Vec<f64> = (1..=levels).map(|l| l as f64 / levels as f64).collect();
        let cases: Vec<(f64, f64)> = at_rows
            .iter()
            .chain(&between)
            .chain(&cube_levels)
            .flat_map(|&r| PROBES_DEG.iter().map(move |&e| (r, e.to_radians())))
            .collect();
        let truths: Vec<f64> = cases.par_iter().map(|&(r, e)| reference(&Horizon, e, r)).collect();
        for ((r, e), truth) in cases.iter().zip(&truths) {
            let got = table.specular_at(*e, *r)[0];
            let allowed = if at_rows.contains(r) || cube_levels.contains(r) { 0.002 } else { 0.006 };
            assert!((got - truth).abs() < allowed, "roughness {r} at {:.1}°: {got} against {truth}", e.to_degrees());
        }
        for (level, r) in cube_levels.iter().enumerate().map(|(k, r)| (k + 1, r)) {
            let (mut table_off, mut cube_off) = (0.0f64, 0.0f64);
            for ((cr, e), truth) in cases.iter().zip(&truths) {
                if cr != r {
                    continue;
                }
                table_off = table_off.max((table.specular_at(*e, *r)[0] - truth).abs());
                cube_off = cube_off.max((f64::from(cube.specular[level].sample(direction_at(*e))[0]) - truth).abs());
            }
            assert!(table_off * 4.0 < cube_off, "level {level}: table {table_off} against cube {cube_off}");
        }

        // The zebra's rough rows held to the same integral: the sharpest room there is, averaged
        // by the widest lobes, which is where too few samples showed first (0.012 off at 512 a
        // lobe, before a wide lobe was given more). Measured 2026-11-21: 0.0003 at worst.
        let zebra = Zebra::default();
        let striped = ElevationTable::bake(&zebra);
        let cases: Vec<(f64, f64)> = [12.0 / last, 1.0]
            .iter()
            .flat_map(|&r| [-70.0f64, -10.0, 2.0, 45.0, 80.0].map(|e| (r, e.to_radians())))
            .collect();
        let truths: Vec<f64> = cases.par_iter().map(|&(r, e)| reference(&zebra, e, r)).collect();
        for ((r, e), truth) in cases.iter().zip(&truths) {
            let got = striped.specular_at(*e, *r)[0];
            assert!((got - truth).abs() < 0.001, "zebra, roughness {r} at {:.1}°: {got} against {truth}", e.to_degrees());
        }
    }

    /// At roughness 1 the lobe is a cosine, so the last row is the irradiance; and the irradiance's
    /// ring formula is held to a plain integral over the sphere.
    #[test]
    fn at_roughness_one_the_row_is_the_irradiance_and_the_irradiance_is_its_integral() {
        let table = ElevationTable::bake(&Horizon);
        let probes: Vec<f64> = PROBES_DEG.iter().map(|e| e.to_radians()).collect();
        let means: Vec<f64> = probes.par_iter().map(|&e| cosine_mean(&Horizon, e)).collect();
        for (e, mean) in probes.iter().zip(&means) {
            let irradiance = table.irradiance_at(*e)[0];
            assert!((irradiance - mean).abs() < 2e-4, "irradiance {irradiance} against {mean} at {e}");
        }
        for i in 0..=90 {
            let e = (i as f64 / 90.0 - 0.5) * PI * 0.98;
            let (row, irradiance) = (table.specular_at(e, 1.0)[0], table.irradiance_at(e)[0]);
            assert!((row - irradiance).abs() < 0.005, "at {e}: the last row {row}, the irradiance {irradiance}");
        }
    }

    /// Only a blur: a rougher row never varies more along its length than a smoother one, since
    /// each is a wider average of the same room. And the prefilter adds no ripple of its own: on
    /// the rows whose lobe is wider than the degree and a half the ripple is measured against
    /// (below that a row's own edges are not ripple), no column strays from its neighbours' mean
    /// by more than two steps of a half float at a half.
    #[test]
    fn each_rougher_row_varies_no_more_than_the_one_before() {
        for (name, table) in [("horizon", ElevationTable::bake(&Horizon)), ("zebra", ElevationTable::bake(&Zebra::default()))] {
            let row = |r: u32| -> Vec<f64> {
                let start = (r * table.columns) as usize;
                table.specular[start..start + table.columns as usize].iter().map(|v| f64::from(v[0])).collect()
            };
            // Seventeen columns, a degree and a half.
            let smoothed = |v: &[f64]| -> Vec<f64> {
                (8..v.len() - 8).map(|k| v[k - 8..=k + 8].iter().sum::<f64>() / 17.0).collect()
            };
            let variation = |v: &[f64]| -> f64 { v.windows(2).map(|w| (w[1] - w[0]).abs()).sum() };
            let mut previous = f64::INFINITY;
            for r in 0..table.rows {
                let values = row(r);
                let smooth = smoothed(&values);
                if r as f64 / (table.rows - 1) as f64 >= 0.3 {
                    let ripple = (8..values.len() - 8).map(|k| (values[k] - smooth[k - 8]).abs()).fold(0.0, f64::max);
                    assert!(ripple < 0.0005, "{name} row {r}: a ripple of {ripple}");
                }
                let now = variation(&smooth);
                // Give or take 0.05, which is what a row flat to within the ripple bound sums to
                // over two thousand columns: the zebra's roughest rows, which are a half to that.
                assert!(now <= previous * 1.001 + 0.05, "{name} row {r}: {now} after {previous}");
                previous = now;
            }
        }
    }

    /// **What the table is for, measured**: chrome's 0.02 under the horizon. The steepest the
    /// reflection changes with elevation near the line, against the room's own steepest, from
    /// the table and from the cube as the shader reads it (level `0.02 × 5`, a tenth of the way
    /// to the first blurred level). Measured 2026-11-21: the table keeps 95 % of the picture's
    /// edge, the cube 73 %.
    #[test]
    fn chrome_sees_the_horizon_edge_sharper_from_the_table_than_from_the_cube() {
        let cube = EnvironmentMaps::bake_cubes(&Horizon, BakeSettings::sharp());
        let table = ElevationTable::bake(&Horizon);
        let roughness = 0.02;
        let level = roughness * (cube.specular.len() - 1) as f64;
        let from_cube = |e: f64| {
            let d = direction_at(e);
            let a = f64::from(cube.specular[0].sample(d)[0]);
            let b = f64::from(cube.specular[1].sample(d)[0]);
            a + (b - a) * level
        };
        let steepest = |read: &dyn Fn(f64) -> f64| -> f64 {
            let n = 4000;
            (0..n)
                .map(|i| {
                    let a = (5.0 + 4.0 * i as f64 / n as f64).to_radians();
                    let b = (5.0 + 4.0 * (i + 1) as f64 / n as f64).to_radians();
                    (read(a) - read(b)).abs() / (b - a)
                })
                .fold(0.0, f64::max)
        };
        let room = steepest(&|e| f64::from(Horizon.radiance(direction_at(e))[0]));
        let kept_by_table = steepest(&|e| table.specular_at(e, roughness)[0]) / room;
        let kept_by_cube = steepest(&from_cube) / room;
        assert!(kept_by_table > 0.9, "the table keeps {kept_by_table} of the edge");
        assert!(kept_by_cube < 0.8, "the cube keeps {kept_by_cube} of the edge");
    }

    /// The claim [`Environment::by_elevation`] makes, held to every room that makes it: the same
    /// radiance at every azimuth. And the two that should make it do.
    #[test]
    fn every_room_said_to_be_by_elevation_is_the_same_all_round() {
        use super::super::EnvironmentChoice;
        let claimed: Vec<_> = EnvironmentChoice::ALL.into_iter().filter(|c| c.environment().by_elevation()).collect();
        assert_eq!(claimed, vec![EnvironmentChoice::Horizon, EnvironmentChoice::Zebra]);
        for choice in claimed {
            let env = choice.environment();
            for i in 0..=60 {
                let e = (i as f32 / 60.0 - 0.5) * std::f32::consts::PI;
                let first = env.radiance(Vector3::new(e.cos(), 0.0, e.sin()));
                for azimuth in [0.7f32, 1.9, 3.1, 4.4, 5.8] {
                    let d = Vector3::new(e.cos() * azimuth.cos(), e.cos() * azimuth.sin(), e.sin());
                    let other = env.radiance(d);
                    for k in 0..3 {
                        assert!((first[k] - other[k]).abs() < 1e-5, "{choice:?} at elevation {e}, azimuth {azimuth}");
                    }
                }
            }
        }
    }

    /// The bake answers for the room it was given: a table and one-texel cubes for a room by
    /// elevation, cubes and no table for any other.
    #[test]
    fn a_room_by_elevation_bakes_a_table_and_any_other_bakes_cubes() {
        use super::super::EnvironmentChoice;
        for choice in EnvironmentChoice::ALL {
            let maps = choice.bake();
            let by_elevation = choice.environment().by_elevation();
            assert_eq!(maps.elevation.is_some(), by_elevation, "{choice:?}");
            assert_eq!(maps.specular[0].size == 1, by_elevation, "{choice:?}");
        }
    }
}

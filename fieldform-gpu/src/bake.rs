// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! Turning a field that can only answer at points into one a GPU can sample.
//!
//! # Why anything gets baked at all
//!
//! A lattice is thirty operations and evaluates on the GPU directly. A cage's limit surface
//! cannot: there is no closed form for "the surface you get after dragging these control
//! points", so answering *how far is this point from the surface* means searching actual
//! geometry through a bounding volume hierarchy. That search is fine on a CPU asking a few
//! hundred thousand times, and hopeless on a GPU asking hundreds of millions of times a frame.
//!
//! So the answers are computed once, into a grid the GPU reads instead of searching. This is
//! the line the architecture already draws: **procedural geometry stays procedural, and only
//! irreducible leaves get baked.** A cage is irreducible. A lattice never is — it is almost
//! entirely surface, so a grid over it would be enormous and buy nothing.
//!
//! # Narrow band
//!
//! Only distances near the surface are worth storing. Far from it, the exact number does not
//! affect where the surface is, and storing it at full resolution is most of the memory for
//! none of the accuracy. So values are clamped to ±[`BakedField::band`].
//!
//! Clamping *reduces* magnitude, which means the stored value never exceeds the true distance.
//! That direction matters: a renderer stepping along a ray treats the value as a safe travel
//! distance, so understating it is slow and overstating it steps through surfaces. Clamping is
//! therefore safe by construction, and the test below asserts it rather than assuming it.

use fieldform_field::{BakeSide, ScalarField};
use nalgebra::{Point3, Vector3};
use rayon::prelude::*;

/// How many samples along a row one interval test covers.
///
/// One test costs a distance query and a little arithmetic; skipping a run of samples saves
/// that many queries. Too short and the tests dominate, too long and the bound is too loose to
/// prove anything. Sixteen is measured, not guessed — see `bake_normal_accuracy`.
const SKIP_RUN: usize = 16;

/// A field sampled onto a uniform grid, ready to become a 3D texture.
///
/// Stored as `f32` because that is what a GPU texture holds. Geometry is `f64` everywhere else
/// in fieldform; this is one of the two places the two meet, and it is deliberately visible.
#[derive(Debug, Clone)]
pub struct BakedField {
    /// Samples per axis. One more than the number of cells, since both ends are sampled.
    pub dims: [usize; 3],
    /// World position of sample (0, 0, 0).
    pub lo: Point3<f64>,
    /// World size of one cell, per axis.
    pub cell: Vector3<f64>,
    /// Distances beyond this are clamped. See the module docs.
    pub band: f64,
    /// Row-major: `x` fastest, then `y`, then `z`.
    pub data: Vec<f32>,
    /// The field's own normal at each sample, in the same order as `data`.
    ///
    /// Stored rather than recovered, and that is the entire point. Differencing a sampled
    /// field to find its normal reproduces whatever the sampling made piecewise-constant — for
    /// a grid, the cells; for a distance-to-triangles field underneath, the triangles. Measured
    /// on a 100 mm cage, differencing was 4.56 degrees off the true normal at the traced
    /// viewport's settings, against 1.48 degrees for faceting already judged visible.
    /// `bake_normal_accuracy` is the example that produced those numbers.
    ///
    /// Carrying the real answer instead also decouples shading from resolution: the grid then
    /// governs only how closely the *surface* is placed, exactly as analytic normals decoupled
    /// shading from subdivision level for cages.
    ///
    /// **Not always unit length.** A sample near a crease is stored at [`PLANE_MARK`] and more,
    /// which tells a reader to read its cell as planes ([`mark_planes`]) and which side of the
    /// surface the sample is on; and a sample whose closest point is *on* a crease holds the
    /// direction from the crease rather than the shading normal there, at [`CREASE_MARK`].
    pub normals: Vec<[f32; 3]>,
}

impl BakedField {
    /// Samples `field` over `bounds` at `resolution` cells along its longest axis.
    ///
    /// `band` is how far either side of the surface is stored exactly. A sensible default is a
    /// few cells' worth — enough that a renderer approaching the surface has real distances to
    /// work with, and no more.
    pub fn new(
        field: &(dyn ScalarField + Sync),
        bounds: (Point3<f64>, Point3<f64>),
        resolution: usize,
        band: f64,
    ) -> Self {
        Self::new_cancellable(field, bounds, resolution, band, &|| false)
            .expect("a bake nobody can stop always finishes")
    }

    /// [`Self::new`], stoppable between slabs.
    ///
    /// **Because a settled bake outlives the geometry it was for.** It runs on a worker while
    /// the model is still being dragged, and every edit makes the one in flight useless — but
    /// useless work still holds every core, and the draft bake the drag itself needs then waits
    /// behind it. Measured in the application: a draft bake of a 100 mm cage that costs 15 ms
    /// alone took **1.2 seconds** with a settled bake of the previous edit still running.
    ///
    /// Checked once per z-slab, which is a few tens of milliseconds of work at the settled
    /// resolutions and nothing at all at the draft one.
    pub fn new_cancellable(
        field: &(dyn ScalarField + Sync),
        bounds: (Point3<f64>, Point3<f64>),
        resolution: usize,
        band: f64,
        stop: &(dyn Fn() -> bool + Sync),
    ) -> Option<Self> {
        let (lo, hi) = bounds;
        let extent = hi - lo;
        let longest = extent.x.max(extent.y).max(extent.z);
        let resolution = resolution.max(1);
        let step = longest / resolution as f64;

        let dims = [
            ((extent.x / step).ceil() as usize).max(1) + 1,
            ((extent.y / step).ceil() as usize).max(1) + 1,
            ((extent.z / step).ceil() as usize).max(1) + 1,
        ];
        let cell = Vector3::new(step, step, step);

        // Parallel across z-slabs, which are independent and each large enough that splitting
        // pays for itself. Matches how `mesh_field` samples, for the same reason.
        let mut data = vec![0.0f32; dims[0] * dims[1] * dims[2]];
        let mut normals = vec![[0.0f32; 3]; dims[0] * dims[1] * dims[2]];
        // Which side of the surface each sample found its closest point on, or `ON_CREASE`; see
        // `mark_planes`.
        let mut side = vec![0u8; dims[0] * dims[1] * dims[2]];
        let plane = dims[0] * dims[1];
        data.par_chunks_mut(plane)
            .zip(normals.par_chunks_mut(plane))
            .zip(side.par_chunks_mut(plane))
            .enumerate()
            .for_each(|(k, ((slab, normal_slab), side_slab))| {
                if stop() {
                    return;
                }
                let mut j = 0;
                while j < dims[1] {
                    let mut i = 0;
                    while i < dims[0] {
                        // Ask what the field can possibly do over this run of samples before
                        // evaluating any of them. Most of a bake is far from the surface and
                        // ends up clamped to the band, so computing an exact distance there is
                        // work thrown away — and a cage's distance is a hierarchy traversal,
                        // not an arithmetic expression. This is what `ScalarField::interval`
                        // was added for; until now nothing consumed it.
                        let run = (dims[0] - i).min(SKIP_RUN);
                        let block_lo = lo
                            + Vector3::new(
                                i as f64 * cell.x,
                                j as f64 * cell.y,
                                k as f64 * cell.z,
                            );
                        // A cell of margin on every side, so a run filled with the band value
                        // still interpolates correctly against an evaluated neighbour.
                        let pad = Vector3::new(cell.x, cell.y, cell.z);
                        let block_hi = block_lo + Vector3::new((run - 1) as f64 * cell.x, 0.0, 0.0);
                        let (bound_lo, bound_hi) =
                            field.interval(block_lo - pad, block_hi + pad);

                        if bound_lo >= band || bound_hi <= -band {
                            // Provably outside the band for its whole length. The stored value
                            // is the clamp; the stored normal is never read, because a ray only
                            // asks for a normal where it found a surface and there is none here.
                            let value = if bound_lo >= band { band } else { -band } as f32;
                            for step in 0..run {
                                let at = j * dims[0] + i + step;
                                slab[at] = value;
                                normal_slab[at] = [0.0, 0.0, 1.0];
                            }
                            i += run;
                            continue;
                        }

                        // **And what is left, shortened to this run** -- backlog item 17. The
                        // bound above says whether the run is worth evaluating; the same
                        // interval walk says which branches could have produced it, and the
                        // rest are deleted. Built once for the run and used for every sample
                        // and every normal in it, which is what makes it pay: a run that keeps
                        // one body out of forty evaluates one.
                        //
                        // `None` for a field with no branches to drop, which is every leaf --
                        // the whole field is then the shortest there is.
                        let shortened = field.pruned_to(block_lo - pad, block_hi + pad);
                        let near: &(dyn ScalarField + Sync) = match &shortened {
                            Some(local) => local.as_ref(),
                            None => field,
                        };
                        for step in 0..run {
                            let p = block_lo + Vector3::new(step as f64 * cell.x, 0.0, 0.0);
                            let at = j * dims[0] + i + step;
                            // Both from one question: a cage finds its distance and its
                            // normal at the same closest point, and asking twice searched for
                            // that point twice at every sample.
                            let (value, normal, on) = near.bake_sample(p);
                            slab[at] = value.clamp(-band, band) as f32;
                            // Falls back to differencing only for a field with no analytic
                            // answer of its own. A cage has one, which is the case this exists
                            // to carry.
                            let n = normal.unwrap_or_else(|| central_difference(near, p, cell.x));
                            normal_slab[at] = [n.x as f32, n.y as f32, n.z as f32];
                            side_slab[at] = match on {
                                BakeSide::Face(number) => number.min(BakeSide::COUNT - 1),
                                BakeSide::Crease => ON_CREASE,
                            };
                        }
                        i += run;
                    }
                    j += 1;
                }
            });

        // Asked after the pass rather than trusted to it: a stopped bake leaves the slabs it
        // never reached at zero, and a grid of zeroes is a solid block of surface everywhere
        // rather than an empty one — the worst possible thing to hand a tracer.
        if stop() {
            return None;
        }
        mark_planes(dims, &data, band, &mut normals, &side);
        Some(Self { dims, lo, cell, band, data, normals })
    }

    /// Bytes the grid occupies as an RGBA `f32` texture — normal in `xyz`, distance in `w`.
    ///
    /// Four channels rather than one, which is the price of carrying the normal. It buys back
    /// more than it costs: because shading no longer depends on how finely the grid samples,
    /// the resolution can drop to whatever the *surface position* needs.
    pub fn size_bytes(&self) -> usize {
        self.data.len() * std::mem::size_of::<f32>() * 4
    }

    /// The grid as RGBA texels: normal in `xyz`, distance in `w`.
    pub(crate) fn texels(&self) -> Vec<[f32; 4]> {
        self.data
            .iter()
            .zip(&self.normals)
            .map(|(d, n)| [n[0], n[1], n[2], *d])
            .collect()
    }

    /// The normal at `p`, read as the shader reads it: interpolated trilinearly, except in a
    /// cell beside a crease, where it is the normal of the face the point is on ([`Self::read`]).
    ///
    /// Interpolating normals is smooth across cell boundaries in a way that differencing the
    /// interpolated *distance* is not — the same reason a mesh shaded from vertex normals does
    /// not show its facets while one shaded from face normals does.
    pub fn sample_normal(&self, p: Point3<f64>) -> Vector3<f64> {
        if let Some((_, normal)) = self.plane_read(p) {
            return normal;
        }
        let n = self.trilinear(p, |i, j, k| {
            let at = (k * self.dims[1] + j) * self.dims[0] + i;
            let n = self.normals[at];
            let n = Vector3::new(n[0] as f64, n[1] as f64, n[2] as f64);
            // A marked sample in a cell that fell back to trilinear: unmarked, so it does not
            // outweigh its neighbours.
            if is_plane(&n) { n / n.norm() } else { n }
        });
        n.try_normalize(1e-12).unwrap_or_else(Vector3::z)
    }

    /// The value and the normal at `p`, as the shader reads them.
    pub fn read(&self, p: Point3<f64>) -> (f64, Vector3<f64>) {
        (self.sample(p), self.sample_normal(p))
    }

    /// The eight samples round `p`: each one's index, its offset from the cell's low corner in
    /// cells (nought or one, and nought on the far side of the grid, where the corner is the
    /// same sample twice), its trilinear weight, and the point's own position in the cell.
    fn cell_of(&self, p: Point3<f64>) -> ([usize; 8], [Vector3<f64>; 8], [f64; 8], Vector3<f64>) {
        let g = Vector3::new(
            ((p.x - self.lo.x) / self.cell.x).clamp(0.0, (self.dims[0] - 1) as f64),
            ((p.y - self.lo.y) / self.cell.y).clamp(0.0, (self.dims[1] - 1) as f64),
            ((p.z - self.lo.z) / self.cell.z).clamp(0.0, (self.dims[2] - 1) as f64),
        );
        let base = [g.x.floor() as usize, g.y.floor() as usize, g.z.floor() as usize];
        let t = Vector3::new(g.x - base[0] as f64, g.y - base[1] as f64, g.z - base[2] as f64);
        let mut at = [0usize; 8];
        let mut offset = [Vector3::zeros(); 8];
        let mut weight = [0.0f64; 8];
        for corner in 0..8 {
            let bit = [corner & 1, (corner >> 1) & 1, (corner >> 2) & 1];
            let index: [usize; 3] =
                std::array::from_fn(|axis| (base[axis] + bit[axis]).min(self.dims[axis] - 1));
            at[corner] = (index[2] * self.dims[1] + index[1]) * self.dims[0] + index[0];
            offset[corner] = Vector3::new(
                (index[0] - base[0]) as f64,
                (index[1] - base[1]) as f64,
                (index[2] - base[2]) as f64,
            );
            weight[corner] = (0..3)
                .map(|axis| if bit[axis] == 1 { t[axis] } else { 1.0 - t[axis] })
                .product();
        }
        (at, offset, weight, t)
    }

    /// The value and normal at `p` from the samples read as planes, in a cell every one of whose
    /// samples [`mark_planes`] marked; `None` everywhere else, where trilinear interpolation is
    /// the read.
    ///
    /// **What it reads.** A sample `s` with distance `d` and normal `n` says the surface is the
    /// plane `d + n·(x − s)` near it. On a face that is the face; beside a crease it is one side
    /// of the crease or, for a sample whose closest point is the crease, a plane through it. Round
    /// a convex edge the solid is where every side is negative, so the value is the *largest*
    /// side, and that has an edge exactly where two sides cross. Round a concave one it is the
    /// smallest. Which of the two this cell is, it asks of the samples themselves: the right one
    /// gives each sample back its own value, since a supporting plane never reads more than the
    /// true distance at another sample; the wrong one does not.
    ///
    /// **A side is read from its own samples, and only sides are set against each other.** The
    /// largest of *every* plane is the largest of the sides only while each side is flat. A
    /// hole's wall curves towards the solid it is cut from, so each of its samples' planes reads
    /// more than the wall does everywhere but where it touches, by `L²/2R` at `L` along the wall;
    /// the largest of them is the one that touches farthest off, and it carried the rim into the
    /// plate as a flat shard. A plane through the rim does the same over the plate's face. Measured
    /// on an import of NIST's FTC-07 at 256 cells, 1.376 mm each, whose smallest holes are 6.35 mm
    /// across: surface read up to **0.85 mm** off the mesh, and every hole's rim drawn in
    /// scallops (`fieldform-gpu/examples/mesh_rim_probe.rs`). So the samples of one side
    /// ([`BakeSide`]) are read together first, as [`Self::whole_read`] reads a cell with no crease
    /// in it: each sample's distance, and the rise from it to the point at the mean of the
    /// sample's slope and the side's own, the samples weighed as a trilinear read weighs them.
    /// The largest or the smallest is then taken of the sides. Where two sides or more are in the
    /// cell they place the crease between them and the planes through the crease are left out;
    /// where there is one, those planes are the other side of it. The same import's cells read
    /// this way are then within 0.011 mm of the mesh at the ninety-ninth percentile and 0.08 mm
    /// at worst.
    ///
    /// **Where it gives up**, back to the read of a whole cell: a sample inside the band that is
    /// not marked, so does not say which side it is on; fewer than two samples inside the band;
    /// no two normals more than [`PLANE_SPREAD_DEG`] apart, so the cell is beside a crease but
    /// holds no fold; one side and nothing else; two samples of one number facing more than
    /// [`SAME_NUMBER_DEG`] apart, which are two sides given one number; or neither answer giving
    /// the samples back to within [`PLANE_MISFIT`] of a cell -- a vertex where a convex edge
    /// meets a concave one, or a curve too tight for its planes to agree.
    ///
    /// **Why the normal is a blend.** The nearest sample alone holds one normal over part of the
    /// cell, and a curved wall beside a crease turns a few degrees a cell, which would show as
    /// patches. So the normal is the blend of the winning side's, by the same weights as its
    /// value: smooth along a side, and nothing of the other side across the crease. That is what
    /// draws a hard edge. A sample whose closest point is the crease is no part of it: its
    /// direction from the edge places the edge and is no side's normal, and let in it tilted a
    /// flat face by 1.9° a quarter of a cell from its edge. Where such a sample's plane is the
    /// one that wins, the normal is the blend of the side's samples within [`SAME_SIDE_DEG`] of it.
    ///
    /// **What it costs, and why each side is summed once.** Every march step in such a cell
    /// runs this in the shader. Asking which of the two answers gives the samples back means
    /// reading every side at every sample, and read from scratch that is eight samples times
    /// eight sides times eight samples. A side's read at a sample is its samples weighed alike
    /// but for the one it is read at, so each side is summed once and a sample's read is that
    /// sum and its own term. Measured on a close-up of the same import at 1920 by 1080, forty
    /// frames each read back, the old read and this one run turn about (2026-12-26, an RTX 4080
    /// SUPER): 54 to 59 ms a frame as it was, 72 to 79 ms read from scratch, **61 to 62 ms**
    /// summed once, of which the slopes of [`Self::whole_read`] in the cells with no crease are
    /// the greater part.
    fn plane_read(&self, p: Point3<f64>) -> Option<(f64, Vector3<f64>)> {
        const SIDES: usize = BakeSide::COUNT as usize;
        let (at, offset, weight, t) = self.cell_of(p);
        let raw: [Vector3<f64>; 8] = std::array::from_fn(|c| {
            let n = self.normals[at[c]];
            Vector3::new(n[0] as f64, n[1] as f64, n[2] as f64)
        });
        if !raw.iter().any(is_plane) {
            return None;
        }
        let cell = self.cell.x;
        let d: [f64; 8] = std::array::from_fn(|c| self.data[at[c]] as f64);
        let n: [Vector3<f64>; 8] = std::array::from_fn(|c| raw[c].try_normalize(1e-12).unwrap_or_else(Vector3::z));
        let used: [bool; 8] = std::array::from_fn(|c| d[c].abs() < self.band * IN_BAND);

        let count = used.iter().filter(|u| **u).count();
        if count < 2 || (0..8).any(|c| used[c] && !is_plane(&raw[c])) {
            return None;
        }
        let spread = PLANE_SPREAD_DEG.to_radians().cos();
        let folds = (0..8).any(|a| (0..8).any(|b| used[a] && used[b] && n[a].dot(&n[b]) < spread));
        if !folds {
            return None;
        }

        // A sample's side, or past the sides a number of its own for one on a crease; and each
        // sample that is read is in the group of the first sample of its side.
        let side: [usize; 8] =
            std::array::from_fn(|c| if is_crease_sample(&raw[c]) { SIDES + c } else { side_of(&raw[c]) });
        let sides = (0..8).filter(|&c| used[c] && side[c] < SIDES).fold(0u32, |all, c| all | 1 << side[c]);
        let two_sided = sides.count_ones() >= 2;
        let reads: [bool; 8] = std::array::from_fn(|c| used[c] && (side[c] < SIDES || !two_sided));
        let lead: [usize; 8] =
            std::array::from_fn(|c| (0..c).find(|&j| reads[c] && reads[j] && side[j] == side[c]).unwrap_or(c));
        if (0..8).filter(|&c| reads[c] && lead[c] == c).count() < 2 {
            return None;
        }
        let same = SAME_NUMBER_DEG.to_radians().cos();
        let apart = |a: usize, b: usize| reads[a] && reads[b] && lead[a] == lead[b] && n[a].dot(&n[b]) < same;
        if (0..8).any(|a| (a + 1..8).any(|b| apart(a, b))) {
            return None;
        }

        // A group's read at `x` from what its samples sum to there: `sum` of each one's distance
        // and half its slope towards `x`, `facing` of their normals and `centre` of their places,
        // each weighed as `total` is of the weights alone. The rise from the samples to `x` is
        // at the mean of each sample's slope and the group's own.
        let read = |sum: f64, total: f64, facing: Vector3<f64>, centre: Vector3<f64>, x: Vector3<f64>| {
            (sum + 0.5 * cell * facing.dot(&(x * total - centre)) / total) / total
        };

        // Each group's samples summed once, every one weighing the same: what its read at a
        // sample is made of, since a sample weighs one at itself and every other nought.
        // `BLEND_FLOOR` is on every weight, so a group none of whose samples is the one still
        // reads there.
        let (mut sum, mut total) = ([0.0f64; 8], [0.0f64; 8]);
        let (mut facing, mut centre) = ([Vector3::zeros(); 8], [Vector3::zeros(); 8]);
        for c in (0..8).filter(|&c| reads[c]) {
            let g = lead[c];
            sum[g] += d[c] - 0.5 * cell * n[c].dot(&offset[c]);
            facing[g] += n[c];
            centre[g] += offset[c];
            total[g] += 1.0;
        }
        let (mut over, mut under) = (0.0f64, 0.0f64);
        for j in (0..8).filter(|&j| used[j]) {
            let (mut most, mut least) = (f64::NEG_INFINITY, f64::INFINITY);
            for g in (0..8).filter(|&g| total[g] > 0.0) {
                let own = if reads[j] && lead[j] == g { 1.0 } else { 0.0 };
                let q = read(
                    BLEND_FLOOR * (sum[g] + 0.5 * cell * facing[g].dot(&offset[j])) + own * d[j],
                    BLEND_FLOOR * total[g] + own,
                    facing[g] * BLEND_FLOOR + n[j] * own,
                    centre[g] * BLEND_FLOOR + offset[j] * own,
                    offset[j],
                );
                most = most.max(q);
                least = least.min(q);
            }
            over += (most - d[j]).max(0.0);
            under += (d[j] - least).max(0.0);
        }
        let convex = over <= under;
        if over.min(under) / count as f64 > PLANE_MISFIT * cell {
            return None;
        }

        // And at the point, its samples weighed as a trilinear read weighs them.
        let (mut sum, mut total) = ([0.0f64; 8], [0.0f64; 8]);
        let (mut facing, mut centre) = ([Vector3::zeros(); 8], [Vector3::zeros(); 8]);
        for c in (0..8).filter(|&c| reads[c]) {
            let (w, g) = (weight[c] + BLEND_FLOOR, lead[c]);
            sum[g] += w * (d[c] + 0.5 * cell * n[c].dot(&(t - offset[c])));
            facing[g] += n[c] * w;
            centre[g] += offset[c] * w;
            total[g] += w;
        }
        let mut value = if convex { f64::NEG_INFINITY } else { f64::INFINITY };
        let mut winner = 0;
        for g in (0..8).filter(|&g| total[g] > 0.0) {
            let q = read(sum[g], total[g], facing[g], centre[g], t);
            if (convex && q > value) || (!convex && q < value) {
                value = q;
                winner = g;
            }
        }
        if side[winner] < SIDES {
            // The winning side's own normals, weighed as its value was.
            return Some((value, facing[winner].try_normalize(1e-12).unwrap_or_else(Vector3::z)));
        }
        let edge = n[winner];
        let (outer, inner) = (SAME_SIDE_DEG.0.to_radians().cos(), SAME_SIDE_DEG.1.to_radians().cos());
        let mut normal = Vector3::zeros();
        for c in (0..8).filter(|&c| used[c] && side[c] < SIDES) {
            let near = smoothstep(outer, inner, n[c].dot(&edge));
            normal += n[c] * (weight[c] * near);
        }
        Some((value, normal.try_normalize(1e-12).unwrap_or(edge)))
    }

    fn at(&self, i: usize, j: usize, k: usize) -> f64 {
        let i = i.min(self.dims[0] - 1);
        let j = j.min(self.dims[1] - 1);
        let k = k.min(self.dims[2] - 1);
        self.data[(k * self.dims[1] + j) * self.dims[0] + i] as f64
    }

    /// The value at `p`, as the shader reads it: a cell beside a crease as planes
    /// ([`Self::plane_read`]), and every other from its eight samples and their slopes
    /// ([`Self::whole_read`]).
    ///
    /// This exists so the bake can be checked on the CPU against the field it came from. What
    /// this returns is what the shader will see, so a discrepancy found here is a discrepancy
    /// that would otherwise have been found by looking at a wrong picture.
    pub fn sample(&self, p: Point3<f64>) -> f64 {
        if let Some((value, _)) = self.plane_read(p) {
            return value;
        }
        self.whole_read(p)
    }

    /// The value at `p` from all eight of its cell's samples: each one's distance and half its
    /// slope towards `p`, blended as a trilinear read blends them.
    ///
    /// **Why the slope, when the distance alone is a read already.** Blending distances draws a
    /// straight line between samples, and a curved surface is not on it: the read is off by
    /// `h²/8R` midway between samples `h` apart on a curve of radius `R`, inwards on a hole and
    /// outwards on a boss, and nought at the samples. So a round hole a few cells across was
    /// drawn with a wave in its wall, a cell long. The grid already holds what says so: the
    /// normal at each sample is the field's slope there. A sample's own plane, `d + n·(p − s)`,
    /// is off by the same amount the other way -- it is the tangent, and the blend of distances
    /// is the chord -- so half the slope is the mean of the two and what is left is the curve's
    /// *change* of curvature. Measured on the import the plane read's numbers are from, on the
    /// mesh in the cells no crease is near: 0.073 mm off at the ninety-ninth percentile blended,
    /// **0.012 mm** with the slopes, on 1.376 mm cells.
    ///
    /// **Only where every sample is a distance.** A sample at the band holds the clamp and a
    /// normal nobody computed; a cell with one in it is blended as it always was, and no ray
    /// finds a surface in one.
    fn whole_read(&self, p: Point3<f64>) -> f64 {
        let (at, offset, weight, t) = self.cell_of(p);
        if (0..8).any(|c| (self.data[at[c]] as f64).abs() >= self.band * IN_BAND) {
            return self.trilinear(p, |i, j, k| self.at(i, j, k));
        }
        (0..8)
            .map(|c| {
                let n = self.normals[at[c]];
                let n = Vector3::new(n[0] as f64, n[1] as f64, n[2] as f64);
                // A marked sample in a cell that is not read as planes: unmarked.
                let n = if is_plane(&n) { n / n.norm() } else { n };
                weight[c] * (self.data[at[c]] as f64 + 0.5 * n.dot(&(t - offset[c])) * self.cell.x)
            })
            .sum()
    }

    /// Trilinear interpolation of whatever `fetch` returns at each of the eight corners.
    ///
    /// Shared by distance and normal so the two cannot drift into interpolating differently,
    /// which would put the shading and the surface in slightly different places.
    fn trilinear<T, F>(&self, p: Point3<f64>, fetch: F) -> T
    where
        T: std::ops::Add<T, Output = T> + std::ops::Mul<f64, Output = T> + Copy,
        F: Fn(usize, usize, usize) -> T,
    {
        let g = Vector3::new(
            ((p.x - self.lo.x) / self.cell.x).clamp(0.0, (self.dims[0] - 1) as f64),
            ((p.y - self.lo.y) / self.cell.y).clamp(0.0, (self.dims[1] - 1) as f64),
            ((p.z - self.lo.z) / self.cell.z).clamp(0.0, (self.dims[2] - 1) as f64),
        );
        let (i, j, k) = (g.x.floor(), g.y.floor(), g.z.floor());
        let (tx, ty, tz) = (g.x - i, g.y - j, g.z - k);
        let (i, j, k) = (i as usize, j as usize, k as usize);
        let (i1, j1, k1) = (
            (i + 1).min(self.dims[0] - 1),
            (j + 1).min(self.dims[1] - 1),
            (k + 1).min(self.dims[2] - 1),
        );

        let lerp = |a: T, b: T, t: f64| a * (1.0 - t) + b * t;
        let c00 = lerp(fetch(i, j, k), fetch(i1, j, k), tx);
        let c10 = lerp(fetch(i, j1, k), fetch(i1, j1, k), tx);
        let c01 = lerp(fetch(i, j, k1), fetch(i1, j, k1), tx);
        let c11 = lerp(fetch(i, j1, k1), fetch(i1, j1, k1), tx);
        lerp(lerp(c00, c10, ty), lerp(c01, c11, ty), tz)
    }
}

/// The least length a sample's normal is stored at to say "read this cell as planes" (see
/// [`mark_planes`]): this for a sample on side nought, and [`SIDE_STEP`] more for each side after
/// it. A length rather than a fourth channel or a second texture: the texel is already four
/// floats, every reader normalizes what it blends, and a mark costs no memory.
const PLANE_MARK: f32 = 2.0;

/// What one side adds to [`PLANE_MARK`]: an eighth, so the eight sides are 2 to 2.875. Exact in
/// a float, and a thousand times what taking a length back out of three of them loses.
const SIDE_STEP: f32 = 1.0 / BakeSide::COUNT as f32;

/// The length for a marked sample whose own closest point is on the crease, which holds the
/// direction from the crease rather than a side's normal: a plane, and no shading normal.
const CREASE_MARK: f32 = 4.0;

/// What `mark_planes` is told of a sample whose closest point is on a crease, in place of a side.
const ON_CREASE: u8 = u8::MAX;

/// Whether a stored normal carries a mark. Squared lengths one, four to 8.3 and sixteen; the
/// thresholds sit between them.
fn is_plane(n: &Vector3<f64>) -> bool {
    n.norm_squared() > 2.0
}

/// Whether a stored normal carries [`CREASE_MARK`].
fn is_crease_sample(n: &Vector3<f64>) -> bool {
    n.norm_squared() > 12.25
}

/// The side a marked sample is on, from its normal's length.
fn side_of(n: &Vector3<f64>) -> usize {
    (((n.norm() - PLANE_MARK as f64) / SIDE_STEP as f64).round().max(0.0) as usize).min(BakeSide::COUNT as usize - 1)
}

/// What every sample of a group weighs at least, in a blend whose weights are a trilinear
/// read's and sum to one: enough that a group none of whose samples is on the near side of the
/// cell still reads, and a thousandth of what a sample beside the point weighs.
const BLEND_FLOOR: f64 = 1e-3;

/// How far apart two samples of one side's number may face before they are taken for two sides
/// that were given the same number (`MeshField`'s sides are coloured like a map, and a map can
/// run out of colours), and the cell is read trilinearly. A side turns by less in a cell than
/// any the bake can draw.
const SAME_NUMBER_DEG: f64 = 60.0;

/// A sample whose value is this close to the band is the clamp, not a distance, and is no plane.
const IN_BAND: f64 = 0.999;

/// How far, in cells and on average over the cell's samples, the planes may fail to give the
/// samples back before the cell is read trilinearly instead.
///
/// Round a straight crease between flat faces they give them back exactly. A curved face beside
/// a crease misses by about `L²/2R` at a sample `L` from where the plane touches, which is under
/// a tenth of a cell for any curve the bake can show; a vertex where a convex edge meets a
/// concave one misses by its own size, and is what this is here to catch.
const PLANE_MISFIT: f64 = 0.25;

/// How far apart two of a cell's normals must be before the cell is read as planes: a cell
/// near a crease that does not straddle it is read trilinearly, as it always was.
///
/// **Why the read needs it, measured.** A plane is the sample's distance and its *shading*
/// normal, and the distance is to the tessellation while the normal is the limit surface's. On
/// a smooth face the two agree to a facet's angle, but not everywhere: beside a creased cube's
/// corner, where the descent gathers samples into one point and the triangles grow, they were
/// 9° apart, the eight planes of one cell on the plain wall spread over 1.9 mm, and taking their
/// smallest put the wall 1.84 mm proud of itself on a 9 mm cell (`gpu_matches_cpu`'s creased
/// cage). A cell that holds a fold has normals at least the fold apart, and a crease folds by
/// over 30° by the field's own rule; twenty degrees keeps clear of both.
const PLANE_SPREAD_DEG: f64 = 20.0;

/// Which samples' normals a crease cell blends with the winning plane's: all of them within the
/// first angle, none beyond the second, smoothly between. Wide enough that a curved wall a cell
/// or two across still blends; narrow enough that no crease the bake marks (over 30°, the
/// shading's own threshold) reaches across.
const SAME_SIDE_DEG: (f64, f64) = (25.0, 15.0);

fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Marks the samples a crease cell reads as planes, by storing their normal at [`PLANE_MARK`]
/// and its side's steps more, or at [`CREASE_MARK`].
///
/// **Which samples.** Every one within [`MARK_REACH`] samples of one whose closest point was on a
/// crease (`ScalarField::bake_sample`), and a cell is read as planes where all its samples are
/// marked: wherever it is within a sample of such a one, and so within two of a crease. One
/// sample would not do: a cell beside a convex edge can hold samples inside the solid, whose
/// closest points are on the faces, and none outside it, where the crease is the closest point;
/// read trilinearly, it blunted the edge as before. And the samples of that cell on its far side,
/// two from the crease, have to say which side they are on with the rest.
///
/// Only samples inside the band are marked: a clamped value is no distance and makes no plane.
/// A bake with no crease in it stores exactly what it stored before this existed.
fn mark_planes(dims: [usize; 3], data: &[f32], band: f64, normals: &mut [[f32; 3]], side: &[u8]) {
    let seeds: Vec<usize> = side.iter().enumerate().filter(|(_, s)| **s == ON_CREASE).map(|(at, _)| at).collect();
    if seeds.is_empty() {
        return;
    }
    let mut marked = vec![false; data.len()];
    for at in seeds {
        let (i, rest) = (at % dims[0], at / dims[0]);
        let (j, k) = (rest % dims[1], rest / dims[1]);
        for dk in -MARK_REACH..=MARK_REACH {
            for dj in -MARK_REACH..=MARK_REACH {
                for di in -MARK_REACH..=MARK_REACH {
                    let (ni, nj, nk) = (i as i64 + di, j as i64 + dj, k as i64 + dk);
                    if ni < 0 || nj < 0 || nk < 0 {
                        continue;
                    }
                    let (ni, nj, nk) = (ni as usize, nj as usize, nk as usize);
                    if ni >= dims[0] || nj >= dims[1] || nk >= dims[2] {
                        continue;
                    }
                    marked[(nk * dims[1] + nj) * dims[0] + ni] = true;
                }
            }
        }
    }
    for (at, mark) in marked.into_iter().enumerate() {
        if mark && (data[at] as f64).abs() < band * IN_BAND {
            let length = if side[at] == ON_CREASE { CREASE_MARK } else { PLANE_MARK + side[at] as f32 * SIDE_STEP };
            // From its own length, whatever that was: the mark is read back out of the length.
            let n = &mut normals[at];
            let own = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            if own > 1e-12 {
                for c in n.iter_mut() {
                    *c *= length / own;
                }
            }
        }
    }
}

/// How many samples from one whose closest point is on a crease [`mark_planes`] marks.
const MARK_REACH: i64 = 2;

/// Central differences, for a field with no analytic normal of its own.
fn central_difference(field: &(dyn ScalarField + Sync), p: Point3<f64>, h: f64) -> Vector3<f64> {
    let d = |o: Vector3<f64>| field.distance(p + o);
    Vector3::new(
        d(Vector3::new(h, 0.0, 0.0)) - d(Vector3::new(-h, 0.0, 0.0)),
        d(Vector3::new(0.0, h, 0.0)) - d(Vector3::new(0.0, -h, 0.0)),
        d(Vector3::new(0.0, 0.0, h)) - d(Vector3::new(0.0, 0.0, -h)),
    )
    .try_normalize(1e-18)
    .unwrap_or_else(Vector3::z)
}

/// A baked grid, presented as an ordinary field.
///
/// Lets a bake be composed, meshed, traced or tested anywhere a field is accepted, and in
/// particular lets it be compared against the field it was baked from using the machinery that
/// already exists.
pub struct BakedFieldSource(pub BakedField);

impl ScalarField for BakedFieldSource {
    fn distance(&self, p: Point3<f64>) -> f64 {
        self.0.sample(p)
    }

    /// The stored normal, interpolated — not the gradient of the stored distance.
    ///
    /// These are different answers, and the difference is the whole reason normals are baked.
    /// See [`BakedField::normals`].
    fn normal(&self, p: Point3<f64>) -> Option<Vector3<f64>> {
        Some(self.0.sample_normal(p))
    }

    /// Clamping to a band and interpolating between samples both shorten the value, so what
    /// comes out bounds the distance from below rather than being it. Saying so is what stops
    /// a blend being taken against it and coming out the wrong shape (D8).
    fn normalization(&self) -> fieldform_field::Normalization {
        fieldform_field::Normalization::LowerBound
    }
}

#[cfg(test)]
mod tests {
    /// A ball, and a counter of how many readings it was asked for.
    struct CountedBall(std::sync::atomic::AtomicUsize);

    impl ScalarField for CountedBall {
        fn distance(&self, p: Point3<f64>) -> f64 {
            self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            p.coords.norm() - 10.0
        }
    }

    /// **A bake that is told to stop gives nothing back, and stops sampling.** Nothing reads a
    /// cancelled bake, and the half it managed is worse than nothing: the slabs it never reached
    /// are zeroes, and a grid of zeroes is surface everywhere. It has to be refused rather than
    /// returned short.
    ///
    /// The count is the other half of the promise. A token checked only at the end would let a
    /// settled bake of geometry nobody is looking at hold every core to completion, which is the
    /// failure this exists to prevent: a draft bake of 15 ms measured 1.2 s beside one.
    #[test]
    fn a_bake_told_to_stop_gives_nothing_back_and_stops_reading() {
        let field = CountedBall(std::sync::atomic::AtomicUsize::new(0));
        let bounds = (Point3::new(-12.0, -12.0, -12.0), Point3::new(12.0, 12.0, 12.0));
        let out = BakedField::new_cancellable(&field, bounds, 48, 4.0, &|| true);
        assert!(out.is_none(), "a stopped bake has nothing worth keeping");
        let read = field.0.load(std::sync::atomic::Ordering::Relaxed);
        assert_eq!(read, 0, "a bake stopped before it began should read nothing, read {read}");

        // And one nobody stops is the bake it always was.
        let field = CountedBall(std::sync::atomic::AtomicUsize::new(0));
        let free = BakedField::new_cancellable(&field, bounds, 16, 4.0, &|| false)
            .expect("nothing stopped it");
        let plain = BakedField::new(&CountedBall(std::sync::atomic::AtomicUsize::new(0)), bounds, 16, 4.0);
        assert_eq!(free.dims, plain.dims);
        assert_eq!(free.data, plain.data);
    }
    use super::*;
    use fieldform_cage::Cage;
    use fieldform_field::CageField;

    fn cube_field() -> CageField {
        CageField::from_cage(&Cage::cube_of(100.0), 4).unwrap()
    }

    fn cube_bounds() -> (Point3<f64>, Point3<f64>) {
        (
            Point3::new(-80.0, -80.0, -80.0),
            Point3::new(80.0, 80.0, 80.0),
        )
    }

    /// Half a turned box's side.
    const TURNED_HALF: f64 = 40.0;

    /// A box turned off the grid's axes, as a mesh: every edge a 90° crease crossing the bake's
    /// cells at an angle, which is where blending the samples blunted it. With the turn, so a
    /// test can name a point on the box in the box's own terms.
    fn turned_box() -> (fieldform_field::MeshField, nalgebra::Rotation3<f64>) {
        let h = TURNED_HALF;
        let turn = nalgebra::Rotation3::from_euler_angles(0.31, 0.17, 0.53);
        let corners = [
            [-h, -h, -h], [h, -h, -h], [h, h, -h], [-h, h, -h],
            [-h, -h, h], [h, -h, h], [h, h, h], [-h, h, h],
        ];
        let positions = corners.iter().map(|c| turn * Point3::new(c[0], c[1], c[2])).collect();
        let triangles = vec![
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
            [3, 7, 6], [3, 6, 2], [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
        ];
        (fieldform_field::MeshField::from_mesh(positions, triangles).expect("a closed box"), turn)
    }

    /// A turned box's bake at five-millimetre cells, and the cell.
    fn turned_bake() -> (fieldform_field::MeshField, nalgebra::Rotation3<f64>, BakedField, f64) {
        let (field, turn) = turned_box();
        let bounds = (Point3::new(-60.0, -60.0, -60.0), Point3::new(60.0, 60.0, 60.0));
        let baked = BakedField::new(&field, bounds, 24, 30.0);
        let cell = baked.cell.x;
        (field, turn, baked, cell)
    }

    /// **The point of the plane read**: a crease comes back on its edge. Blended, the same samples
    /// put the edge a quarter of a cell or more inside itself, by an amount that changes along it
    /// as the edge crosses the cells -- which is the ragged rim that was reported.
    #[test]
    fn a_crease_is_read_back_on_its_edge_rather_than_inside_it() {
        let (_, turn, baked, cell) = turned_bake();
        let stations: Vec<Point3<f64>> = (0..=40)
            .map(|i| -0.6 * TURNED_HALF + 1.2 * TURNED_HALF * i as f64 / 40.0)
            .map(|t| turn * Point3::new(TURNED_HALF, t, TURNED_HALF))
            .collect();
        let mut worst: f64 = 0.0;
        let mut blended = 0.0;
        for &q in &stations {
            worst = worst.max(baked.sample(q).abs());
            blended += baked.trilinear(q, |i, j, k| baked.at(i, j, k));
        }
        blended /= stations.len() as f64;
        assert!(worst < 0.05 * cell, "the edge read {worst:.3} mm off on a {cell:.1} mm cell");
        assert!(
            blended > 0.1 * cell,
            "blending the samples read the edge {blended:.3} mm out on average; this test is only \
             worth having while that is the read it replaced"
        );
    }

    /// And it shades as two flat faces meeting: a quarter of a cell from the edge, the normal is
    /// the face's, where blended normals had turned most of the way to the other face's.
    #[test]
    fn a_face_beside_a_crease_shades_flat_up_to_its_edge() {
        let (_, turn, baked, cell) = turned_bake();
        let face = turn * Vector3::z();
        for i in 0..=20 {
            let t = -0.6 * TURNED_HALF + 1.2 * TURNED_HALF * i as f64 / 20.0;
            let q = turn * Point3::new(TURNED_HALF - 0.25 * cell, t, TURNED_HALF);
            let tilt = baked.sample_normal(q).dot(&face).clamp(-1.0, 1.0).acos().to_degrees();
            assert!(tilt < 1.0, "the +Z face read {tilt:.2}° off its normal a quarter cell from the edge");
        }
    }

    /// Round a convex crease the planes are supporting planes, so where a cell is read as planes
    /// the value may be short and is never long: the property a renderer stepping by the value
    /// rests on. Only those cells: a cell blended as it always was keeps the blend's own
    /// behaviour, which inside a convex edge reads about a hundredth of a cell long.
    #[test]
    fn the_plane_read_of_a_convex_crease_never_overstates() {
        let (field, turn, baked, cell) = turned_bake();
        let mut read_as_planes = 0;
        // Round the +X/+Z edge and its two ends, a cross-section three cells square at each of
        // forty stations along it.
        for i in 0..=40 {
            let t = -1.2 * TURNED_HALF + 2.4 * TURNED_HALF * i as f64 / 40.0;
            for a in -6..=6 {
                for b in -6..=6 {
                    let (u, v) = (a as f64 * 0.25 * cell, b as f64 * 0.25 * cell);
                    let p = turn * Point3::new(TURNED_HALF + u, t, TURNED_HALF + v);
                    let Some((read, _)) = baked.plane_read(p) else { continue };
                    read_as_planes += 1;
                    let truth = field.distance(p);
                    assert!(read <= truth + 1e-3 * cell, "read {read:.4} where the field is {truth:.4}, at {p:?}");
                }
            }
        }
        assert!(read_as_planes > 2000, "only {read_as_planes} of the points fell in a crease's cells");
    }

    /// A bake with no crease in it marks nothing, and no cell of it is read as planes: every
    /// one is the read of a whole cell.
    #[test]
    fn a_bake_with_no_crease_marks_nothing_and_no_cell_of_it_is_read_as_planes() {
        let baked = BakedField::new(&cube_field(), cube_bounds(), 32, 20.0);
        assert!(baked.normals.iter().all(|n| n[0] * n[0] + n[1] * n[1] + n[2] * n[2] < 2.0));
        for i in 0..500 {
            let a = i as f64 * 2.399_963_23;
            let p = Point3::new(a.cos() * 55.0, a.sin() * 55.0, (i as f64 * 0.37).sin() * 55.0);
            assert!(baked.plane_read(p).is_none());
            assert_eq!(baked.sample(p), baked.whole_read(p));
        }
    }

    /// **What the slopes are for**: a curved surface read where it is, between the samples as at
    /// them. Blended, the values alone put a smooth cage's surface a hundredth of a cell and more
    /// off itself midway between samples; with each sample's slope in the blend, a fraction of
    /// that. And a cell with a clamped sample in it is blended as it always was.
    #[test]
    fn a_smooth_surface_is_read_closer_with_its_slopes_than_blended() {
        let field = cube_field();
        let baked = BakedField::new(&field, cube_bounds(), 32, 20.0);
        let cell = baked.cell.x;
        let (mut sloped, mut blended, mut checked) = (0.0f64, 0.0f64, 0);
        let (mut worst_sloped, mut worst_blended) = (0.0f64, 0.0f64);
        for i in 0..400 {
            let a = i as f64 * 2.399_963_23;
            let dir = Vector3::new(a.cos(), a.sin(), (i as f64 * 0.7).sin()).normalize();
            let mut p = Point3::origin() + dir * 140.0;
            for _ in 0..100 {
                let d = field.distance(p);
                if d.abs() < 1e-9 {
                    break;
                }
                p -= dir * d;
            }
            if field.distance(p).abs() > 1e-6 {
                continue;
            }
            checked += 1;
            let (with, without) = (baked.sample(p).abs(), baked.trilinear(p, |i, j, k| baked.at(i, j, k)).abs());
            sloped += with;
            blended += without;
            worst_sloped = worst_sloped.max(with);
            worst_blended = worst_blended.max(without);
        }
        assert!(checked > 300, "only {checked} surface points found");
        let (sloped, blended) = (sloped / checked as f64, blended / checked as f64);
        assert!(blended > 0.004 * cell, "blended, the surface read {blended:.4} mm off on average; this test is only worth having while that is what the slopes mend");
        assert!(sloped * 2.5 < blended, "the slopes read the surface {sloped:.4} mm off on average, where the values blended read {blended:.4}");
        assert!(worst_sloped < worst_blended, "worst {worst_sloped:.4} mm with the slopes, {worst_blended:.4} without");

        // Out where a sample is the band's clamp, the blend alone.
        let far = Point3::new(-79.0, -79.0, -79.0);
        assert_eq!(baked.sample(far), baked.trilinear(far, |i, j, k| baked.at(i, j, k)));
    }

    /// A disc with a round hole through it about the Y axis, as an importer leaves one: flat
    /// faces top and bottom, and each wall a strip of long triangles from one rim to the other.
    fn ring(inner: f64, outer: f64, half: f64, segments: u32) -> fieldform_field::MeshField {
        let mut positions = Vec::new();
        for k in 0..segments {
            let (sin, cos) = (std::f64::consts::TAU * k as f64 / segments as f64).sin_cos();
            for (r, y) in [(inner, -half), (inner, half), (outer, -half), (outer, half)] {
                positions.push(Point3::new(r * cos, y, r * sin));
            }
        }
        let mut triangles = Vec::new();
        for k in 0..segments {
            let (a, b) = (4 * k, 4 * ((k + 1) % segments));
            // The top, the bottom, the outer wall and the hole's, each wound to face out of the solid.
            for [p, q, r, s] in [[a + 1, b + 1, b + 3, a + 3], [a, a + 2, b + 2, b], [a + 2, a + 3, b + 3, b + 2], [a, b, b + 1, a + 1]] {
                triangles.push([p, q, r]);
                triangles.push([p, r, s]);
            }
        }
        fieldform_field::MeshField::from_mesh(positions, triangles).expect("a closed ring")
    }

    /// **A round hole's rim is read on the rim.** The hole of the report: 6.35 mm across on
    /// 1.4 mm cells, so its wall turns by a quarter of a radian from one sample to the next. The
    /// largest of every sample's plane drew that rim in flat shards, up to 0.6 of a cell off the
    /// mesh, because a plane touching the wall a cell away along it stands inside the plate here.
    /// Read a side at a time it is on the mesh: the wall beside the rim, the face beside the rim,
    /// and each shaded as itself up to the edge between them.
    #[test]
    fn a_round_holes_rim_is_read_on_the_rim() {
        let (inner, half) = (3.175, 4.0);
        let field = ring(inner, 12.0, half, 32);
        let bounds = (Point3::new(-14.0, -7.0, -14.0), Point3::new(14.0, 7.0, 14.0));
        let baked = BakedField::new(&field, bounds, 20, 6.0);
        let cell = baked.cell.x;
        // Where the mesh's own wall is, at a turn round the hole: on the facet, not the circle.
        let wall = |turn: f64| {
            let facet = std::f64::consts::TAU / 32.0;
            let within = turn.rem_euclid(facet) - facet * 0.5;
            inner * (facet * 0.5).cos() / within.cos()
        };
        let (mut worst_wall, mut worst_face, mut mean, mut read_as_planes, mut count) = (0.0f64, 0.0f64, 0.0f64, 0, 0);
        for i in 0..720 {
            let turn = std::f64::consts::TAU * i as f64 / 720.0;
            let (sin, cos) = turn.sin_cos();
            for step in 0..=6 {
                let off = cell * 1.5 * step as f64 / 6.0;
                // Down the wall from the rim, and out over the face from it.
                let on_wall = Point3::new(wall(turn) * cos, half - off, wall(turn) * sin);
                let on_face = Point3::new((wall(turn) + off) * cos, half, (wall(turn) + off) * sin);
                assert!(field.distance(on_wall).abs() < 1e-9 && field.distance(on_face).abs() < 1e-9);
                let (w, f) = (baked.sample(on_wall).abs(), baked.sample(on_face).abs());
                worst_wall = worst_wall.max(w);
                worst_face = worst_face.max(f);
                mean += w + f;
                count += 2;
                read_as_planes += baked.plane_read(on_wall).is_some() as usize + baked.plane_read(on_face).is_some() as usize;
            }
        }
        mean /= count as f64;
        assert!(read_as_planes * 2 > count, "only {read_as_planes} of {count} points beside the rim were read as planes");
        assert!(worst_wall < 0.03 * cell, "the wall beside the rim read {:.3} of a cell off the mesh", worst_wall / cell);
        assert!(worst_face < 0.03 * cell, "the face beside the rim read {:.3} of a cell off the mesh", worst_face / cell);
        assert!(mean < 0.005 * cell, "beside the rim the mesh read {:.4} of a cell off on average", mean / cell);

        // A quarter of a cell from the rim, the face is flat and the wall faces the axis.
        let mut worst_tilt = 0.0f64;
        for i in 0..90 {
            let turn = std::f64::consts::TAU * (i as f64 + 0.3) / 90.0;
            let (sin, cos) = turn.sin_cos();
            let on_face = Point3::new((wall(turn) + 0.25 * cell) * cos, half, (wall(turn) + 0.25 * cell) * sin);
            let tilt = baked.sample_normal(on_face).dot(&Vector3::y()).clamp(-1.0, 1.0).acos().to_degrees();
            assert!(tilt < 1.0, "the face read {tilt:.2}° off its normal a quarter cell from the rim");
            let on_wall = Point3::new(wall(turn) * cos, half - 0.25 * cell, wall(turn) * sin);
            let inward = Vector3::new(-cos, 0.0, -sin);
            worst_tilt = worst_tilt.max(baked.sample_normal(on_wall).dot(&inward).clamp(-1.0, 1.0).acos().to_degrees());
        }
        assert!(worst_tilt < 4.0, "the wall read {worst_tilt:.2}° off facing the axis a quarter cell under the rim");
    }

    /// The property everything downstream rests on: a renderer treats the value as a safe
    /// travel distance, so it may be short but must never be long. Both clamping and
    /// interpolation shorten it, and this asserts that rather than trusting the argument.
    #[test]
    fn a_baked_value_never_exceeds_the_true_distance() {
        let field = cube_field();
        let bounds = cube_bounds();
        let baked = BakedField::new(&field, bounds, 48, 20.0);

        let n = 25;
        let mut worst_overshoot: f64 = 0.0;
        for i in 0..=n {
            for j in 0..=n {
                for k in 0..=n {
                    let t = |a: f64, b: f64, s: usize| a + (b - a) * s as f64 / n as f64;
                    let p = Point3::new(
                        t(bounds.0.x, bounds.1.x, i),
                        t(bounds.0.y, bounds.1.y, j),
                        t(bounds.0.z, bounds.1.z, k),
                    );
                    let truth = field.distance(p).clamp(-baked.band, baked.band);
                    // Compared in magnitude: the stored value must not claim more room than
                    // there is, on whichever side of the surface it sits.
                    let overshoot = baked.sample(p).abs() - truth.abs();
                    worst_overshoot = worst_overshoot.max(overshoot);
                }
            }
        }

        // One cell of slack: trilinear interpolation across a curved surface can read slightly
        // long between samples, and that is bounded by the cell size rather than unbounded.
        let cell = baked.cell.x;
        assert!(
            worst_overshoot < cell,
            "baked value overshot the true distance by {worst_overshoot:.4} mm, \
             more than one {cell:.4} mm cell"
        );
    }

    /// The bake has to put the surface where the field puts it, or the picture is of a
    /// different shape. Checked by sign agreement away from the surface, where a
    /// half-cell-scale disagreement is expected and meaningless.
    #[test]
    fn the_bake_agrees_with_the_field_about_what_is_inside() {
        let field = cube_field();
        let bounds = cube_bounds();
        let baked = BakedField::new(&field, bounds, 64, 20.0);

        let cell = baked.cell.x;
        let mut checked = 0;
        let n = 20;
        for i in 0..=n {
            for j in 0..=n {
                for k in 0..=n {
                    let t = |a: f64, b: f64, s: usize| a + (b - a) * s as f64 / n as f64;
                    let p = Point3::new(
                        t(bounds.0.x, bounds.1.x, i),
                        t(bounds.0.y, bounds.1.y, j),
                        t(bounds.0.z, bounds.1.z, k),
                    );
                    let truth = field.distance(p);
                    // Skip points within a cell of the surface: which side of it they fall on
                    // is decided by interpolation, and disagreeing there is the sampling
                    // resolution, not an error.
                    if truth.abs() < cell {
                        continue;
                    }
                    assert_eq!(
                        baked.sample(p) < 0.0,
                        truth < 0.0,
                        "at {p:?} the bake says {} and the field says {truth}",
                        baked.sample(p)
                    );
                    checked += 1;
                }
            }
        }
        assert!(checked > 1000, "only {checked} points were far enough to check");
    }

    /// Away from the band the exact number stops mattering, and the whole point of clamping is
    /// that it does not pretend otherwise.
    #[test]
    fn values_outside_the_band_are_clamped_to_it() {
        let baked = BakedField::new(&cube_field(), cube_bounds(), 32, 5.0);
        assert!(
            baked.data.iter().all(|v| v.abs() <= 5.0 + 1e-6),
            "every stored value should be inside the band"
        );
        // A corner is far outside a 100 mm cube, so it must be pinned at the band rather than
        // reporting its real distance.
        let corner = baked.sample(Point3::new(-79.0, -79.0, -79.0));
        assert!((corner - 5.0).abs() < 1e-6, "corner read {corner}, expected the band");
    }

    /// A bake is a lower bound, not a distance, and has to say so — otherwise a blend taken
    /// against it produces a seam in the wrong place and looks entirely plausible (D8).
    #[test]
    fn a_bake_declares_itself_a_lower_bound() {
        let baked = BakedFieldSource(BakedField::new(&cube_field(), cube_bounds(), 16, 10.0));
        assert_eq!(
            baked.normalization(),
            fieldform_field::Normalization::LowerBound
        );
    }

    /// The number that decides whether a resolution is affordable, stated rather than guessed.
    #[test]
    fn the_size_of_a_bake_is_what_the_grid_says_it_is() {
        let baked = BakedField::new(&cube_field(), cube_bounds(), 64, 10.0);
        let [x, y, z] = baked.dims;
        // Four channels: normal in xyz, distance in w.
        assert_eq!(baked.size_bytes(), x * y * z * 16);
        assert_eq!(baked.texels().len(), x * y * z);
        // 65^3 RGBA texels is about 4.4 MB. Four times what storing distance alone cost, and
        // worth it because shading no longer depends on this number — a cage is a small,
        // smooth, closed surface, and the resolution now only has to place it.
        assert!(baked.size_bytes() < 8 * 1024 * 1024, "{} bytes", baked.size_bytes());
    }

    /// The fix, asserted where it can be checked without a GPU.
    ///
    /// A stored normal has to beat a differenced one by a wide margin, or carrying it is not
    /// worth four times the memory. Differencing the same bake measures about 4.5 degrees off
    /// at the viewport's settings — worse than faceting already judged visible — because it
    /// recovers whatever the sampling made piecewise-constant rather than the real answer.
    #[test]
    fn a_stored_normal_beats_a_differenced_one() {
        let field = cube_field();
        let bounds = cube_bounds();
        let baked = BakedFieldSource(BakedField::new(&field, bounds, 64, 20.0));
        let cell = baked.0.cell.x;

        // Points on the surface, walked in from outside along a spread of directions.
        let mut worst_stored: f64 = 0.0;
        let mut worst_differenced: f64 = 0.0;
        let mut checked = 0;
        for i in 0..200 {
            let a = i as f64 * 2.399_963_23;
            let dir = Vector3::new(a.cos(), a.sin(), (i as f64 * 0.7).sin()).normalize();
            let mut p = Point3::origin() + dir * 140.0;
            for _ in 0..100 {
                let d = field.distance(p);
                if d.abs() < 1e-6 {
                    break;
                }
                p -= dir * d;
            }
            if field.distance(p).abs() > 1e-4 {
                continue;
            }
            checked += 1;

            let truth = field.closest(p).normal;
            let angle = |v: Vector3<f64>| truth.dot(&v).clamp(-1.0, 1.0).acos().to_degrees();
            worst_stored = worst_stored.max(angle(baked.normal(p).unwrap()));
            worst_differenced =
                worst_differenced.max(angle(central_difference(&baked, p, cell * 0.5)));
        }

        assert!(checked > 100, "only {checked} surface points found");
        assert!(
            worst_stored < 1.0,
            "a stored normal should be near-exact, got {worst_stored:.2} deg"
        );
        assert!(
            worst_stored * 3.0 < worst_differenced,
            "stored {worst_stored:.2} deg should comfortably beat differenced \
             {worst_differenced:.2} deg, or carrying it is not worth the memory"
        );
    }
}

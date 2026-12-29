// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! Removing triangles a mesh does not need, judged against the field it came from.
//!
//! # Why this can be exact here, and is a guess everywhere else
//!
//! A general mesh simplifier has only the mesh: it decides whether a collapse is acceptable by
//! how far the new vertex sits from the *planes of the triangles it replaced* — Garland and
//! Heckbert's quadric error, which is the right answer available to someone who has thrown the
//! surface away. This crate has not thrown it away. The field is still here, so a collapse can
//! be judged by asking the surface directly where the new vertex landed, and a vertex that
//! stays on the surface within the export tolerance is one nothing was lost by.
//!
//! That difference matters most exactly where a mesh is worst. A quadric measures against the
//! triangles, so a fringe of slivers standing off a knife edge measures as *agreeing with
//! itself* and survives; the field says it is not on the surface and it goes.
//!
//! # What it will not do
//!
//! It will not tear or fold the mesh. Two conditions are checked before every collapse and both
//! are refusals rather than repairs:
//!
//! - **The link condition.** An edge may collapse only when the vertices adjacent to both of its
//!   ends are exactly the vertices of the triangles being removed. Collapsing across a shortcut
//!   between two parts of the surface pinches it into something that is no longer a surface, and
//!   no amount of care afterwards can undo that.
//! - **No triangle may flip.** Every triangle that survives keeps facing the way it did. A
//!   collapse that turns one inside out has moved the surface through itself.
//!
//! Neither is an optimisation. A simplifier that skips them produces a mesh that looks finer
//! and is broken, which is worse than one that is merely heavy.
//!
//! # Where a triangle may be long
//!
//! Anywhere the field says it lies on the surface, which on a flat face is any length at all.
//! The pass used to refuse every triangle longer than twelve tolerances, and at an export's
//! tolerances every triangle of a flat face is longer than that: a plate came out with the
//! triangles it went in with. [`within_tolerance`] says what is asked of a long triangle
//! instead and why that is enough; [`NO_NEEDLE`] says what keeps one from being made thin.

use std::collections::{HashMap, HashSet};

use nalgebra::{Point3, Vector3};
use rayon::prelude::*;

use crate::{FieldMesh, ScalarField};

/// What a simplification pass did, so a caller can say whether it was worth running.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Simplified {
    /// The mesh's triangle count as it came in.
    pub triangles_before: usize,
    /// The triangle count once the pass had collapsed all it could.
    pub triangles_after: usize,
    /// Collapses refused because the surface would have moved too far.
    pub refused_for_error: usize,
    /// Collapses refused because the mesh would have stopped being one.
    pub refused_for_topology: usize,
    /// Collapses refused because a long triangle would have been left thinner than it was, and
    /// thinner than the pass may make one. See [`NO_NEEDLE`].
    pub refused_for_shape: usize,
    /// How many sweeps it took, the last of them the one that found nothing left to collapse.
    pub sweeps: usize,
}

impl Simplified {
    /// The fraction of triangles removed, between 0 and 1.
    pub fn saved(&self) -> f64 {
        if self.triangles_before == 0 {
            0.0
        } else {
            1.0 - self.triangles_after as f64 / self.triangles_before as f64
        }
    }
}

/// Collapses every edge that can go without moving the surface more than `tolerance_mm`.
///
/// Sweeps until nothing more will collapse. Each sweep considers the shortest edges first, so
/// the slivers a dual contour leaves along a crease are the first to go, and a flat face is
/// thinned from its finest corner outward rather than everywhere at once.
///
/// **The fewest triangles the tolerance allows, whatever their shape.** A flat face comes out
/// as a fan of long thin triangles from the few vertices its outline needs, which is what a
/// file wants and a wireframe does not. [`simplify_keeping_shape`] is the same pass for
/// somebody who will look at the triangles.
pub fn simplify(
    mesh: &mut FieldMesh,
    field: &(dyn ScalarField + Sync),
    tolerance_mm: f64,
) -> Simplified {
    simplify_no_sharper_than(mesh, field, tolerance_mm, NO_SPLINTER)
}

/// [`simplify`], making no needle: a collapse that would leave a long triangle with a corner
/// sharper than [`NO_NEEDLE`] is refused, unless the triangle was long already and is left no
/// sharper than it was.
///
/// More triangles than [`simplify`] leaves, on a part of flat faces several times as many, and
/// every one of them where the same tolerance puts it. What the difference buys is the mesh
/// between a fine outline and a coarse face: rings of triangles that grow, where the other
/// leaves a fan of needles from the far corner.
pub fn simplify_keeping_shape(
    mesh: &mut FieldMesh,
    field: &(dyn ScalarField + Sync),
    tolerance_mm: f64,
) -> Simplified {
    simplify_no_sharper_than(mesh, field, tolerance_mm, NO_NEEDLE)
}

/// The pass with the limit on a long triangle's sharpest corner given, in radians: what
/// [`simplify`] and [`simplify_keeping_shape`] each are at a limit of their own. Here so that the
/// table the second one's limit was chosen from can be printed again
/// (`examples/kernel_audit.rs`, `reduce`).
pub fn simplify_no_sharper_than(
    mesh: &mut FieldMesh,
    field: &(dyn ScalarField + Sync),
    tolerance_mm: f64,
    sharpest: f64,
) -> Simplified {
    reduce(mesh, field, tolerance_mm, sharpest, &crate::Cancel::default())
        .expect("a token nobody holds is never set")
}

/// [`simplify`] or, with `keep_shape`, [`simplify_keeping_shape`]; `None` if `cancel` was set
/// first. The mesh is left part-reduced when that happens, which is fine: a cancelled
/// tessellation throws its mesh away.
pub(crate) fn simplify_cancellable(
    mesh: &mut FieldMesh,
    field: &(dyn ScalarField + Sync),
    tolerance_mm: f64,
    keep_shape: bool,
    cancel: &crate::Cancel,
) -> Option<Simplified> {
    reduce(mesh, field, tolerance_mm, if keep_shape { NO_NEEDLE } else { NO_SPLINTER }, cancel)
}

fn reduce(
    mesh: &mut FieldMesh,
    field: &(dyn ScalarField + Sync),
    tolerance_mm: f64,
    needle: f64,
    cancel: &crate::Cancel,
) -> Option<Simplified> {
    let before = mesh.triangles.len();
    let mut report = Simplified {
        triangles_before: before,
        triangles_after: before,
        refused_for_error: 0,
        refused_for_topology: 0,
        refused_for_shape: 0,
        sweeps: 0,
    };
    if mesh.triangles.is_empty() {
        return Some(report);
    }
    let _held = cancel.hold(
        mesh.triangles.len() * SIMPLIFY_BYTES_PER_TRIANGLE
            + mesh.positions.len() * SIMPLIFY_BYTES_PER_VERTEX,
    )?;

    // Where each vertex has ended up. A collapsed vertex points at the one it became, and
    // `resolve` follows the chain — so a vertex collapsed twice is not two vertices.
    let mut moved_to: Vec<u32> = (0..mesh.positions.len() as u32).collect();
    let mut live: Vec<[u32; 3]> = cancel.filled(0, [0; 3])?;
    if live.try_reserve_exact(mesh.triangles.len()).is_err() {
        cancel.out_of_memory();
        return None;
    }
    live.extend_from_slice(&mesh.triangles);
    let mut gone = cancel.filled(live.len(), false)?;
    // Before the first sweep nothing has been judged, which is every vertex having just been
    // reached: the first sweep judges every edge.
    let mut carried = Carried {
        touched: cancel.filled(mesh.positions.len(), true)?,
        refused: cancel.filled(live.len() * 3, NOT_REFUSED)?,
    };

    for _ in 0..MOST_SWEEPS {
        let collapsed = sweep(
            mesh,
            field,
            tolerance_mm,
            needle,
            &mut moved_to,
            &live,
            &mut gone,
            &mut carried,
            &mut report,
            cancel,
        )?;
        if cancel.is_cancelled() {
            return None;
        }
        report.sweeps += 1;
        if collapsed == 0 {
            break;
        }
    }

    // Rebuild, dropping the triangles that went and the vertices nothing points at any more.
    let mut kept: Vec<[u32; 3]> = Vec::with_capacity(live.len());
    for (i, t) in live.iter().enumerate() {
        if gone[i] {
            continue;
        }
        let t = [resolve(&moved_to, t[0]), resolve(&moved_to, t[1]), resolve(&moved_to, t[2])];
        if t[0] != t[1] && t[1] != t[2] && t[2] != t[0] {
            kept.push(t);
        }
    }

    let mut renumber: HashMap<u32, u32> = HashMap::new();
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    for t in &mut kept {
        for slot in t.iter_mut() {
            let fresh = *renumber.entry(*slot).or_insert_with(|| {
                positions.push(mesh.positions[*slot as usize]);
                normals.push(mesh.normals[*slot as usize]);
                positions.len() as u32 - 1
            });
            *slot = fresh;
        }
    }

    mesh.positions = positions;
    mesh.normals = normals;
    mesh.triangles = kept;
    report.triangles_after = mesh.triangles.len();
    Some(report)
}

/// Where a vertex has ended up after any collapses so far.
fn resolve(moved_to: &[u32], mut v: u32) -> u32 {
    while moved_to[v as usize] != v {
        v = moved_to[v as usize];
    }
    v
}

/// What one sweep leaves for the next.
///
/// **A sweep after the first has almost nothing new to ask, and this is how it knows.** Whether
/// an edge may collapse is read off the triangles round its two ends, and a collapse changes a
/// triangle only by reaching every corner it has. So an edge neither of whose ends the last sweep
/// reached has the neighbourhood it had when it was last judged, and the verdict it was given
/// then is the verdict it would be given now. Sweeps repeat until one collapses nothing, and
/// before this each of them judged every edge still standing: nine sweeps on a mesh of 700
/// thousand triangles judged 600 thousand edges apiece to find 108 collapses in the eighth and
/// none in the ninth (`examples/kernel_audit.rs`).
struct Carried {
    /// The vertices an accepted collapse reached in the sweep before this one.
    touched: Vec<bool>,
    /// For each edge that was judged and refused, why -- [`REFUSED_FOR_ERROR`],
    /// [`REFUSED_FOR_TOPOLOGY`] or [`REFUSED_FOR_SHAPE`] -- kept against the place the edge first
    /// appears among the triangles' corners, three to a triangle. That place is the edge's own
    /// for as long as nothing reaches it: the triangles holding an edge are the ones round both
    /// its ends.
    refused: Vec<u8>,
}

const NOT_REFUSED: u8 = 0;
const REFUSED_FOR_ERROR: u8 = 1;
const REFUSED_FOR_TOPOLOGY: u8 = 2;
const REFUSED_FOR_SHAPE: u8 = 3;

/// How many sweeps a reduction may take. A sweep makes no collapse in the neighbourhood of
/// another, so each takes a share of what is left to take, and the count is what bounds a run
/// rather than what ends one: a sweep that collapses nothing is the end.
const MOST_SWEEPS: usize = 256;

/// A corner of a triangle that is no longer there.
const GONE: u32 = u32::MAX;

/// Which triangles touch each vertex, over what is still there: a run for every vertex in one
/// array, in the order of the triangles.
struct Incident {
    starts: Vec<usize>,
    triangles: Vec<usize>,
}

impl Incident {
    /// `standing` is each triangle's corners as they now stand, or [`GONE`].
    fn of(standing: &[[u32; 3]], vertices: usize, cancel: &crate::Cancel) -> Option<Self> {
        let mut starts: Vec<usize> = cancel.filled(vertices + 1, 0)?;
        for t in standing.iter().filter(|t| t[0] != GONE) {
            for &v in t {
                starts[v as usize + 1] += 1;
            }
        }
        for v in 0..vertices {
            starts[v + 1] += starts[v];
        }
        let mut triangles: Vec<usize> = cancel.filled(starts[vertices], 0)?;
        let mut filled: Vec<u32> = cancel.filled(vertices, 0)?;
        for (i, t) in standing.iter().enumerate().filter(|(_, t)| t[0] != GONE) {
            for &v in t {
                triangles[starts[v as usize] + filled[v as usize] as usize] = i;
                filled[v as usize] += 1;
            }
        }
        Some(Self { starts, triangles })
    }

    /// The triangles round `v`, or `None` where there are none.
    fn get(&self, v: u32) -> Option<&[usize]> {
        let run = &self.triangles[self.starts[v as usize]..self.starts[v as usize + 1]];
        (!run.is_empty()).then_some(run)
    }
}

/// What a sweep learnt of one edge when it asked.
enum Asked {
    /// Reached by a collapse this sweep has already made: not this sweep's to ask about.
    Passed,
    /// Refused when last judged, and nothing has reached it since.
    Remembered(u8),
    Judged(Option<Judged>),
}

/// One pass over the edges, shortest first. Returns how many collapsed, or `None` if it could
/// not hold what it needs.
#[allow(clippy::too_many_arguments)]
fn sweep(
    mesh: &mut FieldMesh,
    field: &(dyn ScalarField + Sync),
    tolerance_mm: f64,
    needle: f64,
    moved_to: &mut [u32],
    live: &[[u32; 3]],
    gone: &mut [bool],
    carried: &mut Carried,
    report: &mut Simplified,
    cancel: &crate::Cancel,
) -> Option<usize> {
    // **What is still there, laid out by sorting rather than by hashing.** Each sweep needs the
    // triangles round every vertex and the edges shortest first, and built them as a hash table
    // of vectors and a hash set: a quarter of a second a sweep on a mesh of 700 thousand
    // triangles, on one thread, which was as much as the judging once that was shared out.
    let standing: Vec<[u32; 3]> = {
        let (moved_to, gone) = (&*moved_to, &*gone);
        live.par_iter()
            .zip(gone.par_iter())
            .map(|(t, gone)| if *gone { [GONE; 3] } else { t.map(|v| resolve(moved_to, v)) })
            .collect()
    };
    let around = Incident::of(&standing, mesh.positions.len(), cancel)?;

    // Candidate edges, shortest first: the slivers a crease leaves are the ones worth removing,
    // and a long edge on a flat face is already doing its job.
    //
    // Every corner names an edge; sorted, an edge's namings are a run, and the first of the run
    // is where the edge first appears. Equal lengths are taken in the order the edges first
    // appear, which is the order a list filled by walking the triangles had them in.
    let mut named: Vec<(u64, u64)> = Vec::new();
    if named.try_reserve_exact(standing.len() * 3).is_err() {
        cancel.out_of_memory();
        return None;
    }
    for (i, t) in standing.iter().enumerate() {
        if t[0] == GONE {
            continue;
        }
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            if a != b {
                named.push((edge_key(a, b), (i * 3 + k) as u64));
            }
        }
    }
    named.par_sort_unstable();
    named.dedup_by_key(|n| n.0);
    let mut edges: Vec<(f64, u64, u64)> = {
        let positions = &mesh.positions;
        named
            .par_iter()
            .map(|&(key, place)| {
                let (a, b) = ((key >> 32) as usize, key as u32 as usize);
                ((positions[a] - positions[b]).norm(), place, key)
            })
            .collect()
    };
    drop(named);
    edges.par_sort_unstable_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)));

    let mut collapsed = 0;
    let mut touched: Vec<bool> = cancel.filled(mesh.positions.len(), false)?;
    // **Judged a batch at a time, side by side; made one at a time, in the order they came.**
    //
    // Whether an edge may collapse is read off its own neighbourhood -- the triangles round its
    // two ends -- and the field. And nothing in a neighbourhood an accepted collapse has reached
    // is collapsed again this sweep: that is what `touched` is for, below. So an edge neither of
    // whose ends is touched has a neighbourhood nothing has changed since the sweep began, and its
    // verdict is the same whether it is asked now or when its turn comes. Each batch is judged at
    // once against the mesh as the batch found it, and then walked in order: an edge an earlier
    // collapse *of the same batch* has since reached is passed over, exactly as it would have
    // been in turn, and its verdict, judged for nothing, is dropped uncounted. The collapses made
    // and the refusals counted are, one for one, what judging in turn made.
    //
    // The judging is where a sweep's time is -- five or six hundred field readings an edge that
    // gets as far as being judged -- and it was on one thread: 107 s of a reduce on 2.2 million
    // triangles (`examples/kernel_audit.rs`).
    for batch in edges.chunks(JUDGED_AT_ONCE) {
        if cancel.is_cancelled() {
            return Some(collapsed);
        }
        let asked: Vec<Asked> = {
            let mesh: &FieldMesh = mesh;
            let (moved_to, gone, touched, around, carried) =
                (&*moved_to, &*gone, &touched, &around, &*carried);
            batch
                .par_iter()
                .map(|&(_, place, key)| {
                    let (a, b) = ((key >> 32) as u32, key as u32);
                    // **Nothing in an accepted collapse's neighbourhood may move again this
                    // sweep.**
                    //
                    // Not just the two ends: every vertex of every triangle the collapse touched.
                    // Those triangles were *checked* against the field in their new shape, and
                    // moving one of their corners afterwards invalidates a check that has already
                    // been passed. Guarding only the two ends left that hole, and it is what let a
                    // mesh claiming 0.1 mm stray 4.6 mm — each collapse legal on its own, and the
                    // neighbours' approvals quietly expired.
                    //
                    // A sweep therefore accepts fewer collapses, and the sweeps repeat until
                    // nothing more will go, which recovers the throughput without recovering the
                    // error.
                    if touched[a as usize] || touched[b as usize] {
                        return Asked::Passed;
                    }
                    let refused = carried.refused[place as usize];
                    if refused != NOT_REFUSED
                        && !carried.touched[a as usize]
                        && !carried.touched[b as usize]
                    {
                        return Asked::Remembered(refused);
                    }
                    Asked::Judged(judge(
                        mesh,
                        field,
                        tolerance_mm,
                        needle,
                        moved_to,
                        live,
                        gone,
                        around,
                        a,
                        b,
                    ))
                })
                .collect()
        };
        for (&(_, place, key), asked) in batch.iter().zip(asked) {
            let (a, b) = ((key >> 32) as u32, key as u32);
            // Reached by a collapse made since the batch was asked: not this sweep's any more.
            if touched[a as usize] || touched[b as usize] {
                continue;
            }
            let collapse = match asked {
                Asked::Passed | Asked::Judged(None) => continue,
                Asked::Remembered(refused) => {
                    match refused {
                        REFUSED_FOR_ERROR => report.refused_for_error += 1,
                        REFUSED_FOR_SHAPE => report.refused_for_shape += 1,
                        _ => report.refused_for_topology += 1,
                    }
                    continue;
                }
                Asked::Judged(Some(Judged::Strays)) => {
                    report.refused_for_error += 1;
                    carried.refused[place as usize] = REFUSED_FOR_ERROR;
                    continue;
                }
                Asked::Judged(Some(Judged::Breaks)) => {
                    report.refused_for_topology += 1;
                    carried.refused[place as usize] = REFUSED_FOR_TOPOLOGY;
                    continue;
                }
                Asked::Judged(Some(Judged::Needles)) => {
                    report.refused_for_shape += 1;
                    carried.refused[place as usize] = REFUSED_FOR_SHAPE;
                    continue;
                }
                Asked::Judged(Some(Judged::Collapses(collapse))) => collapse,
            };
            let (a, b) = (collapse.a, collapse.b);
            for &i in &collapse.dying {
                gone[i] = true;
            }
            // **The surviving vertex takes the position the check approved.**
            //
            // Without this the collapse keeps `a` where it was, which is somewhere the check
            // never looked — up to half an edge from the point it validated. A test caught it: at
            // a tolerance of zero a vertex still moved 0.025 mm, which is the distance between the
            // point that was approved and the point that was kept.
            mesh.positions[a as usize] = collapse.target;
            mesh.normals[a as usize] = collapse.normal;
            moved_to[b as usize] = a;
            touched[a as usize] = true;
            touched[b as usize] = true;
            for &i in &collapse.ring {
                for &v in &live[i] {
                    touched[resolve(moved_to, v) as usize] = true;
                }
            }
            collapsed += 1;
        }
    }

    carried.touched = touched;
    Some(collapsed)
}

/// How many edges of a sweep are judged at once. About what the sweep used to look up from
/// between, to see whether it had been told to stop.
const JUDGED_AT_ONCE: usize = 1024;

/// What judging one edge found.
enum Judged {
    /// The surface would move further than the tolerance.
    Strays,
    /// The mesh would stop being a surface, or a triangle would turn over.
    Breaks,
    /// A long triangle would be left thinner than it was, and thinner than may be made.
    Needles,
    Collapses(Collapse),
}

/// A collapse that may be made: the edge's two ends as they now stand, where the one that
/// survives goes and its normal there, and the triangles round them.
struct Collapse {
    a: u32,
    b: u32,
    target: Point3<f64>,
    normal: Vector3<f64>,
    ring: Vec<usize>,
    dying: Vec<usize>,
}

/// Whether the edge `a`-`b` may collapse, read off the mesh as it stands and changing nothing.
/// `None` where there is no edge left to ask about.
#[allow(clippy::too_many_arguments)]
fn judge(
    mesh: &FieldMesh,
    field: &(dyn ScalarField + Sync),
    tolerance_mm: f64,
    needle: f64,
    moved_to: &[u32],
    live: &[[u32; 3]],
    gone: &[bool],
    around: &Incident,
    a: u32,
    b: u32,
) -> Option<Judged> {
    let (a, b) = (resolve(moved_to, a), resolve(moved_to, b));
    if a == b {
        return None;
    }
    let (fa, fb) = (around.get(a)?, around.get(b)?);

    let ring: Vec<usize> = {
        let mut r: Vec<usize> = fa.iter().chain(fb.iter()).copied().collect();
        r.sort_unstable();
        r.dedup();
        r.into_iter().filter(|i| !gone[*i]).collect()
    };
    let dying: Vec<usize> = ring
        .iter()
        .copied()
        .filter(|i| {
            let v = live[*i].map(|x| resolve(moved_to, x));
            v.contains(&a) && v.contains(&b)
        })
        .collect();
    let (at_a, at_b) = (mesh.positions[a as usize], mesh.positions[b as usize]);

    // **The field decides, and it is asked between the vertices as well as at them.**
    //
    // A quadric would ask the triangles being removed, which agree with themselves even
    // when they are a fringe standing off the true surface. The field says where the
    // surface actually is.
    //
    // But asking only where the new vertex lands is not enough, and a test caught it: every
    // vertex of a tetrahedron inscribed in a sphere sits exactly on that sphere, so a check
    // at the vertices alone permits simplifying a sphere to four triangles. What moves is
    // the surface *between* them. So each triangle the collapse would change is sampled
    // across, by [`within_tolerance`].
    //
    // The triangles that putting the merged vertex at `target` would change, each by its
    // corners with the one that moves given first: it is beside that one that a triangle shows
    // what moving it did. A triangle with no corner that moves is as it was and is not asked
    // about, and neither is one that is going: a dying triangle is passed over, not stopped at.
    // Stopping at the first of them skipped every triangle after it in the ring, and that is
    // what once let a mesh claiming 0.1 mm stray 4.1 mm.
    let changed = |target: Point3<f64>, stays: Stays| {
        let (ring, dying) = (&ring, &dying);
        ring.iter().filter(move |i| !dying.contains(i)).filter_map(move |&i| {
            let t = live[i].map(|v| resolve(moved_to, v));
            let moves = |v: u32| (v == a && stays != Stays::A) || (v == b && stays != Stays::B);
            let moved = (0..3).find(|&k| moves(t[k]))?;
            Some(std::array::from_fn::<Point3<f64>, 3, _>(|k| {
                let v = t[(moved + k) % 3];
                if v == a || v == b { target } else { mesh.positions[v as usize] }
            }))
        })
    };
    // **Every changed triangle's middle, before any of them is sampled across.** A triangle
    // that leans or bulges shows it in its middle, so a collapse that will be refused is
    // refused for one reading a triangle and not a hundred -- and most of what is asked is
    // refused: an edge between a crease and the face beside it is asked again whenever a
    // neighbour goes, and answers no every time. The middle is also where a flat triangle
    // stands furthest off a curved face, and the rows do not always pass through it.
    let middles = |target: Point3<f64>, stays: Stays, within: f64| -> bool {
        changed(target, stays).all(|[p0, p1, p2]| {
            let middle = Point3::from((p0.coords + p1.coords + p2.coords) / 3.0);
            field.distance(middle).abs() <= within
        })
    };

    let mid = Point3::from((at_a.coords + at_b.coords) * 0.5);
    let value = field.distance(mid);

    // **First, a collapse that moves nothing, if there is one.**
    //
    // The merged vertex may go where either end is, or between them where that is on the
    // surface already, and on a flat face one of the three leaves every triangle lying exactly
    // where it lay: between them for two vertices of one face or one straight crease, onto the
    // crease for a vertex of a face beside it, onto the corner for a vertex of a crease. Put
    // half way regardless, as it always used to be, a crease's vertex is drawn into the face
    // and a corner's along its crease -- by less than the tolerance where the two were close,
    // which is a collapse that passes and a box with a corner cut off it. A test found exactly
    // that: seven corners where there were eight.
    //
    // So what moves nothing is tried first and taken where it is there to take, and the
    // tolerance is spent only where the surface is curved and nothing else will do. On a curved
    // surface this asks one reading of each end and is done: a vertex the mesher left a little
    // off the surface is not exactly on it.
    //
    // **And one that moves nothing but may not be made is the end of the matter.** If it would
    // turn a triangle over or leave a needle, the edge is refused for that; it is not then
    // bought with a lean, which would be trading the shape of the body for the shape of a
    // triangle. That much is decided on the middles alone, which is erring toward refusing.
    let exactly = tolerance_mm.min((tolerance_mm * 1e-6).max(1e-9));
    let mut linked = None;
    let mut refused = None;
    for (target, stays) in [(mid, Stays::Neither), (at_a, Stays::A), (at_b, Stays::B)] {
        if stays == Stays::Neither && value.abs() > exactly {
            continue;
        }
        if !middles(target, stays, exactly) {
            continue;
        }
        if !*linked
            .get_or_insert_with(|| link_condition(mesh, live, moved_to, fa, fb, a, b, &dying))
        {
            return Some(Judged::Breaks);
        }
        if flips(mesh, live, moved_to, &ring, &dying, a, b, target) {
            refused = Some(Judged::Breaks);
            continue;
        }
        if needles(mesh, live, moved_to, &ring, &dying, a, b, target, tolerance_mm, needle) {
            refused = Some(Judged::Needles);
            continue;
        }
        if !changed(target, stays)
            .all(|[p0, p1, p2]| sampled(field, p0, p1, p2, EXACT_ROWS, exactly, exactly))
        {
            continue;
        }
        let normal = match stays {
            Stays::A => mesh.normals[a as usize],
            Stays::B => mesh.normals[b as usize],
            Stays::Neither => {
                crate::mesh::surface_normal(field, target, tolerance_mm.max(1e-6) * 0.5)
            }
        };
        return Some(Judged::Collapses(Collapse { a, b, target, normal, ring, dying }));
    }
    if refused.is_some() {
        return refused;
    }

    // **Otherwise onto the surface from the midpoint, within the tolerance.**
    //
    // One Newton step, which is exact for a plane and close for anything flatter than the
    // edge is long. The check is what decides whether close was close enough, so this only
    // has to be a good guess rather than a solution.
    let normal = crate::mesh::surface_normal(field, mid, tolerance_mm.max(1e-6) * 0.5);
    let target = mid - normal * value;
    if field.distance(target).abs() > tolerance_mm
        || !middles(target, Stays::Neither, tolerance_mm)
        || !changed(target, Stays::Neither).all(|[p0, p1, p2]| {
            within_tolerance(field, p0, p1, p2, tolerance_mm, Made::ByCollapse)
        })
    {
        return Some(Judged::Strays);
    }

    if !linked.unwrap_or_else(|| link_condition(mesh, live, moved_to, fa, fb, a, b, &dying))
        || flips(mesh, live, moved_to, &ring, &dying, a, b, target)
    {
        return Some(Judged::Breaks);
    }
    if needles(mesh, live, moved_to, &ring, &dying, a, b, target, tolerance_mm, needle) {
        return Some(Judged::Needles);
    }

    let normal = crate::mesh::surface_normal(field, target, tolerance_mm.max(1e-6) * 0.5);
    Some(Judged::Collapses(Collapse { a, b, target, normal, ring, dying }))
}

/// Which end of a collapsing edge stays where it is.
#[derive(Clone, Copy, PartialEq)]
enum Stays {
    A,
    B,
    /// Neither: the merged vertex goes between them.
    Neither,
}

/// Swaps the diagonal of adjacent triangle pairs where doing so makes them less like slivers.
///
/// # Why shape is worth a pass of its own
///
/// A dual contour puts one vertex per cell and joins them across edges, so its triangles inherit
/// the grid's shape rather than the surface's. At a level change or a crease that produces long
/// thin ones, and a wireframe of slivers reads as an unconsidered mesh at the same triangle count
/// as a wireframe of near-equilateral ones. It also matters beyond looks: a sliver carries a
/// poorly conditioned normal, and anything integrating over the mesh weights it badly.
///
/// A flip changes only *which* diagonal joins four points. It moves no vertex, so it cannot move
/// the surface — but the two new triangles are not the two old ones, and a flat pair replacing a
/// folded pair can cut a corner the old pair followed. So each flip is still checked against the
/// field, by the same [`within_tolerance`] a collapse uses.
///
/// Refuses, in every case, rather than repairing afterwards:
///
/// - an edge not shared by exactly two triangles, since a flip is only defined for a pair;
/// - a flip whose new edge already exists, which would give two triangles the same three corners;
/// - a flip that turns either triangle over, or that leaves the pair no better than it found it
///   -- where turning a triangle that faced into the part the right way out counts as better
///   whatever the angles do.
///
/// Returns how many flips were made.
pub fn improve_shape(
    mesh: &mut FieldMesh,
    field: &(dyn ScalarField + Sync),
    tolerance_mm: f64,
) -> usize {
    improve_shape_cancellable(mesh, field, tolerance_mm, &crate::Cancel::default())
        .expect("a token nobody holds is never set")
}

/// [`improve_shape`], or `None` if `cancel` was set first. Checked between flip passes, of
/// which there are a handful and the first does most of the work.
pub(crate) fn improve_shape_cancellable(
    mesh: &mut FieldMesh,
    field: &(dyn ScalarField + Sync),
    tolerance_mm: f64,
    cancel: &crate::Cancel,
) -> Option<usize> {
    let mut total = 0;
    // The pass's edge table, rebuilt each pass and given back between them.
    let per_pass = mesh.triangles.len() * FLIP_BYTES_PER_TRIANGLE;
    // Converges on its own — on the measured document the passes made 11774, 2449, 450, 71, 0.
    // The cap is here so a pathological mesh cannot spin, not because it is normally reached.
    for _ in 0..8 {
        if cancel.is_cancelled() {
            return None;
        }
        let _held = cancel.hold(per_pass)?;
        let made = flip_pass(mesh, field, tolerance_mm);
        if made == 0 {
            break;
        }
        total += made;
    }
    // What a flip could not mend, a collapse may. Charged as a flip pass is: an incidence list
    // a vertex and the triangles' flags are the same order of memory.
    //
    // The folds a pass found no mend for, and left as it found them, are handed to the next:
    // see [`mend_pass`].
    let mut no_mend = HashSet::new();
    for _ in 0..MOST_MEND_PASSES {
        if cancel.is_cancelled() {
            return None;
        }
        let _held = cancel.hold(per_pass)?;
        let made = mend_pass(mesh, field, tolerance_mm, &mut no_mend);
        if made == 0 {
            break;
        }
        total += made;
    }
    Some(total)
}

/// How many times [`mend_pass`] is run: each mends one fold per neighbourhood, and a fan of
/// folds round one vertex is mended a triangle a pass.
const MOST_MEND_PASSES: usize = 4;

/// Whether a triangle faces into the part: disagreeing with its corners' own normals, which the
/// mesh holds, and then with the field, which is asked only of those.
fn folded(mesh: &FieldMesh, field: &(dyn ScalarField + Sync), t: [u32; 3]) -> bool {
    let p = |v: u32| mesh.positions[v as usize];
    let facing = t.iter().map(|v| mesh.normals[*v as usize]).sum::<Vector3<f64>>();
    (p(t[1]) - p(t[0])).cross(&(p(t[2]) - p(t[0]))).dot(&facing) <= 0.0 && !faces_outward(field, p(t[0]), p(t[1]), p(t[2]))
}

/// **A fold no flip can mend, mended by collapsing an edge of the triangle that faces in**
/// (backlog item 149). Where a pit narrower than a cell -- the point of a drilled hole -- meets
/// the mesher's floor, several cells' vertices are kept on the one face they share, and the
/// triangles between them lie flat in it, overlapping, some face down. Every corner is on the
/// surface; it is the order they are joined in that is wrong, and a flip only ever swaps one
/// diagonal of a pair for the other, which there leaves one of the pair facing in. Taking one of
/// the fold's corners away undoes the overlap.
///
/// An edge of a folded triangle is collapsed into one of its ends, the end that stays not moved,
/// so nothing is placed anywhere it was not: shortest edge first, and each end in turn. Taken
/// only where the edge is shared by exactly two triangles, where it passes the link condition
/// the reduce pass holds a collapse to, and where every triangle it changes faces out and stands
/// no further off the surface than the tolerance or the triangles it replaces (see
/// [`mend_by_collapse`]). So a mend takes the folded triangle away and leaves nothing facing in
/// that was not already.
///
/// One mend per neighbourhood per pass, since a triangle changed by one has stale neighbours
/// for the next. Vertices a collapse leaves unused are left in the list, as [`weld`] leaves them.
///
/// **`no_mend` is the folds the last pass found no mend for and left as it found them**, by
/// their corners; this pass does not look again, and leaves its own there for the next. Most
/// folds that can be mended are mended by the first pass, and the ones that cannot -- a pit
/// narrower than a cell is still narrower than a cell -- were worked out again by every pass
/// after it, to the same answer: of the 7 900 folds in a part of every kind of body the first
/// pass mended 3 200 and the next three 640 between them, each of the three working out the
/// 3 200 that have no mend, which was 15 s of the part's 43 s tessellation
/// (`benchmarks/stress`, `part-everything`). Whether a fold has a mend is read from the
/// triangles round its three corners, the positions and the field ([`mend_by_collapse`]). A
/// mend marks every corner of every triangle it removes or changes, so a fold with no corner
/// marked by the end of a pass has the same triangles round it in the next, in the same order,
/// and the same answer.
fn mend_pass(
    mesh: &mut FieldMesh,
    field: &(dyn ScalarField + Sync),
    tolerance_mm: f64,
    no_mend: &mut HashSet<[u32; 3]>,
) -> usize {
    let candidates: Vec<usize> = {
        let mesh: &FieldMesh = mesh;
        (0..mesh.triangles.len()).into_par_iter().filter(|&i| folded(mesh, field, mesh.triangles[i])).collect()
    };
    if candidates.is_empty() {
        return 0;
    }
    // Which triangles touch each vertex, kept only for the corners of the folds: a mend reads
    // the triangles round the two ends of an edge of a fold and nothing further out, and a
    // list for every vertex of a mesh of millions was most of a pass that mends a few hundred.
    let mut wanted = vec![false; mesh.positions.len()];
    for &i in &candidates {
        for &v in &mesh.triangles[i] {
            wanted[v as usize] = true;
        }
    }
    let mut around: Vec<Vec<usize>> = vec![Vec::new(); mesh.positions.len()];
    for (i, t) in mesh.triangles.iter().enumerate() {
        for &v in t {
            if wanted[v as usize] {
                around[v as usize].push(i);
            }
        }
    }
    drop(wanted);
    let mut gone = vec![false; mesh.triangles.len()];
    let mut touched = vec![false; mesh.positions.len()];
    let mut made = 0;
    // **Every fold's mend worked out side by side, from the mesh as the pass found it, and made
    // in turn.** Working a mend out is the dear half: a grid of readings across each triangle it
    // would leave, for each way of collapsing each edge, a few thousand readings a fold. In turn,
    // on one core, that was nearly the whole of a tessellation wherever folds come by the
    // thousand, which is any body thinner than the detail asked for: 455 s of the 475 s a part
    // of every kind of body took at Coarse, 103 s of 107 s on a gyroid of twelve cells a side
    // and 12.6 s of 12.7 s on a run of tubing whose mesh is 5 600 triangles (`benchmarks/stress`:
    // `part-everything`, `count-lattice-cells-12`, `count-pipe-spans-128`). Side by side those
    // are 23 s, 11 s and 1.1 s on 36 threads, and the meshes are the same meshes.
    //
    // It is the same mend either way. The walk below passes over a fold with a corner an
    // earlier mend touched, and a mend touches every corner of every triangle it removes or
    // changes. So where a fold is not passed over, no triangle round either end of the edge it
    // collapses has been removed or changed -- one that had would have marked that end -- and
    // those triangles, with the positions, which a mend never moves, are all that working it
    // out reads. What it would have read in turn is what it read here.
    //
    // A fold the walk then passes over has been worked out for nothing, as a pair the flips
    // pass over has been judged for nothing: the price of doing the dear half on every core.
    let worked: Vec<_> = {
        let mesh: &FieldMesh = mesh;
        let (around, gone, no_mend) = (&around, &gone, &*no_mend);
        candidates
            .par_iter()
            .map(|&i| {
                let t = mesh.triangles[i];
                // Found to have none by the last pass, and nothing round it changed since.
                if no_mend.contains(&t) {
                    return None;
                }
                let p = |v: u32| mesh.positions[v as usize];
                let mut edges = [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])];
                edges.sort_by(|x, y| (p(x.0) - p(x.1)).norm().total_cmp(&(p(y.0) - p(y.1)).norm()));
                edges.iter().flat_map(|&(a, b)| [(a, b), (b, a)]).find_map(|(keep, go)| {
                    mend_by_collapse(mesh, field, tolerance_mm, around, gone, keep, go)
                })
            })
            .collect()
    };
    // The folds with no mend, to be told from the ones a mend beside them has since changed.
    let mut unmended: Vec<usize> = Vec::new();
    for (i, mended) in candidates.into_iter().zip(worked) {
        let t = mesh.triangles[i];
        if gone[i] || t.iter().any(|&v| touched[v as usize]) {
            continue;
        }
        let Some((keep, go, dying, changed)) = mended else {
            unmended.push(i);
            continue;
        };
        for &d in &dying {
            gone[d] = true;
        }
        for &(c, ref tri) in &changed {
            mesh.triangles[c] = *tri;
            around[keep as usize].push(c);
        }
        for &c in dying.iter().chain(changed.iter().map(|(c, _)| c)) {
            for &v in &mesh.triangles[c] {
                touched[v as usize] = true;
            }
        }
        touched[go as usize] = true;
        made += 1;
    }
    // What the next pass need not look at again: a fold with no mend and no corner marked, now
    // that every mend of this pass has been made.
    no_mend.clear();
    no_mend.extend(
        unmended
            .into_iter()
            .map(|i| mesh.triangles[i])
            .filter(|t| t.iter().all(|&v| !touched[v as usize])),
    );
    if made > 0 {
        let mut k = 0;
        mesh.triangles.retain(|_| {
            k += 1;
            !gone[k - 1]
        });
    }
    made
}

/// The edge `keep`-`go` collapsed into `keep`, if it mends: the triangles that go and the ones
/// that change, each with what it becomes. See [`mend_pass`].
#[allow(clippy::type_complexity)]
fn mend_by_collapse(
    mesh: &FieldMesh,
    field: &(dyn ScalarField + Sync),
    tolerance_mm: f64,
    around: &[Vec<usize>],
    gone: &[bool],
    keep: u32,
    go: u32,
) -> Option<(u32, u32, Vec<usize>, Vec<(usize, [u32; 3])>)> {
    let live = |v: u32| around[v as usize].iter().copied().filter(|&i| !gone[i]);
    let dying: Vec<usize> = live(go).filter(|&i| mesh.triangles[i].contains(&keep)).collect();
    if dying.len() != 2 {
        return None;
    }
    // The link condition: what the two ends share is exactly what the two dying triangles hold
    // opposite the edge, or the collapse pinches two sheets together.
    let ring = |v: u32| -> HashSet<u32> {
        live(v).flat_map(|i| mesh.triangles[i]).filter(|&x| x != keep && x != go).collect()
    };
    let shared: HashSet<u32> = ring(keep).intersection(&ring(go)).copied().collect();
    let opposite: HashSet<u32> =
        dying.iter().flat_map(|&i| mesh.triangles[i]).filter(|&x| x != keep && x != go).collect();
    if shared != opposite {
        return None;
    }
    let p = |v: u32| mesh.positions[v as usize];
    let others: Vec<usize> = live(go).filter(|i| !dying.contains(i)).collect();
    // **Held to the tolerance, or to how far the triangles it replaces already stray, whichever
    // is more.** A fold where a pit is narrower than the floor cell lies flat across the pit, as
    // deep off the surface as the pit is below the cell's face -- 3.8 tolerances at a drill's
    // point -- and no mend that adds no vertex can follow the pit closer. Held to the tolerance
    // alone, every mend there was refused; held to what was there, a mend never takes the mesh
    // further from the surface than it already stood.
    let allowed = dying
        .iter()
        .chain(&others)
        .map(|&i| {
            let [a, b, c] = mesh.triangles[i].map(p);
            stands_off(field, a, b, c, tolerance_mm)
        })
        .fold(tolerance_mm, f64::max);
    // A millionth over it is let through: a changed triangle whose worst sample is the one the
    // allowance was read from reads it again a rounding apart, and was refused for that alone at
    // a drill's point, which kept three folds.
    let allowed = allowed * (1.0 + 1e-6);
    let mut changed = Vec::new();
    for i in others {
        let tri = mesh.triangles[i].map(|v| if v == go { keep } else { v });
        let (a, b, c) = (p(tri[0]), p(tri[1]), p(tri[2]));
        if (b - a).cross(&(c - a)).norm() == 0.0
            || !faces_outward(field, a, b, c)
            || stands_off(field, a, b, c, tolerance_mm) > allowed
        {
            return None;
        }
        changed.push((i, tri));
    }
    Some((keep, go, dying, changed))
}

/// The furthest a triangle stands off the field at the rows [`within_tolerance`] samples it at,
/// a tolerance apart up to [`MOST_ROWS`].
fn stands_off(field: &(dyn ScalarField + Sync), p0: Point3<f64>, p1: Point3<f64>, p2: Point3<f64>, tolerance_mm: f64) -> f64 {
    let longest = (p1 - p0).norm().max((p2 - p1).norm()).max((p0 - p2).norm());
    let rows = ((longest / tolerance_mm.max(1e-9)).ceil() as usize).clamp(1, MOST_ROWS);
    let mut worst: f64 = 0.0;
    for i in 0..=rows {
        for j in 0..=(rows - i) {
            let (u, v) = (i as f64 / rows as f64, j as f64 / rows as f64);
            worst = worst.max(field.distance(p0 + (p1 - p0) * u + (p2 - p0) * v).abs());
        }
    }
    worst
}

/// The smallest angle in a triangle, in radians. Sixty degrees is equilateral; near zero is a
/// sliver.
fn smallest_angle(a: Point3<f64>, b: Point3<f64>, c: Point3<f64>) -> f64 {
    let mut worst = std::f64::consts::PI;
    for (p, q, r) in [(a, b, c), (b, c, a), (c, a, b)] {
        let (Some(u), Some(v)) = ((q - p).try_normalize(1e-12), (r - p).try_normalize(1e-12))
        else {
            return 0.0;
        };
        worst = worst.min(u.dot(&v).clamp(-1.0, 1.0).acos());
    }
    worst
}

/// Whether a triangle faces the way the field says out is.
///
/// **The old pair's normals are not the authority on this, and using them cost twice as many
/// inward-facing triangles as the mesh started with.** Along a knife edge a sliver's normal is
/// noise — the three corners are nearly collinear, so the cross product points wherever the
/// rounding fell. Two of those agreeing with each other says nothing, and a flip that inherits
/// their answer inherits the noise. The field's gradient at the new triangle's own centre is
/// defined regardless of what shape the triangles around it are in, and it is what the export
/// check measures winding against, so it is what a flip is held to.
fn faces_outward(field: &(dyn ScalarField + Sync), a: Point3<f64>, b: Point3<f64>, c: Point3<f64>) -> bool {
    let normal = (b - a).cross(&(c - a));
    let centre = Point3::from((a.coords + b.coords + c.coords) / 3.0);
    // Stepped by the triangle's own size: a fixed step reads as noise on a triangle far smaller
    // than it, and cuts the corner on one far larger.
    let h = (normal.norm().sqrt() * 0.25).clamp(1e-4, 1.0);
    let d = |o: Vector3<f64>| field.distance(centre + o);
    let grad = Vector3::new(
        d(Vector3::new(h, 0.0, 0.0)) - d(Vector3::new(-h, 0.0, 0.0)),
        d(Vector3::new(0.0, h, 0.0)) - d(Vector3::new(0.0, -h, 0.0)),
        d(Vector3::new(0.0, 0.0, h)) - d(Vector3::new(0.0, 0.0, -h)),
    );
    normal.dot(&grad) > 0.0
}

/// What each pass after the mesher holds while it runs, charged to the run's token so a run past
/// its memory stops at the start of a pass rather than part way into an allocation it cannot
/// survive. Worked out from the structures each builds — a sorted table of edges, a vector of
/// neighbours per vertex — with the allocator's bookkeeping, and rounded up: they are charges
/// against a limit, not the estimate, which is measured. The flips' is three edges of sixteen
/// bytes and a flag; it was 230 while the table was a hash map holding a vector per edge.
const FLIP_BYTES_PER_TRIANGLE: usize = 56;
const RELAX_BYTES_PER_VERTEX: usize = 200;
// The reduce pass's is its triangles' corners as they stand and which of them touch each vertex,
// every corner's edge sorted and then every edge with its length, and a byte a corner of memory.
const SIMPLIFY_BYTES_PER_TRIANGLE: usize = 140;
const SIMPLIFY_BYTES_PER_VERTEX: usize = 16;

/// Above this smallest angle a pair is left alone. Thirty degrees is half of equilateral.
const WORTH_FLIPPING: f64 = 30.0 * std::f64::consts::PI / 180.0;

/// A pair of triangles whose shared edge is worth swapping for the other diagonal, and may be.
struct Flip {
    first: usize,
    second: usize,
    one: [u32; 3],
    two: [u32; 3],
    /// The edge the swap would make, as [`edge_key`] has it.
    new_edge: u64,
}

/// An edge as one number, the lower corner in the high half: the order edges are sorted in.
fn edge_key(a: u32, b: u32) -> u64 {
    (u64::from(a.min(b)) << 32) | u64::from(a.max(b))
}

fn flip_pass(mesh: &mut FieldMesh, field: &(dyn ScalarField + Sync), tolerance_mm: f64) -> usize {
    // Which triangles each edge belongs to, and which vertices are already joined: every
    // triangle's three edges as `(edge, triangle)`, sorted, so an edge's triangles are a run and
    // "is there an edge between these two" is a search.
    //
    // **A sorted array and not a hash table of vectors, for two reasons, both measured**
    // (`examples/kernel_audit.rs`). The table was the pass: on a mesh of 1.9 million triangles
    // the flips took 14.2 s while asking the field for 10 million readings, a third of a second's
    // worth -- the rest was a vector allocated per edge, 2.8 million of them, built and dropped
    // again on each of the handful of passes. And a hash table is walked in an order the standard
    // library draws afresh for every table, while which pair is flipped first decides what its
    // neighbours may still do: the same body meshed twice gave two different meshes. Sorted, the
    // pairs are taken in the order of their edges' corners, which is the mesh's own.
    let mut edges: Vec<(u64, u32)> = Vec::with_capacity(mesh.triangles.len() * 3);
    for (i, t) in mesh.triangles.iter().enumerate() {
        for k in 0..3 {
            edges.push((edge_key(t[k], t[(k + 1) % 3]), i as u32));
        }
    }
    edges.par_sort_unstable();

    // **Judged side by side, made in turn.** Whether a pair is worth flipping and may be is read
    // off the two triangles, the positions and the field, and a flip moves no position: so until
    // one of the pair is itself flipped, the answer is the same whenever it is asked. Every pair
    // is therefore judged at once, on every core, and what is left for the walk below is the two
    // questions that do depend on what this pass has already done. A pair it then passes over
    // has been judged for nothing, which is a few readings more than judging in turn makes, for
    // the dear half of the pass -- the angles and the field -- done sixteen at a time.
    let flips: Vec<Flip> = {
        let mesh: &FieldMesh = mesh;
        let edges = &edges;
        (0..edges.len().saturating_sub(1))
            .into_par_iter()
            .filter_map(|start| {
                // The first of a run of exactly two: an edge shared by a pair, which is the only
                // kind a flip is defined for.
                let key = edges[start].0;
                if edges[start + 1].0 != key
                    || (start > 0 && edges[start - 1].0 == key)
                    || edges.get(start + 2).is_some_and(|e| e.0 == key)
                {
                    return None;
                }
                let (a, c) = ((key >> 32) as u32, key as u32);
                let (i, j) = (edges[start].1 as usize, edges[start + 1].1 as usize);
                // **Which triangle traverses the shared edge which way decides the new winding**,
                // and ignoring it was worth six times more inward-facing triangles than the mesh
                // started with. In a consistently wound surface one of the pair runs `a → c` and
                // the other `c → a`; naming them by that rather than by which came first is what
                // makes the two new triangles come out facing the way the old pair did.
                let traverses = |t: [u32; 3], from: u32, to: u32| {
                    (0..3).any(|k| t[k] == from && t[(k + 1) % 3] == to)
                };
                let (first, second) = if traverses(mesh.triangles[i], a, c) {
                    (i, j)
                } else if traverses(mesh.triangles[j], a, c) {
                    (j, i)
                } else {
                    // Neither runs a → c: the pair is not consistently wound here, and flipping
                    // across an inconsistency would bake it in rather than mend it.
                    return None;
                };
                let b = mesh.triangles[first].iter().copied().find(|v| *v != a && *v != c)?;
                let d = mesh.triangles[second].iter().copied().find(|v| *v != a && *v != c)?;
                if b == d {
                    return None;
                }

                let p = |v: u32| mesh.positions[v as usize];
                let before = smallest_angle(p(a), p(b), p(c)).min(smallest_angle(p(a), p(c), p(d)));
                // **Only a pair that is actually poorly shaped is worth the field queries.** A
                // flip can only repair a quad whose diagonal was chosen badly; where both
                // triangles are already decent there is nothing to win, and checking anyway is
                // what made this pass cost as much as the mesher that produced the input.
                if before > WORTH_FLIPPING {
                    return None;
                }
                let after = smallest_angle(p(b), p(a), p(d)).min(smallest_angle(p(b), p(d), p(c)));
                // Whether either of the pair faces into the part: asked once, and only where the
                // answer changes what is done. **The field is asked only of a triangle that
                // disagrees with its own corners' normals**, which the mesh already holds: a fold
                // the shape pass can mend has every corner on the surface facing out and the
                // triangle between them facing in, and asking the field of every pair the angle
                // rule refuses read it half a million times more on a part of 100 000 triangles.
                let folded = std::cell::OnceCell::new();
                let is_folded = || {
                    *folded.get_or_init(|| {
                        [mesh.triangles[first], mesh.triangles[second]].iter().any(|t| {
                            let facing = t.iter().map(|v| mesh.normals[*v as usize]).sum::<Vector3<f64>>();
                            (p(t[1]) - p(t[0])).cross(&(p(t[2]) - p(t[0]))).dot(&facing) <= 0.0
                                && !faces_outward(field, p(t[0]), p(t[1]), p(t[2]))
                        })
                    })
                };
                // **A fold mended is better, even by a thinner pair.** Along a knife edge the one
                // flip that turns a sliver the right way out can leave a sharper corner than it
                // found (a lens at Normal: 0.6 degrees to 0.4), and a sliver facing out is a shape
                // where one facing in is a fault.
                if after <= before && !is_folded() {
                    return None;
                }
                // Whether the two are already joined, in the mesh as the pass found it. An edge
                // the pass has made since is the walk's to ask about.
                let new_edge = edge_key(b, d);
                if edges.binary_search_by_key(&new_edge, |e| e.0).is_ok() {
                    return None;
                }

                // The quad's boundary runs b → a → d → c, so a fan from `b` keeps the winding the
                // pair already had. Nothing is negotiated here: the order follows from the
                // traversal above.
                let one = [b, a, d];
                let two = [b, d, c];

                // A flip moves no vertex, but the two new triangles are not the two old ones — a
                // flat pair replacing a folded one cuts a corner the old pair followed. Same check
                // a collapse makes, for the same reason.
                // **A pair one of whose triangles faces into the part is mended whatever its
                // length** ([`Made::ByMend`]). Where a coarse cell meets finer ones the mesher's
                // ring collapses to one triangle it cannot choose the corners of, and beside a
                // coarse cell that triangle is a sliver tens of tolerances long, wound inside out
                // (backlog item 149: every inward triangle of a torus at Normal was one). The flip
                // across its long edge mends it, and it was refused for its length alone. Asked
                // only of a pair too long for a plain flip, so every other pair costs what it did.
                let long = [one, two].iter().any(|t| too_long_to_flip(p(t[0]), p(t[1]), p(t[2]), tolerance_mm));
                let made = match (long, long && is_folded()) {
                    (false, _) => Made::ByFlip,
                    (true, true) => Made::ByMend,
                    (true, false) => return None,
                };
                let fits = |t: [u32; 3]| within_tolerance(field, p(t[0]), p(t[1]), p(t[2]), tolerance_mm, made);
                if !fits(one) || !fits(two) {
                    return None;
                }
                if !faces_outward(field, p(one[0]), p(one[1]), p(one[2]))
                    || !faces_outward(field, p(two[0]), p(two[1]), p(two[2]))
                {
                    return None;
                }
                Some(Flip { first, second, one, two, new_edge })
            })
            .collect()
    };
    drop(edges);

    let mut made = 0;
    // One flip per triangle per pass. A triangle changed by one flip has stale neighbours for
    // the next, and flipping against stale adjacency is how a mesh acquires two triangles with
    // the same corners.
    let mut settled = vec![false; mesh.triangles.len()];
    // The edges this pass makes, which the table it judged against does not hold.
    let mut made_edges: HashSet<u64> = HashSet::new();
    for flip in flips {
        if settled[flip.first] || settled[flip.second] {
            continue;
        }
        // **Within one pass, two pairs can create the same edge**, which leaves it shared by
        // four triangles — non-manifold, and it took the export from 58 such edges to 272 before
        // this was checked. `settled` stops a *triangle* being touched twice; the new edge has to
        // be recorded for the same reason.
        if !made_edges.insert(flip.new_edge) {
            continue;
        }
        mesh.triangles[flip.first] = flip.one;
        mesh.triangles[flip.second] = flip.two;
        settled[flip.first] = true;
        settled[flip.second] = true;
        made += 1;
    }
    made
}

/// Whether a triangle stays within `tolerance_mm` of the field across its whole area.
///
/// **The sampling has to scale with the triangle, and a fixed set of probes was the bug.**
/// Checking the centroid and the three edge midpoints bounds nothing: as a collapse makes
/// triangles larger those four points sit further apart, the bulge between them grows unseen,
/// and each accepted collapse compounds the last. Measured on a real document it produced a
/// mesh straying 6.3 mm from the field while claiming a tolerance of 0.1 mm — a 95% saving that
/// was not a saving but a different, wrong shape.
///
/// So the grid is chosen from the triangle's own size: enough rows that no two samples are more
/// than about a tolerance apart along an edge. A triangle the size of the tolerance costs one
/// sample; a triangle a hundred times that costs a hundredth of its area in samples, which is
/// the price of the claim being true.
///
/// # A triangle longer than [`MOST_ROWS`] tolerances
///
/// It used to be refused outright, on the reasoning that past that size a triangle "is no longer
/// approximating the surface, it is replacing it". That is true of a curved surface and exactly
/// wrong of a flat one, where a triangle of any length *is* the surface -- and at an export's
/// tolerances every triangle of a flat face is longer than twelve of them. So the reduce pass
/// judged every edge of a plate and collapsed none: fifteen thousand triangles in, fifteen
/// thousand out (`examples/kernel_audit.rs`, `reduce`).
///
/// A collapse's triangles are now given the twelve rows whatever their length
/// ([`Made::ByCollapse`]), which past twelve tolerances stand further apart than a tolerance.
/// That is not the fixed set of probes over again, for three reasons that are about what a
/// collapse can do rather than about the count:
///
/// - **What a collapse does to a long triangle is lean it.** A collapse moves one corner of each
///   triangle it leaves, to a point on the surface. If the corner stays in the triangle's own
///   face, the triangles round it cover what they covered and nothing has moved. If it leaves the
///   face -- off a crease, round a corner, down a wall -- the triangle leans away from the surface
///   along its whole length, by an amount that falls off evenly from the corner that moved to the
///   edge that did not. A sample anywhere sees that; see below for the two that see it best.
/// - **What is fine is still sampled finely.** The rows are a share of the triangle's own edges,
///   so a short edge on the rim of a hole has its thirteen samples however far away the third
///   corner is, and the chord a collapse makes of a curved crease is measured along the chord.
/// - **What a curved face could hide between rows, a triangle on it cannot be long enough to
///   reach.** A flat triangle stands off a curved surface by the square of its length, so one
///   that passes at twelve rows is short against the curve, and its rows shorter still.
///
/// What this does not see is something narrower than a row that no vertex marks: a triangle laid
/// across it reads as lying flat. But a mesh that held such a thing held it with vertices, and
/// taking those away is a collapse of short edges among short triangles, sampled as finely as
/// they ever were. The tests that hold this lay a hole, a groove and a boss in a flat face and
/// measure the reduced mesh at five times the rows it was judged by.
///
/// **The flips still refuse** ([`Made::ByFlip`]), and not for a reason of their own: a
/// tessellation that reduces nothing is to come out the mesh it always did. **Except to mend a
/// fold** ([`Made::ByMend`], 2026-11-28): a pair one of whose triangles faces into the part is
/// sampled at the twelve rows like a collapse, because the slivers a coarse cell's collapsed ring
/// leaves are long by construction and were the only thing standing between the shape pass and
/// every inward triangle it was handed.
///
/// # Beside the corner a collapse moved
///
/// A lean is greatest at the corner that moved, and there is no sample there to see it: the
/// corner itself is on the surface, which is where the collapse put it. The two samples beside
/// it, one along each edge, see the lean a row short of what it comes to -- so they are held a
/// row short of the tolerance, and a lean that passes them is within the whole of it. Without
/// that a triangle nine tolerances long could lean nine eighths of one and pass, which is what a
/// collapse beside the edge of a plain box did: measured, 0.056 mm at a tolerance of 0.05. It
/// costs a curved face nothing, where a triangle stands off the surface in its middle and
/// hardly at all beside a corner that is on it.
fn within_tolerance(
    field: &(dyn ScalarField + Sync),
    p0: Point3<f64>,
    p1: Point3<f64>,
    p2: Point3<f64>,
    tolerance_mm: f64,
    made: Made,
) -> bool {
    let longest = (p1 - p0).norm().max((p2 - p1).norm()).max((p0 - p2).norm());
    // One row per tolerance of edge, so neighbouring samples are about a tolerance apart.
    let wanted = (longest / tolerance_mm.max(1e-9)).ceil() as usize;
    if made == Made::ByFlip && too_long_to_flip(p0, p1, p2, tolerance_mm) {
        return false;
    }
    let rows = wanted.clamp(1, MOST_ROWS);
    // With one row the samples are the corners and there is nothing beside one.
    let beside = if made == Made::ByCollapse && rows > 1 {
        tolerance_mm * (rows - 1) as f64 / rows as f64
    } else {
        tolerance_mm
    };
    sampled(field, p0, p1, p2, rows, tolerance_mm, beside)
}

/// Whether the field is within `allowed` at every one of `rows` rows of samples across a
/// triangle, its corners among them, and within `beside` at the two next to its first corner.
fn sampled(
    field: &(dyn ScalarField + Sync),
    p0: Point3<f64>,
    p1: Point3<f64>,
    p2: Point3<f64>,
    rows: usize,
    allowed: f64,
    beside: f64,
) -> bool {
    for i in 0..=rows {
        for j in 0..=(rows - i) {
            let (u, v) = (i as f64 / rows as f64, j as f64 / rows as f64);
            let p = p0 + (p1 - p0) * u + (p2 - p0) * v;
            let allowed = if i + j == 1 { beside } else { allowed };
            if field.distance(p).abs() > allowed {
                return false;
            }
        }
    }
    true
}

/// The rows of samples a triangle is given when what is asked is whether it lies *exactly* on
/// the surface, which is what a collapse that moves nothing leaves.
///
/// Half of [`MOST_ROWS`], because it is a different question. Asked whether a triangle is within
/// a tolerance, a sample has to land near where the triangle is worst, and the rows stand as
/// close as a tolerance for that. Asked whether it has moved at all, any sample answers: a lean
/// shows over the whole of a triangle and a chord over the whole of an edge, and what either
/// leaves anywhere is a great deal more than the millionth of a tolerance "exactly" is held to.
/// The rows are there for what is narrow, and what is narrow on a flat face has vertices of its
/// own; see [`within_tolerance`]. A flat face is where nearly every collapse is one of these,
/// so this is most of what reducing a prismatic part costs.
const EXACT_ROWS: usize = 6;

/// Whether a plain flip refuses a triangle for its length: one more than [`MOST_ROWS`]
/// tolerances long cannot be sampled a tolerance apart.
fn too_long_to_flip(p0: Point3<f64>, p1: Point3<f64>, p2: Point3<f64>, tolerance_mm: f64) -> bool {
    let longest = (p1 - p0).norm().max((p2 - p1).norm()).max((p0 - p2).norm());
    (longest / tolerance_mm.max(1e-9)).ceil() as usize > MOST_ROWS
}

/// The most rows of samples a triangle is ever given. One up to this many tolerances long is
/// sampled about a tolerance apart; what becomes of a longer one is up to how it was [`Made`].
const MOST_ROWS: usize = 12;

/// How the triangle [`within_tolerance`] is asked about came to be, which is what there is to
/// look for in it.
// Each says what a triangle was made by, and "by" is the word that says it.
#[allow(clippy::enum_variant_names)]
#[derive(Clone, Copy, PartialEq)]
enum Made {
    /// By a flip, which moves no corner. A pair too long to sample a tolerance apart is refused
    /// outright, as every such triangle used to be.
    ByFlip,
    /// By a flip that turns a triangle facing into the part the right way out. Sampled whatever
    /// its length, as a collapse's are: a fold left in is a fault every reader of the mesh sees,
    /// and the pair that mends it lies across what the fold and its neighbour already covered,
    /// with no corner moved, so there is nothing new for the rows to miss.
    ByMend,
    /// By a collapse, which moved the first corner given. Sampled whatever its length, and held
    /// a row short of the tolerance beside that corner.
    ByCollapse,
}

/// The sharpest corner a collapse may leave a long triangle with while shape is being kept:
/// fifteen degrees, half of what the flips count as worth mending. Chosen from a table of what
/// each limit costs (`examples/kernel_audit.rs`, `reduce`): it leaves twice the triangles of no
/// limit on a part of flat faces, and past twenty degrees the count climbs steeply.
///
/// **Why the reduce pass holds a shape at all, with two passes after it that are for shape.**
/// Because neither can mend what it would make. The flips refuse a pair longer than
/// [`MOST_ROWS`] tolerances, and relaxation moves vertices and takes none away. Left to the
/// tolerance alone, a flat face thins until nothing is on it but the vertices its outline
/// needs, and the triangles between a fine outline -- the rim of a hole, the edge of a chamfer
/// -- and a far corner are needles a hundred times as long as they are wide. They lie exactly on
/// the surface. They are also what a wireframe of an unconsidered mesh looks like, and their
/// normals are the first thing to go wrong in a reader that works in single precision.
///
/// **Only a long triangle is held to it**, because only a long one is beyond the flips: one
/// within [`MOST_ROWS`] tolerances is judged as it always was, and mended afterwards as it
/// always was.
///
/// **And only against what the triangle was.** One that is long already and sharper than this
/// may stay as sharp, or the needles a mesher leaves along a crease would be a wall round
/// themselves. No collapse makes a long triangle sharper, and none makes a sharp one long: so
/// the long triangles a reduction leaves are no sharper than this, or than the sharpest long
/// one it was handed.
const NO_NEEDLE: f64 = 15.0 * std::f64::consts::PI / 180.0;

/// The sharpest corner a collapse may leave a long triangle with when shape is *not* being
/// kept: a thousandth of a radian, a triangle a thousand times as long as it is tall.
///
/// Even the fewest triangles the tolerance allows are meant to be triangles. Three vertices of
/// one straight crease are a triangle of no area that lies exactly on the surface, so the
/// tolerance has nothing to say against it; and a reader in single precision places a normal to
/// about its rounding over the triangle's sharpest angle, which at this limit is a few
/// thousandths of a degree and a hundred times thinner is a third of one.
const NO_SPLINTER: f64 = 1e-3;

/// Whether collapsing `a`-`b` would leave a long triangle with a corner sharper than `needle`
/// and sharper than it had. See [`NO_NEEDLE`].
#[allow(clippy::too_many_arguments)]
fn needles(
    mesh: &FieldMesh,
    live: &[[u32; 3]],
    moved_to: &[u32],
    ring: &[usize],
    dying: &[usize],
    a: u32,
    b: u32,
    target: Point3<f64>,
    tolerance_mm: f64,
    needle: f64,
) -> bool {
    let long = MOST_ROWS as f64 * tolerance_mm.max(1e-9);
    ring.iter().filter(|i| !dying.contains(i)).any(|&i| {
        let was = live[i].map(|v| mesh.positions[resolve(moved_to, v) as usize]);
        let now = live[i].map(|v| {
            let v = resolve(moved_to, v);
            if v == a || v == b { target } else { mesh.positions[v as usize] }
        });
        let longest = |c: &[Point3<f64>; 3]| {
            (c[1] - c[0]).norm().max((c[2] - c[1]).norm()).max((c[0] - c[2]).norm())
        };
        if now == was || longest(&now) <= long {
            return false;
        }
        let sharpest = smallest_angle(now[0], now[1], now[2]);
        sharpest < needle
            && (longest(&was) <= long || sharpest < smallest_angle(was[0], was[1], was[2]))
    })
}

/// Whether collapsing `a`-`b` keeps the mesh a surface.
///
/// The vertices shared by the two ends must be exactly the vertices opposite the triangles being
/// removed. Anything more is a shortcut across the surface, and collapsing along it pinches two
/// separate sheets together.
#[allow(clippy::too_many_arguments)]
fn link_condition(
    _mesh: &FieldMesh,
    live: &[[u32; 3]],
    moved_to: &[u32],
    fa: &[usize],
    fb: &[usize],
    a: u32,
    b: u32,
    dying: &[usize],
) -> bool {
    let ring_of = |faces: &[usize], v: u32| -> HashSet<u32> {
        let mut out = HashSet::new();
        for &i in faces {
            for &x in &live[i] {
                let x = resolve(moved_to, x);
                if x != v {
                    out.insert(x);
                }
            }
        }
        out
    };
    let mut shared = ring_of(fa, a);
    shared.retain(|x| ring_of(fb, b).contains(x));
    shared.remove(&a);
    shared.remove(&b);

    let mut opposite: HashSet<u32> = HashSet::new();
    for &i in dying {
        for &x in &live[i] {
            let x = resolve(moved_to, x);
            if x != a && x != b {
                opposite.insert(x);
            }
        }
    }
    shared == opposite
}

/// Whether any surviving triangle would turn over.
#[allow(clippy::too_many_arguments)]
fn flips(
    mesh: &FieldMesh,
    live: &[[u32; 3]],
    moved_to: &[u32],
    ring: &[usize],
    dying: &[usize],
    a: u32,
    b: u32,
    target: Point3<f64>,
) -> bool {
    for &i in ring {
        if dying.contains(&i) {
            continue;
        }
        let t = live[i];
        let at = |v: u32| {
            let v = resolve(moved_to, v);
            if v == a || v == b { target } else { mesh.positions[v as usize] }
        };
        let (p0, p1, p2) = (
            mesh.positions[resolve(moved_to, t[0]) as usize],
            mesh.positions[resolve(moved_to, t[1]) as usize],
            mesh.positions[resolve(moved_to, t[2]) as usize],
        );
        let was = (p1 - p0).cross(&(p2 - p0));
        let (q0, q1, q2) = (at(t[0]), at(t[1]), at(t[2]));
        // As it was: a collapse onto one of its own ends leaves that end's triangles alone, and
        // one of no area among them is not this collapse's doing.
        if (q0, q1, q2) == (p0, p1, p2) {
            continue;
        }
        let now = (q1 - q0).cross(&(q2 - q0));
        // Turned by more than a right angle, or collapsed to nothing. A small turn is the
        // ordinary consequence of moving a vertex and is what the error check has already
        // approved; a large one means the triangle has been pulled through its own plane.
        if now.norm() <= 0.0 || was.dot(&now) <= 0.0 {
            return true;
        }
    }
    false
}

/// Slides vertices along the surface until the triangles between them are better shaped.
///
/// # Why this and not more flipping
///
/// [`improve_shape`] swaps the diagonal of a quad whose four corners were fine and whose diagonal
/// was picked badly. Most dual-contouring slivers are not that: the quad itself is thin, because
/// a level change put its corners in a row, and no choice of diagonal helps. Measured, flipping
/// moved the mean smallest angle by a tenth of a degree. The corners have to move.
///
/// # Why it is allowed to move them
///
/// A vertex is not data — the mesher chose it, and any point on the surface would have served.
/// So a vertex may go anywhere on the surface, and the whole method is: propose the average of
/// its neighbours, keep only the part of that step which runs *along* the surface, and put it
/// back on the surface with a Newton step down the gradient. Repeat.
///
/// # What it must not do, and what stops it
///
/// **Round off the creases.** This is the failure that makes naive Laplacian smoothing useless
/// for CAD: sliding a vertex along a sharp edge is free by every measure this function has —
/// it stays on the surface, its triangles stay within tolerance — and the edge comes out ragged
/// or gone. A crease is where the incident face normals disagree, so a vertex whose normals
/// spread beyond [`CREASE_SPREAD`] is not moved at all. That is a deliberate over-refusal: it
/// also pins vertices merely *near* a crease, which is why the fringe of triangles along one
/// stays as the mesher left it.
///
/// **Turn a triangle over, or take one off the surface.** Every triangle touching a moved vertex
/// is checked afterwards and the move is undone if any fails. Unlike a collapse, the check is
/// the triangle's centre rather than a grid across it: a collapse makes triangles bigger and its
/// error grows in the middle of the new ones, while a relaxation leaves them the size they were
/// and moves them a fraction of that. The grid would cost a hundredfold for an answer that
/// cannot differ much.
///
/// Returns how many vertices ended up somewhere new.
pub fn relax(mesh: &mut FieldMesh, field: &(dyn ScalarField + Sync), tolerance_mm: f64) -> usize {
    relax_cancellable(mesh, field, tolerance_mm, &crate::Cancel::default())
        .expect("a token nobody holds is never set")
}

/// [`relax`], or `None` if `cancel` was set first — checked by every proposal, and between the
/// turns the moves are accepted in.
pub(crate) fn relax_cancellable(
    mesh: &mut FieldMesh,
    field: &(dyn ScalarField + Sync),
    tolerance_mm: f64,
    cancel: &crate::Cancel,
) -> Option<usize> {
    let _held = cancel.hold(mesh.positions.len() * RELAX_BYTES_PER_VERTEX)?;
    let around = Around::of(mesh, cancel)?;

    // Pinned once, from the mesh as it arrived. Recomputing it per pass would let a vertex that
    // relaxation had *made* smooth start moving on the second pass, which is how a crease erodes
    // one pass at a time rather than all at once.
    //
    // Each vertex is judged from its own triangles and nothing another vertex decides, so they
    // are judged side by side: on one thread this was a quarter of what relaxation cost once its
    // moves were accepted in turns (`examples/kernel_audit.rs`).
    let pinned: Vec<bool> = {
        let mesh: &FieldMesh = mesh;
        (0..mesh.positions.len())
            .into_par_iter()
            .map(|v| on_a_crease(mesh, around.touching(v)))
            .collect()
    };

    // **The order the moves are accepted in, cut into turns that can each be judged at once.**
    //
    // Moves are accepted one vertex after another in the order of their numbers, each judged
    // against its neighbours as they then stand. So a move's verdict depends on the neighbours
    // numbered below it, which have had theirs, and on nothing else that this pass changes: a
    // vertex touches only the triangles it is a corner of. Give every vertex a turn one later than
    // the latest of its lower neighbours, and two vertices in one turn are never neighbours, the
    // lower neighbours of each are all settled in earlier turns and the higher ones in later ones.
    // Judging a whole turn side by side and then making its moves is, move for move and bit for
    // bit, what judging the vertices singly in order was.
    //
    // It is the half of a pass that was on one thread. The proposals were already made on every
    // core, and what was left -- two dozen readings a vertex, a million vertices, five passes --
    // was most of the wait on a mesh of 1.9 million triangles (`examples/kernel_audit.rs`), whose
    // vertices settle in about a thousand turns of a thousand.
    //
    // A pinned vertex never moves, so nothing waits on it and it takes no turn.
    let mut turn_of: Vec<u32> = cancel.filled(mesh.positions.len(), 0)?;
    let mut turns = 0u32;
    for v in 0..mesh.positions.len() {
        if pinned[v] || around.neighbours(v).is_empty() {
            continue;
        }
        let after = around
            .neighbours(v)
            .iter()
            .filter(|&&u| (u as usize) < v && !pinned[u as usize])
            .map(|&u| turn_of[u as usize] + 1)
            .max()
            .unwrap_or(0);
        turn_of[v] = after;
        turns = turns.max(after + 1);
    }
    // The vertices of each turn, in the order of their numbers: a counting sort.
    let mut turn_starts: Vec<usize> = cancel.filled(turns as usize + 1, 0)?;
    for v in 0..mesh.positions.len() {
        if !(pinned[v] || around.neighbours(v).is_empty()) {
            turn_starts[turn_of[v] as usize + 1] += 1;
        }
    }
    for t in 0..turns as usize {
        turn_starts[t + 1] += turn_starts[t];
    }
    let mut in_turn: Vec<u32> = cancel.filled(turn_starts[turns as usize], 0)?;
    {
        let mut next = turn_starts.clone();
        for v in 0..mesh.positions.len() {
            if !(pinned[v] || around.neighbours(v).is_empty()) {
                in_turn[next[turn_of[v] as usize]] = v as u32;
                next[turn_of[v] as usize] += 1;
            }
        }
    }
    drop(turn_of);

    let mut moved = 0;
    for _ in 0..RELAX_PASSES {
        // **Proposed for every vertex at once, accepted in order.** Working out where a vertex
        // would like to go is twenty-odd field queries and reads nothing but positions, so it
        // parallelizes exactly; accepting has an order to keep, because two neighbours moving
        // against the same stale positions can both be individually fine and jointly fold the
        // triangle between them. The turns above are that order, cut where it can be: no two
        // vertices of one turn are neighbours.
        let want: Vec<Option<Point3<f64>>> = (0..mesh.positions.len())
            .into_par_iter()
            .map(|v| {
                if pinned[v] || around.neighbours(v).is_empty() || cancel.is_cancelled() {
                    return None;
                }
                proposed(mesh, field, v, around.neighbours(v))
            })
            .collect();

        if cancel.is_cancelled() {
            return None;
        }
        let mut this_pass = 0;
        for turn in turn_starts.windows(2) {
            if cancel.is_cancelled() {
                return None;
            }
            let turn = &in_turn[turn[0]..turn[1]];
            let accepted: Vec<bool> = {
                let mesh: &FieldMesh = mesh;
                let judge = |&v: &u32| {
                    let v = v as usize;
                    want[v].is_some_and(|to| {
                        move_is_good(mesh, field, v, to, around.touching(v), tolerance_mm)
                    })
                };
                // A short turn is judged where it stands: handing a few vertices out to other
                // cores costs more than judging them, and the verdicts are the same either way.
                if turn.len() < TURN_WORTH_SHARING {
                    turn.iter().map(judge).collect()
                } else {
                    turn.par_iter().map(judge).collect()
                }
            };
            for (&v, accepted) in turn.iter().zip(accepted) {
                if accepted && let Some(to) = want[v as usize] {
                    mesh.positions[v as usize] = to;
                    this_pass += 1;
                }
            }
        }
        if this_pass == 0 {
            break;
        }
        moved += this_pass;
    }
    Some(moved)
}

/// The fewest vertices in a turn that are worth judging on more than one core.
const TURN_WORTH_SHARING: usize = 16;

/// What is around each vertex of a mesh: the triangles it is a corner of, and the vertices it
/// shares an edge with.
///
/// **Two arrays, not a vector for every vertex.** Each vertex's triangles are a run in one array
/// and its neighbours a run in another, laid out by counting first -- the arrangement
/// `MeshField` uses for the same question, for the reason it gives there: a vector apiece is an
/// allocation apiece, two million of them on a mesh of a million vertices, made and dropped
/// around a structure that is read and thrown away.
///
/// The order within a run is the order a vector apiece was filled in: triangles as the mesh lists
/// them, neighbours as the triangles first name them. The neighbours' order is not a detail. A
/// proposal is their sum, and a sum of floats taken in another order is another number.
struct Around {
    /// Where vertex `v`'s triangles start in `touching`; one past the last vertex is the end.
    starts: Vec<usize>,
    touching: Vec<u32>,
    /// Neighbours, in runs twice as long as the triangles' -- each triangle names two -- of which
    /// the first `near_len[v]` are filled.
    near: Vec<u32>,
    near_len: Vec<u32>,
}

impl Around {
    fn of(mesh: &FieldMesh, cancel: &crate::Cancel) -> Option<Self> {
        let vertices = mesh.positions.len();
        let mut starts: Vec<usize> = cancel.filled(vertices + 1, 0)?;
        for tri in &mesh.triangles {
            for &v in tri {
                starts[v as usize + 1] += 1;
            }
        }
        for v in 0..vertices {
            starts[v + 1] += starts[v];
        }
        let mut touching: Vec<u32> = cancel.filled(mesh.triangles.len() * 3, 0)?;
        let mut near: Vec<u32> = cancel.filled(mesh.triangles.len() * 6, 0)?;
        let mut near_len: Vec<u32> = cancel.filled(vertices, 0)?;
        let mut filled: Vec<u32> = cancel.filled(vertices, 0)?;
        for (t, tri) in mesh.triangles.iter().enumerate() {
            for k in 0..3 {
                let v = tri[k] as usize;
                touching[starts[v] + filled[v] as usize] = t as u32;
                filled[v] += 1;
                let run = 2 * starts[v];
                for o in [tri[(k + 1) % 3], tri[(k + 2) % 3]] {
                    let have = near_len[v] as usize;
                    if !near[run..run + have].contains(&o) {
                        near[run + have] = o;
                        near_len[v] += 1;
                    }
                }
            }
        }
        Some(Self { starts, touching, near, near_len })
    }

    fn touching(&self, v: usize) -> &[u32] {
        &self.touching[self.starts[v]..self.starts[v + 1]]
    }

    fn neighbours(&self, v: usize) -> &[u32] {
        let run = 2 * self.starts[v];
        &self.near[run..run + self.near_len[v] as usize]
    }
}

/// Whether vertex `v` may move to `to`: every triangle it is a corner of still on the surface and
/// still facing the way it does now.
fn move_is_good(
    mesh: &FieldMesh,
    field: &(dyn ScalarField + Sync),
    v: usize,
    to: Point3<f64>,
    touching: &[u32],
    tolerance_mm: f64,
) -> bool {
    touching.iter().all(|&t| {
        let tri = mesh.triangles[t as usize];
        let stands = |i: usize| mesh.positions[tri[i] as usize];
        // Read before the move, because the question is whether this move turned the triangle
        // over -- not whether it agreed with the field to begin with. A triangle the mesher
        // wound inward is the flip pass's business, and relaxation silently righting some of
        // them would make each pass's effect depend on what the last one happened to fix.
        let was_facing = (stands(1) - stands(0)).cross(&(stands(2) - stands(0)));
        let moved = |i: usize| if tri[i] as usize == v { to } else { stands(i) };
        still_good([moved(0), moved(1), moved(2)], field, was_facing, tolerance_mm)
    })
}

/// How far incident face normals may spread before a vertex counts as sitting on a crease and is
/// left alone. Forty degrees: wide enough not to pin the ordinary curvature of a sphere sampled
/// at the export's own tolerance, narrow enough to catch a boolean's seam.
const CREASE_SPREAD: f64 = 40.0 * std::f64::consts::PI / 180.0;

/// Passes. Converges quickly — the step is damped, so the later passes move almost nothing, and
/// the loop stops on its own when a pass moves nothing at all.
const RELAX_PASSES: usize = 5;

/// How much of the way toward the neighbours' average a vertex goes in one pass. Damped, because
/// the full step overshoots on a curved surface and the Newton correction then has to drag it
/// back, which costs more field queries than taking a smaller step twice.
const RELAX_STEP: f64 = 0.5;

fn on_a_crease(mesh: &FieldMesh, touching: &[u32]) -> bool {
    let normals: Vec<_> = touching
        .iter()
        .filter_map(|&t| {
            let tri = mesh.triangles[t as usize];
            let p = |i: usize| mesh.positions[tri[i] as usize];
            (p(1) - p(0)).cross(&(p(2) - p(0))).try_normalize(1e-12)
        })
        .collect();
    // A vertex the mesher left with no usable normal at all is pinned too: nothing here can tell
    // whether moving it would be safe.
    if normals.len() != touching.len() {
        return true;
    }
    normals
        .iter()
        .any(|a| normals.iter().any(|b| a.dot(b).clamp(-1.0, 1.0).acos() > CREASE_SPREAD))
}

/// Where a vertex would like to go: toward its neighbours, along the surface, and back onto it.
fn proposed(
    mesh: &FieldMesh,
    field: &(dyn ScalarField + Sync),
    v: usize,
    neighbours: &[u32],
) -> Option<Point3<f64>> {
    let here = mesh.positions[v];
    let mut sum = Vector3::zeros();
    for &n in neighbours {
        sum += mesh.positions[n as usize].coords;
    }
    let toward = sum / neighbours.len() as f64 - here.coords;

    // The step's length sets the scale everything else is measured at — a fixed one reads as
    // noise on a fine mesh and cuts corners on a coarse one.
    let h = (toward.norm() * 0.5).clamp(1e-5, 1.0);
    let up = gradient(field, here, h).try_normalize(1e-12)?;

    // Only the part running along the surface. The part along the normal is the mesher's answer
    // to where the surface *is*, and this function has no better one.
    let along = toward - up * toward.dot(&up);
    let mut p = here + along * RELAX_STEP;

    // Back onto the surface. Two steps: the first does nearly all of it, the second catches the
    // curvature the first ignored.
    for _ in 0..2 {
        let d = field.distance(p);
        let g = gradient(field, p, h);
        let n2 = g.norm_squared();
        if n2 < 1e-18 {
            return None;
        }
        p -= g * (d / n2);
    }
    Some(p)
}

fn gradient(field: &(dyn ScalarField + Sync), p: Point3<f64>, h: f64) -> Vector3<f64> {
    let d = |o: Vector3<f64>| field.distance(p + o);
    Vector3::new(
        d(Vector3::new(h, 0.0, 0.0)) - d(Vector3::new(-h, 0.0, 0.0)),
        d(Vector3::new(0.0, h, 0.0)) - d(Vector3::new(0.0, -h, 0.0)),
        d(Vector3::new(0.0, 0.0, h)) - d(Vector3::new(0.0, 0.0, -h)),
    ) / (2.0 * h)
}

/// Whether a triangle is still on the surface and still facing the way it was, after one of its
/// corners moved.
///
/// Four field queries: the middle and the middle of each edge. The middle alone let a move pass
/// that bowed an edge off the surface -- a triangle's worst point is on an edge as often as at its
/// centre, and the export was measured several chords out where relaxation had been allowed to
/// stretch triangles across a curve. Asking [`faces_outward`] instead would be six, for a stricter question than
/// this pass is entitled to ask: a triangle the mesher wound inward was inward before the vertex
/// moved, and refusing the move over it would make relaxation's reach depend on defects it is not
/// the one fixing.
fn still_good(
    corners: [Point3<f64>; 3],
    field: &(dyn ScalarField + Sync),
    was_facing: Vector3<f64>,
    tolerance_mm: f64,
) -> bool {
    let p = |i: usize| corners[i];
    // A triangle that has collapsed to a line has no facing to check and no business surviving.
    let normal = (p(1) - p(0)).cross(&(p(2) - p(0)));
    if normal.norm() < 1e-18 || normal.dot(&was_facing) <= 0.0 {
        return false;
    }
    let centre = Point3::from((p(0).coords + p(1).coords + p(2).coords) / 3.0);
    let mid = |i: usize, j: usize| Point3::from((p(i).coords + p(j).coords) / 2.0);
    [centre, mid(0, 1), mid(1, 2), mid(2, 0)]
        .iter()
        .all(|q| field.distance(*q).abs() <= tolerance_mm)
}

/// Merges pairs of corners the mesher left in the same place, and drops the triangles that
/// become nothing.
///
/// # Why this is safe when dropping a zero-area triangle generally is not
///
/// It was tried once as "drop every triangle with no area" and it tore roughly two open edges per
/// triangle dropped. The reasoning offered for it — that a collapsed triangle's remaining edges
/// are the same edge traversed both ways, so they cancel and the surface stays closed — is true,
/// but only when two of its corners are in the *same place*. A **collinear** triangle has three
/// distinct corners in a line: its three edges are three different edges, and removing it leaves
/// a hole. On the measured document the two kinds ran 44 coincident against 104 collinear, so the
/// blanket rule was wrong about seventy per cent of what it was deleting.
///
/// This is the subset the argument actually covers. It only ever merges two corners *of one
/// triangle* that are already coincident, which is why it cannot join sheets that merely pass
/// near each other.
///
/// # What it is for
///
/// Backlog 27's fringe, the half neither collapsing nor relaxing can reach: a collapse cannot
/// shorten an edge that has no length, and relaxation cannot separate two vertices it is pulling
/// together. A quad straddling a wall that has thinned to nothing emits a triangle whose two
/// corners landed on top of each other; welding them is what makes it one triangle instead of a
/// degenerate pair.
///
/// Returns how many triangles were removed.
pub fn weld(mesh: &mut FieldMesh, tolerance_mm: f64) -> usize {
    // Union-find over vertices, but only ever joining two corners of one triangle.
    let mut parent: Vec<u32> = (0..mesh.positions.len() as u32).collect();
    fn root(parent: &mut [u32], mut v: u32) -> u32 {
        while parent[v as usize] != v {
            parent[v as usize] = parent[parent[v as usize] as usize];
            v = parent[v as usize];
        }
        v
    }

    for tri in &mesh.triangles {
        for k in 0..3 {
            let (a, b) = (tri[k], tri[(k + 1) % 3]);
            if a == b {
                continue;
            }
            let apart = (mesh.positions[a as usize] - mesh.positions[b as usize]).norm();
            if apart > tolerance_mm {
                continue;
            }
            let (ra, rb) = (root(&mut parent, a), root(&mut parent, b));
            if ra != rb {
                // Toward the lower index, so the result does not depend on triangle order.
                let (keep, gone) = (ra.min(rb), ra.max(rb));
                parent[gone as usize] = keep;
            }
        }
    }

    let before = mesh.triangles.len();
    let mut welded = Vec::with_capacity(before);
    for tri in &mesh.triangles {
        let t = [
            root(&mut parent, tri[0]),
            root(&mut parent, tri[1]),
            root(&mut parent, tri[2]),
        ];
        // A repeated corner is the degenerate pair collapsing into nothing. Its two remaining
        // edges are one edge traversed both ways, so the surface closes over its absence.
        if t[0] == t[1] || t[1] == t[2] || t[2] == t[0] {
            continue;
        }
        welded.push(t);
    }
    mesh.triangles = welded;

    // `positions` and `normals` are left as they are. A vertex nothing indexes costs eight bytes
    // in memory and nothing in the file — the STL writer reads through the triangles — and
    // compacting them would mean renumbering, which is a second chance to get an index wrong for
    // no gain.
    before - mesh.triangles.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh_field;

    struct Sphere {
        radius: f64,
    }
    impl ScalarField for Sphere {
        fn distance(&self, p: Point3<f64>) -> f64 {
            p.coords.norm() - self.radius
        }
        fn normal(&self, p: Point3<f64>) -> Option<nalgebra::Vector3<f64>> {
            p.coords.try_normalize(1e-12)
        }
    }

    fn edge_uses(mesh: &FieldMesh) -> HashMap<(u32, u32), usize> {
        let mut uses = HashMap::new();
        for t in &mesh.triangles {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                *uses.entry((a.min(b), a.max(b))).or_insert(0) += 1;
            }
        }
        uses
    }

    /// Simplifying removes triangles and keeps the surface where the tolerance says.
    ///
    /// **Checked over the triangles, not at their corners**, because that is the only check that
    /// means anything: three corners can sit exactly on a sphere while the triangle between them
    /// bulges away from it, which is how an earlier version of this claimed a 95% saving that
    /// was really a different shape.
    #[test]
    fn simplifying_a_sphere_removes_triangles_and_keeps_the_surface() {
        let field = Sphere { radius: 10.0 };
        let r = 14.0;
        let tolerance = 0.2;
        let mut mesh = mesh_field(
            &field,
            (Point3::new(-r, -r, -r), Point3::new(r, r, r)),
            48,
        );
        let before = mesh.triangles.len();
        let report = simplify(&mut mesh, &field, tolerance);

        assert_eq!(report.triangles_before, before);
        assert!(report.saved() > 0.1, "removed only {:.1}%", report.saved() * 100.0);

        // Sampled across each surviving triangle, at the points a flat triangle strays furthest.
        let mut worst = 0.0f64;
        for t in &mesh.triangles {
            let (a, b, c) = (
                mesh.positions[t[0] as usize],
                mesh.positions[t[1] as usize],
                mesh.positions[t[2] as usize],
            );
            for (u, v) in [
                (1.0 / 3.0, 1.0 / 3.0),
                (0.5, 0.5),
                (0.5, 0.0),
                (0.0, 0.5),
                (0.25, 0.25),
            ] {
                let p = a + (b - a) * u + (c - a) * v;
                worst = worst.max(field.distance(p).abs());
            }
        }
        assert!(
            worst <= tolerance + 1e-9,
            "a point on the mesh sits {worst:.4} mm off a {tolerance} mm tolerance"
        );
    }

    /// And it does not tear the mesh: no edge is left belonging to one triangle.
    #[test]
    fn simplifying_never_tears_the_surface() {
        let field = Sphere { radius: 10.0 };
        let r = 14.0;
        let mut mesh = mesh_field(
            &field,
            (Point3::new(-r, -r, -r), Point3::new(r, r, r)),
            40,
        );
        let torn_before = edge_uses(&mesh).values().filter(|n| **n == 1).count();
        assert_eq!(torn_before, 0, "the mesher should not have torn it either");

        simplify(&mut mesh, &field, 0.05);
        let torn = edge_uses(&mesh).values().filter(|n| **n == 1).count();
        assert_eq!(torn, 0, "{torn} edges belong to one triangle after simplifying");
    }

    /// A tolerance of nothing removes what costs nothing, and nothing else.
    ///
    /// **The test that found the error criterion was wrong.** Judging a collapse only by where
    /// the new *vertex* lands permitted removing 98.3% of a sphere at zero tolerance, because
    /// every vertex of a tetrahedron inscribed in a sphere sits exactly on that sphere. What
    /// moves is the surface between the vertices, so the check samples the triangles that would
    /// survive as well — after which the same case removes 3.8%.
    ///
    /// And that 3.8% is the point rather than a residue: at zero tolerance the only collapses
    /// left are the ones that move the surface nowhere at all, which is precisely the fringe of
    /// degenerate slivers a dual contour leaves along a crease. Removing those is what this
    /// pass is for.
    #[test]
    fn a_tolerance_of_nothing_removes_slivers_and_leaves_the_shape() {
        let field = Sphere { radius: 10.0 };
        let r = 14.0;
        let mut mesh = mesh_field(
            &field,
            (Point3::new(-r, -r, -r), Point3::new(r, r, r)),
            32,
        );
        let slivers = |m: &FieldMesh| {
            m.triangles
                .iter()
                .filter(|t| {
                    let (a, b, c) = (
                        m.positions[t[0] as usize],
                        m.positions[t[1] as usize],
                        m.positions[t[2] as usize],
                    );
                    (b - a).cross(&(c - a)).norm() * 0.5 < 1e-6
                })
                .count()
        };
        let off_sphere = |m: &FieldMesh| {
            m.positions
                .iter()
                .map(|p| (p.coords.norm() - 10.0).abs())
                .fold(0.0f64, f64::max)
        };
        let before = slivers(&mesh);
        // Dual contouring does not put its vertices exactly on the surface — the solved point
        // is near it, not on it — so the baseline is measured rather than assumed to be zero.
        // That is what this test is about: simplifying must not make it worse.
        let was_off = off_sphere(&mesh);
        let report = simplify(&mut mesh, &field, 0.0);

        assert!(
            report.saved() < 0.10,
            "a zero tolerance removed {:.1}%, which is more than the slivers",
            report.saved() * 100.0
        );
        assert!(
            slivers(&mesh) < before.max(1),
            "it should have removed slivers: {before} before, {} after",
            slivers(&mesh)
        );
        // And the shape is no further from the sphere than the mesher left it, which is what
        // a zero tolerance promises: nothing that moves the surface.
        let now_off = off_sphere(&mesh);
        assert!(
            now_off <= was_off + 1e-9,
            "worst deviation went from {was_off:.6} mm to {now_off:.6} mm at zero tolerance"
        );
    }

    /// A field written where it is used.
    struct Of<F>(F);
    impl<F: Fn(Point3<f64>) -> f64 + Send + Sync> ScalarField for Of<F> {
        fn distance(&self, p: Point3<f64>) -> f64 {
            (self.0)(p)
        }
    }

    /// The distance to a box of the given half sizes about `centre`, exact inside and out.
    fn to_box(p: Point3<f64>, centre: [f64; 3], half: [f64; 3]) -> f64 {
        let q = Vector3::new(
            (p.x - centre[0]).abs() - half[0],
            (p.y - centre[1]).abs() - half[1],
            (p.z - centre[2]).abs() - half[2],
        );
        q.map(|v| v.max(0.0)).norm() + q.max().min(0.0)
    }

    /// The plate the flat-face tests cut and build on: 30 by 20 by 6, about the origin.
    const PLATE: [f64; 3] = [15.0, 10.0, 3.0];
    /// The tolerance they reduce to. Twelve of it is 0.6 mm, which is about the size of the
    /// triangles the mesh starts with: nearly every triangle the pass leaves is a long one.
    const FLAT_TOLERANCE: f64 = 0.05;

    /// A plate, and the same plate with each of the things a flat face can hold: a hole through
    /// it, a groove across it and a boss standing on it. None lies on the grid's own lines.
    fn plates() -> Vec<(&'static str, Box<dyn ScalarField + Sync>)> {
        let plate = |p: Point3<f64>| to_box(p, [0.0; 3], PLATE);
        vec![
            ("a plate", Box::new(Of(plate))),
            (
                "a plate with a hole through it",
                Box::new(Of(move |p: Point3<f64>| {
                    let hole = ((p.x - 3.3).hypot(p.y + 1.7)) - 2.5;
                    plate(p).max(-hole)
                })),
            ),
            (
                "a plate with a groove across it",
                Box::new(Of(move |p: Point3<f64>| {
                    plate(p).max(-to_box(p, [0.0, 4.13, 3.0], [20.0, 0.6, 0.5]))
                })),
            ),
            (
                "a plate with a boss on it",
                Box::new(Of(move |p: Point3<f64>| {
                    // A capped cylinder standing on the top face, a little into it.
                    let across = (p.x + 6.21).hypot(p.y + 3.87) - 1.2;
                    let along = (p.z - 3.0).abs() - 0.6;
                    let boss = across.max(along).min(0.0)
                        + Vector3::new(across.max(0.0), along.max(0.0), 0.0).norm();
                    plate(p).min(boss)
                })),
            ),
        ]
    }

    /// One of [`plates`] as the export's own mesher leaves it, held to cells of half a
    /// millimetre: every triangle much the same size, so the mesh says nothing of where the face
    /// is flat and the pass has to ask. The adaptive mesher, because its creases are where the
    /// field's are; a cap on its cells, so no fine cell stands beside a coarse one.
    fn meshed(field: &(dyn ScalarField + Sync)) -> FieldMesh {
        let mut mesh = crate::mesh_field_adaptive(
            field,
            (Point3::new(-16.1, -11.1, -4.1), Point3::new(15.9, 10.9, 3.9)),
            &crate::MeshTolerance {
                chord_mm: FLAT_TOLERANCE,
                angle_deg: 15.0,
                max_edge_mm: 0.5,
                min_cell_mm: 0.25,
            },
        );
        weld(&mut mesh, 1e-7);
        mesh
    }

    /// The furthest any of `rows` rows of samples across any triangle stands from the field.
    fn worst_off(mesh: &FieldMesh, field: &(dyn ScalarField + Sync), rows: usize) -> f64 {
        mesh.triangles
            .par_iter()
            .map(|t| {
                let [a, b, c] = t.map(|v| mesh.positions[v as usize]);
                let mut worst = 0.0f64;
                for i in 0..=rows {
                    for j in 0..=(rows - i) {
                        let (u, v) = (i as f64 / rows as f64, j as f64 / rows as f64);
                        worst = worst.max(field.distance(a + (b - a) * u + (c - a) * v).abs());
                    }
                }
                worst
            })
            .reduce(|| 0.0, f64::max)
    }

    fn longest_edge(mesh: &FieldMesh, t: &[u32; 3]) -> f64 {
        let [a, b, c] = t.map(|v| mesh.positions[v as usize]);
        (b - a).norm().max((c - b).norm()).max((a - c).norm())
    }

    /// **A flat face in thousands of triangles comes out in a handful, and is still the face.**
    /// Every triangle of this plate is longer than twelve tolerances by the time two of them
    /// have merged, which is where the pass used to stop: it took nothing off a plate at all.
    #[test]
    fn a_flat_face_in_many_triangles_comes_out_in_few_and_still_lies_on_the_face() {
        let field = Of(|p: Point3<f64>| to_box(p, [0.0; 3], PLATE));
        let mut mesh = meshed(&field);
        let before = mesh.triangles.len();
        assert!(before > 10_000, "the plate should start as a fine mesh, not {before} triangles");

        let report = simplify(&mut mesh, &field, FLAT_TOLERANCE);
        assert!(
            report.triangles_after * 100 < before,
            "{before} triangles came out as {}, which is not a flat face reduced",
            report.triangles_after
        );
        let worst = worst_off(&mesh, &field, 60);
        assert!(worst <= 1e-9, "a triangle of a flat face stands {worst:e} mm off it");
    }

    /// **The edges of a box are where they were, to their whole length.** A crease is not a
    /// thing the pass knows of: it is held by the triangles either side of it leaning the moment
    /// a vertex leaves it. So the creases of the reduced mesh are found the way a reader would
    /// find them, by two triangles meeting at an angle, and measured: they lie on the box's
    /// twelve edges, they add up to those edges' length, and the eight corners are all there.
    #[test]
    fn a_crease_between_two_flat_faces_is_still_where_it_was() {
        let field = Of(|p: Point3<f64>| to_box(p, [0.0; 3], PLATE));
        for keep in [false, true] {
            let mut mesh = meshed(&field);
            if keep {
                simplify_keeping_shape(&mut mesh, &field, FLAT_TOLERANCE);
            } else {
                simplify(&mut mesh, &field, FLAT_TOLERANCE);
            }

            let mut sides: HashMap<(u32, u32), Vec<Vector3<f64>>> = HashMap::new();
            for t in &mesh.triangles {
                let [a, b, c] = t.map(|v| mesh.positions[v as usize]);
                let normal = (b - a).cross(&(c - a)).normalize();
                for k in 0..3 {
                    let (u, v) = (t[k], t[(k + 1) % 3]);
                    sides.entry((u.min(v), u.max(v))).or_default().push(normal);
                }
            }
            // How many of a point's three coordinates are on the box's own planes.
            let on_planes = |p: Point3<f64>| {
                (0..3).filter(|&k| (p[k].abs() - PLATE[k]).abs() < 1e-6).count()
            };
            let mut length = 0.0;
            for ((u, v), normals) in &sides {
                assert_eq!(normals.len(), 2, "an edge of a closed mesh has two triangles");
                if normals[0].dot(&normals[1]) > 0.5 {
                    continue;
                }
                let (p, q) = (mesh.positions[*u as usize], mesh.positions[*v as usize]);
                assert!(
                    on_planes(p) >= 2 && on_planes(q) >= 2,
                    "a crease runs from {p:?} to {q:?}, which is not along an edge of the box"
                );
                length += (q - p).norm();
            }
            let edges = 4.0 * 2.0 * (PLATE[0] + PLATE[1] + PLATE[2]);
            assert!(
                (length - edges).abs() < 1e-6,
                "the creases are {length} mm long and the box's edges are {edges}"
            );
            let corners = mesh.positions.iter().filter(|p| on_planes(**p) == 3).count();
            assert_eq!(corners, 8, "a box has eight corners");
        }
    }

    /// **What a flat face holds is still there when the face is reduced**, and the mesh is still
    /// a closed one facing outward. Held on a hole, a groove and a boss, kept in shape and not,
    /// and measured at five times the rows a collapse is judged by: a triangle laid across the
    /// groove, or a rim cut short, stands off the field by a good deal more than a tolerance.
    #[test]
    fn what_a_flat_face_holds_is_still_there_when_the_face_is_reduced() {
        for (name, field) in plates() {
            let field = field.as_ref();
            let start = meshed(field);
            // The mesher's own, as the control: nothing is asked of the pass that the mesh it
            // was handed did not manage.
            let was = worst_off(&start, field, 6);
            assert!(was <= FLAT_TOLERANCE, "{name}: meshed {was} mm off, before any reduction");
            for keep in [false, true] {
                let mut mesh = meshed(field);
                let report = if keep {
                    simplify_keeping_shape(&mut mesh, field, FLAT_TOLERANCE)
                } else {
                    simplify(&mut mesh, field, FLAT_TOLERANCE)
                };
                assert!(
                    report.triangles_after * 5 < report.triangles_before,
                    "{name}, shape kept {keep}: only {} of {} triangles went",
                    report.triangles_before - report.triangles_after,
                    report.triangles_before
                );
                let worst = worst_off(&mesh, field, 60);
                assert!(
                    worst <= FLAT_TOLERANCE * 1.02,
                    "{name}, shape kept {keep}: {worst} mm off a {FLAT_TOLERANCE} mm tolerance"
                );
                let torn = edge_uses(&mesh).values().filter(|n| **n != 2).count();
                assert_eq!(torn, 0, "{name}, shape kept {keep}: {torn} edges not shared by two");
                assert_eq!(
                    facing_outward(&mesh, field),
                    mesh.triangles.len(),
                    "{name}, shape kept {keep}: a triangle faces inward"
                );
            }
        }
    }

    /// **Keeping shape makes no long triangle sharper than the limit, and costs triangles.** The
    /// long triangles of a reduced mesh are no sharper than [`NO_NEEDLE`], or than the sharpest
    /// long one the mesher handed over; and without the limit the same body comes out in fewer
    /// triangles, some of them needles.
    #[test]
    fn keeping_shape_makes_no_long_triangle_sharper_than_the_limit() {
        let (_, field) = plates().swap_remove(1);
        let field = field.as_ref();
        let start = meshed(field);
        let long = MOST_ROWS as f64 * FLAT_TOLERANCE;
        let sharpest_long = |mesh: &FieldMesh| {
            mesh.triangles
                .iter()
                .filter(|t| longest_edge(mesh, t) > long)
                .map(|t| {
                    let [a, b, c] = t.map(|v| mesh.positions[v as usize]);
                    smallest_angle(a, b, c)
                })
                .fold(std::f64::consts::PI, f64::min)
        };

        let mut kept = meshed(field);
        let report = simplify_keeping_shape(&mut kept, field, FLAT_TOLERANCE);
        assert!(report.refused_for_shape > 0, "the limit should have had something to refuse");
        let floor = NO_NEEDLE.min(sharpest_long(&start));
        assert!(
            sharpest_long(&kept) >= floor,
            "a long triangle has a corner of {:.2} degrees, under {:.2}",
            sharpest_long(&kept).to_degrees(),
            floor.to_degrees()
        );

        let mut fewest = meshed(field);
        simplify(&mut fewest, field, FLAT_TOLERANCE);
        assert!(
            fewest.triangles.len() < kept.triangles.len(),
            "{} triangles as they fall, {} with their shape kept",
            fewest.triangles.len(),
            kept.triangles.len()
        );
        assert!(sharpest_long(&fewest) < NO_NEEDLE, "and those it saves are the needles");
        assert!(sharpest_long(&fewest) >= NO_SPLINTER, "though none is a splinter");
    }

    #[test]
    fn flipping_a_diagonal_keeps_every_triangle_facing_out() {
        // A sphere meshed coarsely has plenty of badly shaped pairs, so the pass has work to do.
        // **Adaptive, because that is where slivers come from.** A uniform grid meets a sphere
        // at much the same angle everywhere and produces triangles this pass rightly declines to
        // touch; it is the level changes that leave long thin ones.
        let field = Creased;
        let mut mesh = sliverish(&field);
        let outward_before = facing_outward(&mesh, &field);

        let made = improve_shape(&mut mesh, &field, FLIP_TOLERANCE);
        assert!(made > 0, "a level change leaves diagonals worth swapping");

        // The count that regressed six-fold when the flip inherited its winding from the old
        // pair's normals instead of asking the field.
        assert!(
            facing_outward(&mesh, &field) >= outward_before,
            "a flip may not leave fewer triangles facing out than it found"
        );
    }

    #[test]
    fn flipping_never_gives_an_edge_more_than_two_triangles() {
        let field = Creased;
        let mut mesh = sliverish(&field);
        let before = shared_by_more_than_two(&mesh);
        improve_shape(&mut mesh, &field, FLIP_TOLERANCE);
        // Two pairs in one pass creating the same new edge is what this asserts against; it took
        // the user's document from 58 such edges to 272 before the pass recorded what it made.
        assert_eq!(
            shared_by_more_than_two(&mesh),
            before,
            "a flip may not make an edge non-manifold"
        );
    }

    #[test]
    fn flipping_leaves_the_mesh_on_the_surface() {
        let field = Creased;
        let mut mesh = sliverish(&field);
        improve_shape(&mut mesh, &field, FLIP_TOLERANCE);
        // A flip moves no vertex, so the corners are exactly where the mesher put them — but the
        // triangle between them is new, and its middle is what the tolerance is about.
        for t in &mesh.triangles {
            let c = (mesh.positions[t[0] as usize].coords
                + mesh.positions[t[1] as usize].coords
                + mesh.positions[t[2] as usize].coords)
                / 3.0;
            assert!(field.distance(Point3::from(c)).abs() < 0.6);
        }
    }

    /// Proportionate to [`sliverish`]'s triangles, which run to 6 mm. At 0.1 mm — the figure the
    /// measured export uses on triangles a tenth the size — every flip here is correctly refused
    /// for cutting the crease corner, and the pass does nothing.
    const FLIP_TOLERANCE: f64 = 1.0;

    /// Two overlapping spheres. **The crease is the point**: a smooth sphere's slivers come from
    /// genuinely thin quads, where swapping the diagonal cannot help and the pass correctly makes
    /// no flips at all. It is where the surface turns a corner that the mesher lays down quads
    /// whose diagonal was picked badly.
    struct Creased;

    impl ScalarField for Creased {
        fn distance(&self, p: Point3<f64>) -> f64 {
            let a = (p.coords - Vector3::new(-4.0, 0.0, 0.0)).norm() - 8.0;
            let b = (p.coords - Vector3::new(4.0, 0.0, 0.0)).norm() - 8.0;
            a.min(b)
        }
    }

    /// A mesh with the level changes that produce slivers, which is what a flip is for.
    fn sliverish(field: &(dyn ScalarField + Sync)) -> FieldMesh {

        crate::mesh_field_adaptive(
            field,
            (Point3::new(-14.0, -14.0, -14.0), Point3::new(14.0, 14.0, 14.0)),
            &crate::MeshTolerance {
                chord_mm: 0.15,
                angle_deg: 20.0,
                max_edge_mm: 6.0,
                min_cell_mm: 0.5,
            },
        )
    }

    /// How many triangles wind the way the field says out is.
    fn facing_outward(mesh: &FieldMesh, field: &(dyn ScalarField + Sync)) -> usize {
        mesh.triangles
            .iter()
            .filter(|t| {
                let p = |i: usize| mesh.positions[t[i] as usize];
                faces_outward(field, p(0), p(1), p(2))
            })
            .count()
    }

    fn shared_by_more_than_two(mesh: &FieldMesh) -> usize {
        let mut count: HashMap<(u32, u32), usize> = HashMap::new();
        for t in &mesh.triangles {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                *count.entry((a.min(b), a.max(b))).or_default() += 1;
            }
        }
        count.values().filter(|&&n| n > 2).count()
    }

    #[test]
    fn relaxing_makes_the_triangles_better_shaped() {
        let field = Creased;
        let mut mesh = sliverish(&field);
        let before = mean_smallest_angle(&mesh);

        let moved = relax(&mut mesh, &field, FLIP_TOLERANCE);
        assert!(moved > 0, "a dual contour has vertices worth sliding");

        // The measurement this pass exists for. On the user's document it went 38.7 to 47.9
        // degrees, where flipping alone had moved it by a tenth of one.
        let after = mean_smallest_angle(&mesh);
        assert!(
            after > before + 2.0,
            "mean smallest angle went {before:.1} to {after:.1} deg"
        );
    }

    #[test]
    fn relaxing_leaves_every_vertex_on_the_surface() {
        let field = Creased;
        let mut mesh = sliverish(&field);
        relax(&mut mesh, &field, FLIP_TOLERANCE);
        // Unlike a flip, this *moves* vertices, so the corners are no longer where the mesher put
        // them and being back on the surface is a claim rather than a given. The Newton step is
        // what makes it true; without it a tangential slide across a curved surface lands off it
        // by the sagitta of the step.
        for &p in &mesh.positions {
            assert!(
                field.distance(p).abs() < FLIP_TOLERANCE,
                "a vertex ended up {:.3} mm off the surface",
                field.distance(p)
            );
        }
    }

    #[test]
    fn relaxing_does_not_slide_a_vertex_along_a_crease() {
        let field = Creased;
        let mut mesh = sliverish(&field);
        let before = mesh.positions.clone();

        // Which vertices sit on the crease, decided the same way the pass decides it.
        let mut touching: Vec<Vec<u32>> = vec![Vec::new(); mesh.positions.len()];
        for (t, tri) in mesh.triangles.iter().enumerate() {
            for k in 0..3 {
                touching[tri[k] as usize].push(t as u32);
            }
        }
        let creased: Vec<usize> = (0..mesh.positions.len())
            .filter(|&v| on_a_crease(&mesh, &touching[v]))
            .collect();
        assert!(
            !creased.is_empty(),
            "two overlapping spheres meet at a crease; the test needs one to guard"
        );

        relax(&mut mesh, &field, FLIP_TOLERANCE);

        // **The failure that makes plain Laplacian smoothing useless for CAD.** Sliding a vertex
        // along a sharp edge is free by every other measure here — it stays on the surface, and
        // its triangles stay within tolerance — and the edge comes out ragged. Nothing but this
        // pin prevents it, so the pin is what gets asserted.
        for v in creased {
            assert_eq!(
                mesh.positions[v], before[v],
                "a vertex on the crease moved"
            );
        }
    }

    fn mean_smallest_angle(mesh: &FieldMesh) -> f64 {
        let total: f64 = mesh
            .triangles
            .iter()
            .map(|t| {
                let p = |i: usize| mesh.positions[t[i] as usize];
                smallest_angle(p(0), p(1), p(2)).to_degrees()
            })
            .sum();
        total / mesh.triangles.len() as f64
    }

    #[test]
    fn welding_removes_a_pair_of_coincident_corners_and_leaves_a_collinear_one() {
        // **The distinction the blanket "drop zero-area triangles" rule got wrong.** Both of
        // these have no area. Only the first one's remaining edges cancel.
        let mut mesh = FieldMesh {
            positions: vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.0, 0.0, 0.0),
                Point3::new(1.0, 0.0, 0.0), // on top of the one before it
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.0, 0.0, 0.0),
                Point3::new(2.0, 0.0, 0.0), // three distinct corners, in a line
            ],
            normals: vec![Vector3::z(); 6],
            triangles: vec![[0, 1, 2], [3, 4, 5]],
        };

        let dropped = weld(&mut mesh, 1e-9);

        assert_eq!(dropped, 1);
        assert_eq!(
            mesh.triangles,
            vec![[3, 4, 5]],
            "the collinear triangle has three different edges; removing it would leave a hole"
        );
    }

    #[test]
    fn welding_leaves_the_surface_as_closed_as_it_found_it() {
        let field = Creased;
        let mut mesh = sliverish(&field);
        let before = open_edges(&mesh);

        weld(&mut mesh, 1e-9);

        // The measurement that reverted the first attempt at this: dropping degenerate triangles
        // wholesale cost about two open edges each.
        assert_eq!(open_edges(&mesh), before, "welding opened the surface");
    }

    /// Edges used by exactly one triangle — a hole's boundary.
    fn open_edges(mesh: &FieldMesh) -> usize {
        let mut count: HashMap<(u32, u32), usize> = HashMap::new();
        for t in &mesh.triangles {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                *count.entry((a.min(b), a.max(b))).or_default() += 1;
            }
        }
        count.values().filter(|&&n| n == 1).count()
    }

    /// A plate with a hole drilled into it, the hole's point a 118-degree cone, laid where one of
    /// a reference part's four drillings is and meshed in that part's own box at Normal, so the
    /// mesher's cells fall on the point as they did there (backlog item 149).
    struct DrilledPlate;
    impl ScalarField for DrilledPlate {
        fn distance(&self, p: Point3<f64>) -> f64 {
            let apex = Point3::new(142.875, 98.425, 3.1723);
            let plate = {
                let (lo, hi) = (Point3::new(130.0, 85.0, -5.0), Point3::new(155.0, 110.0, 12.7));
                let q = (p - nalgebra::center(&lo, &hi)).abs() - (hi - lo) * 0.5;
                q.sup(&Vector3::zeros()).norm() + q.max().min(0.0)
            };
            let q = p - apex;
            let r = q.x.hypot(q.y);
            let bore = (r - 3.175).max((2.1723 - p.z).max(p.z - 14.7));
            let half = 19.1854f64.atan2(14.7 - apex.z);
            let (s, c) = (half.sin(), half.cos());
            let cone = if r * s + q.z * c < 0.0 { r.hypot(q.z) } else { r * c - q.z * s };
            plate.max(-bore.max(cone))
        }
    }

    /// **A drill's point narrower than the mesher's floor is meshed with nothing facing in, and
    /// its vertices on the surface** (backlog item 149). Under the point several cells keep their
    /// vertices on the one face they share and the triangles between lie flat in it, overlapping:
    /// the flips mend none of them, which is the control, and the mend leaves none. And no vertex
    /// stands more than about a chord off, where the steps onto the surface used to be clamped
    /// once at the end and left one 0.31 mm, three and a half chords, inside the material.
    #[test]
    fn a_drills_point_narrower_than_the_floor_is_meshed_with_nothing_facing_in() {
        let tolerance = fieldform_scene::MeshDetail::Normal.tolerance(330.0);
        let bounds = (Point3::new(-165.0, -120.0, -130.0), Point3::new(165.0, 120.0, 20.0));
        let mut mesh = crate::tessellate(&DrilledPlate, bounds, &tolerance, false, false, &crate::Cancel::new(), &crate::Progress::new())
            .expect("not cancelled")
            .mesh;
        let worst = mesh.positions.iter().map(|p| DrilledPlate.distance(*p).abs()).fold(0.0, f64::max);
        assert!(worst < 1.5 * tolerance.chord_mm, "a vertex {worst} mm off");

        let facing_in = |mesh: &FieldMesh| mesh.triangles.len() - facing_outward(mesh, &DrilledPlate);
        relax(&mut mesh, &DrilledPlate, tolerance.chord_mm);
        while flip_pass(&mut mesh, &DrilledPlate, tolerance.chord_mm) > 0 {}
        let flipped = facing_in(&mesh);
        assert!(flipped > 0, "the control: the flips alone leave the point's folds");
        let mut no_mend = HashSet::new();
        while mend_pass(&mut mesh, &DrilledPlate, tolerance.chord_mm, &mut no_mend) > 0 {}
        assert_eq!(facing_in(&mesh), 0, "{flipped} facing in before the mend");
        assert_eq!(shared_by_more_than_two(&mesh), 0);
    }
}

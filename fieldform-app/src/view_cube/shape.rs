// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026 49form
//! The view cube's geometry: its twenty-six regions as outlines in space, how they land on the
//! screen, and which one a point of the screen is over.
//!
//! Nothing here paints. The painter and the hit test read the same outlines, which is what
//! keeps "the region that lights up" and "the region a click means" one thing: they are the same
//! polygon, projected the same way, and a region that can be seen can be hit.

use super::*;

/// How much of each edge and corner is cut away, as a fraction of the cube's half-extent.
///
/// The cube is a *chamfered* cube: its twelve edges are cut into flat strips and its eight
/// corners into small triangles, so that all twenty-six regions are shapes of their own rather
/// than the outer bands of a face. A corner is then one triangle you can see and aim at, not three
/// slivers on three faces, and hovering it lights the whole of it.
///
/// This is the one number that decides how big the edge and corner targets read against the
/// faces. At 0.34 a face-on face keeps two thirds of the cube's width for itself, an edge is a
/// strip a sixth of the cube wide, and a corner seen corner-on is a triangle about a third of a
/// face across. Raising it makes edges and corners easier to hit and faces harder.
pub(crate) const BEVEL: f32 = 0.34;

/// Where the cube's picture ends, as a half-extent in cube units.
///
/// The chamfered cube's furthest points are its twenty-four vertices, each at
/// `sqrt(1 + 2 (1 - BEVEL)^2)` from the centre -- 1.40 for this bevel, however it is turned --
/// so this leaves a little room round them.
pub(crate) const ORTHO_HALF: f32 = 1.5;

/// A region whose normal is within this of edge-on to the viewer is not drawn or hit.
///
/// A small positive number rather than nought: at exactly edge-on a region projects to a line,
/// and it is the sliver just short of that which makes a stroke's join misbehave. Not drawing a
/// region slightly before it goes edge-on is invisible, and it costs a click on a sliver a
/// thousandth of the cube wide nothing.
pub(crate) const EDGE_ON: f32 = 0.05;

/// What kind of region this is: how many of its three signs are not nought.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub(crate) enum RegionKind {
    Face,
    Edge,
    Corner,
}

impl CubeRegion {
    pub(crate) fn kind(self) -> RegionKind {
        match self.sign.iter().filter(|c| **c != 0).count() {
            1 => RegionKind::Face,
            2 => RegionKind::Edge,
            _ => RegionKind::Corner,
        }
    }

    /// What the region is called: `Front`, `Top · Front`, `Top · Front · Left`. Vertical first,
    /// then front to back, then left to right, which is the order a person says it in.
    pub(crate) fn name(self) -> String {
        let words = [
            (2, ["Bottom", "", "Top"]),
            (0, ["Front", "", "Back"]),
            (1, ["Right", "", "Left"]),
        ];
        let named: Vec<&str> = words
            .iter()
            .filter_map(|(axis, names)| match self.sign[*axis] {
                0 => None,
                s => Some(names[(s + 1) as usize]),
            })
            .collect();
        named.join(" · ")
    }
}

/// Every one of the twenty-six regions: a sign in each of three places, never all nought.
pub(crate) fn view_cube_regions() -> [CubeRegion; 26] {
    let mut all = [CubeRegion { sign: [0; 3] }; 26];
    let mut n = 0;
    for x in -1i8..=1 {
        for y in -1i8..=1 {
            for z in -1i8..=1 {
                if x == 0 && y == 0 && z == 0 {
                    continue;
                }
                all[n] = CubeRegion { sign: [x, y, z] };
                n += 1;
            }
        }
    }
    all
}

/// A region's outline in cube space, where the cube's half-extent is one.
///
/// Every vertex of the chamfered cube has one coordinate at plus or minus one and the other two
/// at plus or minus `1 - BEVEL`: twenty-four of them. A face is the four whose outer axis is its
/// own, an edge is the four on the two faces it joins that lie along it, and a corner is the three,
/// one on each face, round its point. All of them are flat, so each region is one polygon with one
/// normal -- the normal of its sign, which is also where the camera goes when it is clicked.
pub(crate) fn region_outline(region: CubeRegion) -> Vec<Vector3<f32>> {
    let inner = 1.0 - BEVEL;
    let s = region.sign.map(f32::from);
    // A vertex: `outer` is the axis at the cube's surface, and every other axis is cut in.
    let vertex = |outer: usize, signs: [f32; 3]| {
        let mut p = Vector3::zeros();
        for k in 0..3 {
            p[k] = signs[k] * if k == outer { 1.0 } else { inner };
        }
        p
    };
    let on: Vec<usize> = (0..3).filter(|&k| region.sign[k] != 0).collect();
    match on.len() {
        1 => {
            let a = on[0];
            let (u, v) = ((a + 1) % 3, (a + 2) % 3);
            [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
                .into_iter()
                .map(|(du, dv)| {
                    let mut signs = [0.0; 3];
                    signs[a] = s[a];
                    signs[u] = du;
                    signs[v] = dv;
                    vertex(a, signs)
                })
                .collect()
        }
        2 => {
            let (i, j) = (on[0], on[1]);
            let m = 3 - i - j;
            [(i, -1.0), (j, -1.0), (j, 1.0), (i, 1.0)]
                .into_iter()
                .map(|(outer, along)| {
                    let mut signs = [0.0; 3];
                    signs[i] = s[i];
                    signs[j] = s[j];
                    signs[m] = along;
                    vertex(outer, signs)
                })
                .collect()
        }
        _ => (0..3).map(|outer| vertex(outer, s)).collect(),
    }
}

/// Which way a face's label reads, as two world directions: along its lines, and up its letters.
///
/// The ups are the ones the face's own click gives the camera (`CubeRegion::up`), so a label
/// stands upright in the view you get by clicking it -- Front reads upright from the front, Top
/// with its letters running away from you. Handed so that, seen from outside the face, the labels
/// are not mirrored: along, up and out are right-handed, as the screen's right, up and toward-you
/// are.
pub(crate) fn face_text_axes(face: CubeRegion) -> (Vector3<f32>, Vector3<f32>) {
    let up = face.up();
    (up.cross(&face.direction()), up)
}

/// The cube as the camera sees it, projected to a square of the screen.
///
/// Orthographic, whatever the viewport's own projection is: the cube is an orientation indicator,
/// not a model, and perspective on something this small only reads as distortion. It is the main
/// camera's rotation and nothing else -- the cube does not move or zoom, it turns.
#[derive(Copy, Clone)]
pub(crate) struct CubeView {
    /// Cube-space unit vectors along the screen's right, along its up, and toward the viewer.
    pub(crate) right: Vector3<f32>,
    pub(crate) up: Vector3<f32>,
    pub(crate) toward: Vector3<f32>,
    centre: egui::Pos2,
    /// Screen points to one cube unit.
    pub(crate) scale: f32,
}

impl CubeView {
    pub(crate) fn new(camera: &OrbitCamera, rect: egui::Rect) -> Self {
        let toward = (camera.eye - camera.target).try_normalize(1e-9).unwrap_or_else(Vector3::z);
        Self::looking(toward, camera.up, rect)
    }

    /// The view from `toward`, with `up` as near to screen-up as it can be made.
    pub(crate) fn looking(toward: Vector3<f32>, up: Vector3<f32>, rect: egui::Rect) -> Self {
        // The camera's own basis: `look_at`'s, so the cube turns with the picture and not
        // against it.
        let right = up
            .cross(&toward)
            .try_normalize(1e-6)
            .or_else(|| Vector3::y().cross(&toward).try_normalize(1e-6))
            .unwrap_or_else(Vector3::x);
        let true_up = toward.cross(&right);
        Self {
            right,
            up: true_up,
            toward,
            centre: rect.center(),
            scale: rect.width().min(rect.height()) / (2.0 * ORTHO_HALF),
        }
    }

    /// Where a point of the cube lands on the screen.
    pub(crate) fn project(&self, p: Vector3<f32>) -> egui::Pos2 {
        egui::pos2(
            self.centre.x + p.dot(&self.right) * self.scale,
            self.centre.y - p.dot(&self.up) * self.scale,
        )
    }

    /// How squarely a region faces the viewer: one head-on, nought edge-on, negative turned away.
    pub(crate) fn facing(&self, region: CubeRegion) -> f32 {
        region.direction().dot(&self.toward)
    }

    /// A direction in cube space, as it is in the screen's own axes: right, up, toward.
    pub(crate) fn in_view(&self, v: Vector3<f32>) -> Vector3<f32> {
        Vector3::new(v.dot(&self.right), v.dot(&self.up), v.dot(&self.toward))
    }

    /// The plane of a face, as a frame on the screen: where its middle lands, and where one cube
    /// unit along each of its two label directions goes.
    pub(crate) fn face_frame(&self, face: CubeRegion) -> FaceFrame {
        let (along, up) = face_text_axes(face);
        let origin_p = face.direction();
        let origin = self.project(origin_p);
        FaceFrame {
            origin,
            along: self.project(origin_p + along) - origin,
            up: self.project(origin_p + up) - origin,
        }
    }
}

/// A face as a frame on the screen: a point in its plane, with `(along, up)` coordinates in cube
/// units mapped to screen points by two vectors. Orthographic, so the map is affine, and a label
/// laid out flat can be carried onto the face by moving its corners.
#[derive(Copy, Clone, Debug)]
pub(crate) struct FaceFrame {
    pub(crate) origin: egui::Pos2,
    pub(crate) along: egui::Vec2,
    pub(crate) up: egui::Vec2,
}

impl FaceFrame {
    pub(crate) fn map(&self, along: f32, up: f32) -> egui::Pos2 {
        self.origin + self.along * along + self.up * up
    }
}

/// One region of the cube that can be seen, ready to paint and to hit.
pub(crate) struct ScreenRegion {
    pub(crate) region: CubeRegion,
    /// The outline on the screen, in order round it.
    pub(crate) polygon: Vec<egui::Pos2>,
    /// The cube-space vertices, in the same order, which say which edges two regions share.
    pub(crate) corners: Vec<Vector3<f32>>,
    pub(crate) facing: f32,
}

/// Every region turned toward the viewer, on the screen.
///
/// A convex solid under an orthographic projection shows each front-facing polygon whole and
/// none of them over another, so there is no order to paint in and no region hides a click meant
/// for another: the pieces tile the cube's silhouette exactly, and a point of it is over one.
pub(crate) fn screen_regions(view: &CubeView) -> Vec<ScreenRegion> {
    view_cube_regions()
        .into_iter()
        .filter_map(|region| {
            let facing = view.facing(region);
            if facing <= EDGE_ON {
                return None;
            }
            let corners = region_outline(region);
            let polygon = corners.iter().map(|c| view.project(*c)).collect();
            Some(ScreenRegion { region, polygon, corners, facing })
        })
        .collect()
}

/// The region a point of the screen is over, if it is over the cube.
pub(crate) fn region_at(regions: &[ScreenRegion], at: egui::Pos2) -> Option<CubeRegion> {
    regions
        .iter()
        .find(|r| point_in_convex_polygon(at, &r.polygon))
        .map(|r| r.region)
}

/// The cube's outline as closed loops of screen points: the edges of a visible region that no other
/// visible region shares, which is where the cube meets the background, chained end to end.
///
/// A loop and not a set of segments because a stroked segment has a feathered cap a pixel long, and
/// at each corner of the outline the two caps stick out past it as a small mark; a closed path has
/// no ends. A convex solid has one loop, but a region left out for being near edge-on can leave
/// the chain open, and what there is is returned rather than lost.
pub(crate) fn silhouette_loops(regions: &[ScreenRegion]) -> Vec<Vec<egui::Pos2>> {
    // Corners are told apart by cube-space position, quantised: the same vertex is built by
    // each region that has it, and need not come out of the arithmetic bit for bit.
    type Key = [i32; 3];
    let key = |p: &Vector3<f32>| -> Key {
        [(p.x * 1000.0).round() as i32, (p.y * 1000.0).round() as i32, (p.z * 1000.0).round() as i32]
    };
    // Each edge once, with how many visible regions have it: (end, end, their screen points, count).
    let mut seen: Vec<(Key, Key, [egui::Pos2; 2], u32)> = Vec::new();
    for r in regions {
        for i in 0..r.corners.len() {
            let j = (i + 1) % r.corners.len();
            let (a, b) = (key(&r.corners[i]), key(&r.corners[j]));
            match seen.iter_mut().find(|e| (e.0 == a && e.1 == b) || (e.0 == b && e.1 == a)) {
                Some(e) => e.3 += 1,
                None => seen.push((a, b, [r.polygon[i], r.polygon[j]], 1)),
            }
        }
    }
    let edges: Vec<(Key, Key, [egui::Pos2; 2])> =
        seen.into_iter().filter(|e| e.3 == 1).map(|e| (e.0, e.1, e.2)).collect();

    let mut used = vec![false; edges.len()];
    let mut loops = Vec::new();
    for start in 0..edges.len() {
        if used[start] {
            continue;
        }
        used[start] = true;
        let head = edges[start].0;
        let mut tail = edges[start].1;
        let mut points = vec![edges[start].2[0], edges[start].2[1]];
        while tail != head {
            let Some(next) = (0..edges.len()).find(|&i| !used[i] && (edges[i].0 == tail || edges[i].1 == tail)) else {
                break;
            };
            used[next] = true;
            if edges[next].0 == tail {
                points.push(edges[next].2[1]);
                tail = edges[next].1;
            } else {
                points.push(edges[next].2[0]);
                tail = edges[next].0;
            }
        }
        if tail == head {
            // The last point is the first, come round again.
            points.pop();
        }
        loops.push(points);
    }
    loops
}

/// Whether a point is inside a convex polygon, on either side of its edges as long as it is the
/// same side of every one. A point exactly on an edge counts as inside.
pub(crate) fn point_in_convex_polygon(p: egui::Pos2, poly: &[egui::Pos2]) -> bool {
    let mut sign = 0.0_f32;
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        let edge = b - a;
        let to_p = p - a;
        let cross = edge.x * to_p.y - edge.y * to_p.x;
        if cross.abs() > 1e-6 {
            if sign == 0.0 {
                sign = cross.signum();
            } else if cross.signum() != sign {
                return false;
            }
        }
    }
    true
}

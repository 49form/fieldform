// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026 49form
//! The view cube's geometry: a cube with a curvature-continuous fillet all round, its twenty-six
//! regions as parts of that one surface, and which of them a point of the screen is over.
//!
//! Nothing here paints. The painter and the hit test read the same surface, which is what keeps
//! "the region that lights up" and "the region a click means" one thing.

use super::*;

/// How far the fillet reaches from each neighbouring face, as a fraction of the cube's
/// half-extent. The edges are the G2 blend of the faces either side: a 3-norm of how far past the
/// flat a point is, which leaves each face with no step in curvature.
///
/// This is the one number that decides how big the edge and corner targets read against the
/// faces. Raising it makes edges and corners easier to hit and faces harder.
pub(crate) const REACH: f32 = 0.42;

/// Half the width of a face's flat.
pub(crate) const FLAT: f32 = 1.0 - REACH;

/// Where the cube's picture ends, as a half-extent in cube units: its corners, the furthest points,
/// are 1.51 from the centre, and this leaves a little room round them.
pub(crate) const ORTHO_HALF: f32 = 1.55;

/// The angle the cube is seen through. Long: enough for a flat face to mirror a span of the room
/// rather than one direction of it, too little to distort something this small.
pub(crate) const FOV_DEG: f32 = 25.0;

/// How far the eye stands from the cube's middle, in cube units: where the picture's half-height
/// at the middle is [`ORTHO_HALF`].
pub(crate) fn eye_distance() -> f32 {
    ORTHO_HALF / (FOV_DEG.to_radians() * 0.5).tan()
}

/// Cells across a face's flat and across half a fillet. Fine enough that the reflected horizon is
/// a line and not a staircase at the size the cube is drawn.
const FLAT_CELLS: usize = 18;
const FILLET_CELLS: usize = 7;

/// What kind of region this is: how many of its three signs are not nought.
#[cfg(test)]
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub(crate) enum RegionKind {
    Face,
    Edge,
    Corner,
}

impl CubeRegion {
    #[cfg(test)]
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
#[cfg(test)]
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

fn norm3(v: Vector3<f32>) -> f32 {
    (v.x.abs().powi(3) + v.y.abs().powi(3) + v.z.abs().powi(3)).cbrt()
}

/// The cube as a field: how far past the flats a point is, less the fillet's reach. Negative
/// inside, and never more than the distance to the surface, so a ray may step by it.
pub(crate) fn cube_field(p: Vector3<f32>) -> f32 {
    norm3(p.map(|c| (c.abs() - FLAT).max(0.0))) - REACH
}

/// The point of the surface, and its normal, that a point of the sharp cube maps to.
pub(crate) fn surface_point(on_cube: Vector3<f32>) -> (Vector3<f32>, Vector3<f32>) {
    let core = on_cube.map(|c| c.clamp(-FLAT, FLAT));
    let past = on_cube - core;
    let length = norm3(past);
    let point = core + past * (REACH / length);
    let normal = past.map(|d| d * d.abs()).normalize();
    (point, normal)
}

/// The region a point of the surface belongs to: the signs of the coordinates that are past the
/// flat. One of them is a face, two an edge, three a corner.
pub(crate) fn region_of(p: Vector3<f32>) -> CubeRegion {
    let side = |c: f32| {
        if c > FLAT + 1e-4 {
            1
        } else if c < -FLAT - 1e-4 {
            -1
        } else {
            0
        }
    };
    CubeRegion { sign: [side(p.x), side(p.y), side(p.z)] }
}

/// The middle of a region, on the surface.
#[cfg(test)]
pub(crate) fn anchor(region: CubeRegion) -> Vector3<f32> {
    let s = Vector3::new(region.sign[0] as f32, region.sign[1] as f32, region.sign[2] as f32);
    s * FLAT + s * (REACH / norm3(s))
}

/// A rectangle of the surface belonging to one region, as a grid of points.
pub(crate) struct Patch {
    pub(crate) region: CubeRegion,
    /// Points across a row, and the points and normals row by row.
    pub(crate) across: usize,
    pub(crate) points: Vec<Vector3<f32>>,
    pub(crate) normals: Vec<Vector3<f32>>,
}

/// The whole surface: each face of the sharp cube cut into nine cells -- the flat, four half
/// edges and four thirds of a corner -- and each cell carried onto the filleted one. Neighbouring
/// cells share their boundary points' positions, so there is no seam; they do not share the
/// points, so a region can be lit on its own to a sharp boundary.
pub(crate) fn cube_patches() -> &'static [Patch] {
    static PATCHES: std::sync::OnceLock<Vec<Patch>> = std::sync::OnceLock::new();
    PATCHES.get_or_init(|| {
        let spans = [(-1.0, -FLAT, FILLET_CELLS), (-FLAT, FLAT, FLAT_CELLS), (FLAT, 1.0, FILLET_CELLS)];
        let mut patches = Vec::with_capacity(54);
        for axis in 0..3 {
            let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
            for sign in [-1i8, 1] {
                for (iu, &(u0, u1, nu)) in spans.iter().enumerate() {
                    for (iv, &(v0, v1, nv)) in spans.iter().enumerate() {
                        let mut region = [0i8; 3];
                        region[axis] = sign;
                        region[u] = iu as i8 - 1;
                        region[v] = iv as i8 - 1;
                        let (mut points, mut normals) = (Vec::new(), Vec::new());
                        for j in 0..=nv {
                            for i in 0..=nu {
                                let mut on_cube = Vector3::zeros();
                                on_cube[axis] = f32::from(sign);
                                on_cube[u] = u0 + (u1 - u0) * i as f32 / nu as f32;
                                on_cube[v] = v0 + (v1 - v0) * j as f32 / nv as f32;
                                let (p, n) = surface_point(on_cube);
                                points.push(p);
                                normals.push(n);
                            }
                        }
                        patches.push(Patch { region: CubeRegion { sign: region }, across: nu + 1, points, normals });
                    }
                }
            }
        }
        patches
    })
}

/// The line between two regions that meet: its points on the surface, in order, with their
/// normals.
pub(crate) struct Border {
    pub(crate) regions: [CubeRegion; 2],
    pub(crate) points: Vec<Vector3<f32>>,
    pub(crate) normals: Vec<Vector3<f32>>,
}

/// Every line where one region meets another, which together are the outline of each of the
/// twenty-six.
pub(crate) fn region_borders() -> &'static [Border] {
    static BORDERS: std::sync::OnceLock<Vec<Border>> = std::sync::OnceLock::new();
    BORDERS.get_or_init(|| {
        let key = |p: Vector3<f32>| [p.x, p.y, p.z].map(|c| (c * 1000.0).round() as i32);
        // Every segment of a patch's edge is a neighbour's too: it is a border where the two are
        // of different regions.
        let mut seen: std::collections::HashMap<[[i32; 3]; 2], CubeRegion> = Default::default();
        type End = ([i32; 3], Vector3<f32>, Vector3<f32>);
        let mut pairs: Vec<([CubeRegion; 2], Vec<[End; 2]>)> = Vec::new();
        for patch in cube_patches() {
            let (across, down) = (patch.across, patch.points.len() / patch.across);
            let top = (0..across - 1).map(|i| (i, i + 1));
            let bottom = (0..across - 1).map(|i| (i + across * (down - 1), i + 1 + across * (down - 1)));
            let left = (0..down - 1).map(|j| (j * across, (j + 1) * across));
            let right = (0..down - 1).map(|j| (j * across + across - 1, (j + 1) * across + across - 1));
            for (a, b) in top.chain(bottom).chain(left).chain(right) {
                let end = |i: usize| (key(patch.points[i]), patch.points[i], patch.normals[i]);
                let segment = [end(a), end(b)];
                let mut ends = [segment[0].0, segment[1].0];
                ends.sort();
                let other = *seen.entry(ends).or_insert(patch.region);
                if other == patch.region {
                    continue;
                }
                let between = [other, patch.region];
                match pairs.iter_mut().find(|p| p.0 == between || p.0 == [between[1], between[0]]) {
                    Some(pair) => pair.1.push(segment),
                    None => pairs.push((between, vec![segment])),
                }
            }
        }
        // Each pair's segments, strung end to end into the one line they make.
        pairs
            .into_iter()
            .map(|(regions, mut segments)| {
                let meets = |k: [i32; 3], all: &[[End; 2]]| all.iter().filter(|s| s[0].0 == k || s[1].0 == k).count();
                let start = segments
                    .iter()
                    .flat_map(|s| *s)
                    .find(|e| meets(e.0, &segments) == 1)
                    .unwrap_or(segments[0][0]);
                let mut line = vec![start];
                while let Some(next) = segments.iter().position(|s| {
                    let last = line[line.len() - 1].0;
                    s[0].0 == last || s[1].0 == last
                }) {
                    let [a, b] = segments.swap_remove(next);
                    line.push(if a.0 == line[line.len() - 1].0 { b } else { a });
                }
                Border { regions, points: line.iter().map(|e| e.1).collect(), normals: line.iter().map(|e| e.2).collect() }
            })
            .collect()
    })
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
/// Through its own long lens, whatever the viewport's projection is: the cube is an orientation
/// indicator, not a model. It is the main camera's rotation and nothing else -- the cube does not
/// move or zoom, it turns.
#[derive(Copy, Clone, Debug)]
pub(crate) struct CubeView {
    /// Cube-space unit vectors along the screen's right, along its up, and toward the viewer.
    pub(crate) right: Vector3<f32>,
    pub(crate) up: Vector3<f32>,
    pub(crate) toward: Vector3<f32>,
    centre: egui::Pos2,
    /// Screen points to one cube unit, across the cube's middle.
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

    /// Where the cube's middle lands.
    pub(crate) fn middle(&self) -> egui::Pos2 {
        self.centre
    }

    /// Where a point of the cube lands on the screen.
    pub(crate) fn project(&self, p: Vector3<f32>) -> egui::Pos2 {
        let eye = eye_distance();
        let scale = self.scale * eye / (eye - p.dot(&self.toward));
        egui::pos2(self.centre.x + p.dot(&self.right) * scale, self.centre.y - p.dot(&self.up) * scale)
    }

    /// Whether the surface at `point`, facing `normal`, is turned to the eye.
    pub(crate) fn sees(&self, point: Vector3<f32>, normal: Vector3<f32>) -> bool {
        normal.dot(&(self.toward * eye_distance() - point)) > 0.0
    }

    /// How squarely a region faces the viewer: one head-on, nought edge-on, negative turned away.
    pub(crate) fn facing(&self, region: CubeRegion) -> f32 {
        let middle = region.direction();
        middle.dot(&(self.toward * eye_distance() - middle).normalize())
    }

    /// The plane of a face, as a frame on the screen: where its middle lands, and where one cube
    /// unit along each of its two label directions goes.
    pub(crate) fn face_frame(&self, face: CubeRegion) -> FaceFrame {
        let (along, up) = face_text_axes(face);
        FaceFrame { view: *self, at: face.direction(), axes: (along, up), shift: egui::Vec2::ZERO }
    }
}

/// A face as a frame on the screen: its plane, with `(along, up)` coordinates in cube units
/// carried to screen points through the lens, so that a label laid out flat lies on the face once
/// its corners are moved.
#[derive(Copy, Clone, Debug)]
pub(crate) struct FaceFrame {
    pub(crate) view: CubeView,
    pub(crate) at: Vector3<f32>,
    pub(crate) axes: (Vector3<f32>, Vector3<f32>),
    /// Moved on the screen by this much after: a shadow's offset.
    pub(crate) shift: egui::Vec2,
}

impl FaceFrame {
    pub(crate) fn map(&self, along: f32, up: f32) -> egui::Pos2 {
        self.view.project(self.at + self.axes.0 * along + self.axes.1 * up) + self.shift
    }
}

/// The region a point of the screen is over, if it is over the cube: a ray walked into the field
/// from the viewer's side.
pub(crate) fn region_at(view: &CubeView, at: egui::Pos2) -> Option<CubeRegion> {
    let across = (at - view.centre) / view.scale;
    let eye = view.toward * eye_distance();
    let ray = (view.right * across.x - view.up * across.y - eye).normalize();
    // Begun just short of the cube.
    let mut along = eye_distance() - 2.0;
    for _ in 0..128 {
        let p = eye + ray * along;
        let step = cube_field(p);
        if step < 1e-3 {
            return Some(region_of(p));
        }
        along += step;
        if along > eye_distance() + 2.0 {
            break;
        }
    }
    None
}

/// How nearly edge-on a point of the surface must be to be offered to the outline: the sine of
/// the angle between its tangent plane and the line to the eye. A point of the outline is one
/// where that line grazes the surface, and the grid's point nearest such a place is within a cell
/// of it: a fillet's cell turns the normal 13 degrees at most, whose sine is 0.23.
const RIM: f32 = 0.35;

/// Where the cube ends on the screen: the hull of its points, which for a convex solid is its
/// outline. One closed loop, going round.
///
/// **Of the points near the rim, which are the only ones the hull can keep.** A point squarely
/// toward the eye or squarely away has neighbours all round it on the screen and is no corner of
/// the hull; sorting all 6,500 of them took 17 ms of every frame in a build that does not
/// optimise this crate, for the fifth of them that could matter.
/// `the_outline_of_the_rim_is_the_outline_of_every_point` holds this to the hull of them all.
pub(crate) fn silhouette(view: &CubeView) -> Vec<egui::Pos2> {
    let eye = view.toward * eye_distance();
    let points = cube_patches().iter().flat_map(|patch| {
        patch.points.iter().zip(&patch.normals).filter_map(|(p, n)| {
            let to_eye = eye - *p;
            let edge_on = n.dot(&to_eye).abs() <= RIM * to_eye.norm();
            edge_on.then(|| view.project(*p))
        })
    });
    hull(points.collect())
}

/// The convex hull of points of the screen, as one closed loop going round.
fn hull(mut points: Vec<egui::Pos2>) -> Vec<egui::Pos2> {
    points.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
    let turn = |o: egui::Pos2, a: egui::Pos2, b: egui::Pos2| (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
    let mut hull: Vec<egui::Pos2> = Vec::new();
    for _ in 0..2 {
        let start = hull.len();
        for &p in &points {
            while hull.len() >= start + 2 && turn(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 1e-3 {
                hull.pop();
            }
            hull.push(p);
        }
        hull.pop();
        points.reverse();
    }
    hull
}

/// The hull of every point of the surface: what [`silhouette`] is held to.
#[cfg(test)]
pub(crate) fn silhouette_of_every_point(view: &CubeView) -> Vec<egui::Pos2> {
    hull(cube_patches().iter().flat_map(|patch| patch.points.iter().map(|p| view.project(*p))).collect())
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

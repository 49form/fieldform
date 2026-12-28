// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026 49form
//! The view cube: the orientation gizmo in the viewport's corner, and the snap a click on it starts.
//!
//! It is a read-out of the camera that is also a control. A click on any of its twenty-six
//! regions -- six faces, twelve edges, eight corners -- swings the camera to look from there, and a
//! drag that begins on it turns the camera exactly as a drag in the viewport does. The geometry is
//! `shape.rs`, the look is `paint.rs`, and this file is where it meets the viewport's input.

use super::*;

mod paint;
mod shape;
mod solid;

pub(crate) use paint::*;
pub(crate) use shape::*;
pub(crate) use solid::*;

// ---------------------------------------------------------------------------
// ViewCube: orientation gizmo, upper-right of the viewport.
// ---------------------------------------------------------------------------

/// The square the cube is drawn in. The cube fills about two thirds of it face-on, and the
/// rest is room for it to turn in: its corners reach further than its faces do.
const VIEWCUBE_SIZE: f32 = 110.0;
const VIEWCUBE_MARGIN: f32 = 12.0;
/// The gap between the buttons under and beside the cube, and the width of one under it.
const VIEWCUBE_BUTTON_GAP: f32 = 6.0;
const VIEWCUBE_ROW_BUTTON: f32 = 26.0;

/// Below this the viewport has no room to spare and the cube hides rather than sitting on top
/// of geometry there is already too little of.
pub(crate) const VIEWCUBE_MIN_VIEWPORT: f32 = 240.0;

/// How long a click-to-snap takes.
pub(crate) const SNAP_SECONDS: f32 = 0.25;

/// How long a region takes to warm to the pointer and cool again, so the highlight arrives rather
/// than switches. Short: it is feedback, and a slow one reads as lag.
const HOVER_FADE_SECONDS: f32 = 0.09;

/// One of the twenty-six regions of the cube: six faces, twelve edges, eight corners.
///
/// A sign vector with each component in `{-1, 0, +1}` and not all zero — which is exactly
/// twenty-six values, and splits into the three kinds by how many components are non-zero.
/// The same vector is both *where you clicked* and *where the camera goes*, and that is the
/// point of representing it this way: hit-testing and camera targeting cannot drift apart
/// because there is only one vocabulary between them.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub(crate) struct CubeRegion {
    pub(crate) sign: [i8; 3],
}

impl CubeRegion {
    /// The direction from the target toward the eye — the view direction reversed, since a
    /// camera looking at the front face stands in front of it.
    pub(crate) fn direction(self) -> Vector3<f32> {
        Vector3::new(self.sign[0] as f32, self.sign[1] as f32, self.sign[2] as f32).normalize()
    }

    /// Which way is up once the camera is there, before the camera has its say.
    ///
    /// World up, except where the view direction *is* world up: straight down and straight up
    /// leave the usual choice degenerate, its cross product with the view direction being
    /// zero. Those two take a fixed axis here, and `OrbitCamera::up_keeping_roll` then
    /// replaces it with the axis nearest the roll the camera already has -- snapped to an
    /// axis, which is what a *raw* derivation lacked when repeated Top/Bottom clicks slowly
    /// rotated the view. The fixed axis is what remains when the camera has no roll to keep.
    pub(crate) fn up(self) -> Vector3<f32> {
        if self.sign[0] == 0 && self.sign[1] == 0 {
            Vector3::y()
        } else {
            Vector3::z()
        }
    }

    /// The face label, for the six regions that are faces.
    pub(crate) fn label(self) -> Option<&'static str> {
        match self.sign {
            [-1, 0, 0] => Some("FRONT"),
            [1, 0, 0] => Some("BACK"),
            [0, 1, 0] => Some("LEFT"),
            [0, -1, 0] => Some("RIGHT"),
            [0, 0, 1] => Some("TOP"),
            [0, 0, -1] => Some("BOTTOM"),
            _ => None,
        }
    }
}

/// The six face normals, as regions.
pub(crate) fn view_cube_faces() -> [CubeRegion; 6] {
    [
        CubeRegion { sign: [-1, 0, 0] },
        CubeRegion { sign: [1, 0, 0] },
        CubeRegion { sign: [0, 1, 0] },
        CubeRegion { sign: [0, -1, 0] },
        CubeRegion { sign: [0, 0, 1] },
        CubeRegion { sign: [0, 0, -1] },
    ]
}

pub(crate) fn view_cube_rect(viewport: egui::Rect) -> egui::Rect {
    let max = egui::pos2(
        viewport.max.x - VIEWCUBE_MARGIN,
        viewport.min.y + VIEWCUBE_MARGIN + VIEWCUBE_SIZE,
    );
    let min = egui::pos2(max.x - VIEWCUBE_SIZE, viewport.min.y + VIEWCUBE_MARGIN);
    egui::Rect::from_min_max(min, max)
}

/// Where the Home button sits: just left of the cube, at the top of a column of three whose
/// middle one is level with the cube's middle.
pub(crate) fn view_cube_home_rect(cube: egui::Rect) -> egui::Rect {
    let size = 18.0;
    egui::Rect::from_min_size(
        egui::pos2(cube.min.x - size - 4.0, cube.center().y - size * 1.5 - VIEWCUBE_BUTTON_GAP),
        egui::vec2(size, size),
    )
}

/// Where the projection toggle sits: under the cube, the middle of a row of three, the display
/// mode to its left and the grid to its right.
pub(crate) fn view_cube_projection_rect(cube: egui::Rect) -> egui::Rect {
    let size = egui::vec2(VIEWCUBE_ROW_BUTTON, 18.0);
    egui::Rect::from_min_size(egui::pos2(cube.center().x - size.x * 0.5, cube.max.y + 6.0), size)
}

/// Where the display mode's button sits: under the cube, left of the projection toggle.
pub(crate) fn view_cube_mode_rect(cube: egui::Rect) -> egui::Rect {
    let projection = view_cube_projection_rect(cube);
    projection.translate(egui::vec2(-(projection.width() + VIEWCUBE_BUTTON_GAP), 0.0))
}

/// What the display mode's button says.
fn mode_letters(mode: ViewMode) -> &'static str {
    match mode {
        ViewMode::Polygon => "C",
        ViewMode::Field => "F",
        ViewMode::Overlay => "FC",
    }
}

/// Where the grid toggle sits: under the cube, to the right of the projection toggle.
///
/// Beside the projection toggle because the two are answered together: the grid shows only in
/// an orthographic view, so the switch that makes it appear is the one next to it.
pub(crate) fn view_cube_grid_rect(cube: egui::Rect) -> egui::Rect {
    let projection = view_cube_projection_rect(cube);
    egui::Rect::from_min_size(
        egui::pos2(projection.max.x + VIEWCUBE_BUTTON_GAP, projection.min.y),
        projection.size(),
    )
}

/// Where the two quarter-turn arrows sit: under Home, in the column left of the cube, the
/// anticlockwise one above the clockwise one.
///
/// **For orienting a sketch the way it reads** (the owner, 2026-10-31): a view square to a plane
/// is right about the plane's normal and arbitrary about its roll, and a quarter turn either way
/// is the whole of what is ever wanted of the roll.
pub(crate) fn view_cube_roll_rects(cube: egui::Rect) -> (egui::Rect, egui::Rect) {
    let home = view_cube_home_rect(cube);
    let size = home.size();
    let step = size.y + VIEWCUBE_BUTTON_GAP;
    let at = |row: f32| egui::Rect::from_min_size(egui::pos2(home.min.x, home.min.y + step * row), size);
    (at(1.0), at(2.0))
}

/// The cube and everything that hangs off it, as one rectangle.
///
/// What the viewport asks first, to know whether a press could be the cube's at all: the
/// buttons under and beside the cube lie outside the cube's square.
pub(crate) fn view_cube_controls_rect(viewport: egui::Rect) -> egui::Rect {
    let cube = view_cube_rect(viewport);
    let (anticlockwise, clockwise) = view_cube_roll_rects(cube);
    cube.union(view_cube_home_rect(cube))
        .union(view_cube_projection_rect(cube))
        .union(view_cube_grid_rect(cube))
        .union(view_cube_mode_rect(cube))
        .union(anticlockwise)
        .union(clockwise)
}

/// What a press landed on, as far as the cube is concerned.
///
/// **Asked at the press and kept for the whole gesture.** By the time egui calls a press a drag
/// the pointer has moved off whatever it began on, and a question about where it *is* answers
/// for a pointer that has crossed the cube's corner on its way somewhere else -- which is how a
/// tumble begun in the open used to stall for as long as it was over the cube.
#[derive(Copy, Clone, PartialEq, Eq, Debug, Default)]
pub(crate) enum CubeCover {
    /// Not the cube's: the viewport's own press, or the cube is hidden.
    #[default]
    Nothing,
    /// A region of the cube itself. Its click snaps the view; its drag is the viewport's tumble,
    /// turned about what the camera is looking at.
    Body(CubeRegion),
    /// One of the buttons round the cube, which have their own say and nothing else does.
    Button,
}

/// What a press at `at` lands on. The cube is only its own outline: the corners of its square
/// that no region covers are the viewport's, and a press there picks what is behind it.
pub(crate) fn view_cube_cover(camera: &OrbitCamera, viewport: egui::Rect, at: egui::Pos2) -> CubeCover {
    if viewport.width() < VIEWCUBE_MIN_VIEWPORT
        || viewport.height() < VIEWCUBE_MIN_VIEWPORT
        || !view_cube_controls_rect(viewport).contains(at)
    {
        return CubeCover::Nothing;
    }
    let cube = view_cube_rect(viewport);
    let (anticlockwise, clockwise) = view_cube_roll_rects(cube);
    if [
        view_cube_home_rect(cube),
        view_cube_projection_rect(cube),
        view_cube_grid_rect(cube),
        view_cube_mode_rect(cube),
        anticlockwise,
        clockwise,
    ]
    .iter()
    .any(|r| r.contains(at))
    {
        return CubeCover::Button;
    }
    let view = CubeView::new(camera, cube);
    region_at(&view, at).map_or(CubeCover::Nothing, CubeCover::Body)
}

/// A curled arrow for a quarter turn: three quarters of a circle with a head at its end, going
/// the way the view will turn. Painted rather than lettered, since the proportional face has no
/// arrows and a glyph it cannot draw is an empty box.
fn paint_roll_arrow(painter: &egui::Painter, rect: egui::Rect, clockwise: bool, ink: egui::Color32) {
    let centre = rect.center();
    let r = rect.width() * 0.28;
    let stroke = egui::Stroke::new(1.3_f32, ink);
    // From the bottom round to the left side: open on the lower right, where the head is.
    let (start, sweep) = (std::f32::consts::FRAC_PI_2, 1.5 * std::f32::consts::PI);
    let sign = if clockwise { -1.0 } else { 1.0 };
    let points: Vec<egui::Pos2> = (0..=24)
        .map(|i| {
            let a = start + sign * sweep * (i as f32 / 24.0);
            egui::pos2(centre.x + r * a.cos(), centre.y + r * a.sin())
        })
        .collect();
    painter.add(egui::Shape::line(points.clone(), stroke));
    // The head: at the arc's end, pointing the way the arc was going.
    let end = points[24];
    let before = points[22];
    let along = (end - before).normalized();
    let across = egui::vec2(-along.y, along.x);
    let head = 3.6;
    painter.add(egui::Shape::convex_polygon(
        vec![end + along * head, end - along * head * 0.3 + across * head * 0.8, end - along * head * 0.3 - across * head * 0.8],
        ink,
        egui::Stroke::NONE,
    ));
}

/// Draws the ViewCube and its buttons, and acts on the buttons. Passively tracks the main
/// camera's orientation every frame.
///
/// **The cube body is not a widget of its own.** A press on it belongs to the viewport, and
/// `press` -- what the viewport found it landed on, when it went down -- says so: its click
/// arrives here as the viewport's click, and its drag is the viewport's tumble, the same code
/// with the same sensitivity. Two widgets claiming one drag was what froze the cube: each
/// believed it owned the camera's gesture and the viewport ended the cube's on its next frame.
///
/// Returns the region clicked this frame, if one was, and sets `cycle` if the display mode's
/// button was, which is the caller's to act on.
///
/// The widget only has the camera, and clicking a *face* now means more than orienting: it sets
/// the plane new curves are drawn on. Rather than hand it the whole application, it says what
/// was clicked and the caller decides what that means — which also keeps "what a face click
/// does" in one place instead of two.
pub(crate) fn show_view_cube(
    ui: &egui::Ui,
    camera: &mut OrbitCamera,
    viewport: egui::Rect,
    grid: &mut bool,
    on: &egui::Response,
    press: CubeCover,
    mode: ViewMode,
    cycle: &mut bool,
    picture: Option<egui::TextureId>,
) -> Option<CubeRegion> {
    if viewport.width() < VIEWCUBE_MIN_VIEWPORT || viewport.height() < VIEWCUBE_MIN_VIEWPORT {
        return None;
    }
    let rect = view_cube_rect(viewport);
    let home = view_cube_home_rect(rect);
    let projection_rect = view_cube_projection_rect(rect);
    let grid_rect = view_cube_grid_rect(rect);
    let mode_rect = view_cube_mode_rect(rect);
    let (anticlockwise_rect, clockwise_rect) = view_cube_roll_rects(rect);
    let mode_response = ui
        .interact(mode_rect, ui.id().with("view_cube_mode"), egui::Sense::click())
        .on_hover_text(format!(
            "Showing {} — click or press Tab for {}",
            mode.menu_label(),
            mode.next().menu_label(),
        ));
    let home_response = ui
        .interact(home, ui.id().with("view_cube_home"), egui::Sense::click())
        .on_hover_text("Home: the isometric view, framed on the scene");
    let anticlockwise_response = ui
        .interact(anticlockwise_rect, ui.id().with("view_cube_roll_acw"), egui::Sense::click())
        .on_hover_text("Turn the view a quarter turn anticlockwise");
    let clockwise_response = ui
        .interact(clockwise_rect, ui.id().with("view_cube_roll_cw"), egui::Sense::click())
        .on_hover_text("Turn the view a quarter turn clockwise");
    let projection_response = ui
        .interact(
            projection_rect,
            ui.id().with("view_cube_projection"),
            egui::Sense::click(),
        )
        .on_hover_text(format!(
            "{} — click for {}",
            camera.projection.label(),
            camera.projection.toggled().label().to_lowercase(),
        ));
    let grid_response = ui
        .interact(grid_rect, ui.id().with("view_cube_grid"), egui::Sense::click())
        .on_hover_text(match (*grid, camera.projection) {
            (false, _) => "Grid hidden — click to show it",
            (true, Projection::Orthographic) => {
                "Grid on the drawing plane — click to hide. Shift snaps to it"
            }
            (true, Projection::Perspective) => "Floor grid — click to hide",
        });

    // Clipped generously enough to take in the buttons, which sit outside the cube's own square.
    let painter = ui.painter().with_clip_rect(
        rect.union(home)
            .union(projection_rect)
            .union(grid_rect)
            .union(mode_rect)
            .union(anticlockwise_rect)
            .union(clockwise_rect)
            .expand(4.0),
    );

    let view = CubeView::new(camera, rect);

    // Turning the cube is the viewport's tumble, begun on it: nothing is hovered while it runs,
    // so the region under the hand does not flicker as the cube turns beneath it.
    let turning = matches!(press, CubeCover::Body(_)) && on.dragged_by(egui::PointerButton::Primary);
    let hovered = if turning {
        None
    } else {
        on.hover_pos().and_then(|pos| region_at(&view, pos))
    };
    if turning {
        ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
    } else if let Some(region) = hovered {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
        on.clone().on_hover_text(region.name());
    }

    let fade_id = ui.id().with("view_cube_warmth");
    paint_cube(&painter, &view, picture, |region| {
        ui.ctx().animate_value_with_time(
            fade_id.with(region.sign),
            if hovered == Some(region) { 1.0 } else { 0.0 },
            HOVER_FADE_SECONDS,
        )
    });

    let look = crate::theme::chrome::of(ui.visuals().dark_mode);

    // Home: a house, drawn rather than typed, so it does not depend on the font having the
    // glyph.
    paint_chip(&painter, home, home_response.hovered(), look);
    let house = if home_response.hovered() {
        look.hot
    } else {
        look.chip_ink.gamma_multiply(0.82)
    };
    let c = home.center();
    let s = home.width() * 0.26;
    painter.add(egui::Shape::convex_polygon(
        vec![
            egui::pos2(c.x, c.y - s * 1.45),
            egui::pos2(c.x + s * 1.3, c.y - s * 0.1),
            egui::pos2(c.x - s * 1.3, c.y - s * 0.1),
        ],
        house,
        egui::Stroke::NONE,
    ));
    painter.rect_filled(
        egui::Rect::from_min_max(
            egui::pos2(c.x - s * 0.75, c.y - s * 0.1),
            egui::pos2(c.x + s * 0.75, c.y + s * 1.15),
        ),
        0.0,
        house,
    );

    // The projection toggle, under the cube. Its icon is the thing it switches to, drawn
    // rather than lettered: converging lines for perspective, parallel ones for orthographic.
    paint_chip(&painter, projection_rect, projection_response.hovered(), look);
    let is_ortho = camera.projection == Projection::Orthographic;
    let ink = if projection_response.hovered() {
        look.hot
    } else {
        look.chip_ink.gamma_multiply(0.82)
    };
    let p = projection_rect;
    let stroke = egui::Stroke::new(1.3_f32, ink);
    let (left, right) = (p.min.x + 7.0, p.max.x - 7.0);
    let (top, bottom) = (p.min.y + 5.0, p.max.y - 5.0);
    // Showing the *other* mode would be a button that lies about what it is: a toolbar icon
    // says what you are in, and the tooltip says what clicking does.
    let inset = if is_ortho { 0.0 } else { (right - left) * 0.24 };
    painter.line_segment([egui::pos2(left, top), egui::pos2(right, top)], stroke);
    painter.line_segment(
        [egui::pos2(left + inset, bottom), egui::pos2(right - inset, bottom)],
        stroke,
    );
    painter.line_segment([egui::pos2(left, top), egui::pos2(left + inset, bottom)], stroke);
    painter.line_segment([egui::pos2(right, top), egui::pos2(right - inset, bottom)], stroke);

    if projection_response.clicked() {
        camera.projection = camera.projection.toggled();
    }

    // The display mode, left of the projection toggle: lettered for what is on screen, F the
    // field and C the cage.
    paint_chip(&painter, mode_rect, mode_response.hovered(), look);
    painter.text(
        mode_rect.center(),
        egui::Align2::CENTER_CENTER,
        mode_letters(mode),
        egui::FontId::proportional(11.5),
        if mode_response.hovered() {
            look.hot
        } else {
            look.chip_ink.gamma_multiply(0.82)
        },
    );
    *cycle |= mode_response.clicked();

    // The grid toggle, beside the projection toggle: a lattice of two lines each way. A
    // switch shows its state, so it is bright while the grid is on and dim while it is off —
    // and half-dim while the grid is on but the view is perspective, where it is not drawn,
    // which is the case that would otherwise read as the switch being broken.
    paint_chip(&painter, grid_rect, grid_response.hovered(), look);
    let ink = if grid_response.hovered() {
        look.hot
    } else if *grid && is_ortho {
        look.chip_ink.gamma_multiply(0.82)
    } else if *grid {
        look.chip_ink.gamma_multiply(0.47)
    } else {
        look.chip_ink.gamma_multiply(0.28)
    };
    let stroke = egui::Stroke::new(1.2_f32, ink);
    // Square, whatever the button's shape.
    let lattice = egui::Rect::from_center_size(grid_rect.center(), egui::Vec2::splat(grid_rect.height() - 10.0));
    painter.rect_stroke(lattice, 0.0, stroke, egui::StrokeKind::Middle);
    for t in [1.0 / 3.0, 2.0 / 3.0] {
        let x = lattice.min.x + lattice.width() * t;
        let y = lattice.min.y + lattice.height() * t;
        painter.line_segment(
            [egui::pos2(x, lattice.min.y), egui::pos2(x, lattice.max.y)],
            stroke,
        );
        painter.line_segment(
            [egui::pos2(lattice.min.x, y), egui::pos2(lattice.max.x, y)],
            stroke,
        );
    }
    if grid_response.clicked() {
        *grid = !*grid;
    }

    // The quarter-turn arrows, under Home. On screen anticlockwise is the arc running the way
    // the hands do not; the camera's roll is about the line of sight toward the eye, so the sign
    // is the view's.
    for (response, clockwise) in [(&anticlockwise_response, false), (&clockwise_response, true)] {
        let ink = if response.hovered() {
            look.hot
        } else {
            look.chip_ink.gamma_multiply(0.82)
        };
        let rect = if clockwise { clockwise_rect } else { anticlockwise_rect };
        paint_chip(&painter, rect, response.hovered(), look);
        paint_roll_arrow(&painter, rect, clockwise, ink);
        if response.clicked() {
            camera.begin_roll(if clockwise { -90.0 } else { 90.0 });
        }
    }

    if home_response.clicked() {
        // Home is the standard isometric, framed on whatever is on screen. Framing reuses the
        // camera's own scene extent rather than a fixed fallback distance, so Home means the
        // same thing on a bracket and on an airframe.
        camera.begin_snap(CubeRegion { sign: [1, 1, 1] });
        camera.frame_scene();
    }
    // The click is the *press's*: the region the button went down on, not wherever the pointer
    // has come to rest within a click's reach of it.
    if on.clicked_by(egui::PointerButton::Primary)
        && let CubeCover::Body(region) = press
    {
        // Clicking a face does *not* switch the viewport to orthographic, which is a convention
        // some CAD tools follow — decided against deliberately rather than by omission, since
        // there is a projection toggle right below the cube and changing it from up here would
        // be a surprise.
        camera.begin_snap(region);
        return Some(region);
    }
    None
}

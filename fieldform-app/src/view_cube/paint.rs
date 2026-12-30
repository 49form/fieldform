// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026 49form
//! What is painted of the view cube: the renderer's picture of it (`solid.rs`), tinted by the axes
//! and lit where hovered, its labels carried onto the faces, and the chips its buttons sit on.
//! Until that picture is ready, and on a card that refuses it, the cube is shaded here. What is
//! painted is `shape.rs`'s surface and nothing else, so what is painted is what is hit.

use super::*;
use fieldform_gpu::{Environment, EnvironmentChoice};

/// How much of the cube is there: a little clear, so the model it sits over is not cut off by a
/// solid block (the owner, 2026-11-28). Under it the hovered region fills in toward opaque.
const OPACITY: f32 = 0.92;

/// How far a hovered region is washed with the live yellow over the picture: short of one, so it
/// keeps some of the mirror's light and dark and still has a shape.
const WASH: f32 = 0.62;

/// The yellow of "live": what a click would act on, here and everywhere else in the interface.
const LIVE: [f32; 3] = [255.0, 214.0, 64.0];
/// The three axes' colours, red, green and blue for X, Y and Z, as the gizmo draws them.
const AXES: [[f32; 3]; 3] = [[222.0, 98.0, 92.0], [104.0, 190.0, 112.0], [96.0, 146.0, 230.0]];
/// How far the chrome leans toward the axis colours: enough to tell X from Y from Z at a glance.
const TINT: f32 = 0.18;
/// The two inks of a label: whichever stands out from its face, with the other round it.
const DARK_INK: [u8; 3] = [8, 10, 14];
const LIGHT_INK: [u8; 3] = [250, 251, 253];

/// The label's height, as the em of its font in cube units.
const LABEL_EM: f32 = 0.28;
/// The widest a label may be, in cube units: inside the flat of the face. A word that would be
/// wider is drawn smaller rather than run onto the fillet.
pub(crate) const LABEL_MAX_WIDTH: f32 = 1.06;

fn mix(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

fn smoothstep(lo: f32, hi: f32, x: f32) -> f32 {
    let t = ((x - lo) / (hi - lo)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The colour of the axes at a normal: each face its own axis's, the fillets passing smoothly
/// from one to the next.
pub(crate) fn axis_tint(normal: Vector3<f32>) -> [f32; 3] {
    let weight = [0, 1, 2].map(|k| normal[k].powi(4));
    let total: f32 = weight.iter().sum();
    [0, 1, 2].map(|c| (0..3).map(|k| AXES[k][c] * weight[k]).sum::<f32>() / total)
}

/// Rec. 709 luminance of a display colour in 0..255.
pub(crate) fn luminance(c: [f32; 3]) -> f32 {
    let linear = |v: f32| {
        let v = v / 255.0;
        if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
    };
    0.2126 * linear(c[0]) + 0.7152 * linear(c[1]) + 0.0722 * linear(c[2])
}

/// The colour at a point of the surface: chrome mirroring the room, tinted by the axes, and -- by
/// `highlight`, nought to one -- toward the live yellow, which keeps some of the mirror's light
/// and dark so a hovered region still has a shape.
pub(crate) fn surface_colour(
    room: &dyn Environment,
    base: [f32; 3],
    view: &CubeView,
    point: Vector3<f32>,
    normal: Vector3<f32>,
    highlight: f32,
) -> egui::Color32 {
    let highlight = highlight.clamp(0.0, 1.0);
    let to_eye = (view.toward * eye_distance() - point).normalize();
    let facing = normal.dot(&to_eye).max(0.0);
    let reflected = normal * (2.0 * facing) - to_eye;
    let chrome = fieldform_gpu::mirrored(room, base, reflected, facing).map(|c| c * 255.0);
    let tinted = mix(chrome, axis_tint(normal), TINT);
    let glow = 0.72 + 0.5 * luminance(chrome).min(0.55);
    let [r, g, b] = mix(tinted, LIVE.map(|c| (c * glow).min(255.0)), highlight);
    let alpha = OPACITY + (1.0 - OPACITY) * highlight;
    egui::Color32::from_rgba_unmultiplied(r.round() as u8, g.round() as u8, b.round() as u8, (alpha * 255.0).round() as u8)
}

/// What is laid over the picture at a normal: the axis's tint, and toward the live yellow by
/// `highlight`, nought to one.
fn wash(normal: Vector3<f32>, highlight: f32) -> egui::Color32 {
    let highlight = highlight.clamp(0.0, 1.0);
    let [r, g, b] = mix(axis_tint(normal), LIVE, highlight).map(|c| c.round() as u8);
    let alpha = TINT + (WASH - TINT) * highlight;
    egui::Color32::from_rgba_unmultiplied(r, g, b, (alpha * 255.0).round() as u8)
}

/// What the cube mirrors, and the colour of the metal it is.
pub(crate) fn chrome() -> (Box<dyn Environment>, [f32; 3]) {
    let base = fieldform_scene::Material::preset("Chrome").map_or([0.55; 3], |m| m.base_color.map(|c| c as f32));
    (EnvironmentChoice::Horizon.environment(), base)
}

/// The ink and its shadow for a label on a face of this luminance, faded as the face turns
/// edge-on: a face seen at a graze is a sliver and its letters are not a thing to read there.
pub(crate) fn label_inks(facing: f32, face: f32) -> (egui::Color32, egui::Color32) {
    let fade = smoothstep(0.12, 0.40, facing);
    let ink = |c: [u8; 3], a: f32| egui::Color32::from_rgba_unmultiplied(c[0], c[1], c[2], (a * fade).round() as u8);
    let against = |c: [u8; 3]| {
        let l = luminance(c.map(f32::from));
        (l.max(face) + 0.05) / (l.min(face) + 0.05)
    };
    if against(DARK_INK) >= against(LIGHT_INK) {
        (ink(DARK_INK, 255.0), ink(LIGHT_INK, 110.0))
    } else {
        (ink(LIGHT_INK, 255.0), ink(DARK_INK, 140.0))
    }
}

/// How wide a label is, in cube units, before it is fitted: its glyphs' own extent, at the size
/// the cube draws them.
#[cfg(test)]
pub(crate) fn label_width(painter: &egui::Painter, text: &str, px_per_unit: f32) -> f32 {
    let galley = painter.layout_no_wrap(text.to_owned(), label_font(px_per_unit), egui::Color32::WHITE);
    glyph_bounds(&galley).map_or(0.0, |b| b.width() / px_per_unit)
}

/// The monospace face, not the interface's proportional one. The labels are about eleven points
/// tall and foreshortened and sheared with their face, and the proportional face is a light one:
/// its thin strokes fall between pixels and a word loses letters -- RIGHT read as "R CHT", its I
/// gone and its G a C. The monospace face is heavier and made for small sizes, and reads at the
/// same size and at a graze.
fn label_font(px_per_unit: f32) -> egui::FontId {
    egui::FontId::monospace(LABEL_EM * px_per_unit)
}

/// The tight box round a galley's glyphs, in the galley's own coordinates.
fn glyph_bounds(galley: &egui::Galley) -> Option<egui::Rect> {
    galley
        .rows
        .iter()
        .filter(|r| !r.row.visuals.mesh.is_empty())
        .map(|r| r.row.visuals.mesh_bounds.translate(r.pos.to_vec2()))
        .reduce(|a, b| a.union(b))
}

/// A word set on a face: its glyphs, as laid out flat by the text engine, with every corner moved
/// to where the face's own plane puts it.
///
/// The face-on size is the size it is laid out at, so the letters are as sharp as the font makes
/// them where the face is square to the viewer; turned, they foreshorten with the face, which is
/// the whole of what makes them look stuck to it. Laid out in white and coloured here, so the
/// text engine's cache is one entry a word and not one for every fade.
pub(crate) fn label_shape(
    painter: &egui::Painter,
    frame: &FaceFrame,
    text: &str,
    px_per_unit: f32,
    ink: egui::Color32,
) -> Option<egui::Shape> {
    let galley = painter.layout_no_wrap(text.to_owned(), label_font(px_per_unit), egui::Color32::WHITE);
    let bounds = glyph_bounds(&galley)?;
    let atlas = painter.fonts(|f| f.font_image_size());
    // Narrower than the flat of the face, whatever the font makes of the word.
    let fit = (LABEL_MAX_WIDTH / (bounds.width() / px_per_unit)).min(1.0);
    let centre = bounds.center().to_vec2();

    let mut mesh = egui::Mesh::with_texture(egui::TextureId::default());
    for placed in &galley.rows {
        let visuals = &placed.row.visuals;
        if visuals.mesh.is_empty() {
            continue;
        }
        let base = mesh.vertices.len() as u32;
        mesh.indices.extend(visuals.mesh.indices.iter().map(|i| i + base));
        for (i, v) in visuals.mesh.vertices.iter().enumerate() {
            // Galley pixels, from the middle of the glyphs, down; the face counts up.
            let local = placed.pos.to_vec2() + v.pos.to_vec2() - centre;
            let along = local.x / px_per_unit * fit;
            let up = -local.y / px_per_unit * fit;
            mesh.vertices.push(egui::epaint::Vertex {
                pos: frame.map(along, up),
                // The text engine keeps texel coordinates; the renderer wants them over the atlas.
                uv: egui::pos2(v.uv.x / atlas[0] as f32, v.uv.y / atlas[1] as f32),
                color: if visuals.glyph_vertex_range.contains(&i) { ink } else { egui::Color32::TRANSPARENT },
            });
        }
    }
    Some(egui::Shape::mesh(mesh))
}

/// The thin line that stands round every region, so that what a click would take shows before
/// the pointer is over it.
const OUTLINE: egui::Color32 = egui::Color32::from_rgba_premultiplied(84, 84, 84, 84);

/// The strokes of a border where it is turned to the viewer.
fn border_lines(shapes: &mut Vec<egui::Shape>, view: &CubeView, border: &Border, stroke: egui::Stroke) {
    let mut run = Vec::with_capacity(border.points.len());
    for (p, n) in border.points.iter().zip(&border.normals) {
        if view.sees(*p, *n) {
            run.push(view.project(*p));
        } else if run.len() > 1 {
            shapes.push(egui::Shape::line(std::mem::take(&mut run), stroke));
        } else {
            run.clear();
        }
    }
    if run.len() > 1 {
        shapes.push(egui::Shape::line(run, stroke));
    }
}

/// The rim of a lit region, stroked: the edge of the mesh is a staircase, and a stroke is smooth.
fn rim_lines(shapes: &mut Vec<egui::Shape>, view: &CubeView, region: CubeRegion, lit: f32) {
    let [r, g, b] = LIVE.map(|c| (c * 0.9) as u8);
    let stroke = egui::Stroke::new(1.0_f32, egui::Color32::from_rgba_unmultiplied(r, g, b, (lit * 220.0) as u8));
    for border in region_borders().iter().filter(|b| b.regions.contains(&region)) {
        border_lines(shapes, view, border, stroke);
    }
}

/// Every region the surface is cut into, in the order its patches first name them.
fn regions() -> &'static [CubeRegion] {
    static REGIONS: std::sync::OnceLock<Vec<CubeRegion>> = std::sync::OnceLock::new();
    REGIONS.get_or_init(|| {
        let mut regions: Vec<CubeRegion> = Vec::with_capacity(26);
        for patch in cube_patches() {
            if !regions.contains(&patch.region) {
                regions.push(patch.region);
            }
        }
        regions
    })
}

/// The wash over each point of each patch while nothing is hovered: the axes' tint, which is the
/// surface's own and no view's, so it is worked out once.
fn plain_washes() -> &'static [Vec<egui::Color32>] {
    static WASHES: std::sync::OnceLock<Vec<Vec<egui::Color32>>> = std::sync::OnceLock::new();
    WASHES.get_or_init(|| cube_patches().iter().map(|patch| patch.normals.iter().map(|n| wash(*n, 0.0)).collect()).collect())
}

/// Everything the painted cube depends on. While it is what it was, the cube is what it was.
#[derive(Clone, PartialEq)]
struct Painted {
    /// The view, by its bits: the three axes, the middle and the scale.
    view: [u32; 12],
    picture: Option<egui::TextureId>,
    /// Each region's hover, in the order of [`regions`], in 255ths.
    lit: Vec<u8>,
    /// What a label's glyphs are read from: the atlas's size, which their coordinates are over,
    /// and the screen's pixels to a point, which they are laid out for.
    atlas: [usize; 2],
    pixels_per_point: u32,
}

thread_local! {
    /// The cube as last painted, and what it was painted from.
    ///
    /// **The cube is painted from scratch only when it has changed.** It is 6,500 points carried
    /// through the lens and an outline found among them, and it was done on every frame: 15 ms
    /// for the mesh and 17 for the outline in a build that does not optimise this crate, on a
    /// cube that had not moved. A still is drawn a band a frame, so a frame of 40 ms where 5
    /// would do made every sharp picture several times later than the card could draw it.
    static LAST: std::cell::RefCell<Option<(Painted, Vec<egui::Shape>)>> = const { std::cell::RefCell::new(None) };
}

/// The cube: its picture, or the surface turned toward the viewer shaded here, then its outline
/// and the faces lettered.
///
/// `highlight` gives each region's amount of hover, nought to one, which the caller eases so a
/// region warms and cools rather than switching. It is asked for every region on every frame,
/// since asking is what moves the easing on.
pub(crate) fn paint_cube(
    painter: &egui::Painter,
    view: &CubeView,
    picture: Option<egui::TextureId>,
    highlight: impl Fn(CubeRegion) -> f32,
) {
    let v = [view.right, view.up, view.toward];
    let middle = view.middle();
    let mut bits = [0u32; 12];
    for (i, bit) in bits.iter_mut().enumerate().take(9) {
        *bit = v[i / 3][i % 3].to_bits();
    }
    bits[9] = middle.x.to_bits();
    bits[10] = middle.y.to_bits();
    bits[11] = view.scale.to_bits();
    let painted = Painted {
        view: bits,
        picture,
        lit: regions().iter().map(|r| (highlight(*r).clamp(0.0, 1.0) * 255.0).round() as u8).collect(),
        atlas: painter.fonts(|f| f.font_image_size()),
        pixels_per_point: painter.ctx().pixels_per_point().to_bits(),
    };
    let kept = LAST.with(|last| match &*last.borrow() {
        Some((of, shapes)) if *of == painted => Some(shapes.clone()),
        _ => None,
    });
    let shapes = kept.unwrap_or_else(|| {
        let shapes = cube_shapes(painter, view, picture, &painted.lit);
        LAST.with(|last| *last.borrow_mut() = Some((painted, shapes.clone())));
        shapes
    });
    painter.extend(shapes);
}

/// A region's hover, nought to one, from the list in the order of [`regions`].
fn hover_of(lit: &[u8], region: CubeRegion) -> f32 {
    let at = regions().iter().position(|r| *r == region);
    at.and_then(|at| lit.get(at)).map_or(0.0, |l| f32::from(*l) / 255.0)
}

/// The surface turned toward the viewer as one mesh, and the regions that are lit at all:
/// washed over the picture where there is one, shaded here where there is not. `lit` is each
/// region's hover in 255ths, in the order of [`regions`].
pub(crate) fn cube_mesh(view: &CubeView, pictured: bool, lit: &[u8]) -> (egui::Mesh, Vec<(CubeRegion, f32)>) {
    let (room, base) = chrome();
    let hover = |region: CubeRegion| hover_of(lit, region);
    let mut mesh = egui::Mesh::default();
    let mut lit_regions: Vec<(CubeRegion, f32)> = Vec::new();
    let mut seen: Vec<bool> = Vec::new();
    for (patch, plain) in cube_patches().iter().zip(plain_washes()) {
        // A convex solid: what faces the viewer lies over nothing else that does.
        seen.clear();
        seen.extend(patch.points.iter().zip(&patch.normals).map(|(p, n)| view.sees(*p, *n)));
        if !seen.iter().any(|s| *s) {
            continue;
        }
        let lit = hover(patch.region);
        if lit > 0.01 && !lit_regions.iter().any(|(r, _)| *r == patch.region) {
            lit_regions.push((patch.region, lit));
        }
        let first = mesh.vertices.len() as u32;
        for (i, (p, n)) in patch.points.iter().zip(&patch.normals).enumerate() {
            mesh.vertices.push(egui::epaint::Vertex {
                pos: view.project(*p),
                uv: egui::epaint::WHITE_UV,
                color: match (pictured, lit > 0.0) {
                    (true, false) => plain[i],
                    (true, true) => wash(*n, lit),
                    (false, _) => surface_colour(room.as_ref(), base, view, *p, *n, lit),
                },
            });
        }
        let across = patch.across;
        for i in 0..patch.points.len() - across {
            if i % across == across - 1 {
                continue;
            }
            for t in [[i, i + 1, i + across], [i + 1, i + across + 1, i + across]] {
                if t.iter().any(|&k| seen[k]) {
                    mesh.indices.extend(t.map(|k| first + k as u32));
                }
            }
        }
    }
    (mesh, lit_regions)
}

#[cfg(test)]
thread_local! {
    /// How many times this thread has painted the cube from scratch.
    static BUILT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Everything painted of the cube for one view, in the order it is laid down.
fn cube_shapes(
    painter: &egui::Painter,
    view: &CubeView,
    picture: Option<egui::TextureId>,
    lit: &[u8],
) -> Vec<egui::Shape> {
    #[cfg(test)]
    BUILT.with(|built| built.set(built.get() + 1));
    let mut shapes: Vec<egui::Shape> = Vec::new();
    if let Some(picture) = picture {
        let square = egui::Rect::from_center_size(view.middle(), egui::Vec2::splat(2.0 * ORTHO_HALF * view.scale));
        let whole = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
        shapes.push(egui::Shape::image(picture, square, whole, egui::Color32::from_white_alpha((OPACITY * 255.0) as u8)));
    }
    let (mesh, lit_regions) = cube_mesh(view, picture.is_some(), lit);
    shapes.push(egui::Shape::mesh(mesh));
    for border in region_borders() {
        border_lines(&mut shapes, view, border, egui::Stroke::new(1.0_f32, OUTLINE));
    }
    for (region, amount) in &lit_regions {
        rim_lines(&mut shapes, view, *region, *amount);
    }

    // Where the cube ends, which also smooths the mesh's own edge.
    let outline = egui::Stroke::new(1.1_f32, egui::Color32::from_rgba_unmultiplied(10, 12, 16, 190));
    shapes.push(egui::Shape::closed_line(silhouette(view), outline));

    let (room, base) = chrome();
    for face in view_cube_faces() {
        let facing = view.facing(face);
        let Some(word) = face.label() else { continue };
        if facing <= 0.12 {
            continue;
        }
        let under = surface_colour(room.as_ref(), base, view, face.direction(), face.direction(), hover_of(lit, face));
        let (ink, edge) = label_inks(facing, luminance([under.r(), under.g(), under.b()].map(f32::from)));
        let frame = view.face_frame(face);
        // One offset copy under the ink, a shadow: an outline all round a word this small fills it in.
        let beside = FaceFrame { shift: egui::vec2(0.9, 0.9), ..frame };
        shapes.extend(label_shape(painter, &beside, word, view.scale, edge));
        shapes.extend(label_shape(painter, &frame, word, view.scale, ink));
    }
    shapes
}

/// What a button under or beside the cube sits on: a dark, slightly clear box with a hairline,
/// so a glyph reads over the lightest model and the dark ground alike, and a hover is a change of
/// the whole control and not only of its ink.
pub(crate) fn paint_chip(painter: &egui::Painter, rect: egui::Rect, hovered: bool, c: &crate::theme::chrome::Palette) {
    let radius = 0.0;
    let fill = if hovered { c.chip_hover } else { c.chip };
    let edge = if hovered { c.hot.gamma_multiply(0.82) } else { c.chip_edge };
    painter.rect_filled(rect, radius, fill);
    painter.rect_stroke(rect, radius, egui::Stroke::new(1.0_f32, edge), egui::StrokeKind::Inside);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square() -> egui::Rect {
        egui::Rect::from_min_size(egui::pos2(300.0, 40.0), egui::vec2(110.0, 110.0))
    }

    /// **A cube that has not changed is not painted again.** The same view, the same picture and
    /// nothing hovered lays down the shapes it laid down before without working them out; a turn
    /// of the cube or a region warming under the pointer works them out afresh.
    #[test]
    fn a_cube_that_has_not_changed_is_not_worked_out_again() {
        let ctx = egui::Context::default();
        let corner = CubeView::looking(Vector3::new(1.0, -1.0, 0.8).normalize(), Vector3::z(), square());
        let turned = CubeView::looking(Vector3::new(1.0, -0.9, 0.8).normalize(), Vector3::z(), square());
        let top = CubeRegion { sign: [0, 0, 1] };
        let built = || BUILT.with(|b| b.get());
        let before = built();
        let mut laid = Vec::new();
        let _ = ctx.run_ui(egui::RawInput::default(), |ui| {
            let painter = ui.painter().clone();
            let mut paint = |view: &CubeView, warm: f32| {
                paint_cube(&painter, view, None, |region| if region == top { warm } else { 0.0 });
                laid.push(built() - before);
            };
            paint(&corner, 0.0);
            paint(&corner, 0.0);
            paint(&corner, 0.0);
            paint(&turned, 0.0);
            paint(&turned, 0.5);
            paint(&turned, 0.5);
            paint(&corner, 0.0);
        });
        assert_eq!(laid, vec![1, 1, 1, 2, 3, 3, 4], "worked out once a change, and for nothing else");
    }

    /// **What is laid down from the kept shapes is what would have been worked out.** The second
    /// painting of one view is shape for shape the first.
    #[test]
    fn the_kept_cube_is_the_cube_as_painted() {
        let ctx = egui::Context::default();
        let view = CubeView::looking(Vector3::new(-0.4, 0.7, 0.5).normalize(), Vector3::z(), square());
        let mut frames: Vec<Vec<egui::Shape>> = Vec::new();
        for _ in 0..2 {
            let out = ctx.run_ui(egui::RawInput::default(), |ui| {
                paint_cube(ui.painter(), &view, None, |_| 0.0);
            });
            frames.push(out.shapes.into_iter().map(|clipped| clipped.shape).collect());
        }
        assert!(frames[0].len() > 10, "the cube is a mesh, its borders, its outline and its labels");
        assert_eq!(frames[0], frames[1]);
    }

    /// **The wash kept for an unhovered cube is the wash worked out.** Over the picture every
    /// point of the surface carries its axis's tint; it is read from a table made once, and the
    /// table is the function.
    #[test]
    fn the_wash_kept_for_a_plain_cube_is_the_wash_worked_out() {
        let view = CubeView::looking(Vector3::new(1.0, -1.0, 0.8).normalize(), Vector3::z(), square());
        let (mesh, lit) = cube_mesh(&view, true, &vec![0; regions().len()]);
        assert!(lit.is_empty());
        let mut at = 0;
        for patch in cube_patches() {
            if !patch.points.iter().zip(&patch.normals).any(|(p, n)| view.sees(*p, *n)) {
                continue;
            }
            for (p, n) in patch.points.iter().zip(&patch.normals) {
                assert_eq!(mesh.vertices[at].color, wash(*n, 0.0));
                assert_eq!(mesh.vertices[at].pos, view.project(*p));
                at += 1;
            }
        }
        assert_eq!(at, mesh.vertices.len());
        assert_eq!(regions().len(), 26, "the surface is cut into twenty-six regions");
    }
}

// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026 49form
//! How the view cube looks: its shading, its labels carried onto the faces, and the chips its
//! buttons sit on. What it draws is `shape.rs`'s polygons and nothing else, so what is painted is
//! what is hit.

use super::*;

/// A fair amount of light always, then the rest from a lamp. A face turned away from the lamp is
/// still three quarters as bright as the lightest, which keeps the dark ink of its label above
/// 4.5 to 1 even with the cube a little clear over the darkest ground the viewport has.
const AMBIENT: f32 = 0.72;
const DIFFUSE: f32 = 0.28;

/// How much of the cube is there: a little clear, so the model it sits over is not cut off by a
/// solid block (the owner, 2026-11-28). Under it the hovered region fills in toward opaque.
const OPACITY: f32 = 0.88;

/// Where the lamp is, in the screen's own axes -- over the left shoulder, a little above, and
/// toward the viewer -- so the cube is lit the same however it is turned. A cube lit from the
/// world would go dark on the side the model happens to be turned to.
fn lamp() -> Vector3<f32> {
    Vector3::new(-0.42, 0.62, 0.66).normalize()
}

/// The cube's own colours, in 0..255 so they can be mixed before they are a `Color32`.
const FACE: [f32; 3] = [226.0, 229.0, 234.0];
/// The cut edges and corners are paler than the faces: they are where the light catches.
const BEVELLED: [f32; 3] = [243.0, 245.0, 248.0];
/// The yellow of "live": what a click would act on, here and everywhere else in the interface.
const LIVE: [f32; 3] = [255.0, 214.0, 64.0];
/// The three axes' colours, red, green and blue for X, Y and Z, as the gizmo draws them.
const AXES: [[f32; 3]; 3] = [[222.0, 98.0, 92.0], [104.0, 190.0, 112.0], [96.0, 146.0, 230.0]];
/// How far a face leans toward the colour of the axis it faces along: enough to tell X from Y from
/// Z at a glance and to read as a coding, not enough for the cube to look painted.
const FACE_TINT: f32 = 0.28;
/// How far an edge leans toward the colour of the axis it *runs* along, which is the one of its
/// three that neither of its two faces is named for: the Y edge is where the X and Z faces meet,
/// as on the axis triad. Less than a face, so the faces stay the thing that is read.
const EDGE_TINT: f32 = 0.14;
/// The ink of the labels, a dark slate rather than black.
const INK: [u8; 3] = [20, 22, 28];

/// The label's height, as the em of its font in cube units. A face is two across, 1.32 of it flat.
const LABEL_EM: f32 = 0.30;
/// The widest a label may be, in cube units: inside the flat of the face with a margin. A word
/// that would be wider is drawn smaller rather than run onto the bevel.
pub(crate) const LABEL_MAX_WIDTH: f32 = 1.16;

fn mix(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

fn smoothstep(lo: f32, hi: f32, x: f32) -> f32 {
    let t = ((x - lo) / (hi - lo)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// How much of the lamp a region takes, one to nought: how squarely it faces it.
fn lit(region: CubeRegion, view: &CubeView) -> f32 {
    view.in_view(region.direction()).dot(&lamp()).max(0.0)
}

/// A region's colour: its base, lit by the lamp, and -- by `highlight`, nought to one -- toward
/// the live yellow, which is lit the same way so a hovered region still has a shape. A little
/// clear at rest, and filling in as it is hovered.
pub(crate) fn region_colour(region: CubeRegion, view: &CubeView, highlight: f32) -> egui::Color32 {
    let highlight = highlight.clamp(0.0, 1.0);
    let shade = AMBIENT + DIFFUSE * lit(region, view);
    let base = match region.kind() {
        RegionKind::Face => {
            let axis = region.sign.iter().position(|c| *c != 0).unwrap_or(0);
            mix(FACE, AXES[axis], FACE_TINT)
        }
        // The axis it runs along: the one of the three it has no sign on.
        RegionKind::Edge => {
            let along = region.sign.iter().position(|c| *c == 0).unwrap_or(0);
            mix(BEVELLED, AXES[along], EDGE_TINT)
        }
        RegionKind::Corner => BEVELLED,
    };
    let lit_base = [base[0] * shade, base[1] * shade, base[2] * shade];
    let live = [LIVE[0] * (0.84 + 0.16 * shade), LIVE[1] * (0.84 + 0.16 * shade), LIVE[2] * (0.84 + 0.16 * shade)];
    let [r, g, b] = mix(lit_base, live, highlight);
    let alpha = OPACITY + (1.0 - OPACITY) * highlight;
    egui::Color32::from_rgba_unmultiplied(r.round() as u8, g.round() as u8, b.round() as u8, (alpha * 255.0).round() as u8)
}

/// The label's ink, faded as its face turns edge-on: a face seen at a graze is a sliver and its
/// letters are not a thing to read there.
pub(crate) fn label_ink(facing: f32) -> egui::Color32 {
    let fade = smoothstep(0.12, 0.40, facing);
    egui::Color32::from_rgba_unmultiplied(INK[0], INK[1], INK[2], (fade * 255.0).round() as u8)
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

/// Points in clockwise order on the screen, which is the winding egui tessellates fastest and
/// feathers the right way round, whichever way a region's corners were listed.
fn clockwise(points: &[egui::Pos2]) -> Vec<egui::Pos2> {
    let area: f32 = (0..points.len())
        .map(|i| {
            let (a, b) = (points[i], points[(i + 1) % points.len()]);
            a.x * b.y - b.x * a.y
        })
        .sum();
    if area >= 0.0 {
        points.to_vec()
    } else {
        points.iter().rev().copied().collect()
    }
}

/// The cube: every visible region filled, outlined, and the faces lettered.
///
/// `highlight` gives each region's amount of hover, nought to one, which the caller eases so a
/// region warms and cools rather than switching.
pub(crate) fn paint_cube(
    painter: &egui::Painter,
    view: &CubeView,
    regions: &[ScreenRegion],
    highlight: impl Fn(CubeRegion) -> f32,
) {
    for r in regions {
        painter.add(egui::Shape::convex_polygon(
            clockwise(&r.polygon),
            region_colour(r.region, view, highlight(r.region)),
            egui::Stroke::NONE,
        ));
    }

    // Each region's edge, thin and dark. Closed paths, which have joins and no ends: a stroked
    // segment has a feathered cap a pixel long, and the caps showed as small marks sticking out
    // of the cube at its corners. A region this near edge-on is not drawn at all (`EDGE_ON`),
    // which is what keeps a join from going wrong on a polygon with no width.
    let seam = egui::Stroke::new(0.8_f32, egui::Color32::from_rgba_unmultiplied(16, 20, 26, 110));
    for r in regions {
        painter.add(egui::Shape::closed_line(clockwise(&r.polygon), seam));
    }
    // And where the cube ends, once more, so its outline is the strongest line on it.
    let outline = egui::Stroke::new(1.3_f32, egui::Color32::from_rgba_unmultiplied(12, 15, 20, 210));
    for points in silhouette_loops(regions) {
        painter.add(egui::Shape::closed_line(points, outline));
    }

    for r in regions {
        let Some(word) = r.region.label() else { continue };
        let ink = label_ink(r.facing);
        if ink.a() == 0 {
            continue;
        }
        if let Some(shape) = label_shape(painter, &view.face_frame(r.region), word, view.scale, ink) {
            painter.add(shape);
        }
    }
}

/// What a button under or beside the cube sits on: a dark, slightly clear pill with a hairline,
/// so a glyph reads over the lightest model and the dark ground alike, and a hover is a change of
/// the whole control and not only of its ink.
pub(crate) fn paint_chip(painter: &egui::Painter, rect: egui::Rect, hovered: bool) {
    let radius = rect.height() * 0.5;
    let fill = egui::Color32::from_rgba_unmultiplied(22, 25, 30, if hovered { 205 } else { 150 });
    let edge = if hovered {
        egui::Color32::from_rgba_unmultiplied(255, 214, 64, 210)
    } else {
        egui::Color32::from_white_alpha(36)
    };
    painter.rect_filled(rect, radius, fill);
    painter.rect_stroke(rect, radius, egui::Stroke::new(1.0_f32, edge), egui::StrokeKind::Inside);
}

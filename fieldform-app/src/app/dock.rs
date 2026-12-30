// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026 49form
//! The full-window layout's panels, the blocks, the graph and the shelf: each floats over the
//! viewport, free or docked to one of the window's four edges. The picture runs behind them either
//! way; what keeps to a corner of it keeps clear of the docked ones.
//!
//! A panel is moved by its title bar: released near an edge it docks there, anywhere else it
//! floats. Its Dock menu and `view show=graph dock=left` say the same thing without a hand on it.

use crate::app::shelf::ShelfItem;
use crate::chrome_paint::floating_frame;
use crate::theme::chrome;
use crate::*;

/// How near an edge of the window a panel is let go to dock there.
const SNAP: f32 = 56.0;
/// How far a docked panel is pulled before it comes away.
const PULL: f32 = 10.0;
const HEADER: f32 = 22.0;
/// How far a docked panel stands in from the window's edges, and from the next one.
const INSET: f32 = 10.0;
/// A panel's frame on both sides: its margin and its line.
const FRAME: f32 = 22.0;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Dock {
    Float,
    Left,
    Right,
    Top,
    Bottom,
}

impl Dock {
    const ALL: [Dock; 5] = [Dock::Float, Dock::Left, Dock::Right, Dock::Top, Dock::Bottom];

    pub(crate) fn word(self) -> &'static str {
        match self {
            Dock::Float => "float",
            Dock::Left => "left",
            Dock::Right => "right",
            Dock::Top => "top",
            Dock::Bottom => "bottom",
        }
    }

    pub(crate) fn from_word(word: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|d| d.word() == word)
    }

    fn label(self) -> &'static str {
        match self {
            Dock::Float => "Float",
            Dock::Left => "Dock left",
            Dock::Right => "Dock right",
            Dock::Top => "Dock top",
            Dock::Bottom => "Dock bottom",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Pane {
    Blocks,
    Graph,
    Shelf,
}

impl Pane {
    const ALL: [Pane; 3] = [Pane::Blocks, Pane::Graph, Pane::Shelf];

    /// What the console calls it.
    pub(crate) fn word(self) -> &'static str {
        match self {
            Pane::Blocks => "notebook",
            Pane::Graph => "graph",
            Pane::Shelf => "shelf",
        }
    }

    pub(crate) fn from_word(word: &str) -> Option<Self> {
        match word {
            "notebook" | "list" => Some(Pane::Blocks),
            "graph" => Some(Pane::Graph),
            "shelf" => Some(Pane::Shelf),
            _ => None,
        }
    }

    pub(crate) fn title(self) -> &'static str {
        match self {
            Pane::Blocks => "Blocks",
            Pane::Graph => "Graph",
            Pane::Shelf => "Shelf",
        }
    }

    /// How wide or tall it is when first docked to `side`.
    fn docked_size(self, side: Dock) -> f32 {
        match (self, side) {
            (Pane::Blocks, Dock::Left | Dock::Right) => 370.0,
            (Pane::Blocks, _) => 300.0,
            (Pane::Graph, Dock::Left | Dock::Right) => 420.0,
            (Pane::Graph, _) => 260.0,
            (Pane::Shelf, Dock::Left | Dock::Right) => 170.0,
            (Pane::Shelf, _) => 86.0,
        }
    }

    /// The narrowest it is made docked to `side`, the shelf being a strip.
    fn thinnest(self, side: Dock) -> f32 {
        match (self, side) {
            (Pane::Shelf, Dock::Left | Dock::Right) => 130.0,
            (Pane::Shelf, _) => 86.0,
            _ => 160.0,
        }
    }

    /// The smallest it is made floating.
    fn smallest(self) -> egui::Vec2 {
        match self {
            Pane::Shelf => egui::vec2(170.0, 86.0),
            _ => egui::vec2(260.0, 180.0),
        }
    }
}

/// Where a panel is.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct Place {
    pub(crate) dock: Dock,
    /// Where it floats, its top left; `None` until it has floated, when it takes its usual place.
    pub(crate) at: Option<egui::Pos2>,
    /// Its size while it floats.
    pub(crate) size: egui::Vec2,
    /// Its width docked at a side, and its height docked at the top or bottom, once dragged.
    pub(crate) wide: Option<f32>,
    pub(crate) high: Option<f32>,
}

/// Where the docked panels lie in a window, and what they leave clear of it.
pub(crate) struct Docked {
    /// By [`Pane`]'s order; `None` for one that floats or is put away.
    pub(crate) cards: [Option<egui::Rect>; 3],
    pub(crate) clear: egui::Rect,
    /// How much of each card's width is there for contents wider than the panel's own.
    pub(crate) grown: [f32; 3],
}

/// The height at the top of the window that is the menu's alone: no panel docks, floats or snaps
/// into it, and what keeps to the picture's corners starts below it.
pub(crate) const MENU_ROW: f32 = 32.0;

/// `screen` without the menu's row.
pub(crate) fn below_menu(mut screen: egui::Rect) -> egui::Rect {
    screen.min.y = (screen.min.y + MENU_ROW).min(screen.max.y);
    screen
}

/// The docked panels of `screen`. The sides come first, so that they run the whole height and the
/// top and bottom lie between them. On one edge the shelf is the outermost.
///
/// A panel at a side whose contents are wider than it by `over` is that much wider, inward: at
/// the right it would otherwise grow off the window, and what keeps clear of the panels would run
/// under it at either. [`Docked::grown`] says by how much, since the contents are still laid out
/// by the panel's own width, or it could never narrow again.
pub(crate) fn docked_layout(places: &[Place; 3], open: [bool; 3], over: [f32; 3], screen: egui::Rect) -> Docked {
    let mut room = screen.shrink(INSET);
    let mut clear = screen;
    let mut cards = [None; 3];
    let mut grown = [0.0; 3];
    for side in [Dock::Left, Dock::Right, Dock::Top, Dock::Bottom] {
        for pane in [Pane::Shelf, Pane::Blocks, Pane::Graph] {
            let place = places[pane as usize];
            if !open[pane as usize] || place.dock != side {
                continue;
            }
            let (kept, window, left) = match side {
                Dock::Left | Dock::Right => (place.wide, screen.width() * 0.45, room.width()),
                _ => (place.high, screen.height() * 0.5, room.height()),
            };
            let own = kept
                .unwrap_or(pane.docked_size(side))
                .clamp(pane.thinnest(side), window.max(pane.thinnest(side)))
                .min(left.max(0.0));
            if matches!(side, Dock::Left | Dock::Right) {
                grown[pane as usize] = over[pane as usize].clamp(0.0, (left - own).max(0.0));
            }
            let thick = own + grown[pane as usize];
            let mut card = room;
            match side {
                Dock::Left => {
                    card.max.x = room.min.x + thick;
                    room.min.x = card.max.x + INSET;
                    clear.min.x = card.max.x;
                }
                Dock::Right => {
                    card.min.x = room.max.x - thick;
                    room.max.x = card.min.x - INSET;
                    clear.max.x = card.min.x;
                }
                Dock::Top => {
                    card.max.y = room.min.y + thick;
                    room.min.y = card.max.y + INSET;
                    clear.min.y = card.max.y;
                }
                _ => {
                    card.min.y = room.max.y - thick;
                    room.max.y = card.min.y - INSET;
                    clear.max.y = card.min.y;
                }
            }
            cards[pane as usize] = Some(card);
        }
    }
    Docked { cards, clear, grown }
}

/// A panel held by its title bar.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Moving {
    pane: Pane,
    /// Where the pointer pressed, and where in the panel that was.
    press: egui::Pos2,
    grab: egui::Vec2,
    /// Whether it has come away yet, a docked panel needing a pull.
    loose: bool,
}

/// The panels with nothing saved: the blocks docked at the left and shown; the graph put away, to
/// dock along the bottom; the shelf floating above the command line.
pub(crate) fn usual_places() -> [Place; 3] {
    [
        Place { dock: Dock::Left, at: None, size: egui::vec2(370.0, 560.0), wide: None, high: None },
        Place { dock: Dock::Bottom, at: None, size: egui::vec2(720.0, 320.0), wide: None, high: None },
        Place { dock: Dock::Float, at: None, size: egui::vec2(420.0, 86.0), wide: None, high: None },
    ]
}

/// Whether each panel is shown with nothing saved. The shelf is, once something is on it.
const USUAL_OPEN: [bool; 3] = [true, false, false];

/// The settings entry the panels are kept in.
const KEPT: &str = "docks";

/// The places a settings file keeps and which panels it has shown, over the usual ones: whatever
/// it does not say, or says wrongly, stays usual.
pub(crate) fn layout_of(settings: Option<&str>) -> ([Place; 3], [bool; 3]) {
    let mut places = usual_places();
    let mut open = USUAL_OPEN;
    open[Pane::Shelf as usize] = !crate::settings::shelf_of(settings).is_empty();
    let entries = crate::settings::entries(settings);
    let Some(kept) = entries.get(KEPT) else { return (places, open) };
    for pane in Pane::ALL {
        let place = &mut places[pane as usize];
        let Some(entry) = kept.get(pane.word()) else { continue };
        let number = |key: &str| entry.get(key)?.as_f64().map(|n| n as f32);
        let pair = |key: &str| {
            let list = entry.get(key)?.as_array()?;
            Some((list.first()?.as_f64()? as f32, list.get(1)?.as_f64()? as f32))
        };
        if let Some(dock) = entry.get("dock").and_then(|d| d.as_str()).and_then(Dock::from_word) {
            place.dock = dock;
        }
        if let Some((x, y)) = pair("at") {
            place.at = Some(egui::pos2(x, y));
        }
        if let Some((w, h)) = pair("size") {
            place.size = egui::vec2(w, h).max(pane.smallest());
        }
        place.wide = number("wide");
        place.high = number("high");
        if let Some(shown) = entry.get("open").and_then(|o| o.as_bool()) {
            open[pane as usize] = shown;
        }
    }
    (places, open)
}

/// The edge of `screen` a panel let go at `at` docks to, the nearest of those within [`SNAP`].
fn snap(screen: egui::Rect, at: egui::Pos2) -> Option<Dock> {
    [
        (Dock::Left, at.x - screen.left()),
        (Dock::Right, screen.right() - at.x),
        (Dock::Top, at.y - screen.top()),
        (Dock::Bottom, screen.bottom() - at.y),
    ]
    .into_iter()
    .filter(|(_, gap)| *gap < SNAP)
    .min_by(|a, b| a.1.total_cmp(&b.1))
    .map(|(side, _)| side)
}

impl App {
    pub(crate) fn place(&self, pane: Pane) -> Place {
        self.layout.places[pane as usize]
    }

    fn pane_open(&self, pane: Pane) -> bool {
        match pane {
            Pane::Blocks => self.layout.notebook_open,
            Pane::Graph => self.layout.graph_open,
            Pane::Shelf => self.layout.shelf_open,
        }
    }

    /// Whether it is on screen: open, or the shelf while a command is carried toward it.
    pub(crate) fn pane_shown(&self, pane: Pane) -> bool {
        self.pane_open(pane)
            || (pane == Pane::Shelf && egui::DragAndDrop::has_payload_of_type::<ShelfItem>(&self.egui_ctx))
    }

    fn panes_shown(&self) -> [bool; 3] {
        Pane::ALL.map(|pane| self.pane_shown(pane))
    }

    pub(crate) fn set_dock(&mut self, pane: Pane, dock: Dock) {
        self.layout.places[pane as usize].dock = dock;
        self.keep_places();
    }

    /// Writes where the panels are, and which are shown, to the settings file.
    pub(crate) fn keep_places(&mut self) {
        if cfg!(test) {
            return;
        }
        let kept: serde_json::Map<String, serde_json::Value> = Pane::ALL
            .into_iter()
            .map(|pane| {
                let place = self.place(pane);
                let mut entry = serde_json::json!({
                    "dock": place.dock.word(),
                    "size": [place.size.x, place.size.y],
                    "open": self.pane_open(pane),
                });
                if let Some(wide) = place.wide {
                    entry["wide"] = serde_json::json!(wide);
                }
                if let Some(high) = place.high {
                    entry["high"] = serde_json::json!(high);
                }
                if let Some(at) = place.at {
                    entry["at"] = serde_json::json!([at.x, at.y]);
                }
                (pane.word().to_string(), entry)
            })
            .collect();
        if let Err(why) = crate::settings::write(KEPT, serde_json::Value::Object(kept)) {
            self.warn(format!("Where the panels are could not be kept: {why}"));
        }
    }

    /// The docked panels of the window `screen`, as they are now, all of them below the menu.
    pub(crate) fn docked(&self, screen: egui::Rect) -> Docked {
        docked_layout(&self.layout.places, self.panes_shown(), self.layout.over, below_menu(screen))
    }

    /// The panels over the viewport.
    ///
    /// **One area a panel, docked or floating**, drawn once a frame: its widgets keep their layer
    /// when its Dock menu or a drag moves it.
    pub(crate) fn panes(&mut self, ctx: &egui::Context, docked: &Docked) {
        for pane in Pane::ALL {
            let place = self.place(pane);
            if !self.pane_shown(pane) {
                continue;
            }
            let card = docked.cards[pane as usize];
            let (at, size) = match card {
                Some(card) => (card.min, card.size() - egui::vec2(docked.grown[pane as usize], 0.0)),
                None if place.dock == Dock::Float => {
                    let screen = ctx.content_rect();
                    let size = place.size.min(screen.size() - egui::vec2(20.0, 20.0));
                    let clear = docked.clear;
                    let usual = match pane {
                        Pane::Blocks => egui::pos2(clear.left() + 14.0, clear.top() + 14.0),
                        Pane::Graph => egui::pos2(clear.center().x - size.x * 0.5, clear.bottom() - size.y - 56.0),
                        // Higher, clear of what the command line last said.
                        Pane::Shelf => egui::pos2(clear.center().x - size.x * 0.5, clear.bottom() - size.y - 72.0),
                    };
                    // Never so far off that its title bar cannot be had back.
                    let at = place.at.unwrap_or(usual);
                    let at = egui::pos2(
                        at.x.clamp(screen.left() - size.x + 80.0, screen.right() - 80.0),
                        at.y.clamp(below_menu(screen).top(), screen.bottom() - HEADER - 10.0),
                    );
                    (at, size)
                }
                None => continue,
            };
            egui::Area::new(egui::Id::new(("pane", pane.word())))
                .order(egui::Order::Middle)
                .fixed_pos(at)
                .constrain(false)
                .show(ctx, |ui| {
                    floating_frame(ui.visuals().dark_mode).show(ui, |ui| {
                        let inner = (size - egui::vec2(FRAME, FRAME)).max(egui::Vec2::ZERO);
                        ui.allocate_ui(inner, |ui| {
                            ui.set_min_size(inner);
                            ui.set_max_size(inner);
                            self.pane_body(ui, pane);
                            match card {
                                Some(card) => self.edge_grip(ui, pane, place.dock, card),
                                None => self.resize_grip(ui, pane),
                            }
                        });
                    });
                });
        }
    }

    /// The inner edge of a docked panel, which it is made wider or taller by.
    fn edge_grip(&mut self, ui: &mut egui::Ui, pane: Pane, side: Dock, card: egui::Rect) {
        let mut strip = card;
        match side {
            Dock::Left => strip.min.x = card.max.x - 8.0,
            Dock::Right => strip.max.x = card.min.x + 8.0,
            Dock::Top => strip.min.y = card.max.y - 8.0,
            _ => strip.max.y = card.min.y + 8.0,
        }
        let at_side = matches!(side, Dock::Left | Dock::Right);
        let cursor = if at_side { egui::CursorIcon::ResizeHorizontal } else { egui::CursorIcon::ResizeVertical };
        let response = ui
            .interact(strip, egui::Id::new(("pane_edge", pane.word())), egui::Sense::drag())
            .on_hover_cursor(cursor);
        #[cfg(test)]
        {
            self.layout.edge_at[pane as usize] = Some(strip);
        }
        if response.dragged() {
            let delta = response.drag_delta();
            let grown = match side {
                Dock::Left => delta.x,
                Dock::Right => -delta.x,
                Dock::Top => delta.y,
                _ => -delta.y,
            };
            let place = &mut self.layout.places[pane as usize];
            let kept = if at_side { &mut place.wide } else { &mut place.high };
            let now = if at_side { card.width() } else { card.height() };
            *kept = Some((now + grown).max(pane.thinnest(side)));
        }
        if response.drag_stopped() {
            self.keep_places();
        }
    }

    fn pane_body(&mut self, ui: &mut egui::Ui, pane: Pane) {
        // Read first: what is wider than a `Ui` widens it.
        let own = ui.max_rect().right();
        self.pane_header(ui, pane);
        self.pane_contents(ui, pane);
        // What the panel and its title bar are drawn out to in the next frame.
        let over = (ui.min_rect().right() - own).max(0.0);
        if (self.layout.over[pane as usize] - over).abs() > 0.5 {
            ui.ctx().request_repaint();
        }
        self.layout.over[pane as usize] = over;
    }

    fn pane_contents(&mut self, ui: &mut egui::Ui, pane: Pane) {
        match pane {
            Pane::Blocks => self.side_contents(ui, true),
            Pane::Graph => {
                let height = (ui.available_height() - 30.0).max(80.0);
                self.graph_panel(ui, height);
            }
            Pane::Shelf => {
                let dock = self.place(pane).dock;
                // A scroll area is 64 high at least unless told, more than the strip has.
                let shelf = egui::ScrollArea::vertical().id_salt("shelf_pane").min_scrolled_height(20.0);
                shelf.auto_shrink([false, false]).show(ui, |ui| self.shelf_strip(ui, Some(dock)));
            }
        }
    }

    /// The title bar: what the panel is, its Dock menu and its close, and the handle it is moved by.
    fn pane_header(&mut self, ui: &mut egui::Ui, pane: Pane) {
        let whole = ui.max_rect();
        let (bar, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), HEADER), egui::Sense::hover());
        // **Drawn out to the panel's right edge, wherever its contents have pushed that** (the
        // owner, 2026-12-29: Dock and the close "always pinned to the right hand side"). A panel
        // grows to hold a row wider than it, and its buttons stayed where its own width ended, in
        // the middle of the grown panel. Drawn there and not laid out there: a bar that took the
        // room would be part of what the growth is measured from, and the panel could not narrow.
        // Along the top or the bottom a panel is as wide as it can be, and grows out of sight.
        let bar = match self.place(pane).dock {
            Dock::Top | Dock::Bottom => bar,
            _ => bar.with_max_x(bar.right() + self.layout.over[pane as usize]),
        };
        let handle = ui
            .interact(bar, egui::Id::new(("pane_header", pane.word())), egui::Sense::click_and_drag())
            .on_hover_cursor(egui::CursorIcon::Grab);
        #[cfg(test)]
        {
            self.layout.header_at[pane as usize] = Some(bar);
        }
        ui.painter().text(
            bar.left_center() + egui::vec2(2.0, 0.0),
            egui::Align2::LEFT_CENTER,
            pane.title(),
            egui::FontId::proportional(14.0),
            chrome::of(ui.visuals().dark_mode).ink_strong,
        );
        let mut buttons = ui.new_child(egui::UiBuilder::new().max_rect(bar).layout(egui::Layout::right_to_left(egui::Align::Center)));
        if buttons.small_button("\u{00d7}").on_hover_text("Put it away").clicked() {
            self.dispatch("view.panel", &Args::new().with("hide", Value::Str(pane.word().into())));
        }
        let now = self.place(pane).dock;
        let mut chosen = None;
        let _menu = buttons.menu_button("Dock", |ui| {
            for dock in Dock::ALL {
                let item = ui.selectable_label(dock == now, dock.label());
                #[cfg(test)]
                self.layout.dock_items.push((dock, item.rect));
                if item.clicked() {
                    chosen = Some(dock);
                    ui.close();
                }
            }
        });
        #[cfg(test)]
        {
            self.layout.dock_button[pane as usize] = Some(_menu.response.rect);
        }
        if let Some(dock) = chosen {
            self.move_pane(pane, dock);
        }
        if handle.drag_started()
            && let Some(press) = ui.input(|i| i.pointer.press_origin())
        {
            // Held where it was taken, or as near that as the floating panel is wide.
            let grab = press - whole.min;
            let grab = egui::vec2(grab.x.min(self.place(pane).size.x - 60.0), grab.y.min(HEADER));
            self.layout.moving = Some(Moving { pane, press, grab, loose: now == Dock::Float });
        }
    }

    /// The corner a floating panel is sized by.
    fn resize_grip(&mut self, ui: &mut egui::Ui, pane: Pane) {
        if self.place(pane).dock != Dock::Float {
            return;
        }
        let corner = ui.max_rect().max + egui::vec2(8.0, 8.0);
        let grip = egui::Rect::from_min_max(corner - egui::vec2(14.0, 14.0), corner);
        let response = ui
            .interact(grip, egui::Id::new(("pane_grip", pane.word())), egui::Sense::drag())
            .on_hover_cursor(egui::CursorIcon::ResizeNwSe);
        for inset in [3.0, 7.0] {
            ui.painter().line_segment(
                [egui::pos2(grip.right() - inset, grip.bottom() - 2.0), egui::pos2(grip.right() - 2.0, grip.bottom() - inset)],
                egui::Stroke::new(1.0_f32, chrome::of(ui.visuals().dark_mode).border),
            );
        }
        if response.dragged() {
            let place = &mut self.layout.places[pane as usize];
            place.size = (place.size + response.drag_delta()).max(pane.smallest());
        }
        if response.drag_stopped() {
            self.keep_places();
        }
    }

    /// Docks or floats a panel as its menu and a drop do: by the command a typed line runs.
    fn move_pane(&mut self, pane: Pane, dock: Dock) {
        let args = Args::new().with("show", Value::Str(pane.word().into())).with("dock", Value::Str(dock.word().into()));
        self.dispatch("view.panel", &args);
    }

    /// Carries a panel held by its title bar, shows where it would dock, and places it when let
    /// go. Read from the pointer itself, since the panel changes container as it comes away.
    pub(crate) fn drive_pane_drag(&mut self, ctx: &egui::Context) {
        let Some(mut moving) = self.layout.moving else { return };
        let (at, down) = ctx.input(|i| (i.pointer.latest_pos(), i.pointer.primary_down()));
        // A drop snaps to the edges of the room below the menu, its top edge included.
        let screen = below_menu(ctx.content_rect());
        if let Some(at) = at {
            moving.loose |= at.distance(moving.press) > PULL;
            if moving.loose {
                let place = &mut self.layout.places[moving.pane as usize];
                place.dock = Dock::Float;
                place.at = Some(at - moving.grab);
            }
        }
        let side = at.filter(|_| moving.loose).and_then(|at| snap(screen, at));
        if down {
            self.layout.moving = Some(moving);
            let shown = side.and_then(|side| {
                let mut places = self.layout.places;
                places[moving.pane as usize].dock = side;
                docked_layout(&places, self.panes_shown(), self.layout.over, screen).cards[moving.pane as usize]
            });
            if let Some(shown) = shown {
                let painter = ctx.layer_painter(egui::LayerId::new(egui::Order::Foreground, egui::Id::new("dock_preview")));
                let brass = chrome::of(ctx.global_style().visuals.dark_mode).brass;
                painter.rect_filled(shown, 0.0, brass.gamma_multiply(0.18));
                painter.rect_stroke(shown, 0.0, egui::Stroke::new(1.5_f32, brass), egui::StrokeKind::Inside);
            }
            ctx.request_repaint();
        } else {
            self.layout.moving = None;
            match side {
                Some(side) => self.move_pane(moving.pane, side),
                None => self.keep_places(),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A panel docks to the edge it is let go beside**, the nearer of two in a corner, and floats
    /// anywhere else.
    #[test]
    fn a_drop_near_an_edge_docks_there() {
        let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1600.0, 1000.0));
        assert_eq!(snap(screen, egui::pos2(10.0, 500.0)), Some(Dock::Left));
        assert_eq!(snap(screen, egui::pos2(1590.0, 500.0)), Some(Dock::Right));
        assert_eq!(snap(screen, egui::pos2(800.0, 12.0)), Some(Dock::Top));
        assert_eq!(snap(screen, egui::pos2(30.0, 995.0)), Some(Dock::Bottom));
        assert_eq!(snap(screen, egui::pos2(800.0, 500.0)), None);
    }

    #[test]
    fn saved_places_are_read_over_the_usual_ones() {
        assert_eq!(layout_of(None), (usual_places(), USUAL_OPEN));
        let (places, open) = layout_of(Some(
            r#"{ "docks": { "graph": { "dock": "left", "at": [5, 6], "wide": 300, "open": true }, "notebook": { "dock": "up" } } }"#,
        ));
        assert_eq!(places[Pane::Graph as usize].dock, Dock::Left);
        assert_eq!(places[Pane::Graph as usize].at, Some(egui::pos2(5.0, 6.0)));
        assert_eq!(places[Pane::Graph as usize].wide, Some(300.0));
        assert_eq!(places[Pane::Blocks as usize], usual_places()[Pane::Blocks as usize]);
        assert_eq!(open, [true, true, false]);
        // A shelf somebody has built is shown until they put it away.
        assert!(layout_of(Some(r#"{ "shelf": ["create.sphere"] }"#)).1[Pane::Shelf as usize]);
        assert!(!layout_of(Some(r#"{ "shelf": ["create.sphere"], "docks": { "shelf": { "open": false } } }"#)).1[Pane::Shelf as usize]);
    }

    /// **A docked panel stands on the picture and what keeps to its corners keeps clear**: the
    /// sides run the whole height and the bottom lies between them.
    #[test]
    fn docked_panels_leave_the_rest_clear() {
        let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1600.0, 1000.0));
        let docked = docked_layout(&usual_places(), [true, true, false], [0.0; 3], screen);
        let (blocks, graph) = (docked.cards[0].expect("blocks"), docked.cards[1].expect("graph"));
        assert_eq!(blocks, egui::Rect::from_min_max(egui::pos2(10.0, 10.0), egui::pos2(380.0, 990.0)));
        assert_eq!(graph, egui::Rect::from_min_max(egui::pos2(390.0, 730.0), egui::pos2(1590.0, 990.0)));
        assert_eq!(docked.clear, egui::Rect::from_min_max(egui::pos2(380.0, 0.0), egui::pos2(1600.0, 730.0)));
        assert_eq!(docked_layout(&usual_places(), [false; 3], [0.0; 3], screen).clear, screen);

        // The shelf as a strip along the bottom: thinner than a panel, and outside the graph.
        let mut places = usual_places();
        places[Pane::Shelf as usize].dock = Dock::Bottom;
        let docked = docked_layout(&places, [false, true, true], [0.0; 3], screen);
        let (graph, shelf) = (docked.cards[1].expect("graph"), docked.cards[2].expect("shelf"));
        assert_eq!((shelf.height(), shelf.bottom()), (86.0, 990.0));
        assert_eq!(graph.bottom(), shelf.top() - INSET);
    }
}

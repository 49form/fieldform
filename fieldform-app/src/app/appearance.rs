// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026 49form
//! How the window looks: day or night, and how bright the picture is drawn. Settings of the
//! person's, kept from one session to the next, and nothing of the document.

use eframe::egui;
use fieldform_ops::{Args, Value};

use crate::app::display_corner::pair;
use crate::App;

/// **Whether the day theme can be chosen. It cannot, for now** (the owner, 2026-12-27): built,
/// and it does not look right yet. Off, its two commands are not in this build (`Command::built`),
/// the Display section has no theme row and a saved "day" is not read. To bring it back, set this
/// and look at it again.
pub(crate) const DAY_OFFERED: bool = false;

/// How bright the picture may be drawn, as a factor on what the room gives.
pub(crate) const BRIGHTNESS: std::ops::RangeInclusive<f32> = 0.25..=4.0;

/// Whether the settings file asks for the day theme; night with nothing saved.
pub(crate) fn saved_day() -> bool {
    // A test never reads the person's own settings.
    DAY_OFFERED && day_of(if cfg!(test) { None } else { crate::settings::read() }.as_deref())
}

fn day_of(settings: Option<&str>) -> bool {
    crate::settings::entries(settings).get("theme").and_then(|v| v.as_str()) == Some("day")
}

/// The brightness with nothing saved: twice what the room gives (the owner, 2026-12-27).
const STARTING_BRIGHTNESS: f32 = 2.0;

/// The brightness the settings file holds; [`STARTING_BRIGHTNESS`] with nothing saved.
pub(crate) fn saved_brightness() -> f32 {
    brightness_of(if cfg!(test) { None } else { crate::settings::read() }.as_deref())
}

fn brightness_of(settings: Option<&str>) -> f32 {
    let held = crate::settings::entries(settings).get("brightness").and_then(|v| v.as_f64());
    held.map_or(STARTING_BRIGHTNESS, |factor| (factor as f32).clamp(*BRIGHTNESS.start(), *BRIGHTNESS.end()))
}

impl App {
    /// `theme mode=day` or `night`; a bare `theme` says which is on.
    pub(crate) fn theme_from_console(&mut self, args: &Args) {
        let wanted = args.get("mode").map(|v| v.text().to_ascii_lowercase());
        match wanted.as_deref() {
            Some("day") => self.set_day(true),
            Some("night") => self.set_day(false),
            Some(other) => self.warn(format!("No theme called {other} \u{2014} day or night")),
            None => self.say(format!("The {} theme. Say `theme mode=<day|night>`.", theme_word(self.view.day))),
        }
    }

    fn set_day(&mut self, day: bool) {
        self.view.day = day;
        crate::theme::wear(&self.egui_ctx, day);
        if !cfg!(test)
            && let Err(why) = crate::settings::write("theme", serde_json::json!(theme_word(day)))
        {
            self.warn(format!("The theme could not be kept: {why}"));
        }
        self.say(format!("The {} theme", theme_word(day)));
    }

    /// `display brightness=150`, in per cent.
    pub(crate) fn brightness_from_console(&mut self, wanted: &str) {
        let held = BRIGHTNESS.start() * 100.0..=BRIGHTNESS.end() * 100.0;
        let Some(percent) = wanted.trim().trim_end_matches('%').parse::<f32>().ok().filter(|p| held.contains(p))
        else {
            self.warn(format!(
                "Brightness is a number of per cent from {:.0} to {:.0}, not {wanted}",
                held.start(),
                held.end()
            ));
            return;
        };
        self.view.brightness = percent / 100.0;
        self.keep_brightness();
        self.say(format!("Brightness {percent:.0}%"));
    }

    fn keep_brightness(&mut self) {
        if !cfg!(test)
            && let Err(why) = crate::settings::write("brightness", serde_json::json!(self.view.brightness))
        {
            self.warn(format!("The brightness could not be kept: {why}"));
        }
    }

    /// The theme and the brightness, in the Display panel.
    pub(crate) fn appearance_rows(&mut self, ui: &mut egui::Ui) {
        if DAY_OFFERED {
            let mut wanted = None;
            pair(ui, "Theme", |ui| {
                for day in [true, false] {
                    let label = if day { "Day" } else { "Night" };
                    if ui.selectable_label(self.view.day == day, label).clicked() && self.view.day != day {
                        wanted = Some(day);
                    }
                }
            });
            if let Some(day) = wanted {
                let mode = Value::Str(theme_word(day).into());
                self.dispatch("view.theme", &Args::new().with("mode", mode));
            }
        }
        let mut percent = self.view.brightness * 100.0;
        let mut response = None;
        pair(ui, "Brightness", |ui| {
            // The track, then its number at the column's right edge; the two fill the column.
            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                let spacing = ui.spacing();
                let track = ui.available_width() - spacing.interact_size.x - spacing.item_spacing.x;
                ui.spacing_mut().slider_width = track.max(24.0);
                let slider = egui::Slider::new(&mut percent, BRIGHTNESS.start() * 100.0..=BRIGHTNESS.end() * 100.0)
                    .logarithmic(true)
                    .fixed_decimals(0)
                    .suffix("%");
                response = Some(ui.add(slider).on_hover_text("How bright the part and what is around it are drawn"));
            });
        });
        let Some(response) = response else { return };
        if response.changed() {
            self.view.brightness = percent / 100.0;
        }
        // Kept once the drag is over, or as a number is typed.
        if response.drag_stopped() || (response.changed() && !response.dragged()) {
            self.keep_brightness();
        }
    }
}

fn theme_word(day: bool) -> &'static str {
    if day { "day" } else { "night" }
}

#[cfg(test)]
mod tests {
    use super::{brightness_of, day_of};

    #[test]
    fn the_theme_is_night_until_day_is_chosen() {
        assert!(!day_of(None));
        assert!(!day_of(Some(r#"{"theme": "night"}"#)));
        assert!(day_of(Some(r#"{"theme": "day"}"#)));
    }

    #[test]
    fn a_saved_brightness_is_held_to_its_range() {
        assert_eq!(brightness_of(None), 2.0);
        assert_eq!(brightness_of(Some(r#"{"brightness": 1.5}"#)), 1.5);
        assert_eq!(brightness_of(Some(r#"{"brightness": 100}"#)), 4.0);
    }
}

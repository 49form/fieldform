// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026 49form
//! The panel frames the floating interface is built from. The colours are
//! [`crate::theme::chrome`]'s.

use eframe::egui;
use egui::Stroke;

use crate::theme::chrome;

/// The frame of a floating panel: clear, so that the picture shows through it, with a thin rim to
/// say where it ends. No shadow, which would be painted under the whole of it and shade the picture.
pub(crate) fn floating_frame(dark: bool) -> egui::Frame {
    egui::Frame::new().stroke(Stroke::new(1.0_f32, chrome::of(dark).line)).inner_margin(10)
}

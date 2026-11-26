// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026 49form
//! The material and the environment, from the panel and from the console.

use crate::*;

impl App {
    /// `material preset=<name>` from the console, or `material` alone to hear the choices.
    pub(crate) fn set_material_from_console(&mut self, args: &Args) {
        let names: Vec<&str> = Material::presets().iter().map(|p| p.name).collect();
        let Some(wanted) = args.get("preset").and_then(|v| v.as_str().map(str::to_string)) else {
            self.say(format!(
                "Presets: {}. Say `material preset=<name>`, or `preset=default` to clear.",
                names.join(", ")
            ));
            return;
        };
        if wanted.eq_ignore_ascii_case("default") || wanted.eq_ignore_ascii_case("none") {
            self.set_part_material(None);
            self.say("Material: default");
            return;
        }
        match Material::preset(&wanted) {
            Some(m) => {
                let name = m.preset_name().unwrap_or("custom");
                self.set_part_material(if m == Material::default() { None } else { Some(m) });
                self.say(format!("Material: {name}"));
            }
            None => self.warn(format!(
                "No material called {wanted}. Presets: {}",
                names.join(", ")
            )),
        }
    }

    /// Lights the part by another room, and says what the room is for.
    pub(crate) fn set_environment(&mut self, choice: fieldform_gpu::EnvironmentChoice) {
        if self.view.environment == choice {
            return;
        }
        self.view.environment = choice;
        // Said when it is chosen: the zebra in particular does nothing visible on clay, and
        // the one sentence that explains why is only interesting once it has been picked.
        self.say(format!("Environment: {} — {}", choice.label(), choice.hint()));
    }

    /// `environment name=<studio|showroom|zebra>` from the console, or `environment` alone to
    /// hear the choices.
    pub(crate) fn set_environment_from_console(&mut self, args: &Args) {
        let names: Vec<&str> = fieldform_gpu::EnvironmentChoice::ALL
            .iter()
            .map(|c| c.label())
            .collect();
        let Some(wanted) = args.get("name").and_then(|v| v.as_str().map(str::to_string)) else {
            self.say(format!(
                "Environments: {}. Say `environment name=<which>`.",
                names.join(", ")
            ));
            return;
        };
        match fieldform_gpu::EnvironmentChoice::from_name(&wanted) {
            Some(choice) => self.set_environment(choice),
            None => self.warn(format!(
                "No environment called {wanted}. Environments: {}",
                names.join(", ")
            )),
        }
    }
}

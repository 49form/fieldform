// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026 49form
//! The extensions library in the application: the scan, and the three verbs.
//!
//! **Scanned off the interface's thread, after the window is up.** A file that is slow to read
//! must not hold the first frame, so the menu says *Scanning…* until the scan is in. A verb that
//! needs the library while one is running waits for it, which is what makes a script that saves
//! an extension and inserts it on the next line mean the same thing every time.

use crate::extensions::definition::Definition;
use crate::extensions::insert;
use crate::extensions::library::{self, Library, State};
use crate::*;
use fieldform_ops::Batch;
use std::sync::mpsc;

/// The library as the application holds it.
#[derive(Default)]
pub(crate) struct ExtensionsState {
    /// The last scan's result, once one is in.
    pub(crate) library: Option<Library>,
    /// A scan in flight.
    scanning: Option<mpsc::Receiver<Library>>,
    /// Whether the first scan has been started, which happens on the first frame.
    started: bool,
}

/// The verbs' own words for what a flag says.
fn flag(args: &Args, key: &str) -> bool {
    crate::console_keys::flag(args, key)
}

fn text(args: &Args, key: &str) -> Option<String> {
    args.get(key).and_then(|v| v.as_str()).map(str::to_string)
}

impl App {
    /// Starts the first scan once the window is up, and picks a finished one up. Every frame.
    pub(crate) fn drive_extensions(&mut self, ctx: &egui::Context) {
        if !self.extensions.started {
            self.start_extension_scan();
        }
        if let Some(receiver) = &self.extensions.scanning {
            match receiver.try_recv() {
                Ok(library) => {
                    self.extensions.library = Some(library);
                    self.extensions.scanning = None;
                }
                Err(mpsc::TryRecvError::Empty) => ctx.request_repaint_after(std::time::Duration::from_millis(100)),
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.extensions.scanning = None;
                    self.warn("The extensions scan stopped without a result");
                }
            }
        }
    }

    /// Reads both folders again, on a thread of its own.
    fn start_extension_scan(&mut self) {
        self.extensions.started = true;
        let (send, receive) = mpsc::channel();
        let ctx = self.egui_ctx.clone();
        let folders = library::folders();
        let spawned = std::thread::Builder::new().name("extensions scan".to_string()).spawn(move || {
            let _ = send.send(Library::scan(&folders));
            ctx.request_repaint();
        });
        match spawned {
            Ok(_) => self.extensions.scanning = Some(receive),
            // No thread to be had: read here rather than not at all.
            Err(_) => self.extensions.library = Some(Library::scan(&library::folders())),
        }
    }

    /// The library, waiting for a scan in flight and making the first one here if none has run.
    pub(crate) fn extension_library(&mut self) -> &Library {
        if let Some(receiver) = self.extensions.scanning.take()
            && let Ok(library) = receiver.recv()
        {
            self.extensions.library = Some(library);
        }
        if self.extensions.library.is_none() {
            self.extensions.started = true;
            self.extensions.library = Some(Library::scan(&library::folders()));
        }
        self.extensions.library.as_ref().expect("scanned above")
    }

    /// `extensions` lists the library; `-rescan` reads both folders again; `-folder` opens the
    /// person's folder in the file manager, making it first if it is not there.
    pub(crate) fn extensions_command(&mut self, args: &Args) {
        if flag(args, "rescan") {
            self.start_extension_scan();
            self.say("Reading the extensions folders again");
            return;
        }
        if flag(args, "folder") {
            if self.agent_link.state.guard.is_some() {
                self.warn("`extensions -folder` opens a window of another application, which an agent may not do");
                return;
            }
            let Some(folder) = library::user_folder() else {
                self.warn("There is no folder for your own extensions: no settings folder could be found");
                return;
            };
            if let Err(e) = std::fs::create_dir_all(&folder) {
                self.warn(format!("Could not make {}: {e}", folder.display()));
                return;
            }
            // Never from a test, which would open a window on whoever runs them.
            if !cfg!(test) {
                let opener = if cfg!(windows) { "explorer" } else { "xdg-open" };
                let _ = std::process::Command::new(opener).arg(&folder).spawn();
            }
            self.say(format!("Opened your extensions folder, {}", folder.display()));
            return;
        }
        let listing = self.extension_library().listing();
        for line in listing.lines() {
            self.say(line.to_string());
        }
    }

    /// `extension name="Group/Name" ['name']`: inserts a library entry into the active part as
    /// ordinary blocks (§6), one undo step, its output selected so a naming lands on it.
    pub(crate) fn extension_command(&mut self, args: &Args) {
        let Some(key) = text(args, "name") else {
            self.warn("Say which: `extension name=\"Group/Name\"` — `extensions` lists the library");
            return;
        };
        let entry = match self.extension_library().find(&key) {
            Ok(entry) => entry.clone(),
            Err(why) => {
                self.warn(why);
                return;
            }
        };
        if let Err(why) = entry.insertable() {
            self.warn(why);
            return;
        }
        let Some(def) = &entry.definition else {
            self.warn(format!("{} was listed without its definition", entry.name));
            return;
        };
        self.insert_definition(&entry.name, def, entry.state == State::RowsOnly);
    }

    /// Makes the insert, or says why it was not made and leaves the document as it was.
    fn insert_definition(&mut self, label: &str, def: &Definition, rows_only: bool) {
        let part = self.active_part;
        let mut prepared = match insert::prepare(&self.doc, part, def) {
            Ok(prepared) => prepared,
            Err(why) => {
                self.warn(format!("{label} was not inserted: {why}"));
                return;
            }
        };
        // What a paste does around the same edit, which this is as well.
        self.splash_shown = false;
        self.material_gesture = None;
        self.gesture = None;
        // **In a section of its own, at the foot of the notebook and named after it** (backlog item
        // 231), so that two or three are told apart from the start. The active section stays where
        // it was: what is made next is the person's own work and not part of the extension.
        let before = self.doc.notebook.clone();
        let mut book = before.clone();
        let under = match book.add(None, label) {
            Ok(section) => section,
            Err(why) => {
                self.warn(format!("{label} was not inserted: {why}"));
                return;
            }
        };
        book.assign_all(prepared.rows().into_iter().map(|row| (row, under)));
        let heading = book.sections.iter().find(|s| s.id == under).map(|s| s.name.clone()).unwrap_or_default();
        prepared.write_geometry(&mut self.doc);
        let mut commands = std::mem::take(&mut prepared.commands);
        commands.push(Box::new(fieldform_ops::SetNotebook::new(before, book)));
        if let Err(e) = self.stack.execute(&mut self.doc, Box::new(Batch::new("extension.insert", commands))) {
            prepared.unwrite_geometry(&mut self.doc);
            self.warn(format!("{label} was not inserted: {e}"));
            return;
        }
        self.stamp_in_order(&prepared.nodes);
        self.stamp_curves_in_order(&prepared.curves);
        self.select_body(prepared.output);
        self.mark_changed();
        self.rebuild_curve_display();
        self.rebuild_render_resources();
        self.refresh_profiles_with(false);
        if rows_only {
            self.say(format!("{label} has several bodies and no Output — it inserts as rows."));
        }
        let blocks = prepared.nodes.len();
        let numbers = def.doc.parameters.len();
        let mut said = format!(
            "Inserted {label} under {heading:?}: {blocks} block{}{}",
            if blocks == 1 { "" } else { "s" },
            match numbers {
                0 => String::new(),
                1 => " and 1 named number".to_string(),
                n => format!(" and {n} named numbers"),
            }
        );
        if !prepared.renamed.is_empty() {
            let moved: Vec<String> = prepared.renamed.iter().map(|(was, now)| format!("{was} as {now}")).collect();
            said.push_str(&format!(" — names already taken here, so {} arrived", moved.join(", ")));
        }
        self.say(said);
    }

    /// `saveextension name="Rounded slot" [group="Mine"] [-replace]`: writes a **copy** of the open
    /// document into the person's extensions folder. The document's own file and name are left as
    /// they are. Before it writes it says what the definition's inputs and output will be, so an
    /// author sees it at the moment they save.
    pub(crate) fn save_extension_command(&mut self, args: &Args) {
        if self.agent_link.state.guard.is_some() {
            self.warn("`saveextension` writes into your extensions folder, outside the folders an agent may use");
            return;
        }
        let name = match text(args, "name") {
            Some(name) => name,
            // From the menu, with nothing typed: the document's own file name, when it has one.
            None => match self.saving.file.as_ref().and_then(|(p, _)| p.file_stem()).and_then(|s| s.to_str()) {
                Some(stem) => stem.to_string(),
                None => {
                    self.warn("Name it: `saveextension name=\"Rounded slot\" group=\"Mine\"`");
                    return;
                }
            },
        };
        let group = text(args, "group");
        for word in std::iter::once(&name).chain(group.as_ref()) {
            if let Err(why) = library::valid_file_word(word) {
                self.warn(format!("Not saved: {why}"));
                return;
            }
        }
        let Some(folder) = library::user_folder() else {
            self.warn("There is no folder for your own extensions: no settings folder could be found");
            return;
        };
        let key = match &group {
            Some(g) => format!("{g}/{name}"),
            None => name.clone(),
        };
        let dir = match &group {
            Some(g) => folder.join(g),
            None => folder.clone(),
        };
        let path = dir.join(format!("{name}.{}", crate::file_names::DOCUMENT_EXTENSION));
        if path.exists() && !flag(args, "replace") {
            self.warn(format!("{key} is already in the library — `-replace` writes over it"));
            return;
        }
        // Before any save: a variable a settle made this frame is named first, as a save does.
        self.drain_ownership_changes(false);
        let def = match Definition::of(self.doc.clone()) {
            Ok(def) => def,
            Err(crate::extensions::definition::Unreadable::NeedsNewerBuild(kind)) => {
                self.warn(format!("Not saved: it holds a block this build does not know (`{kind}`)"));
                return;
            }
            Err(crate::extensions::definition::Unreadable::DoesNotOpen(why)) => {
                self.warn(format!("Not saved: {why}"));
                return;
            }
        };
        self.say(format!("{key}: {}", def.summary()));
        let written = std::fs::create_dir_all(&dir)
            .map_err(|e| e.to_string())
            .and_then(|_| fieldform_io::to_archive(&self.doc).map_err(|e| e.to_string()))
            .and_then(|archive| archive.write(&path).map_err(|e| e.to_string()));
        if let Err(e) = written {
            self.warn(format!("Could not save {key}: {e}"));
            return;
        }
        self.start_extension_scan();
        self.say(format!("Saved a copy as the extension {key}, in {} — the document itself is unchanged", dir.display()));
    }
}
